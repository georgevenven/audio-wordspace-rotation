"""50-Way K-Shot In-Context Classification on ESC-50 with Classic Unquantized bf16 LLMs.

Supports:
  - qwen25_7b: Qwen/Qwen2.5-7B-Instruct (1x median native norm, bf16)
  - gemma2_9b: unsloth/gemma-2-9b-it (1x median native norm, bf16)

Uses exact DynamicCache KV-cache prefix reuse + batched query suffix evaluation.
Downloads into dedicated beans_bridge/esc50_fewshot/_hf_cache and wipes it immediately on exit!
"""
import argparse
import gc
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

ESC_DIR = Path(__file__).resolve().parent
HF_CACHE = ESC_DIR / "_hf_cache"
os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

sys.path.insert(0, str(ESC_DIR))
from common_esc50 import (  # noqa: E402
    CANDIDATE_CLASS_LABELS,
    FOLDS,
    K_LIST,
    N_CLASSES,
    SEEDS,
    build_all_transforms,
    compute_50way_metrics,
    load_esc50_features,
    make_split,
    precompute_lexical_basis,
)

MODELS = {
    "qwen25_7b": dict(repo="Qwen/Qwen2.5-7B-Instruct", default_batch=16),
    "gemma2_9b": dict(repo="unsloth/gemma-2-9b-it", default_batch=8),
}

USER_MSG = (
    "Remember each key-value pair below. For the final key, output only its exact paired value."
)


def wipe_hf_cache():
    if HF_CACHE.exists():
        shutil.rmtree(HF_CACHE, ignore_errors=True)


def render_header(tokenizer):
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": USER_MSG}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return rendered + "Table"


def select_labels_and_anchors_hf(tokenizer, E_cpu, esc_classes, n_anchors=2400):
    """Select 50 clean single-token class labels and 2,400 disjoint single-token anchor words.

    Uses 4-token demonstrations: ("\n", " <slot>", " ->", " <label>") and 3-token query suffix ("\n", " <query>", " ->").
    """
    V, D = E_cpu.shape
    header_raw = render_header(tokenizer)
    header_ids = tokenizer.encode(header_raw, add_special_tokens=False)

    # Resolve "\n" and " ->" token IDs cleanly in context
    base_ex = tokenizer.encode("Table", add_special_tokens=False)
    ex_nl = tokenizer.encode("Table\n", add_special_tokens=False)
    assert len(ex_nl) == len(base_ex) + 1 and ex_nl[:-1] == base_ex, (base_ex, ex_nl)
    nl_id = int(ex_nl[-1])

    probe_w = tokenizer.encode("Table\n lake", add_special_tokens=False)
    probe_arrow = tokenizer.encode("Table\n lake ->", add_special_tokens=False)
    assert probe_arrow[: len(probe_w)] == probe_w and len(probe_arrow) >= len(probe_w) + 1
    sep_ids = probe_arrow[len(probe_w) :]

    # Select 50 clean single-token class labels (" " + w)
    base_ctx = "Table\n lake ->"
    base_ctx_ids = tokenizer.encode(base_ctx, add_special_tokens=False)
    labels = []
    label_ids = []
    used_words = set()
    used_ids = set()
    for w in CANDIDATE_CLASS_LABELS:
        ext = tokenizer.encode(base_ctx + " " + w, add_special_tokens=False)
        if len(ext) != len(base_ctx_ids) + 1 or ext[:-1] != base_ctx_ids:
            continue
        tid = int(ext[-1])
        if tid in used_ids:
            continue
        ext2 = tokenizer.encode(base_ctx + " " + w + "\n", add_special_tokens=False)
        if ext2 != base_ctx_ids + [tid, nl_id]:
            continue
        labels.append(w)
        label_ids.append(tid)
        used_words.add(w.lower())
        used_ids.add(tid)
        if len(labels) == N_CLASSES:
            break
    assert len(labels) == N_CLASSES, f"Only found {len(labels)} valid single-token labels"

    # Build ESC-50 forbidden word set
    esc_words = set()
    for cname in esc_classes:
        for part in cname.lower().replace("_", " ").split():
            esc_words.add(part)

    # Scan tokenizer vocab for clean lowercase alphabetic single-token words with leading space
    pat = re.compile(r"^ ([a-z]{3,10})$")
    vocab = tokenizer.get_vocab()
    cand_anchors = []
    for tok_str, tid in vocab.items():
        tid = int(tid)
        if tid in used_ids or tid >= V:
            continue
        decoded = tokenizer.decode([tid])
        m = pat.match(decoded)
        if not m:
            continue
        w = m.group(1)
        if w in used_words or w in esc_words:
            continue
        cand_anchors.append((tid, w))
    cand_anchors.sort(key=lambda x: x[0])

    rng = np.random.default_rng(20261223)
    order = rng.permutation(len(cand_anchors))
    anchor_ids = []
    anchor_words = []
    seen_w = set()
    lbl0, lbl0_id = labels[0], label_ids[0]
    for idx in order:
        tid, w = cand_anchors[int(idx)]
        if w in seen_w:
            continue
        seq = tokenizer.encode(f"Table\n {w} -> {lbl0}", add_special_tokens=False)
        if seq != base_ex + [nl_id, tid] + sep_ids + [lbl0_id]:
            continue
        anchor_ids.append(tid)
        anchor_words.append(w)
        seen_w.add(w)
        if len(anchor_ids) == n_anchors:
            break
    assert len(anchor_ids) == n_anchors, f"Only found {len(anchor_ids)} valid anchor words"

    # Verify full 2-demo prompt exact token sequence
    sample_prompt = (
        header_raw
        + f"\n {anchor_words[0]} -> {labels[0]}\n {anchor_words[1]} -> {labels[1]}\n {anchor_words[2]} ->"
    )
    sample_ids = tokenizer.encode(sample_prompt, add_special_tokens=False)
    expected_ids = header_ids + [
        nl_id, anchor_ids[0], *sep_ids, label_ids[0],
        nl_id, anchor_ids[1], *sep_ids, label_ids[1],
        nl_id, anchor_ids[2], *sep_ids,
    ]
    assert sample_ids == expected_ids, (
        f"Prompt boundary mismatch!\ngot: {sample_ids[-15:]}\nexp: {expected_ids[-15:]}"
    )

    # Sample native token pool for median norm & ICRL OT-Embed
    row_norms = np.linalg.norm(E_cpu, axis=1)
    lo = min(1024, V // 10)
    hi = int(V * 0.90)
    cand_pool = np.flatnonzero(row_norms[lo:hi] > 1e-6) + lo
    rng_pool = np.random.default_rng(35188)
    pool_ids = rng_pool.choice(cand_pool, size=min(4096, len(cand_pool)), replace=False)
    E_pool = E_cpu[pool_ids].astype(np.float64)
    median_norm = float(np.median(row_norms[pool_ids]))

    anchor_embs = E_cpu[anchor_ids].astype(np.float64)
    label_embs = E_cpu[label_ids].astype(np.float32)

    return dict(
        header_raw=header_raw,
        header_ids=header_ids,
        header_emb=E_cpu[header_ids].astype(np.float32),
        nl_id=nl_id,
        nl_emb=E_cpu[nl_id].astype(np.float32),
        sep_ids=sep_ids,
        sep_emb=E_cpu[sep_ids].astype(np.float32),
        labels=labels,
        label_ids=np.array(label_ids, dtype=np.int64),
        label_embs=label_embs,
        anchor_words=anchor_words,
        anchor_ids=np.array(anchor_ids, dtype=np.int64),
        anchor_embs=anchor_embs,
        E_pool=E_pool,
        median_norm=median_norm,
    )


def clone_expand_cache(prefix_cache, batch_size):
    """Create a fresh DynamicCache sharing prefix KV tensors expanded to batch_size."""
    legacy = prefix_cache.to_legacy_cache()
    expanded = tuple((k.expand(batch_size, -1, -1, -1), v.expand(batch_size, -1, -1, -1)) for k, v in legacy)
    return DynamicCache.from_legacy_cache(expanded)


class HFPrefixRunner:
    def __init__(self, model, tokenizer, cfg, batch_size=16):
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.batch_size = batch_size
        self.label_ids_t = torch.tensor(cfg["label_ids"], dtype=torch.long, device=self.device)
        self.header_t = torch.from_numpy(cfg["header_emb"]).to(device=self.device, dtype=self.dtype)
        self.nl_t = torch.from_numpy(cfg["nl_emb"]).to(device=self.device, dtype=self.dtype)
        self.sep_t = torch.from_numpy(cfg["sep_emb"]).to(device=self.device, dtype=self.dtype)
        self.L_sep = int(self.sep_t.shape[0])
        self.label_embs_t = torch.from_numpy(cfg["label_embs"]).to(device=self.device, dtype=self.dtype)
        self.D = cfg["header_emb"].shape[1]

    def build_prefix_tensor(self, sup_emb, sup_y):
        N = len(sup_y)
        L_hdr = self.header_t.shape[0]
        step = 3 + self.L_sep
        prefix = torch.empty((1, L_hdr + step * N, self.D), dtype=self.dtype, device=self.device)
        prefix[0, :L_hdr] = self.header_t
        prefix[0, L_hdr + 0 :: step] = self.nl_t
        prefix[0, L_hdr + 1 :: step] = torch.from_numpy(np.ascontiguousarray(sup_emb)).to(device=self.device, dtype=self.dtype)
        for k in range(self.L_sep):
            prefix[0, L_hdr + 2 + k :: step] = self.sep_t[k]
        y_t = torch.tensor(sup_y, dtype=torch.long, device=self.device)
        prefix[0, L_hdr + 2 + self.L_sep :: step] = self.label_embs_t[y_t]
        return prefix

    @torch.no_grad()
    def eval_prefix_and_queries(self, sup_emb, sup_y, test_emb, test_y):
        prefix = self.build_prefix_tensor(sup_emb, sup_y)
        L_prefix = prefix.shape[1]

        out_pre = self.model(inputs_embeds=prefix, use_cache=True, logits_to_keep=1)
        prefix_cache = out_pre.past_key_values
        del out_pre

        N_test = len(test_emb)
        test_t = torch.from_numpy(np.ascontiguousarray(test_emb)).to(device=self.device, dtype=self.dtype)
        logits_50 = np.empty((N_test, N_CLASSES), dtype=np.float64)
        full_top1 = np.empty(N_test, dtype=np.int64)
        lse_all = np.empty(N_test, dtype=np.float64)

        suf_len = 2 + self.L_sep
        cache_pos = torch.arange(L_prefix, L_prefix + suf_len, dtype=torch.long, device=self.device)

        for start in range(0, N_test, self.batch_size):
            end = min(N_test, start + self.batch_size)
            B = end - start
            suf = torch.empty((B, suf_len, self.D), dtype=self.dtype, device=self.device)
            suf[:, 0, :] = self.nl_t
            suf[:, 1, :] = test_t[start:end]
            suf[:, 2:, :] = self.sep_t.unsqueeze(0)

            batch_cache = clone_expand_cache(prefix_cache, B)
            out = self.model(
                inputs_embeds=suf,
                past_key_values=batch_cache,
                cache_position=cache_pos,
                use_cache=True,
                logits_to_keep=1,
            )
            logits = out.logits[:, -1, :].float()  # (B, V)
            logits_50[start:end] = logits[:, self.label_ids_t].cpu().numpy().astype(np.float64)
            full_top1[start:end] = logits.argmax(dim=-1).cpu().numpy().astype(np.int64)
            lse_all[start:end] = torch.logsumexp(logits, dim=-1).cpu().numpy().astype(np.float64)
            del batch_cache, out, logits

        del prefix_cache, prefix, test_t
        metrics = compute_50way_metrics(logits_50, full_top1, lse_all, self.cfg["label_ids"], test_y)
        metrics["prefix_tokens"] = int(L_prefix)
        return metrics

    @torch.no_grad()
    def run_preflight_checks(self):
        print("\n--- Preflight Check: KV-Cache Parity & Pure-Text 50-Way 1-Shot Lookup ---", flush=True)
        rng = np.random.default_rng(12345)
        perm = rng.permutation(N_CLASSES)
        text_sup_embs = self.cfg["anchor_embs"][:N_CLASSES].astype(np.float32)[perm]
        text_sup_y = perm.astype(np.int64)

        # 1. Exact KV-cache parity check on 4 queries (cached batched vs uncached single-query)
        prefix = self.build_prefix_tensor(text_sup_embs, text_sup_y)
        L_prefix = prefix.shape[1]
        prefix_cache = self.model(inputs_embeds=prefix, use_cache=True, logits_to_keep=1).past_key_values

        suf_len = 2 + self.L_sep
        q4 = torch.from_numpy(self.cfg["anchor_embs"][:4].astype(np.float32)).to(device=self.device, dtype=self.dtype)
        suf4 = torch.empty((4, suf_len, self.D), dtype=self.dtype, device=self.device)
        suf4[:, 0, :] = self.nl_t
        suf4[:, 1, :] = q4
        suf4[:, 2:, :] = self.sep_t.unsqueeze(0)
        cache_pos = torch.arange(L_prefix, L_prefix + suf_len, dtype=torch.long, device=self.device)

        # Cached batch=1 and cached batch=4
        cached_b1 = []
        for j in range(4):
            bc = clone_expand_cache(prefix_cache, 1)
            o = self.model(inputs_embeds=suf4[j : j + 1], past_key_values=bc, cache_position=cache_pos, use_cache=True, logits_to_keep=1)
            cached_b1.append(o.logits[0, -1, :].float().cpu().numpy())

        bc4 = clone_expand_cache(prefix_cache, 4)
        cached_b4 = self.model(inputs_embeds=suf4, past_key_values=bc4, cache_position=cache_pos, use_cache=True, logits_to_keep=1).logits[:, -1, :].float().cpu().numpy()

        uncached_list = []
        for j in range(4):
            full = torch.cat([prefix, suf4[j : j + 1]], dim=1)
            o = self.model(inputs_embeds=full, use_cache=False, logits_to_keep=1)
            uncached_list.append(o.logits[0, -1, :].float().cpu().numpy())
        uncached = np.stack(uncached_list, axis=0)
        cached_b1 = np.stack(cached_b1, axis=0)

        # Also check input_ids vs inputs_embeds parity on query 0
        sample_ids = (
            self.cfg["header_ids"]
            + sum(
                [[self.cfg["nl_id"], int(self.cfg["anchor_ids"][perm[i]]), *self.cfg["sep_ids"], int(self.cfg["label_ids"][perm[i]])] for i in range(N_CLASSES)],
                [],
            )
            + [self.cfg["nl_id"], int(self.cfg["anchor_ids"][0]), *self.cfg["sep_ids"]]
        )
        ids_t = torch.tensor([sample_ids], dtype=torch.long, device=self.device)
        id_logits = self.model(input_ids=ids_t, use_cache=False, logits_to_keep=1).logits[0, -1, :].float().cpu().numpy()
        ids_vs_emb_diff = float(np.max(np.abs(id_logits - uncached[0])))

        lbl_idx = self.cfg["label_ids"]
        diff_b1_all = float(np.max(np.abs(cached_b1 - uncached)))
        diff_b1_50 = float(np.max(np.abs(cached_b1[:, lbl_idx] - uncached[:, lbl_idx])))
        diff_b4_all = float(np.max(np.abs(cached_b4 - uncached)))
        diff_b4_50 = float(np.max(np.abs(cached_b4[:, lbl_idx] - uncached[:, lbl_idx])))

        def probs50(arr):
            z = arr[:, lbl_idx].astype(np.float64)
            z = z - z.max(axis=1, keepdims=True)
            e = np.exp(z)
            return e / e.sum(axis=1, keepdims=True)

        prob_diff_b1 = float(np.max(np.abs(probs50(cached_b1) - probs50(uncached))))
        prob_diff_b4 = float(np.max(np.abs(probs50(cached_b4) - probs50(uncached))))
        argmax_b4 = int(np.sum(np.argmax(cached_b4[:, lbl_idx], axis=1) == np.argmax(uncached[:, lbl_idx], axis=1)))
        print(
            f"  Parity (4 queries): ids_vs_emb={ids_vs_emb_diff:.2e} | "
            f"b1_logit={diff_b1_all:.2e} (50:{diff_b1_50:.2e}, prob:{prob_diff_b1:.2e}) | "
            f"b4_logit={diff_b4_all:.2e} (50:{diff_b4_50:.2e}, prob:{prob_diff_b4:.2e}, argmax:{argmax_b4}/4)",
            flush=True,
        )
        assert ids_vs_emb_diff < 1e-3, f"input_ids vs inputs_embeds mismatch: {ids_vs_emb_diff}"
        assert prob_diff_b4 < 2.5e-2 and diff_b4_50 <= 0.50 and argmax_b4 == 4, (
            f"KV-cache parity failed: logit={diff_b4_50}, prob={prob_diff_b4}, argmax={argmax_b4}/4"
        )

        # 2. Pure-text 50-way 1-shot lookup across all 50 classes
        t0 = time.monotonic()
        text_test_embs = self.cfg["anchor_embs"][:N_CLASSES].astype(np.float32)
        text_test_y = np.arange(N_CLASSES, dtype=np.int64)
        m = self.eval_prefix_and_queries(text_sup_embs, text_sup_y, text_test_embs, text_test_y)
        dt = time.monotonic() - t0
        print(
            f"  Pure-text 50-way 1-shot ({dt:.2f}s): top1_cond={m['top1_cond']*100:.2f}%, "
            f"top1_unr={m['top1_unrestricted']*100:.2f}%, valid_mass={m['valid_mass']*100:.2f}%, "
            f"p_true={m['mean_p_true']:.4f}, nll={m['nll']:.4f}",
            flush=True,
        )
        assert m["top1_cond"] >= 0.95, f"Pure-text 50-way 1-shot too low: {m['top1_cond']}"

        return dict(
            ids_vs_emb_max_diff=ids_vs_emb_diff,
            kv_parity_b1_logit_all=diff_b1_all,
            kv_parity_b1_logit_50=diff_b1_50,
            kv_parity_b1_prob_50=prob_diff_b1,
            kv_parity_b4_logit_all=diff_b4_all,
            kv_parity_b4_logit_50=diff_b4_50,
            kv_parity_b4_prob_50=prob_diff_b4,
            pure_text_50way_1shot={k: v for k, v in m.items() if k != "pred_cond"},
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--encoders", nargs="+", default=["dasheng", "songmae"])
    ap.add_argument("--folds", nargs="+", type=int, default=FOLDS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--ks", nargs="+", type=int, default=K_LIST)
    ap.add_argument("--scale-mult", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--keep-cache", action="store_true", help="Do not wipe _hf_cache on exit (for smoke->full)")
    args = ap.parse_args()

    if args.smoke:
        args.folds = [1]
        args.seeds = [0]
        args.encoders = ["dasheng"]

    spec = MODELS[args.model]
    repo = spec["repo"]
    batch_size = args.batch_size if args.batch_size > 0 else spec["default_batch"]
    out_path = ESC_DIR / (f"{args.model}_smoke.json" if args.smoke else f"{args.model}_results.json")

    data = load_esc50_features()
    target = data["target"]
    fold_arr = data["fold"]

    if out_path.exists() and not args.smoke:
        state = json.loads(out_path.read_text())
    else:
        state = dict(model=repo, tag=args.model, scale_mult=args.scale_mult, runs={})

    t_start = time.monotonic()
    HF_CACHE.mkdir(parents=True, exist_ok=True)
    model = None
    try:
        print(f"\n=== Loading {repo} (bf16, batch_size={batch_size}) ===", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(repo, cache_dir=str(HF_CACHE))
        model = AutoModelForCausalLM.from_pretrained(
            repo,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
            cache_dir=str(HF_CACHE),
        )
        model.eval()
        E_cpu = model.get_input_embeddings().weight.detach().float().cpu().numpy()
        cfg = select_labels_and_anchors_hf(tokenizer, E_cpu, data["classes"], n_anchors=2400)
        Vt_lex = precompute_lexical_basis(cfg["anchor_embs"])
        target_norm = args.scale_mult * cfg["median_norm"]
        print(
            f"[{args.model}] shape={E_cpu.shape}, median_norm={cfg['median_norm']:.5f}, "
            f"target_norm ({args.scale_mult}x)={target_norm:.5f}, header_toks={len(cfg['header_ids'])}",
            flush=True,
        )

        runner = HFPrefixRunner(model, tokenizer, cfg, batch_size=batch_size)
        preflight = runner.run_preflight_checks()
        state["preflight"] = preflight
        state["meta"] = dict(
            repo=repo,
            dim=int(E_cpu.shape[1]),
            vocab=int(E_cpu.shape[0]),
            median_norm=cfg["median_norm"],
            target_norm=target_norm,
            labels=cfg["labels"],
            label_ids=cfg["label_ids"].tolist(),
            n_anchors=len(cfg["anchor_words"]),
            anchor_sample_10=cfg["anchor_words"][:10],
            header_tokens=int(len(cfg["header_ids"])),
            batch_size=batch_size,
        )

        for enc in args.encoders:
            X_all = data[enc]
            state["runs"].setdefault(enc, {})
            for K in args.ks:
                k_key = str(K)
                state["runs"][enc].setdefault(k_key, {})
                for f in args.folds:
                    for s in args.seeds:
                        split_key = f"f{f}_s{s}"
                        if split_key in state["runs"][enc][k_key]:
                            print(f"[SKIP] {args.model} {enc} K={K} {split_key}", flush=True)
                            continue
                        t_sp = time.monotonic()
                        sp = make_split(target, fold_arr, f, s, K)
                        X_sup = X_all[sp["sup_idx"]]
                        X_test = X_all[sp["test_idx"]]
                        seed_key = f"{args.model}:{enc}:f{f}:s{s}:K{K}"
                        transforms = build_all_transforms(
                            X_sup, X_test, cfg["anchor_embs"], cfg["E_pool"], target_norm, seed_key, M_diverse=64, Vt_lex=Vt_lex
                        )

                        split_res = dict(fold=f, seed=s, K=K, conditions={}, audit={})
                        for cond in ("our_per_ref", "our_diverse_anchors", "random_rotation", "icrl_ot_embed"):
                            sup_e, test_e, aud = transforms[cond]
                            m = runner.eval_prefix_and_queries(sup_e, sp["sup_y"], test_e, sp["test_y"])
                            split_res["conditions"][cond] = m
                            split_res["audit"][cond] = aud

                        if K >= 2:
                            for base_cond, ctrl_name in (
                                ("our_diverse_anchors", "scrambled_extra_labels"),
                                ("our_per_ref", "scrambled_extra_labels_per_ref"),
                            ):
                                sup_e, test_e, _ = transforms[base_cond]
                                m_scr = runner.eval_prefix_and_queries(
                                    sup_e, sp["sup_y_scrambled"], test_e, sp["test_y"]
                                )
                                split_res["conditions"][ctrl_name] = m_scr

                        dt_sp = time.monotonic() - t_sp
                        split_res["elapsed_sec"] = round(dt_sp, 2)
                        state["runs"][enc][k_key][split_key] = split_res

                        c = split_res["conditions"]
                        scr_str = (
                            f" | scr_div={c['scrambled_extra_labels']['top1_cond']*100:5.2f}%"
                            f" scr_ref={c['scrambled_extra_labels_per_ref']['top1_cond']*100:5.2f}%"
                            if K >= 2
                            else ""
                        )
                        print(
                            f"[{args.model} {enc:7s} K={K:2d} {split_key} ({dt_sp:5.1f}s)] "
                            f"per_ref={c['our_per_ref']['top1_cond']*100:5.2f}% "
                            f"div={c['our_diverse_anchors']['top1_cond']*100:5.2f}% "
                            f"rand={c['random_rotation']['top1_cond']*100:5.2f}% "
                            f"ot={c['icrl_ot_embed']['top1_cond']*100:5.2f}%"
                            f"{scr_str} | mass_div={c['our_diverse_anchors']['valid_mass']*100:4.1f}%",
                            flush=True,
                        )
                        if not args.smoke:
                            out_path.write_text(json.dumps(state))

        state["total_elapsed_sec"] = round(time.monotonic() - t_start, 2)
        out_path.write_text(json.dumps(state))
        print(f"\n[{args.model}] Done in {state['total_elapsed_sec']:.1f}s -> {out_path}", flush=True)
    finally:
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if not args.keep_cache:
            wipe_hf_cache()
            print(f"[{args.model}] Wiped {HF_CACHE}", flush=True)


if __name__ == "__main__":
    main()
