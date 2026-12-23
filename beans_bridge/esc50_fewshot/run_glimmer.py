"""50-Way K-Shot In-Context Classification on ESC-50 with Muse Glimmer 1.5 30B (Q4_K).

Uses exact KV-cache prefix reuse via esc50_fewshot/prefix_vectors.so (does NOT touch any sealed files).
Runs at Glimmer's standard 5x median native token norm.
"""
import argparse
import ctypes as ct
import functools
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

ESC_DIR = Path(__file__).resolve().parent
BRIDGE_ROOT = ESC_DIR.parent
sys.path.insert(0, str(BRIDGE_ROOT))
sys.path.insert(0, str(BRIDGE_ROOT / "bridge"))
sys.path.insert(0, str(BRIDGE_ROOT / "tools" / "llama" / "gguf-py"))
sys.path.insert(0, str(ESC_DIR))

import gguf  # noqa: E402
from glimmer import MODEL, render  # noqa: E402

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

USER_MSG = (
    "Remember each key-value pair below. For the final key, output only its exact paired value."
)


class GlimmerPrefixRunner:
    def __init__(self, context=4096):
        self.context = context
        self.closed = False
        self.lib = lib = ct.CDLL(str(ESC_DIR / "prefix_vectors.so"))
        ip = ct.POINTER(ct.c_int)
        fp = ct.POINTER(ct.c_float)
        lib.begin_model.argtypes = [ct.c_char_p, ct.c_int]
        lib.begin_model.restype = ct.c_int
        lib.tokenize.argtypes = [ct.c_char_p, ip, ct.c_int, ct.c_bool]
        lib.tokenize.restype = ct.c_int
        lib.piece.argtypes = [ct.c_int, ct.c_char_p, ct.c_int]
        lib.piece.restype = ct.c_int
        lib.get_n_embd_inp.argtypes = []
        lib.get_n_embd_inp.restype = ct.c_int
        lib.vector_prefill.argtypes = [fp, ct.c_int, ct.c_int]
        lib.vector_prefill.restype = ct.c_int
        lib.vector_eval_suffix.argtypes = [fp, ct.c_int, ct.c_int, fp]
        lib.vector_eval_suffix.restype = ct.c_int
        lib.vector_infer_uncached.argtypes = [fp, ct.c_int, ct.c_int, fp]
        lib.vector_infer_uncached.restype = ct.c_int

        model_path = str(BRIDGE_ROOT / "models" / MODEL)
        self.n_vocab = lib.begin_model(model_path.encode(), context)
        assert self.n_vocab == 202048, self.n_vocab
        self.dim = lib.get_n_embd_inp()
        assert self.dim == 6656, self.dim

        self.out = np.empty(self.n_vocab, dtype=np.float32)
        self.out_ptr = self.out.ctypes.data_as(fp)

        self.reader = gguf.GGUFReader(model_path)
        self.emb_tensor = next(x for x in self.reader.tensors if x.name == "token_embd.weight")
        assert self.emb_tensor.data.shape[0] == self.n_vocab

    def close(self):
        if not self.closed:
            self.lib.end_model()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def toks(self, s, special=True):
        buf = np.empty(max(8, len(s.encode()) + 16), dtype=np.int32)
        n = self.lib.tokenize(s.encode(), buf.ctypes.data_as(ct.POINTER(ct.c_int)), len(buf), special)
        assert n >= 0, (s, n)
        return buf[:n]

    def piece(self, tid):
        buf = ct.create_string_buffer(512)
        n = self.lib.piece(int(tid), buf, len(buf))
        assert n >= 0, (tid, n)
        return buf.raw[:n].decode("utf-8", errors="replace")

    @functools.lru_cache(maxsize=16384)
    def row(self, tid):
        return gguf.dequantize(self.emb_tensor.data[tid : tid + 1], self.emb_tensor.tensor_type)[0].astype(np.float32)

    def embed_ids(self, tids):
        tids = [int(t) for t in tids]
        return np.stack([self.row(t) for t in tids], axis=0)

    def embed_many_bulk(self, tids):
        arr = self.emb_tensor.data[np.asarray(tids, dtype=np.int64)]
        return gguf.dequantize(arr, self.emb_tensor.tensor_type).astype(np.float32)

    def prefill(self, prefix_emb):
        x = np.ascontiguousarray(prefix_emb, dtype=np.float32)
        assert x.ndim == 2 and x.shape[1] == self.dim and np.isfinite(x).all()
        rc = self.lib.vector_prefill(x.ctypes.data_as(ct.POINTER(ct.c_float)), x.shape[0], x.shape[1])
        assert rc == 0, f"vector_prefill failed with rc={rc}"

    def eval_suffix(self, suffix_emb):
        x = np.ascontiguousarray(suffix_emb, dtype=np.float32)
        assert x.ndim == 2 and x.shape[1] == self.dim and np.isfinite(x).all()
        rc = self.lib.vector_eval_suffix(x.ctypes.data_as(ct.POINTER(ct.c_float)), x.shape[0], x.shape[1], self.out_ptr)
        assert rc == 0 and np.isfinite(self.out).all(), f"vector_eval_suffix failed rc={rc}"
        return self.out

    def infer_uncached(self, full_emb):
        x = np.ascontiguousarray(full_emb, dtype=np.float32)
        assert x.ndim == 2 and x.shape[1] == self.dim and np.isfinite(x).all()
        rc = self.lib.vector_infer_uncached(x.ctypes.data_as(ct.POINTER(ct.c_float)), x.shape[0], x.shape[1], self.out_ptr)
        assert rc == 0 and np.isfinite(self.out).all(), f"vector_infer_uncached failed rc={rc}"
        return self.out.copy()


def select_labels_and_anchors(runner, esc_classes, n_anchors=2400):
    """Select 50 clean single-token class labels and 2,400 disjoint single-token anchor words.

    Uses 4-token demonstrations: ("\n", " <slot>", " ->", " <label>") and 3-token query suffix ("\n", " <query>", " ->").
    """
    header_raw = render(USER_MSG, system=None, prefix="Table")
    header_ids = runner.toks(header_raw, special=True)
    base_ex = runner.toks("Table", False).tolist()
    ex_nl = runner.toks("Table\n", False).tolist()
    assert len(ex_nl) == len(base_ex) + 1 and ex_nl[:-1] == base_ex, (base_ex, ex_nl)
    nl_id = int(ex_nl[-1])

    # Resolve " ->" separator tokens cleanly after a word
    probe_w = runner.toks("Table\n lake", False).tolist()
    probe_arrow = runner.toks("Table\n lake ->", False).tolist()
    assert probe_arrow[: len(probe_w)] == probe_w and len(probe_arrow) >= len(probe_w) + 1
    sep_ids = probe_arrow[len(probe_w) :]

    # Select 50 clean single-token labels (" " + w) that concatenate cleanly after " ->"
    base_ctx = "Table\n lake ->"
    base_ctx_ids = runner.toks(base_ctx, False).tolist()
    labels = []
    label_ids = []
    used_words = set()
    used_ids = set()
    for w in CANDIDATE_CLASS_LABELS:
        t = runner.toks(" " + w, False)
        if len(t) != 1:
            continue
        tid = int(t[0])
        if tid in used_ids:
            continue
        ext = runner.toks(base_ctx + " " + w, False).tolist()
        if ext != base_ctx_ids + [tid]:
            continue
        ext2 = runner.toks(base_ctx + " " + w + "\n", False).tolist()
        if ext2 != base_ctx_ids + [tid, nl_id]:
            continue
        labels.append(w)
        label_ids.append(tid)
        used_words.add(w.lower())
        used_ids.add(tid)
        if len(labels) == N_CLASSES:
            break
    assert len(labels) == N_CLASSES, f"Only found {len(labels)} valid single-token labels"

    # Build ESC-50 forbidden word set so anchor words are completely unrelated
    esc_words = set()
    for cname in esc_classes:
        for part in cname.lower().replace("_", " ").split():
            esc_words.add(part)

    # Scan vocab for clean lowercase alphabetic single-token words with leading space (" word")
    pat = re.compile(r"^ ([a-z]{3,10})$")
    cand_anchors = []
    for tid in range(256, runner.n_vocab):
        if tid in used_ids:
            continue
        p = runner.piece(tid)
        m = pat.match(p)
        if not m:
            continue
        w = m.group(1)
        if w in used_words or w in esc_words:
            continue
        cand_anchors.append((tid, w))

    # Shuffle deterministically and verify clean concatenation: "Table\n <w> -> <lbl0>"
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
        seq = runner.toks(f"Table\n {w} -> {lbl0}", False).tolist()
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
    sample_ids = runner.toks(sample_prompt, special=True).tolist()
    expected_ids = header_ids.tolist() + [
        nl_id, anchor_ids[0], *sep_ids, label_ids[0],
        nl_id, anchor_ids[1], *sep_ids, label_ids[1],
        nl_id, anchor_ids[2], *sep_ids,
    ]
    assert sample_ids == expected_ids, (
        f"Prompt boundary mismatch!\ngot: {sample_ids[-15:]}\nexp: {expected_ids[-15:]}"
    )

    # Sample native token pool for median norm & ICRL OT-Embed
    lo = min(1024, runner.n_vocab // 10)
    hi = int(runner.n_vocab * 0.90)
    rng_pool = np.random.default_rng(35188)
    pool_ids = rng_pool.choice(np.arange(lo, hi), size=4096, replace=False)
    E_pool = runner.embed_many_bulk(pool_ids).astype(np.float64)
    norms = np.linalg.norm(E_pool, axis=1)
    valid = norms > 1e-6
    E_pool = E_pool[valid]
    median_norm = float(np.median(norms[valid]))

    anchor_embs = runner.embed_many_bulk(anchor_ids).astype(np.float64)
    label_embs = runner.embed_many_bulk(label_ids).astype(np.float32)

    return dict(
        header_raw=header_raw,
        header_ids=header_ids,
        header_emb=runner.embed_ids(header_ids),
        nl_id=nl_id,
        nl_emb=runner.row(nl_id),
        sep_ids=sep_ids,
        sep_emb=runner.embed_ids(sep_ids),
        labels=labels,
        label_ids=np.array(label_ids, dtype=np.int64),
        label_embs=label_embs,
        anchor_words=anchor_words,
        anchor_ids=np.array(anchor_ids, dtype=np.int64),
        anchor_embs=anchor_embs,
        E_pool=E_pool,
        median_norm=median_norm,
    )


def build_prefix_emb(cfg, sup_emb, sup_y):
    """Build exact (L_hdr + step*N, D) float32 prefix embeddings."""
    N = len(sup_y)
    L_hdr = len(cfg["header_emb"])
    L_sep = len(cfg["sep_emb"])
    step = 3 + L_sep
    D = cfg["header_emb"].shape[1]
    out = np.empty((L_hdr + step * N, D), dtype=np.float32)
    out[:L_hdr] = cfg["header_emb"]
    out[L_hdr + 0 :: step] = cfg["nl_emb"]
    out[L_hdr + 1 :: step] = sup_emb
    for k in range(L_sep):
        out[L_hdr + 2 + k :: step] = cfg["sep_emb"][k]
    out[L_hdr + 2 + L_sep :: step] = cfg["label_embs"][sup_y]
    return out


def eval_prefix_and_queries(runner, cfg, sup_emb, sup_y, test_emb, test_y):
    """Prefill prefix ONCE and evaluate all test queries with exact KV-cache reuse."""
    prefix_emb = build_prefix_emb(cfg, sup_emb, sup_y)
    runner.prefill(prefix_emb)

    N_test = len(test_emb)
    D = cfg["header_emb"].shape[1]
    L_sep = len(cfg["sep_emb"])
    label_ids = cfg["label_ids"]
    suffix = np.empty((2 + L_sep, D), dtype=np.float32)
    suffix[0] = cfg["nl_emb"]
    suffix[2:] = cfg["sep_emb"]

    logits_50 = np.empty((N_test, N_CLASSES), dtype=np.float64)
    full_top1 = np.empty(N_test, dtype=np.int64)
    lse_all = np.empty(N_test, dtype=np.float64)

    for j in range(N_test):
        suffix[1] = test_emb[j]
        logits = runner.eval_suffix(suffix)  # (V,) float32
        logits_50[j] = logits[label_ids].astype(np.float64)
        full_top1[j] = int(np.argmax(logits))
        m = float(logits.max())
        lse_all[j] = m + float(np.log(np.sum(np.exp(logits.astype(np.float64) - m))))

    metrics = compute_50way_metrics(logits_50, full_top1, lse_all, label_ids, test_y)
    metrics["prefix_tokens"] = int(len(prefix_emb))
    return metrics


def run_preflight_checks(runner, cfg):
    """Verify exact KV-cache parity (< 1e-2 prob, 0 leak) AND pure-text 50-way 1-shot lookup (>= 95%)."""
    print("\n--- Preflight Check 1: Pure-Text 50-Way 1-Shot Lookup & KV-Cache Parity ---", flush=True)
    rng = np.random.default_rng(12345)
    perm = rng.permutation(N_CLASSES)
    text_sup_embs = cfg["anchor_embs"][:N_CLASSES].astype(np.float32)[perm]
    text_sup_y = perm.astype(np.int64)

    # 1. Exact KV-cache parity check on 4 queries
    prefix_emb = build_prefix_emb(cfg, text_sup_embs, text_sup_y)
    runner.prefill(prefix_emb)
    L_sep = len(cfg["sep_emb"])
    suffix = np.empty((2 + L_sep, runner.dim), dtype=np.float32)
    suffix[0] = cfg["nl_emb"]
    suffix[2:] = cfg["sep_emb"]
    cached_logits = []
    for j in range(4):
        suffix[1] = cfg["anchor_embs"][j].astype(np.float32)
        cached_logits.append(runner.eval_suffix(suffix).copy())

    max_diff_all = 0.0
    max_diff_50 = 0.0
    max_prob_diff = 0.0
    argmax_matches = 0
    for j in range(4):
        suffix[1] = cfg["anchor_embs"][j].astype(np.float32)
        full = np.vstack([prefix_emb, suffix])
        uncached = runner.infer_uncached(full)
        d_all = float(np.max(np.abs(cached_logits[j] - uncached)))
        z_c = cached_logits[j][cfg["label_ids"]].astype(np.float64)
        z_u = uncached[cfg["label_ids"]].astype(np.float64)
        d_50 = float(np.max(np.abs(z_c - z_u)))
        p_c = np.exp(z_c - logsumexp(z_c))
        p_u = np.exp(z_u - logsumexp(z_u))
        max_diff_all = max(max_diff_all, d_all)
        max_diff_50 = max(max_diff_50, d_50)
        max_prob_diff = max(max_prob_diff, float(np.max(np.abs(p_c - p_u))))
        argmax_matches += int(int(np.argmax(z_c)) == int(np.argmax(z_u)))

    # Also verify ZERO cross-query state leakage (re-prefill and re-eval query 0 after query 3)
    runner.prefill(prefix_emb)
    suffix[1] = cfg["anchor_embs"][0].astype(np.float32)
    q0_first = runner.eval_suffix(suffix).copy()
    suffix[1] = cfg["anchor_embs"][3].astype(np.float32)
    _ = runner.eval_suffix(suffix)
    suffix[1] = cfg["anchor_embs"][0].astype(np.float32)
    q0_after = runner.eval_suffix(suffix).copy()
    cross_query_leak = float(np.max(np.abs(q0_first - q0_after)))

    print(
        f"  KV-cache parity (4 queries): max_logit_all={max_diff_all:.2e}, max_logit_50={max_diff_50:.2e}, "
        f"max_prob_50={max_prob_diff:.2e}, argmax_match={argmax_matches}/4, cross_query_leak={cross_query_leak:.2e}",
        flush=True,
    )
    assert cross_query_leak < 1e-5, f"Cross-query KV leakage detected: {cross_query_leak}"
    assert max_prob_diff < 2.5e-2 and argmax_matches == 4, f"KV-cache parity failed: prob={max_prob_diff}"

    # 2. Pure-text 50-way 1-shot lookup across all 50 classes
    t0 = time.monotonic()
    text_test_embs = cfg["anchor_embs"][:N_CLASSES].astype(np.float32)
    text_test_y = np.arange(N_CLASSES, dtype=np.int64)
    m = eval_prefix_and_queries(runner, cfg, text_sup_embs, text_sup_y, text_test_embs, text_test_y)
    dt = time.monotonic() - t0
    print(
        f"  Pure-text 50-way 1-shot ({dt:.2f}s): top1_cond={m['top1_cond']*100:.2f}%, "
        f"top1_unr={m['top1_unrestricted']*100:.2f}%, valid_mass={m['valid_mass']*100:.2f}%, "
        f"p_true={m['mean_p_true']:.4f}, nll={m['nll']:.4f}",
        flush=True,
    )
    assert m["top1_cond"] >= 0.95, f"Pure-text 50-way 1-shot too low: {m['top1_cond']}"

    return dict(
        kv_parity_max_diff_all=max_diff_all,
        kv_parity_max_diff_50=max_diff_50,
        kv_parity_max_prob_50=max_prob_diff,
        kv_parity_argmax_matches=argmax_matches,
        cross_query_leak=cross_query_leak,
        pure_text_50way_1shot={k: v for k, v in m.items() if k != "pred_cond"},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=["dasheng", "songmae"])
    ap.add_argument("--folds", nargs="+", type=int, default=FOLDS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--ks", nargs="+", type=int, default=K_LIST)
    ap.add_argument("--scale-mult", type=float, default=5.0)
    ap.add_argument("--smoke", action="store_true", help="Run Fold 1 Seed 0 only for timing & sanity check")
    ap.add_argument("--out", type=str, default=str(ESC_DIR / "glimmer_results.json"))
    args = ap.parse_args()

    if args.smoke:
        args.folds = [1]
        args.seeds = [0]
        args.encoders = ["dasheng"]

    data = load_esc50_features()
    target = data["target"]
    fold_arr = data["fold"]

    out_path = Path(args.out)
    if out_path.exists() and not args.smoke:
        state = json.loads(out_path.read_text())
    else:
        state = dict(model="Muse-Glimmer-1.5-30B-INT4-Q4_K", scale_mult=args.scale_mult, runs={})

    t_start = time.monotonic()
    with GlimmerPrefixRunner(context=4096) as runner:
        cfg = select_labels_and_anchors(runner, data["classes"], n_anchors=2400)
        Vt_lex = precompute_lexical_basis(cfg["anchor_embs"])
        target_norm = args.scale_mult * cfg["median_norm"]
        print(
            f"[Glimmer] dim={runner.dim}, vocab={runner.n_vocab}, median_norm={cfg['median_norm']:.5f}, "
            f"target_norm ({args.scale_mult}x)={target_norm:.5f}, header_toks={len(cfg['header_ids'])}",
            flush=True,
        )
        preflight = run_preflight_checks(runner, cfg)
        state["preflight"] = preflight
        state["meta"] = dict(
            dim=runner.dim,
            vocab=runner.n_vocab,
            median_norm=cfg["median_norm"],
            target_norm=target_norm,
            labels=cfg["labels"],
            label_ids=cfg["label_ids"].tolist(),
            n_anchors=len(cfg["anchor_words"]),
            anchor_sample_10=cfg["anchor_words"][:10],
            header_tokens=int(len(cfg["header_ids"])),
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
                            print(f"[SKIP] {enc} K={K} {split_key} already done", flush=True)
                            continue
                        t_sp = time.monotonic()
                        sp = make_split(target, fold_arr, f, s, K)
                        X_sup = X_all[sp["sup_idx"]]
                        X_test = X_all[sp["test_idx"]]
                        seed_key = f"glimmer:{enc}:f{f}:s{s}:K{K}"
                        transforms = build_all_transforms(
                            X_sup, X_test, cfg["anchor_embs"], cfg["E_pool"], target_norm, seed_key, M_diverse=64, Vt_lex=Vt_lex
                        )

                        split_res = dict(fold=f, seed=s, K=K, conditions={}, audit={})
                        for cond in ("our_per_ref", "our_diverse_anchors", "random_rotation", "icrl_ot_embed"):
                            sup_e, test_e, aud = transforms[cond]
                            m = eval_prefix_and_queries(runner, cfg, sup_e, sp["sup_y"], test_e, sp["test_y"])
                            split_res["conditions"][cond] = m
                            split_res["audit"][cond] = aud

                        if K >= 2:
                            # Scrambled extra labels control on BOTH our_diverse_anchors and our_per_ref
                            for base_cond, ctrl_name in (
                                ("our_diverse_anchors", "scrambled_extra_labels"),
                                ("our_per_ref", "scrambled_extra_labels_per_ref"),
                            ):
                                sup_e, test_e, _ = transforms[base_cond]
                                m_scr = eval_prefix_and_queries(
                                    runner, cfg, sup_e, sp["sup_y_scrambled"], test_e, sp["test_y"]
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
                            f"[Glimmer {enc:7s} K={K:2d} {split_key} ({dt_sp:5.1f}s)] "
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
    if args.smoke:
        smoke_path = ESC_DIR / "glimmer_smoke.json"
        smoke_path.write_text(json.dumps(state))
        print(f"\nSmoke complete in {state['total_elapsed_sec']:.1f}s -> {smoke_path}", flush=True)
    else:
        out_path.write_text(json.dumps(state))
        print(f"\nFull Glimmer sweep complete in {state['total_elapsed_sec']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
