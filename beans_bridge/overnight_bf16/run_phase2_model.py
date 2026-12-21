"""Phase 2 Overnight Runner (Run 2: Scaling Law 0.5B->7B & Base vs. Instruct in bf16).

Evaluates ONE model at a time, then wipes _hf_cache immediately:
  - BEANS-Next 5-Enc (n=600) at 1x and 5x norm (random, spun, rigid, other, broken)
    + SongMAE-only (n=600) + Additive-Bias Contradiction-Pair Bound
    (For Base models: BOTH plain_completion with zero chat tags AND plain knn_plain prompt!)
  - CIFAR-10 Vision DINOv2 (n=200): random, spun, rigid, broken
  - Spilled Silent Anchor Words (n=200): rigid vs random
  - Arm 1 Sub-Voronoi (n=100): word_axes (alpha=0.85), vocab_manifold_axes (100% Top-20), random_axes
"""
import argparse
import gc
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

OVERNIGHT_DIR = Path(__file__).resolve().parent
ROOT = OVERNIGHT_DIR.parent
MULTIMODEL_DIR = ROOT / "multimodel"
HF_CACHE = OVERNIGHT_DIR / "_hf_cache"

os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from scipy.special import logsumexp
from scipy.stats import binomtest
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(MULTIMODEL_DIR))
sys.path.insert(0, str(OVERNIGHT_DIR))

from common_overnight import wipe_hf_cache
from data_loader import (
    MIX,
    PRIMARY_WORDS,
    SECOND_WORDS,
    align_refs_procrustes,
    build_episode_arms,
    contradiction_pair_bound,
    load_beans_episodes,
    load_subvoronoi_pairs,
    load_vision_episodes,
    lowdin_orthonormalize,
    orth_to,
    summarize_paired_contrast,
    unit64,
)
from run_model import (
    ALPHABET,
    BatchedModelRunner,
    audit_subvoronoi_exhaustive,
    build_clean_english_pool,
    build_knn_template,
    build_memory_template,
    forward_last_logits,
    get_stop_ids,
    resolve_word_list,
    score_knn_arms,
)


def build_plain_template(tokenizer, order, mode="plain_completion", slot_a="lake", slot_b="salt", add_bos=True):
    """Build chat-free plain-text prompt for Base models."""
    def make_text(slot, ord_str):
        lines = "\n".join(f" {slot} {c}" for c in ord_str) + f"\n {slot}"
        if mode == "plain_completion":
            return "Match the last item to one of the four examples.\n" + lines
        if mode == "knn_plain":
            return (
                "Classify the last item by matching it to one of the four examples.\n"
                + lines
                + "\nGive the label of the most similar example. Output exactly one of A, B, C, D.\nLabel:"
            )
        raise ValueError(mode)

    t_a = make_text(slot_a, order)
    t_b = make_text(slot_b, order)
    ids_a = np.array(tokenizer.encode(t_a, add_special_tokens=add_bos), dtype=np.int64)
    ids_b = np.array(tokenizer.encode(t_b, add_special_tokens=add_bos), dtype=np.int64)
    assert len(ids_a) == len(ids_b), f"{mode} len mismatch: {len(ids_a)} vs {len(ids_b)}"
    slot_pos = np.flatnonzero(ids_a != ids_b)
    assert len(slot_pos) == 5, f"expected 5 slots for {mode}, got {len(slot_pos)}"

    alt_order = "".join(ALPHABET[(ALPHABET.index(c) + 1) % 4] for c in order)
    ids_alt = np.array(tokenizer.encode(make_text(slot_a, alt_order), add_special_tokens=add_bos), dtype=np.int64)
    label_pos = np.flatnonzero(ids_a != ids_alt)
    assert len(label_pos) == 4

    ans_bare, ans_space = [], []
    for c in order:
        e1 = tokenizer.encode(t_a + c, add_special_tokens=add_bos)
        ans_bare.append(int(e1[-1]) if len(e1) == len(ids_a) + 1 else -1)
        e2 = tokenizer.encode(t_a + " " + c, add_special_tokens=add_bos)
        ans_space.append(int(e2[-1]) if len(e2) == len(ids_a) + 1 else -1)
    assert all(x >= 0 for x in ans_bare) or all(x >= 0 for x in ans_space), (ans_bare, ans_space)

    return dict(
        order=order,
        ids=ids_a,
        slot_pos=slot_pos,
        label_pos=label_pos,
        ans_bare=ans_bare,
        ans_space=ans_space,
        text=t_a,
    )


class FlexibleRunner(BatchedModelRunner):
    """Supports both Instruct chat templates AND Base plain-text templates seamlessly."""

    def __init__(self, model, tokenizer, embed_weight_cpu_f32, stop_ids, is_base=False, plain_mode="plain_completion", batch_size=16):
        super().__init__(model, tokenizer, embed_weight_cpu_f32, stop_ids, batch_size=batch_size)
        self.is_base = is_base
        self.plain_mode = plain_mode
        self.add_bos = (tokenizer.bos_token_id is not None)

    def set_plain_mode(self, mode):
        self.plain_mode = mode
        self.knn_templates = {}

    def get_knn_template(self, order, slot_a=None, slot_b=None):
        slot_a = self.slot_a if slot_a is None else slot_a
        slot_b = self.slot_b if slot_b is None else slot_b
        if order not in self.knn_templates:
            if self.is_base:
                tpl = build_plain_template(
                    self.tokenizer, order, mode=self.plain_mode, slot_a=slot_a, slot_b=slot_b, add_bos=self.add_bos
                )
            else:
                tpl = build_knn_template(
                    self.tokenizer, order, slot_a=slot_a, slot_b=slot_b, assistant_prefix=self.knn_prefix
                )
            ids_t = torch.tensor(tpl["ids"], dtype=torch.long, device=self.device)
            with torch.no_grad():
                tpl["base_emb"] = self.embed_layer(ids_t).detach().clone()
            self.knn_templates[order] = tpl
        return self.knn_templates[order]


def audit_and_configure_runner(runner, tokenizer, model, model_id, primary_info, second_info, is_base):
    """Pre-flight norm stats, exact 0.00e+00 parity, and pure-text 4-shot sanity check."""
    E = runner.E_cpu
    V, D = E.shape
    row_norms = np.linalg.norm(E, axis=1)
    lo = min(1024, V // 10)
    hi = max(lo + 4096, int(V * 0.90))
    cand_ids = np.flatnonzero(row_norms[lo:hi] > 1e-6) + lo
    rng = np.random.default_rng(35188)
    sample_ids = rng.choice(cand_ids, size=min(2048, len(cand_ids)), replace=False)
    sample_norms = row_norms[sample_ids]
    median_native_norm = float(np.median(sample_norms))

    w0, w1 = primary_info[0]["word"], primary_info[1]["word"]
    runner.slot_a, runner.slot_b = w0, w1
    tpl = runner.get_knn_template(MIX[0])
    ids_t = torch.tensor(tpl["ids"], dtype=torch.long, device=runner.device).unsqueeze(0)

    with torch.no_grad():
        logits_ids = model(input_ids=ids_t, use_cache=False).logits[:, -1, :].float()
        emb_t = model.get_input_embeddings()(ids_t)
        logits_emb_full = model(inputs_embeds=emb_t, use_cache=False).logits[:, -1, :].float()
        logits_emb_keep1 = model(inputs_embeds=emb_t, logits_to_keep=1, use_cache=False).logits[:, -1, :].float()
    parity_ids = float((logits_ids - logits_emb_full).abs().max().item())
    parity_k1 = float((logits_emb_full - logits_emb_keep1).abs().max().item())
    assert parity_ids < 1e-3, f"Parity failed: {parity_ids}"

    p_embs = E[[x["id"] for x in primary_info]]
    pt_orders, pt_slots, pt_truth = [], [], []
    for o in MIX:
        for t in range(4):
            pt_orders.append(o)
            pt_slots.append(np.vstack([p_embs, p_embs[t : t + 1]]))
            pt_truth.append(t)

    def check_current_config():
        t0 = runner.get_knn_template(MIX[0])
        has_bare = all(x >= 0 for x in t0["ans_bare"])
        has_space = all(x >= 0 for x in t0["ans_space"])
        runner.knn_ans_key = "ans_space" if (is_base and has_space) else ("ans_bare" if has_bare else "ans_space")
        res = runner.eval_knn_batch(pt_orders, pt_slots, check_eos=False)
        if has_bare and has_space:
            bh = sum(r["top1_id"] == runner.get_knn_template(o)["ans_bare"][t] for r, o, t in zip(res, pt_orders, pt_truth))
            sh = sum(r["top1_id"] == runner.get_knn_template(o)["ans_space"][t] for r, o, t in zip(res, pt_orders, pt_truth))
            if sh > bh:
                runner.knn_ans_key = "ans_space"
                res = runner.eval_knn_batch(pt_orders, pt_slots, check_eos=False)
            elif bh > sh:
                runner.knn_ans_key = "ans_bare"
                res = runner.eval_knn_batch(pt_orders, pt_slots, check_eos=False)
        acc = float(np.mean([r["pred_first"] == t for r, t in zip(res, pt_truth)]))
        valid = float(np.mean([r["pred_first"] >= 0 for r in res]))
        forced = float(np.mean([r["pred_forced"] == t for r, t in zip(res, pt_truth)]))
        return acc, valid, forced, runner.knn_ans_key, [r["piece"] for r in res[:4]]

    if is_base:
        runner.set_plain_mode("plain_completion")
        pt_acc, pt_valid, pt_forced, best_key, sample_p = check_current_config()
        chosen_prefix = "plain_completion"
    else:
        best_cfg = None
        for pref in ("", "Label:", "Answer:"):
            runner.set_knn_prefix(pref)
            acc, valid, forced, akey, sp = check_current_config()
            cand = (acc, valid, forced, pref, akey, sp)
            if best_cfg is None or (acc, valid) > (best_cfg[0], best_cfg[1]):
                best_cfg = cand
            if acc >= 0.9375 and valid >= 0.9375:
                break
        pt_acc, pt_valid, pt_forced, chosen_prefix, best_key, sample_p = best_cfg
        runner.set_knn_prefix(chosen_prefix)
        runner.knn_ans_key = best_key

    print(
        f"[AUDIT] {model_id} (is_base={is_base}): V={V}, D={D}, med_norm={median_native_norm:.5f}, "
        f"parity={parity_ids:.2e} | pure_text={pt_acc*100:.1f}% (valid={pt_valid*100:.1f}%, forced={pt_forced*100:.1f}%, "
        f"cfg={chosen_prefix!r}/{best_key}, pieces={sample_p})",
        flush=True,
    )
    cfg = model.config
    return dict(
        model_id=model_id,
        is_base=is_base,
        vocab_size=V,
        hidden_size=D,
        num_hidden_layers=int(cfg.num_hidden_layers),
        num_attention_heads=int(cfg.num_attention_heads),
        median_native_norm=median_native_norm,
        parity_ids_vs_embeds_max_diff=parity_ids,
        parity_logits_to_keep1_max_diff=parity_k1,
        prompt_config=chosen_prefix,
        knn_ans_key=best_key,
        pure_text_first_acc=pt_acc,
        pure_text_valid_rate=pt_valid,
        pure_text_forced_acc=pt_forced,
        primary_anchors=primary_info,
        second_anchors=second_info,
    )


@torch.no_grad()
def run_spilled_anchors_flex(runner, pooled_eps, anchors_primary, anchors_second, primary_info, median_norm, op_scale, is_base):
    """Spilled Silent Anchor Words (n=200) for both Instruct and Base models."""
    by_dom = {"crow": [], "otter": [], "unseen": []}
    for ep in pooled_eps:
        by_dom[ep["domain"]].append(ep)
    sub_eps = by_dom["crow"][:67] + by_dom["otter"][:67] + by_dom["unseen"][:66]
    assert len(sub_eps) == 200

    w0, w1 = primary_info[0]["word"], primary_info[1]["word"]
    anchor_words = [x["word"].lower() for x in primary_info]
    anchor_pat = re.compile(r"(?:^|[^a-z])(" + "|".join(re.escape(w) for w in anchor_words) + r")(?:$|[^a-z])", re.I)

    tpls = {}
    for o in MIX:
        if is_base:
            tpl = build_plain_template(runner.tokenizer, o, mode="plain_completion", slot_a=w0, slot_b=w1, add_bos=runner.add_bos)
        else:
            tpl = build_memory_template(runner.tokenizer, o, slot_a=w0, slot_b=w1)
        ids_t = torch.tensor(tpl["ids"], dtype=torch.long, device=runner.device)
        tpl["base_emb"] = runner.embed_layer(ids_t).detach().clone()
        tpls[o] = tpl
    L = len(next(iter(tpls.values()))["ids"])

    sc = op_scale * median_norm
    out_arms = {}
    for arm in ("rigid", "random"):
        slots_list = [
            build_episode_arms(ep["coords3"], anchors_primary, anchors_second, runner.D, sc, ep["id"], include_all=False)[arm]
            for ep in sub_eps
        ]
        orders = [ep["order"] for ep in sub_eps]
        n_gen = 7
        gen_ids_all = []
        for start in range(0, len(sub_eps), runner.batch_size):
            end = min(len(sub_eps), start + runner.batch_size)
            B = end - start
            emb = torch.empty((B, L, runner.D), dtype=runner.dtype, device=runner.device)
            for bi, idx in enumerate(range(start, end)):
                t = tpls[orders[idx]]
                emb[bi] = t["base_emb"]
                emb[bi, t["slot_pos"], :] = torch.from_numpy(slots_list[idx]).to(device=runner.device, dtype=runner.dtype)
            step_ids = []
            cur_emb = emb
            for _ in range(n_gen):
                logits_step = forward_last_logits(runner.model, cur_emb)
                nxt = logits_step.argmax(dim=-1)
                step_ids.append(nxt.cpu().tolist())
                cur_emb = torch.cat([cur_emb, runner.embed_layer(nxt).unsqueeze(1)], dim=1)
            for bi in range(B):
                gen_ids_all.append([step_ids[s][bi] for s in range(n_gen)])

        n_spill_any = 0
        n_immediate_eos = 0
        n_valid_letter = 0
        n_letter_correct = 0
        anchor_word_counts = Counter()
        first_nonws_counts = Counter()
        for ep, gids in zip(sub_eps, gen_ids_all, strict=True):
            pieces = [runner.tokenizer.decode([tid]) for tid in gids]
            ans_step = 1 if (pieces[0].strip() == "" and len(pieces) > 1) else 0
            ans_piece = pieces[ans_step].strip()
            if len(ans_piece) == 1 and ans_piece in ep["order"]:
                n_valid_letter += 1
                if ep["order"].index(ans_piece) == ep["truth"]:
                    n_letter_correct += 1
            post_ids = gids[ans_step + 1 : ans_step + 6]
            post_pieces = pieces[ans_step + 1 : ans_step + 6]
            if len(post_ids) > 0 and post_ids[0] in runner.stop_ids:
                n_immediate_eos += 1
            active = []
            for tid, pc in zip(post_ids, post_pieces):
                if tid in runner.stop_ids:
                    break
                active.append(pc)
            for pc in active:
                if pc.strip():
                    first_nonws_counts[pc] += 1
                    break
            m = anchor_pat.findall("".join(active))
            if m:
                n_spill_any += 1
                for w in set(x.lower() for x in m):
                    anchor_word_counts[w] += 1
        out_arms[arm] = dict(
            n=len(sub_eps),
            valid_letter=n_valid_letter,
            letter_correct=n_letter_correct,
            immediate_eos=n_immediate_eos,
            spill_any_count=n_spill_any,
            spill_any_rate=float(n_spill_any / len(sub_eps)),
            anchor_word_counts=dict(anchor_word_counts),
            top_first_nonws_tokens=first_nonws_counts.most_common(8),
        )
    print(
        f"[SPILL] rigid={out_arms['rigid']['spill_any_count']}/200 (words={out_arms['rigid']['anchor_word_counts']}) | "
        f"random={out_arms['random']['spill_any_count']}/200",
        flush=True,
    )
    return dict(anchor_words=anchor_words, arms=out_arms)


def run_arm1_subvoronoi_compact(runner, pairs, primary_info, second_info, median_norm, op_scale):
    """Arm 1 Sub-Voronoi (n=100): word_axes, vocab_manifold_axes (100% Top-20), random_axes."""
    SEED = 20261222
    sc = op_scale * median_norm
    E = runner.E_cpu
    V, D = E.shape
    E_unit = (E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)).astype(np.float32)

    lake_id = primary_info[0]["id"]
    srt_ids = np.array([primary_info[1]["id"], primary_info[2]["id"], primary_info[3]["id"]], dtype=np.int32)
    wood_id = second_info[1]["id"]
    moon_id = second_info[3]["id"]

    w_lake = unit64(E[lake_id])
    word3_raw = np.stack([unit64(E[i]) for i in srt_ids])
    w_wood = unit64(E[wood_id])
    w_moon = unit64(E[moon_id])

    sims_lake = E_unit @ w_lake.astype(np.float32)
    lake_order = np.argsort(-sims_lake)
    assert int(lake_order[0]) == lake_id
    top20_ids = lake_order[:20].astype(np.int32)

    B100 = np.linalg.svd(E_unit[lake_order[:100]].astype(np.float64), full_matrices=False)[2]
    B256 = np.linalg.svd(E_unit[lake_order[:256]].astype(np.float64), full_matrices=False)[2]
    e_wood = unit64(orth_to(w_wood, B100))
    e_moon = unit64(orth_to(w_moon, np.vstack([B100, e_wood[None, :]])))
    forbid_arm1 = np.vstack([B100, e_wood[None, :], e_moon[None, :]])

    forbid_set = set(lake_order[:300].tolist()) | {wood_id, moon_id}
    eng_ids = build_clean_english_pool(runner.tokenizer, V, forbid_set)

    W4 = np.stack([w_lake, word3_raw[0], word3_raw[1], word3_raw[2]])
    Q_tmp = lowdin_orthonormalize(orth_to(word3_raw, w_lake))
    target_4 = unit64((W4 - W4.mean(axis=0)) @ Q_tmp.T)
    X3 = np.empty((len(pairs), 6, 3), dtype=np.float64)
    for i, p in enumerate(pairs):
        R = align_refs_procrustes(p["refs_3"], p["ref_stems"], target_4)
        pts = np.vstack([p["refs_3"], p["q1_3"][None, :], p["q2_3"][None, :]])
        X3[i] = pts @ R

    # Build top-K English PCA subspace in B256^perp (K = min(256, D - 300))
    k_u = min(256, max(64, D - 300))
    E_fe = E_unit[eng_ids[:20000]].astype(np.float32)
    E_fe_c = E_fe - E_fe.mean(axis=0, keepdims=True)
    B256_f32 = B256.astype(np.float32)
    E_p256 = E_fe_c - (E_fe_c @ B256_f32.T) @ B256_f32
    Om = np.random.default_rng(SEED).standard_normal((D, k_u + 24)).astype(np.float32)
    Qr2, _ = np.linalg.qr(E_p256 @ Om)
    Ue, _, _ = np.linalg.svd(E_p256.T @ Qr2, full_matrices=False)
    U_man = np.linalg.svd(orth_to(Ue[:, :k_u].T.astype(np.float64), B256), full_matrices=False)[2]

    def make_arm1_tensors(Q, alpha):
        V64 = w_lake[None, None, :] + alpha * np.einsum("nid,dj->nij", X3, Q)
        V64 = unit64(V64) * sc
        for i, p in enumerate(pairs):
            others = [j for j in range(4) if j not in (p["a"], p["b"])]
            V64[i, others[0]] = sc * e_wood
            V64[i, others[1]] = sc * e_moon
        return V64, V64.astype(np.float32)

    w3_proj = orth_to(word3_raw, forbid_arm1)
    if np.linalg.eigvalsh(w3_proj @ w3_proj.T).min() <= 1e-3:
        B20 = np.linalg.svd(E_unit[lake_order[:20]].astype(np.float64), full_matrices=False)[2]
        fw20 = np.linalg.svd(np.vstack([B20, e_wood[None, :], e_moon[None, :]]), full_matrices=False)[2]
        w3_proj = orth_to(word3_raw, fw20)
    Q_word = lowdin_orthonormalize(w3_proj)

    in_x3 = np.concatenate([[X3[i, p["a"]], X3[i, p["b"]], X3[i, 4], X3[i, 5]] for i, p in enumerate(pairs)], axis=0)
    mask_out = np.ones(V, dtype=bool)
    mask_out[top20_ids] = False
    out_idx = np.flatnonzero(mask_out)
    E_out = E_unit[out_idx]
    c19 = float(sims_lake[top20_ids[19]])

    def build_strict_top20_man(alpha_val):
        E_out_U = E_out @ U_man.T.astype(np.float32)
        w_pc = np.exp(-np.arange(len(U_man)) / 64.0)
        C = lowdin_orthonormalize(np.random.default_rng(SEED + 2).standard_normal((3, len(U_man))) * w_pc[None, :])
        intruders = []
        thresh = c19 / np.sqrt(1.0 + alpha_val ** 2)
        for _ in range(50):
            Q_cur = lowdin_orthonormalize(orth_to(C @ U_man, forbid_arm1))
            V_u = unit64(w_lake[None, :] + alpha_val * (in_x3 @ Q_cur)).astype(np.float32)
            max_per_tok = (V_u @ E_out.T).max(axis=0)
            bad = np.flatnonzero(max_per_tok >= thresh - 1e-4)
            if len(bad) == 0:
                return Q_cur
            top_bad = bad[np.argsort(-max_per_tok[bad])[:2]]
            for bi in top_bad:
                intruders.append(E_out_U[bi].astype(np.float64))
            F_i = np.linalg.svd(np.stack(intruders), full_matrices=False)[2]
            C_proj = C - (C @ F_i.T) @ F_i
            if np.linalg.eigvalsh(C_proj @ C_proj.T).min() <= 1e-4:
                return None
            C = lowdin_orthonormalize(C_proj)
        return None

    def build_strict_top20_rand(alpha_val):
        Q_cur = lowdin_orthonormalize(orth_to(np.random.default_rng(SEED + 101).standard_normal((3, D)), forbid_arm1))
        thresh = c19 / np.sqrt(1.0 + alpha_val ** 2)
        extra_forbid = [forbid_arm1]
        for _ in range(30):
            V_u = unit64(w_lake[None, :] + alpha_val * (in_x3 @ Q_cur)).astype(np.float32)
            max_per_tok = (V_u @ E_out.T).max(axis=0)
            bad = np.flatnonzero(max_per_tok >= thresh - 1e-4)
            if len(bad) == 0:
                return Q_cur
            top_bad = bad[np.argsort(-max_per_tok[bad])[:2]]
            extra_forbid.append(E_out[top_bad].astype(np.float64))
            F_all = np.linalg.svd(np.vstack(extra_forbid), full_matrices=False)[2]
            Q_cur = lowdin_orthonormalize(orth_to(Q_cur, F_all))
        return None

    chosen_alpha = None
    Q_man = Q_rand = aud_man = aud_rand = None
    for cand_a in (0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25):
        qm = build_strict_top20_man(cand_a)
        qr = build_strict_top20_rand(cand_a)
        if qm is None or qr is None:
            continue
        _, vm = make_arm1_tensors(qm, cand_a)
        _, vr = make_arm1_tensors(qr, cand_a)
        am = audit_subvoronoi_exhaustive(vm, pairs, E_unit, top20_ids, srt_ids, runner.tokenizer, sc)
        ar = audit_subvoronoi_exhaustive(vr, pairs, E_unit, top20_ids, srt_ids, runner.tokenizer, sc)
        if am["pair_all_slots_top20_frac"] == 1.0 and ar["pair_all_slots_top20_frac"] == 1.0:
            chosen_alpha, Q_man, Q_rand, aud_man, aud_rand = cand_a, qm, qr, am, ar
            break
    if Q_man is None:
        # Fallback: best unconstrained U_man / random at alpha=0.50 (logged transparently via audit)
        chosen_alpha = 0.50
        w_pc = np.exp(-np.arange(len(U_man)) / 64.0)
        C = lowdin_orthonormalize(np.random.default_rng(SEED + 2).standard_normal((3, len(U_man))) * w_pc[None, :])
        Q_man = lowdin_orthonormalize(orth_to(C @ U_man, forbid_arm1))
        Q_rand = lowdin_orthonormalize(orth_to(np.random.default_rng(SEED + 101).standard_normal((3, D)), forbid_arm1))
        _, vm = make_arm1_tensors(Q_man, chosen_alpha)
        _, vr = make_arm1_tensors(Q_rand, chosen_alpha)
        aud_man = audit_subvoronoi_exhaustive(vm, pairs, E_unit, top20_ids, srt_ids, runner.tokenizer, sc)
        aud_rand = audit_subvoronoi_exhaustive(vr, pairs, E_unit, top20_ids, srt_ids, runner.tokenizer, sc)

    # word_axes at highest 100% Top-1 alpha <= 0.85
    alpha_word = None
    for cand_a in (0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35):
        _, V32_w = make_arm1_tensors(Q_word, cand_a)
        aud_w = audit_subvoronoi_exhaustive(V32_w, pairs, E_unit, top20_ids, srt_ids, runner.tokenizer, sc)
        if aud_w["pair_all_slots_top1_frac"] == 1.0:
            alpha_word = cand_a
            break
    assert alpha_word is not None

    _, V32_man = make_arm1_tensors(Q_man, chosen_alpha)
    _, V32_rand = make_arm1_tensors(Q_rand, chosen_alpha)
    U_m = unit64(V32_man.astype(np.float64))
    U_r = unit64(V32_rand.astype(np.float64))
    iso_diff = float(np.max(np.abs(np.einsum("nid,njd->nij", U_m, U_m) - np.einsum("nid,njd->nij", U_r, U_r))))

    conds = {
        "word_axes": (V32_w, alpha_word, aud_w),
        "vocab_manifold_axes": (V32_man, chosen_alpha, aud_man),
        "random_axes": (V32_rand, chosen_alpha, aud_rand),
    }
    cond_scores = {}
    deltas_by = {}
    for cname, (V32, a_u, aud) in conds.items():
        orders, slots_list = [], []
        for i, p in enumerate(pairs):
            refs = V32[i, :4]
            orders.extend([p["order"], p["order"]])
            slots_list.extend([np.vstack([refs, V32[i, 4:5]]), np.vstack([refs, V32[i, 5:6]])])
        res = runner.eval_knn_batch(orders, slots_list, check_eos=False)
        br = bf = 0
        sq, deltas = [], []
        for i, p in enumerate(pairs):
            r1, r2 = res[2 * i], res[2 * i + 1]
            a, b = p["a"], p["b"]
            p1, p2 = r1["pred_first"], r2["pred_first"]
            sq.extend([int(p1 == a), int(p2 == b)])
            if p1 == a and p2 == b:
                br += 1
            elif p1 == b and p2 == a:
                bf += 1
            deltas.append((r1["logits_4"][a] - r1["logits_4"][b]) + (r2["logits_4"][b] - r2["logits_4"][a]))
        d_arr = np.array(deltas, dtype=np.float64)
        deltas_by[cname] = d_arr
        br_p = float(binomtest(br, br + bf, 0.5).pvalue) if (br + bf) > 0 else 1.0
        cond_scores[cname] = dict(
            alpha=a_u,
            audit=aud,
            single_query_acc=float(np.mean(sq)),
            both_right=br,
            both_flipped=bf,
            both_right_vs_flip_p=br_p,
            paired_delta=summarize_paired_contrast(d_arr),
        )
        print(
            f"[ARM1 {cname:20s} a={a_u:.2f}] T1={aud['pair_all_slots_top1_frac']*100:.0f}% "
            f"T20={aud['pair_all_slots_top20_frac']*100:.0f}% | "
            f"SQ={np.mean(sq)*100:.1f}% BR={br}/100 (flip={bf}) Delta={d_arr.mean():+.3f} (%>0={np.mean(d_arr>0)*100:.0f}%)",
            flush=True,
        )

    contrasts = {
        "vocab_manifold_minus_random": summarize_paired_contrast(
            deltas_by["vocab_manifold_axes"] - deltas_by["random_axes"]
        ),
        "word_minus_random": summarize_paired_contrast(deltas_by["word_axes"] - deltas_by["random_axes"]),
    }
    return dict(
        n_pairs=len(pairs),
        scale_mult=op_scale,
        isometry_max_cos_diff_f32=iso_diff,
        manifold_alpha_used=chosen_alpha,
        conditions=cond_scores,
        contrasts=contrasts,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--is-base", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_dir = OVERNIGHT_DIR / "phase2"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.tag}.json"
    if out_path.exists() and not args.force:
        print(f"[SKIP] {out_path} already exists.", flush=True)
        return

    t_start = time.monotonic()
    wipe_hf_cache()
    print(f"================ PHASE 2: {args.model} ({args.tag}, is_base={args.is_base}) ================", flush=True)

    model = None
    runner = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation="sdpa",
        )
        model.eval()
        print(f"Loaded {args.model} in {time.monotonic()-t_start:.1f}s; VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

        E_cpu = model.get_input_embeddings().weight.detach().float().cpu().numpy()
        stop_ids = get_stop_ids(tokenizer, model)
        runner = FlexibleRunner(model, tokenizer, E_cpu, stop_ids, is_base=args.is_base, batch_size=args.batch_size)

        used_ids = set()
        primary_info = resolve_word_list(tokenizer, PRIMARY_WORDS, used_ids)
        second_info = resolve_word_list(tokenizer, SECOND_WORDS, used_ids)

        audit = audit_and_configure_runner(runner, tokenizer, model, args.model, primary_info, second_info, args.is_base)
        median_norm = audit["median_native_norm"]
        anchors_primary = E_cpu[[x["id"] for x in primary_info]].astype(np.float64)
        anchors_second = E_cpu[[x["id"] for x in second_info]].astype(np.float64)

        pooled_eps, song_eps = load_beans_episodes()
        vision_eps = load_vision_episodes()
        sv_pairs = load_subvoronoi_pairs()

        # 1. BEANS-Next 5-Enc (n=600) at 1x and 5x norm across all 5 arms
        arm_names = ("random", "spun", "rigid", "other", "broken")
        orders_b = [e["order"] for e in pooled_eps]
        beans_by_scale = {}
        raw_res_by_scale = {}
        for mult in (1.0, 5.0):
            sc = mult * median_norm
            slots_by = {a: [] for a in arm_names}
            for ep in pooled_eps:
                arms = build_episode_arms(ep["coords3"], anchors_primary, anchors_second, runner.D, sc, ep["id"], include_all=True)
                for a in arm_names:
                    slots_by[a].append(arms[a])
            res = {a: runner.eval_knn_batch(orders_b, slots_by[a], check_eos=False) for a in arm_names}
            scored = score_knn_arms(pooled_eps, res, arm_names)
            bounds = {}
            for base_arm in ("random", "spun"):
                for target in ("truth", "nearest"):
                    bounds[f"{base_arm}_vs_rigid_first/{target}"] = contradiction_pair_bound(
                        pooled_eps,
                        [r["logits_4"] for r in res[base_arm]],
                        [r["pred_first"] for r in res[base_arm]],
                        [r["logits_4"] for r in res["rigid"]],
                        [r["pred_first"] for r in res["rigid"]],
                        target_field=target,
                    )
            beans_by_scale[f"{mult:g}x"] = dict(scale_mult=mult, metrics=scored, contradiction_bounds=bounds)
            raw_res_by_scale[mult] = scored
            print(
                f"[BEANS {args.tag} {mult:g}x] rigid={scored['rigid']['first_correct']['mean']*100:.2f}% "
                f"other={scored['other']['first_correct']['mean']*100:.2f}% "
                f"spun={scored['spun']['first_correct']['mean']*100:.2f}% "
                f"rand={scored['random']['first_correct']['mean']*100:.2f}% "
                f"brk={scored['broken']['first_correct']['mean']*100:.2f}% | "
                f"bound_excess(truth)={bounds['random_vs_rigid_first/truth']['original']['excess']:+d}",
                flush=True,
            )

        # Pick best operating scale (1x vs 5x) by rigid first_correct accuracy (breaking ties in favor of 1x)
        r1 = raw_res_by_scale[1.0]["rigid"]["first_correct"]["mean"]
        r5 = raw_res_by_scale[5.0]["rigid"]["first_correct"]["mean"]
        best_scale = 5.0 if r5 > r1 + 0.005 else 1.0
        print(f"[BEST SCALE {args.tag}] best_scale={best_scale:g}x (1x={r1*100:.2f}%, 5x={r5*100:.2f}%)", flush=True)

        # For Base models, ALSO check the exact knn_plain prompt (n=600) so Base vs Instruct is 100% fair!
        base_knn_plain_check = None
        if args.is_base:
            runner.set_plain_mode("knn_plain")
            # Quick pure-text key check on knn_plain
            p_embs = E_cpu[[x["id"] for x in primary_info]]
            pt_o = [MIX[i % 4] for i in range(16)]
            pt_t = [i // 4 for i in range(16)]
            pt_s = [np.vstack([p_embs, p_embs[t : t + 1]]) for t in pt_t]
            t0 = runner.get_knn_template(MIX[0])
            runner.knn_ans_key = "ans_space" if all(x >= 0 for x in t0["ans_space"]) else "ans_bare"
            pt_res = runner.eval_knn_batch(pt_o, pt_s, check_eos=False)
            if all(x >= 0 for x in t0["ans_bare"]) and all(x >= 0 for x in t0["ans_space"]):
                bh = sum(r["top1_id"] == runner.get_knn_template(o)["ans_bare"][t] for r, o, t in zip(pt_res, pt_o, pt_t))
                sh = sum(r["top1_id"] == runner.get_knn_template(o)["ans_space"][t] for r, o, t in zip(pt_res, pt_o, pt_t))
                runner.knn_ans_key = "ans_space" if sh >= bh else "ans_bare"
                pt_res = runner.eval_knn_batch(pt_o, pt_s, check_eos=False)
            pt_knn_acc = float(np.mean([r["pred_first"] == t for r, t in zip(pt_res, pt_t)]))

            sc = best_scale * median_norm
            slots_kp = {a: [] for a in ("random", "spun", "rigid")}
            for ep in pooled_eps:
                arms = build_episode_arms(ep["coords3"], anchors_primary, anchors_second, runner.D, sc, ep["id"], include_all=True)
                for a in ("random", "spun", "rigid"):
                    slots_kp[a].append(arms[a])
            res_kp = {a: runner.eval_knn_batch(orders_b, slots_kp[a], check_eos=False) for a in ("random", "spun", "rigid")}
            scored_kp = score_knn_arms(pooled_eps, res_kp, ("random", "spun", "rigid"))
            base_knn_plain_check = dict(
                scale_mult=best_scale,
                pure_text_acc=pt_knn_acc,
                metrics=scored_kp,
            )
            print(
                f"[BASE KNN_PLAIN {args.tag} {best_scale:g}x] pt={pt_knn_acc*100:.1f}% | "
                f"rigid={scored_kp['rigid']['first_correct']['mean']*100:.2f}% "
                f"spun={scored_kp['spun']['first_correct']['mean']*100:.2f}% "
                f"rand={scored_kp['random']['first_correct']['mean']*100:.2f}%",
                flush=True,
            )
            # Restore plain_completion
            runner.set_plain_mode("plain_completion")
            runner.knn_ans_key = audit["knn_ans_key"]

        # 2. SongMAE-only (n=600) at best_scale
        sc_best = best_scale * median_norm
        song_orders = [e["order"] for e in song_eps]
        song_slots = {a: [] for a in ("rigid", "random", "broken")}
        for ep in song_eps:
            arms = build_episode_arms(ep["coords3"], anchors_primary, anchors_second, runner.D, sc_best, "song:" + ep["id"], include_all=False)
            for a in ("rigid", "random", "broken"):
                song_slots[a].append(arms[a])
        song_res = {a: runner.eval_knn_batch(song_orders, song_slots[a], check_eos=False) for a in ("rigid", "random", "broken")}
        song_scored = score_knn_arms(song_eps, song_res, ("rigid", "random", "broken"))
        print(
            f"[SONGMAE {args.tag} {best_scale:g}x] rigid={song_scored['rigid']['first_correct']['mean']*100:.2f}% "
            f"rand={song_scored['random']['first_correct']['mean']*100:.2f}% brk={song_scored['broken']['first_correct']['mean']*100:.2f}%",
            flush=True,
        )

        # 3. CIFAR-10 Vision DINOv2 (n=200): random, spun, rigid, broken
        vis_orders = [e["order"] for e in vision_eps]
        vis_slots = {a: [] for a in ("random", "spun", "rigid", "broken")}
        for ep in vision_eps:
            arms = build_episode_arms(ep["coords3"], anchors_primary, anchors_second, runner.D, sc_best, ep["id"], include_all=True)
            for a in ("random", "spun", "rigid", "broken"):
                vis_slots[a].append(arms[a])
        vis_res = {a: runner.eval_knn_batch(vis_orders, vis_slots[a], check_eos=False) for a in ("random", "spun", "rigid", "broken")}
        vis_scored = score_knn_arms(vision_eps, vis_res, ("random", "spun", "rigid", "broken"))
        print(
            f"[VISION {args.tag} {best_scale:g}x] rigid={vis_scored['rigid']['first_correct']['mean']*100:.2f}% "
            f"spun={vis_scored['spun']['first_correct']['mean']*100:.2f}% "
            f"rand={vis_scored['random']['first_correct']['mean']*100:.2f}% brk={vis_scored['broken']['first_correct']['mean']*100:.2f}%",
            flush=True,
        )

        # 4. Spilled Silent Anchor Words (n=200)
        spill = run_spilled_anchors_flex(runner, pooled_eps, anchors_primary, anchors_second, primary_info, median_norm, best_scale, args.is_base)

        # 5. Arm 1 Sub-Voronoi (n=100)
        arm1 = run_arm1_subvoronoi_compact(runner, sv_pairs, primary_info, second_info, median_norm, best_scale)

        elapsed = time.monotonic() - t_start
        payload = dict(
            tag=args.tag,
            model_id=args.model,
            is_base=args.is_base,
            best_scale=best_scale,
            audit=audit,
            beans_by_scale=beans_by_scale,
            base_knn_plain_check=base_knn_plain_check,
            songmae=dict(scale_mult=best_scale, metrics=song_scored),
            vision=dict(scale_mult=best_scale, n=len(vision_eps), metrics=vis_scored),
            spilled_anchors=spill,
            arm1_subvoronoi=arm1,
            total_elapsed_sec=elapsed,
        )
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"================ FINISHED PHASE 2 {args.tag} in {elapsed:.1f}s -> {out_path} ================", flush=True)
    finally:
        if runner is not None:
            del runner
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        wipe_hf_cache()
        print(f"[CACHE WIPED] {HF_CACHE}", flush=True)


if __name__ == "__main__":
    main()
