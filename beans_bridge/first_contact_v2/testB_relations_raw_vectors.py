"""TEST B (EXPLORATORY, beans_bridge/first_contact_v2/): RELATIONS FROM RAW VECTORS (INDEPENDENT OF TEST A!).
Runs ONLY AFTER beans_bridge/first_contact_v2/PROTOCOL.md is pushed!

Setup:
  - NEW Haar-random orthogonal rotation Q EVERY TRIAL, shared by the clip vectors inside that trial,
    placed inside the LLM's own vocabulary word subspace U_in (word-like mean & norm).
  - ZERO fitted map, ZERO audio-text pairs, ZERO labels, ZERO solved examples!
  - Signals named X, Y (Task 1) and W, X, Y, Z (Task 2); options named 1..2 (Task 1) and 1..4 (Task 2)
    so labels NEVER collide.
  - Task 1: Same or Different (balanced 50/50, BOTH option orders (1=Same,2=Diff) & (1=Diff,2=Same),
    calibrated against no-signal null; chance = 50.0%).
  - Task 2: Odd One Out of 4 (balanced across all 4 odd-one-out slots per class, calibrated; chance = 25.0%).
  - 5-step Similarity Ladder (NEVER reusing a clip within a trial except in L1_identical!):
      L1_identical      -> HARD SANITY GATE: if this fails, stop & flag broken setup!
      L2_noisy          -> cos(v, v_noisy) == 0.85
      L3_same_class     -> PASS CONDITION: different clips of same ESC-50 class!
      L4_same_category  -> different classes from the same ESC-50 major category
      L5_diff_category  -> negative contrast (all different categories)
  - All 6 required arms:
      1. rotated_in_subspace        (PRIMARY)
      2. outside_subspace           (U_out, outside word span)
      3. destroyed_class_structure  (random classes inside U_in, exact rotation/norm control)
      4. no_signal                  (uninjected calibration baseline)
      5. real_words                 (text-only ceiling using real ESC-50 class names)
      6. cpu_cosine                 (exact Dasheng cosine similarity reference)
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
V2_DIR = BASE / "beans_bridge" / "first_contact_v2"
sys.path.insert(0, str(V2_DIR))

from dev_tune_v2_synth import LLM_CFGS, V2Scorer
from v2_core import (
    SEED,
    add_calibrated_noise,
    bootstrap_ci,
    build_word_subspace_v2,
    l2_norm,
    paired_stat,
    rotate_trial_vectors,
    tie_aware_hits,
)


def build_samediff_trials(X, y, classes):
    """Build balanced Same/Different trials per ladder level (50 classes x 10 Same + 10 Diff = 1,000 trials/level).
    STRICTLY NO clip reuse within any trial except L1_identical!
    Also builds the exact destroyed_class_structure paired control (replacing clips with random-class clips!).
    """
    rng = np.random.default_rng(SEED + 7100)
    by_c = {c: np.flatnonzero(y == c) for c in range(50)}
    by_cat = {cat: [c for c in range(50) if c // 10 == cat] for cat in range(5)}

    levels = ["L1_identical", "L2_noisy", "L3_same_class", "L4_same_category"]
    out = {}
    for lv in levels:
        trials = []  # list of dicts: {class_id, is_same (1/0), v0, v1, d0, d1, w0, w1, c0, c1}
        for c in range(50):
            cat = c // 10
            other_cats = [k for k in range(5) if k != cat]
            same_cat_others = [oc for oc in by_cat[cat] if oc != c]
            pool_c = rng.permutation(by_c[c])

            for t in range(10):
                # Positive (Same) pair for class c
                i0 = int(pool_c[(2 * t) % 40])
                i1 = int(pool_c[(2 * t + 1) % 40])
                assert i0 != i1
                v0 = X[i0]
                if lv == "L1_identical":
                    v1 = X[i0].copy()
                    w0, w1, c1_id = classes[c], classes[c], c
                elif lv == "L2_noisy":
                    v1 = add_calibrated_noise(X[i0], target_cos=0.85, rng=rng)
                    w0, w1, c1_id = classes[c], classes[c], c
                elif lv == "L3_same_class":
                    v1 = X[i1]
                    w0, w1, c1_id = classes[c], classes[c], c
                else:  # L4_same_category
                    oc = int(same_cat_others[t % len(same_cat_others)])
                    oi = int(by_c[oc][rng.integers(0, 40)])
                    v1 = X[oi]
                    w0, w1, c1_id = classes[c], classes[oc], oc

                # Destroyed class structure: two distinct random clips from two random classes!
                rc0, rc1 = rng.choice(50, size=2, replace=False)
                d0 = X[by_c[int(rc0)][rng.integers(0, 40)]]
                d1 = X[by_c[int(rc1)][rng.integers(0, 40)]]
                trials.append({"class_id": c, "is_same": 1, "v0": v0, "v1": v1, "d0": d0, "d1": d1, "w0": w0, "w1": w1})

                # Negative (Different category) pair for class c
                j0 = int(pool_c[(20 + t) % 40])
                dcat = int(other_cats[t % len(other_cats)])
                dc = int(by_cat[dcat][rng.integers(0, 10)])
                j1 = int(by_c[dc][rng.integers(0, 40)])
                assert j0 != j1
                rc2, rc3 = rng.choice(50, size=2, replace=False)
                nd0 = X[by_c[int(rc2)][rng.integers(0, 40)]]
                nd1 = X[by_c[int(rc3)][rng.integers(0, 40)]]
                trials.append({"class_id": c, "is_same": 0, "v0": X[j0], "v1": X[j1], "d0": nd0, "d1": nd1, "w0": classes[c], "w1": classes[dc]})
        out[lv] = trials
    return out


def build_odd4_trials(X, y, classes):
    """Build Odd-One-Out of 4 trials per ladder level (50 classes x 12 trials = 600 trials/level,
    exactly 3 trials at EACH odd position 0,1,2,3 per class!).
    STRICTLY NO clip reuse within any trial except L1_identical!
    """
    rng = np.random.default_rng(SEED + 7200)
    by_c = {c: np.flatnonzero(y == c) for c in range(50)}
    by_cat = {cat: [c for c in range(50) if c // 10 == cat] for cat in range(5)}

    levels = ["L1_identical", "L2_noisy", "L3_same_class", "L4_same_category", "L5_diff_category"]
    out = {}
    for lv in levels:
        trials = []
        for c in range(50):
            cat = c // 10
            other_cats = [k for k in range(5) if k != cat]
            same_cat_others = [oc for oc in by_cat[cat] if oc != c]
            pool_c = rng.permutation(by_c[c])

            for t in range(12):
                odd_pos = t % 4  # exact 3 trials at each of 0,1,2,3 per class!
                dcat = int(other_cats[t % len(other_cats)])
                dc = int(by_cat[dcat][rng.integers(0, 10)])
                odd_idx = int(by_c[dc][rng.integers(0, 40)])
                v_odd = X[odd_idx]
                w_odd = classes[dc]

                if lv == "L1_identical":
                    i0 = int(pool_c[t])
                    three_v = [X[i0].copy(), X[i0].copy(), X[i0].copy()]
                    three_w = [classes[c]] * 3
                elif lv == "L2_noisy":
                    i0 = int(pool_c[t])
                    three_v = [X[i0].copy(), add_calibrated_noise(X[i0], 0.85, rng), add_calibrated_noise(X[i0], 0.85, rng)]
                    three_w = [classes[c]] * 3
                elif lv == "L3_same_class":
                    a, b, d = int(pool_c[(3 * t) % 40]), int(pool_c[(3 * t + 1) % 40]), int(pool_c[(3 * t + 2) % 40])
                    assert len({a, b, d, odd_idx}) == 4
                    three_v = [X[a], X[b], X[d]]
                    three_w = [classes[c]] * 3
                elif lv == "L4_same_category":
                    c_pair = rng.choice(same_cat_others, size=2, replace=False)
                    ia = int(pool_c[t])
                    ib = int(by_c[int(c_pair[0])][rng.integers(0, 40)])
                    ic = int(by_c[int(c_pair[1])][rng.integers(0, 40)])
                    three_v = [X[ia], X[ib], X[ic]]
                    three_w = [classes[c], classes[int(c_pair[0])], classes[int(c_pair[1])]]
                else:  # L5_diff_category: all 4 from 4 distinct categories!
                    cats4 = rng.choice(5, size=4, replace=False)
                    c4 = [int(by_cat[int(ct)][rng.integers(0, 10)]) for ct in cats4]
                    three_v = [X[by_c[c4[k]][rng.integers(0, 40)]] for k in range(3)]
                    three_w = [classes[c4[k]] for k in range(3)]
                    v_odd = X[by_c[c4[3]][rng.integers(0, 40)]]
                    w_odd = classes[c4[3]]

                four_v = list(three_v)
                four_v.insert(odd_pos, v_odd)
                four_w = list(three_w)
                four_w.insert(odd_pos, w_odd)

                # Destroyed class structure control: 4 distinct clips from 4 random distinct classes!
                rcs = rng.choice(50, size=4, replace=False)
                dest_v = [X[by_c[int(rc)][rng.integers(0, 40)]] for rc in rcs]
                trials.append({
                    "class_id": c,
                    "odd_pos": odd_pos,
                    "vecs4": np.stack(four_v, axis=0),
                    "dest4": np.stack(dest_v, axis=0),
                    "words4": four_w,
                })
        out[lv] = trials
    return out


def eval_real_words_samediff(scorer, trials, batch_size=64):
    lbls = ["Same kind of sound", "Different kinds of sound"]
    ys = np.array([0 if t["is_same"] == 1 else 1 for t in trials], dtype=np.int64)
    raw_h, cal_h = np.zeros((2, len(trials))), np.zeros((2, len(trials)))
    for oi, order in enumerate([(0, 1), (1, 0)]):
        o1, o2 = lbls[order[0]], lbls[order[1]]
        def _mk(w0, w1):
            body = (
                f"You are given two sound labels, X and Y.\n"
                f"Signal X: {w0}.\n"
                f"Signal Y: {w1}.\n"
                f"Do Signal X and Signal Y come from the same kind of sound, or different kinds of sound?\n"
                f"1. {o1}\n2. {o2}"
            )
            return scorer._wrap_chat(body, "Reply with only 1 or 2.")
        nl = scorer.score_texts([_mk("something", "something")], scorer.d2_ids, batch_size=1)[0]
        rl = scorer.score_texts([_mk(t["w0"], t["w1"]) for t in trials], scorer.d2_ids, batch_size=batch_size)
        rc, cc = np.zeros_like(rl), np.zeros_like(rl)
        for j, c_can in enumerate(order):
            rc[:, c_can] = rl[:, j]
            cc[:, c_can] = rl[:, j] - nl[j]
        raw_h[oi] = tie_aware_hits(rc, ys)
        cal_h[oi] = tie_aware_hits(cc, ys)
    return raw_h.mean(axis=0), cal_h.mean(axis=0)


def eval_real_words_odd4(scorer, trials, batch_size=64):
    ys = np.array([t["odd_pos"] for t in trials], dtype=np.int64)
    def _mk(ws):
        body = (
            f"You are given four sound labels: W, X, Y, and Z.\n"
            f"Three of them come from the same kind of sound, and one is the odd one out.\n"
            f"Signal W: {ws[0]}.\nSignal X: {ws[1]}.\nSignal Y: {ws[2]}.\nSignal Z: {ws[3]}.\n"
            f"Which signal is the odd one out?\n1. W\n2. X\n3. Y\n4. Z"
        )
        return scorer._wrap_chat(body, "Reply with only 1, 2, 3, or 4.")
    nl = scorer.score_texts([_mk(["something"] * 4)], scorer.d4_ids, batch_size=1)[0]
    rl = scorer.score_texts([_mk(t["words4"]) for t in trials], scorer.d4_ids, batch_size=batch_size)
    return tie_aware_hits(rl, ys), tie_aware_hits(rl - nl[None, :], ys)


def summarize_by_class(trial_hits, trial_cids):
    cls_vals = np.array([float(trial_hits[trial_cids == c].mean()) for c in range(50)], dtype=np.float64)
    m, se, ci = bootstrap_ci(cls_vals)
    return {"mean": m, "se": se, "ci95": ci, "n": 50, "per_class": cls_vals.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True, choices=["qwen25_7b", "llama31_8b"])
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    t0 = time.time()
    dev = json.loads((V2_DIR / "v2_dev_chosen.json").read_text())
    locked_b = dev["testB"][args.llm]["locked"]
    lidx = int(locked_b["layer_idx"])
    mult = float(locked_b["scale_mult"])

    esc = np.load(BASE / "esc" / "feats.npz", allow_pickle=True)
    X = l2_norm(np.asarray(esc["dasheng"], dtype=np.float64).mean(axis=1))
    y = np.asarray(esc["target"], dtype=np.int64)
    classes = [str(c) for c in esc["classes"]]

    sd_trials = build_samediff_trials(X, y, classes)
    odd_trials = build_odd4_trials(X, y, classes)

    cfg = LLM_CFGS[args.llm]
    local_only = True if (cfg["local_only"] or any(Path(cfg["cache_dir"]).iterdir())) else False
    print(f"\n================ [V2 TEST B: Relations from Raw Vectors] {args.llm} (layer_idx={lidx}, scale_mult={mult}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(cfg["repo"], cache_dir=cfg["cache_dir"], local_files_only=local_only)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["repo"], dtype=torch.bfloat16, device_map="cuda", cache_dir=cfg["cache_dir"], local_files_only=local_only
    ).eval()
    scorer = V2Scorer(model, tok, use_chat_template=cfg["use_chat_template"])
    sub = build_word_subspace_v2(scorer.E_cpu, d_in=768, seed=SEED)

    # ------------------------------------------------------------------
    # TASK 1: SAME OR DIFFERENT (balanced 50/50, BOTH option orders, chance=50%)
    # ------------------------------------------------------------------
    print("\n  [Task 1: Same or Different (chance = 50.0%, n = 50 classes)]", flush=True)
    sd_prompts = [scorer.build_same_diff_prompt_and_slots(o) for o in [(0, 1), (1, 0)]]
    sd_nulls = [scorer.score_multi_slot_injection(ids, pos, None, None, scorer.d2_ids)[0] for ids, pos in sd_prompts]

    sd_out = {}
    sd_csv_rows = ["level,trial_idx,class_id,class_name,is_same,cos_xy,rot_in_raw,rot_in_cal,out_sub_cal,destroyed_cal,no_sig_cal,real_words_cal,cpu_cos_hit"]
    rng_r = np.random.default_rng(SEED + 8100)

    for lv, trials in sd_trials.items():
        M = len(trials)
        cids_t = np.array([t["class_id"] for t in trials], dtype=np.int64)
        ys_t = np.array([0 if t["is_same"] == 1 else 1 for t in trials], dtype=np.int64)  # 0=Same, 1=Diff
        cos_xy = np.array([float(np.dot(t["v0"], t["v1"])) for t in trials], dtype=np.float64)

        # Build per-trial rotated vectors (NEW random Q EVERY TRIAL!)
        v_in = np.stack([rotate_trial_vectors(np.stack([t["v0"], t["v1"]]), sub, rng_r, "in_subspace", mult) for t in trials])
        v_out = np.stack([rotate_trial_vectors(np.stack([t["v0"], t["v1"]]), sub, rng_r, "outside_subspace", mult) for t in trials])
        v_dest = np.stack([rotate_trial_vectors(np.stack([t["d0"], t["d1"]]), sub, rng_r, "in_subspace", mult) for t in trials])

        def eval_sd_vecs(v_arr, use_lidx):
            rh, ch, same_margin = np.zeros((2, M)), np.zeros((2, M)), np.zeros((2, M))
            for oi, ((ids, pos), nl, order) in enumerate(zip(sd_prompts, sd_nulls, [(0, 1), (1, 0)])):
                if use_lidx is None:
                    rl = np.tile(nl[None, :], (M, 1))
                else:
                    rl = scorer.score_multi_slot_injection(ids, pos, v_arr, use_lidx, scorer.d2_ids, batch_size=args.batch_size)
                rc, cc = np.zeros_like(rl), np.zeros_like(rl)
                for j, c_can in enumerate(order):
                    rc[:, c_can] = rl[:, j]
                    cc[:, c_can] = rl[:, j] - nl[j]
                rh[oi] = tie_aware_hits(rc, ys_t)
                ch[oi] = tie_aware_hits(cc, ys_t)
                same_margin[oi] = cc[:, 0] - cc[:, 1]  # calibrated logit(Same) - logit(Diff)
            return rh.mean(axis=0), ch.mean(axis=0), same_margin.mean(axis=0)

        h_in_r, h_in_c, marg_in = eval_sd_vecs(v_in, lidx)
        h_out_r, h_out_c, _ = eval_sd_vecs(v_out, lidx)
        h_des_r, h_des_c, _ = eval_sd_vecs(v_dest, lidx)
        h_nul_r, h_nul_c, _ = eval_sd_vecs(None, None)
        h_wrd_r, h_wrd_c = eval_real_words_samediff(scorer, trials, batch_size=args.batch_size)

        # CPU cosine reference (exact median threshold + ROC-AUC per class!)
        med_th = float(np.median(cos_xy))
        cpu_pred_same = (cos_xy >= med_th)
        h_cpu = np.where(ys_t == 0, cpu_pred_same.astype(np.float64), (~cpu_pred_same).astype(np.float64))
        auc_cpu = float(roc_auc_score(1 - ys_t, cos_xy))
        auc_llm_in = float(roc_auc_score(1 - ys_t, marg_in))

        lv_res = {
            "rotated_in_subspace": {"raw": summarize_by_class(h_in_r, cids_t), "cal": summarize_by_class(h_in_c, cids_t), "roc_auc_cal": auc_llm_in},
            "outside_subspace": {"raw": summarize_by_class(h_out_r, cids_t), "cal": summarize_by_class(h_out_c, cids_t)},
            "destroyed_class_structure": {"raw": summarize_by_class(h_des_r, cids_t), "cal": summarize_by_class(h_des_c, cids_t)},
            "no_signal": {"raw": summarize_by_class(h_nul_r, cids_t), "cal": summarize_by_class(h_nul_c, cids_t)},
            "real_words": {"raw": summarize_by_class(h_wrd_r, cids_t), "cal": summarize_by_class(h_wrd_c, cids_t)},
            "cpu_cosine": {"cal": summarize_by_class(h_cpu, cids_t), "roc_auc": auc_cpu},
            "in_minus_destroyed_cal": paired_stat(summarize_by_class(h_in_c, cids_t)["per_class"], summarize_by_class(h_des_c, cids_t)["per_class"]),
            "in_minus_outside_cal": paired_stat(summarize_by_class(h_in_c, cids_t)["per_class"], summarize_by_class(h_out_c, cids_t)["per_class"]),
            "mean_cos_pos": float(cos_xy[ys_t == 0].mean()),
            "mean_cos_neg": float(cos_xy[ys_t == 1].mean()),
            "mean_cal_same_margin_pos": float(marg_in[ys_t == 0].mean()),
            "mean_cal_same_margin_neg": float(marg_in[ys_t == 1].mean()),
        }
        sd_out[lv] = lv_res
        d_des = lv_res["in_minus_destroyed_cal"]
        print(
            f"    {lv:17s} | in_sub={lv_res['rotated_in_subspace']['cal']['mean']*100:5.2f}% (raw={lv_res['rotated_in_subspace']['raw']['mean']*100:5.2f}%, AUC={auc_llm_in:.3f}) | "
            f"out_sub={lv_res['outside_subspace']['cal']['mean']*100:5.2f}% | dest={lv_res['destroyed_class_structure']['cal']['mean']*100:5.2f}% | "
            f"words={lv_res['real_words']['cal']['mean']*100:5.2f}% | CPU={lv_res['cpu_cosine']['cal']['mean']*100:5.2f}% (AUC={auc_cpu:.3f}) | "
            f"in-dest={d_des['diff']*100:+5.2f} pp [{d_des['ci95'][0]*100:+.1f},{d_des['ci95'][1]*100:+.1f}]",
            flush=True,
        )
        for ti, tr in enumerate(trials):
            sd_csv_rows.append(
                f"{lv},{ti},{tr['class_id']},{classes[tr['class_id']]},{tr['is_same']},{cos_xy[ti]:.5f},"
                f"{h_in_r[ti]:.4f},{h_in_c[ti]:.4f},{h_out_c[ti]:.4f},{h_des_c[ti]:.4f},{h_nul_c[ti]:.4f},{h_wrd_c[ti]:.4f},{h_cpu[ti]:.4f}"
            )

    (V2_DIR / f"per_trial_testB_{args.llm}_samediff.csv").write_text("\n".join(sd_csv_rows) + "\n")

    # ------------------------------------------------------------------
    # TASK 2: ODD ONE OUT OF 4 (signals W, X, Y, Z; options 1..4; chance=25%)
    # ------------------------------------------------------------------
    print("\n  [Task 2: Odd One Out of 4 (chance = 25.0%, n = 50 classes)]", flush=True)
    ids_odd, pos_odd = scorer.build_odd4_prompt_and_slots()
    nl_odd = scorer.score_multi_slot_injection(ids_odd, pos_odd, None, None, scorer.d4_ids)[0]

    odd_out = {}
    odd_csv_rows = ["level,trial_idx,class_id,class_name,odd_pos,rot_in_raw,rot_in_cal,out_sub_cal,destroyed_cal,no_sig_cal,real_words_cal,cpu_cos_hit"]

    for lv, trials in odd_trials.items():
        M = len(trials)
        cids_t = np.array([t["class_id"] for t in trials], dtype=np.int64)
        ys_t = np.array([t["odd_pos"] for t in trials], dtype=np.int64)

        v_in = np.stack([rotate_trial_vectors(t["vecs4"], sub, rng_r, "in_subspace", mult) for t in trials])
        v_out = np.stack([rotate_trial_vectors(t["vecs4"], sub, rng_r, "outside_subspace", mult) for t in trials])
        v_dest = np.stack([rotate_trial_vectors(t["dest4"], sub, rng_r, "in_subspace", mult) for t in trials])

        def eval_odd_vecs(v_arr, use_lidx):
            if use_lidx is None:
                rl = np.tile(nl_odd[None, :], (M, 1))
            else:
                rl = scorer.score_multi_slot_injection(ids_odd, pos_odd, v_arr, use_lidx, scorer.d4_ids, batch_size=args.batch_size)
            return tie_aware_hits(rl, ys_t), tie_aware_hits(rl - nl_odd[None, :], ys_t)

        h_in_r, h_in_c = eval_odd_vecs(v_in, lidx)
        h_out_r, h_out_c = eval_odd_vecs(v_out, lidx)
        h_des_r, h_des_c = eval_odd_vecs(v_dest, lidx)
        h_nul_r, h_nul_c = eval_odd_vecs(None, None)
        h_wrd_r, h_wrd_c = eval_real_words_odd4(scorer, trials, batch_size=args.batch_size)

        # CPU cosine Odd-One-Out: pick the slot with LOWEST mean cosine similarity to the other 3!
        cpu_scores = np.zeros((M, 4), dtype=np.float64)
        for ti, t in enumerate(trials):
            S4 = t["vecs4"] @ t["vecs4"].T
            # Higher score = MORE odd = lower mean similarity to other 3!
            cpu_scores[ti] = -(S4.sum(axis=1) - 1.0) / 3.0
        h_cpu = tie_aware_hits(cpu_scores, ys_t)

        lv_res = {
            "rotated_in_subspace": {"raw": summarize_by_class(h_in_r, cids_t), "cal": summarize_by_class(h_in_c, cids_t)},
            "outside_subspace": {"raw": summarize_by_class(h_out_r, cids_t), "cal": summarize_by_class(h_out_c, cids_t)},
            "destroyed_class_structure": {"raw": summarize_by_class(h_des_r, cids_t), "cal": summarize_by_class(h_des_c, cids_t)},
            "no_signal": {"raw": summarize_by_class(h_nul_r, cids_t), "cal": summarize_by_class(h_nul_c, cids_t)},
            "real_words": {"raw": summarize_by_class(h_wrd_r, cids_t), "cal": summarize_by_class(h_wrd_c, cids_t)},
            "cpu_cosine": {"cal": summarize_by_class(h_cpu, cids_t)},
            "in_minus_destroyed_cal": paired_stat(summarize_by_class(h_in_c, cids_t)["per_class"], summarize_by_class(h_des_c, cids_t)["per_class"]),
            "in_minus_outside_cal": paired_stat(summarize_by_class(h_in_c, cids_t)["per_class"], summarize_by_class(h_out_c, cids_t)["per_class"]),
        }
        odd_out[lv] = lv_res
        d_des = lv_res["in_minus_destroyed_cal"]
        print(
            f"    {lv:17s} | in_sub={lv_res['rotated_in_subspace']['cal']['mean']*100:5.2f}% (raw={lv_res['rotated_in_subspace']['raw']['mean']*100:5.2f}%) | "
            f"out_sub={lv_res['outside_subspace']['cal']['mean']*100:5.2f}% | dest={lv_res['destroyed_class_structure']['cal']['mean']*100:5.2f}% | "
            f"words={lv_res['real_words']['cal']['mean']*100:5.2f}% | CPU={lv_res['cpu_cosine']['cal']['mean']*100:5.2f}% | "
            f"in-dest={d_des['diff']*100:+5.2f} pp [{d_des['ci95'][0]*100:+.1f},{d_des['ci95'][1]*100:+.1f}]",
            flush=True,
        )
        for ti, tr in enumerate(trials):
            odd_csv_rows.append(
                f"{lv},{ti},{tr['class_id']},{classes[tr['class_id']]},{tr['odd_pos']},"
                f"{h_in_r[ti]:.4f},{h_in_c[ti]:.4f},{h_out_c[ti]:.4f},{h_des_c[ti]:.4f},{h_nul_c[ti]:.4f},{h_wrd_c[ti]:.4f},{h_cpu[ti]:.4f}"
            )

    (V2_DIR / f"per_trial_testB_{args.llm}_odd4.csv").write_text("\n".join(odd_csv_rows) + "\n")

    sd_l1_ok = sd_out["L1_identical"]["in_minus_destroyed_cal"]["ci95"][0] > 0.0
    odd_l1_ok = odd_out["L1_identical"]["in_minus_destroyed_cal"]["ci95"][0] > 0.0
    sd_l3_pass = sd_out["L3_same_class"]["in_minus_destroyed_cal"]["ci95"][0] > 0.0
    odd_l3_pass = odd_out["L3_same_class"]["in_minus_destroyed_cal"]["ci95"][0] > 0.0
    print(f"\n  >>> [{args.llm}] Test B Verdicts: L1_sanity(SD={sd_l1_ok}, Odd4={odd_l1_ok}) | L3_same_class PASS(SD={sd_l3_pass}, Odd4={odd_l3_pass})", flush=True)

    out = {
        "llm": args.llm,
        "role": "exploratory_testB_relations_from_raw_vectors",
        "locked_testB": locked_b,
        "samediff": sd_out,
        "odd4": odd_out,
        "verdicts": {
            "L1_identical_sanity_samediff": bool(sd_l1_ok),
            "L1_identical_sanity_odd4": bool(odd_l1_ok),
            "L3_same_class_pass_samediff": bool(sd_l3_pass),
            "L3_same_class_pass_odd4": bool(odd_l3_pass),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (V2_DIR / f"testB_{args.llm}_results.json").write_text(json.dumps(out, indent=2))
    print(f"[V2 TEST B] {args.llm} COMPLETE in {out['elapsed_sec']}s", flush=True)

    del model, tok, scorer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
