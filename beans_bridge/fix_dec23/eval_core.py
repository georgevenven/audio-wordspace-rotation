"""Core evaluation, fitting, recipe reconstruction, and statistical utilities for beans_bridge/fix_dec23.

Fixes ALL bugs identified in overnight_dec23/job4_main_test/run_job4_llm.py:
  1. Synthetic Oracle scan & synthetic selection score EVERY item under ALL 10 cyclic rotations
     (r = 0..9) and average per class (with exact uniform tie-splitting on exact ties).
     Verified by test_rotation_invariance.py: any fixed-letter fake model scores EXACTLY 10.000000%
     for each of the 10 letters A..J (both raw and calibrated).
  2. Real-audio 10-way evaluation assigns balanced cyclic rotations WITHIN EACH CLASS
     (clip k of class c_local gets true letter j = (k + offset_c) % 10, i.e., rotation
     r = (c_local - j) % 10), instead of the buggy global index `i % 10`.
     On ESC-50 (n_c=40), every class has exactly 4 clips at every letter A..J (exact 10.0% for any
     fixed-letter model). On FSD50K (n_c >= 20), offsets balance remainders across the 10 classes
     in each group AND letter-stratified class accuracy is also exact 10.0%.
  3. 2-way tie-breaking uses exact 0.5 credit on exact 0.0 ties identically in JSON and CSV
     (eliminating the bf16 exact-tie mismatch seen in overnight_dec23).
  4. Includes BOTH Centered Orthogonal Procrustes AND Centered Ridge Regression (closed-form SVD),
     plus the COMPLETE union of injection recipes from BOTH concept_scaling_tta/stage4_qwen_best_point.py
     AND overnight_dec23/job4_main_test/run_job4_llm.py.
"""
import json
import re
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
SEED = 20261223
LETTERS_10 = list("ABCDEFGHIJ")
LETTERS_2 = ["A", "B"]

# Complete union of ALL recipes from stage4_qwen_best_point.py AND run_job4_llm.py:
#   stage4 HIDDEN_RECIPES: raw, norm_match, radial_s1.5, radial_s2.0, radial_s3.0,
#                          radial_s2.0_norm, dev_match_norm, dev_s1.5_norm
#   stage4 EMBED_RECIPES:  raw, norm_match, radial_s2.0_norm, radial_s3.0_norm,
#                          radial_s5.0_norm, dev_match_norm, zeromean_s2.0
#   job4 RECIPES:          raw, dev_match_norm (=dev_match_unnorm here), dev_s1.5_norm,
#                          radial_s1.5, radial_s2.0_norm, radial_s3.0_norm
ALL_RECIPES = [
    "raw",
    "norm_match",
    "radial_s1.5",
    "radial_s2.0",
    "radial_s3.0",
    "radial_s1.5_norm",
    "radial_s2.0_norm",
    "radial_s3.0_norm",
    "radial_s5.0_norm",
    "dev_match_unnorm",  # Job 4's dev_match_norm: mu_y + l2_norm(dev) * dev_norm
    "dev_match_norm",    # Stage 4's dev_match_norm: l2_norm(mu_y + l2_norm(dev) * dev_norm) * target_norm
    "dev_s1.5_norm",
    "zeromean_s2.0",
]

RIDGE_LAMBDAS = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]


def l2_norm(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def bootstrap_ci(vals, n_boot=10000, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, dtype=np.float64)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    se = float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
    return float(vals.mean()), se, [float(lo), float(hi)]


def paired_stat(a, b, seed=SEED):
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    m, se, ci = bootstrap_ci(d, seed=seed)
    p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return {"diff": m, "se": se, "ci95": ci, "wilcoxon_p": p, "n": int(len(d))}


def tie_aware_hits(scores_2d, y_true):
    """Exact tie-splitting accuracy per item: if k classes tie for max, credit 1/k if y_true is among them."""
    scores_2d = np.asarray(scores_2d, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    mx = np.max(scores_2d, axis=1, keepdims=True)
    is_max = np.abs(scores_2d - mx) <= 1e-12
    n_ties = np.sum(is_max, axis=1).astype(np.float64)
    hit_true = is_max[np.arange(len(y_true)), y_true].astype(np.float64)
    return hit_true / np.maximum(n_ties, 1.0)


def fit_procrustes(X_tr, Y_tr):
    X_tr = np.asarray(X_tr, dtype=np.float64)
    Y_tr = np.asarray(Y_tr, dtype=np.float64)
    mu_x = X_tr.mean(axis=0)
    mu_y = Y_tr.mean(axis=0)
    Xc = X_tr - mu_x
    Yc = Y_tr - mu_y
    U, S, Vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    R = U @ Vt
    scale = float(np.sum(S) / max(float(np.sum(Xc * Xc)), 1e-12))
    target_norm = float(np.median(np.linalg.norm(Y_tr, axis=1)))
    dev_norm = float(np.median(np.linalg.norm(Yc, axis=1)))
    mean_target_norm = float(np.mean(np.linalg.norm(Y_tr, axis=1)))
    mean_dev_norm = float(np.mean(np.linalg.norm(Yc, axis=1)))
    return {
        "method": "procrustes",
        "mu_x": mu_x,
        "mu_y": mu_y,
        "W": R * scale,
        "R": R,
        "scale": scale,
        "lam": None,
        "target_norm": target_norm,
        "dev_norm": dev_norm,
        "mean_target_norm": mean_target_norm,
        "mean_dev_norm": mean_dev_norm,
    }


def fit_ridge(X_tr, Y_tr, lam):
    X_tr = np.asarray(X_tr, dtype=np.float64)
    Y_tr = np.asarray(Y_tr, dtype=np.float64)
    mu_x = X_tr.mean(axis=0)
    mu_y = Y_tr.mean(axis=0)
    Xc = X_tr - mu_x
    Yc = Y_tr - mu_y
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    filt = s / (s * s + float(lam))
    W = Vt.T @ (filt[:, None] * (U.T @ Yc))
    target_norm = float(np.median(np.linalg.norm(Y_tr, axis=1)))
    dev_norm = float(np.median(np.linalg.norm(Yc, axis=1)))
    mean_target_norm = float(np.mean(np.linalg.norm(Y_tr, axis=1)))
    mean_dev_norm = float(np.mean(np.linalg.norm(Yc, axis=1)))
    return {
        "method": "ridge",
        "mu_x": mu_x,
        "mu_y": mu_y,
        "W": W,
        "R": None,
        "scale": 1.0,
        "lam": float(lam),
        "target_norm": target_norm,
        "dev_norm": dev_norm,
        "mean_target_norm": mean_target_norm,
        "mean_dev_norm": mean_dev_norm,
    }


def fit_map(X_tr, Y_tr, method, lam=None):
    if method == "procrustes":
        return fit_procrustes(X_tr, Y_tr)
    elif method == "ridge":
        assert lam is not None, "Ridge requires lam"
        return fit_ridge(X_tr, Y_tr, lam)
    raise ValueError(f"Unknown method: {method}")


def project_for_injection(Xc, fit_obj, recipe, use_mean_norms=False):
    """Map centered audio features Xc into LLM vector space according to recipe.
    use_mean_norms=False uses median norms (matching stage4); True uses mean norms (matching job4).
    """
    mu_y = fit_obj["mu_y"]
    dev = np.asarray(Xc, dtype=np.float64) @ fit_obj["W"]
    tn = fit_obj["mean_target_norm"] if use_mean_norms else fit_obj["target_norm"]
    dn = fit_obj["mean_dev_norm"] if use_mean_norms else fit_obj["dev_norm"]

    if recipe == "raw":
        return mu_y[None, :] + dev
    elif recipe == "norm_match":
        return l2_norm(mu_y[None, :] + dev) * tn
    elif recipe == "radial_s1.5":
        return mu_y[None, :] + 1.5 * dev
    elif recipe == "radial_s2.0":
        return mu_y[None, :] + 2.0 * dev
    elif recipe == "radial_s3.0":
        return mu_y[None, :] + 3.0 * dev
    elif recipe == "radial_s1.5_norm":
        return l2_norm(mu_y[None, :] + 1.5 * dev) * tn
    elif recipe == "radial_s2.0_norm":
        return l2_norm(mu_y[None, :] + 2.0 * dev) * tn
    elif recipe == "radial_s3.0_norm":
        return l2_norm(mu_y[None, :] + 3.0 * dev) * tn
    elif recipe == "radial_s5.0_norm":
        return l2_norm(mu_y[None, :] + 5.0 * dev) * tn
    elif recipe == "dev_match_unnorm":
        return mu_y[None, :] + l2_norm(dev) * dn
    elif recipe == "dev_match_norm":
        return l2_norm(mu_y[None, :] + l2_norm(dev) * dn) * tn
    elif recipe == "dev_s1.5_norm":
        return l2_norm(mu_y[None, :] + l2_norm(dev) * (1.5 * dn)) * tn
    elif recipe == "zeromean_s2.0":
        return l2_norm(dev) * (2.0 * tn)
    else:
        raise ValueError(f"Unknown recipe: {recipe}")


def cpu_cosine_scores(Xc, fit_obj, Y_options):
    """CPU nearest-word cosine lookup using the EXACT same fitted map (fit_obj['W'] & fit_obj['mu_y'])."""
    pred = np.asarray(Xc, dtype=np.float64) @ fit_obj["W"]
    Yc = np.asarray(Y_options, dtype=np.float64) - fit_obj["mu_y"][None, :]
    return (l2_norm(pred) @ l2_norm(Yc).T).astype(np.float64)


# ---------------------------------------------------------------------------
# FIXED ROTATION-INVARIANT 10-WAY EVALUATORS (model-agnostic interface!)
# ---------------------------------------------------------------------------

def eval_10way_all_rotations(
    score_fn,
    build_prompt_fn,
    option_names,
    inject_vecs,
    y_true_local,
    layer_idx,
    batch_size=64,
    null_cache=None,
):
    """Score EVERY item under ALL 10 cyclic rotations (r = 0..9) and average per class.

    `score_fn(prompt_text, vecs_or_none, layer_idx_or_none, batch_size)` returns (N, 10) logits
    over letters A..J for that prompt.

    Returns dict with:
      - raw_rot_scores: (10, N, 10) canonical-order logits per rotation
      - cal_rot_scores: (10, N, 10) canonical-order null-calibrated logits per rotation
      - item_raw_acc:   (N,) mean tie-aware accuracy across all 10 rotations
      - item_cal_acc:   (N,) mean tie-aware accuracy across all 10 rotations
      - class_raw_acc:  (10,) per-class average accuracy
      - class_cal_acc:  (10,) per-class average accuracy
      - mean_raw_acc:   float (class-averaged!)
      - mean_cal_acc:   float (class-averaged!)
    """
    N = len(inject_vecs)
    y_true_local = np.asarray(y_true_local, dtype=np.int64)
    assert len(y_true_local) == N
    raw_rot = np.zeros((10, N, 10), dtype=np.float64)
    cal_rot = np.zeros((10, N, 10), dtype=np.float64)
    item_raw_hits = np.zeros((10, N), dtype=np.float64)
    item_cal_hits = np.zeros((10, N), dtype=np.float64)

    for r in range(10):
        # Rotation r: letter j holds canonical class (j + r) % 10
        rot_names = [option_names[(j + r) % 10] for j in range(10)]
        prompt = build_prompt_fn(rot_names)
        ckey = tuple(rot_names)
        if null_cache is not None and ckey in null_cache:
            null_l = null_cache[ckey]
        else:
            null_l = np.asarray(score_fn(prompt, None, None, 1)[0], dtype=np.float64)
            if null_cache is not None:
                null_cache[ckey] = null_l

        sub_l = np.asarray(score_fn(prompt, inject_vecs, layer_idx, batch_size), dtype=np.float64)
        for j in range(10):
            c_canon = (j + r) % 10
            raw_rot[r, :, c_canon] = sub_l[:, j]
            cal_rot[r, :, c_canon] = sub_l[:, j] - null_l[j]

        item_raw_hits[r] = tie_aware_hits(raw_rot[r], y_true_local)
        item_cal_hits[r] = tie_aware_hits(cal_rot[r], y_true_local)

    item_raw_acc = item_raw_hits.mean(axis=0)
    item_cal_acc = item_cal_hits.mean(axis=0)

    present_classes = sorted(set(int(c) for c in y_true_local))
    class_raw = np.full(10, np.nan, dtype=np.float64)
    class_cal = np.full(10, np.nan, dtype=np.float64)
    for c in present_classes:
        m = y_true_local == c
        class_raw[c] = float(item_raw_acc[m].mean())
        class_cal[c] = float(item_cal_acc[m].mean())

    return {
        "raw_rot_scores": raw_rot,
        "cal_rot_scores": cal_rot,
        "item_raw_acc": item_raw_acc,
        "item_cal_acc": item_cal_acc,
        "class_raw_acc": class_raw,
        "class_cal_acc": class_cal,
        "mean_raw_acc": float(np.nanmean(class_raw)),
        "mean_cal_acc": float(np.nanmean(class_cal)),
    }


def eval_10way_all_rotations_multi(
    score_fn,
    build_prompt_fn,
    option_names,
    vecs_list,
    y_true_local,
    layer_idx,
    batch_size=130,
    null_cache=None,
):
    """Fast batched version of eval_10way_all_rotations for M candidate vector sets sharing the same prompts!
    `vecs_list` is a list of M arrays each of shape (N, D).
    Returns list of M dicts (mean_raw_acc, mean_cal_acc, item_raw_acc, item_cal_acc).
    """
    M = len(vecs_list)
    N = len(vecs_list[0])
    y_true_local = np.asarray(y_true_local, dtype=np.int64)
    stacked = np.concatenate(vecs_list, axis=0)  # (M*N, D)
    item_raw_hits = np.zeros((M, 10, N), dtype=np.float64)
    item_cal_hits = np.zeros((M, 10, N), dtype=np.float64)

    for r in range(10):
        rot_names = [option_names[(j + r) % 10] for j in range(10)]
        prompt = build_prompt_fn(rot_names)
        ckey = tuple(rot_names)
        if null_cache is not None and ckey in null_cache:
            null_l = null_cache[ckey]
        else:
            null_l = np.asarray(score_fn(prompt, None, None, 1)[0], dtype=np.float64)
            if null_cache is not None:
                null_cache[ckey] = null_l

        sub_all = np.asarray(score_fn(prompt, stacked, layer_idx, batch_size), dtype=np.float64).reshape(M, N, 10)
        raw_c = np.zeros((M, N, 10), dtype=np.float64)
        cal_c = np.zeros((M, N, 10), dtype=np.float64)
        for j in range(10):
            c_canon = (j + r) % 10
            raw_c[:, :, c_canon] = sub_all[:, :, j]
            cal_c[:, :, c_canon] = sub_all[:, :, j] - null_l[j]

        for m in range(M):
            item_raw_hits[m, r] = tie_aware_hits(raw_c[m], y_true_local)
            item_cal_hits[m, r] = tie_aware_hits(cal_c[m], y_true_local)

    present_classes = sorted(set(int(c) for c in y_true_local))
    results = []
    for m in range(M):
        ira = item_raw_hits[m].mean(axis=0)
        ica = item_cal_hits[m].mean(axis=0)
        cr = np.array([float(ira[y_true_local == c].mean()) for c in present_classes], dtype=np.float64)
        cc = np.array([float(ica[y_true_local == c].mean()) for c in present_classes], dtype=np.float64)
        results.append({
            "item_raw_acc": ira,
            "item_cal_acc": ica,
            "mean_raw_acc": float(cr.mean()),
            "mean_cal_acc": float(cc.mean()),
        })
    return results


def assign_balanced_class_rotations(y_true_local, n_classes=10):
    """Assign each clip a cyclic rotation r in 0..9 balanced WITHIN EACH CLASS so that:
      - Clip k of class c_local lands at true letter j = (k + offset_c) % 10
      - Therefore rotation r = (c_local - j) % 10 (since (j + r) % 10 == c_local!)
      - Offsets across classes accumulate remainders (offset_{c+1} = (offset_c + n_c) % 10)
        so across the 10 classes in a group, total counts per letter differ by at most 1!
      - Whenever n_c is divisible by 10 (e.g. ESC-50 n_c=40), EVERY class has EXACTLY n_c/10
        clips at EVERY single letter A..J!
    Returns (rots, true_letters) each shape (N,).
    """
    y_true_local = np.asarray(y_true_local, dtype=np.int64)
    N = len(y_true_local)
    rots = np.zeros(N, dtype=np.int64)
    true_letters = np.zeros(N, dtype=np.int64)
    running_offset = 0
    for c in range(n_classes):
        idx = np.flatnonzero(y_true_local == c)
        for k, pos in enumerate(idx):
            j = (k + running_offset) % 10
            r = (c - j) % 10
            rots[pos] = r
            true_letters[pos] = j
        running_offset = (running_offset + len(idx)) % 10
    return rots, true_letters


def eval_10way_group_balanced(
    score_fn,
    build_prompt_fn,
    option_names,
    inject_vecs,
    y_true_local,
    layer_idx,
    batch_size=64,
    null_cache=None,
):
    """Real-audio 10-way evaluator using per-class balanced cyclic rotations!
    Returns (raw_cls (N,10), cal_cls (N,10), rots (N,), true_letters (N,)).
    """
    N = len(inject_vecs)
    y_true_local = np.asarray(y_true_local, dtype=np.int64)
    rots, true_letters = assign_balanced_class_rotations(y_true_local, n_classes=10)
    raw_cls = np.zeros((N, 10), dtype=np.float64)
    cal_cls = np.zeros((N, 10), dtype=np.float64)

    for r in range(10):
        idx = np.flatnonzero(rots == r)
        if len(idx) == 0:
            continue
        rot_names = [option_names[(j + r) % 10] for j in range(10)]
        prompt = build_prompt_fn(rot_names)
        ckey = tuple(rot_names)
        if null_cache is not None and ckey in null_cache:
            null_l = null_cache[ckey]
        else:
            null_l = np.asarray(score_fn(prompt, None, None, 1)[0], dtype=np.float64)
            if null_cache is not None:
                null_cache[ckey] = null_l

        if layer_idx is None:
            sub_l = np.tile(null_l[None, :], (len(idx), 1))
        else:
            sub_l = np.asarray(score_fn(prompt, inject_vecs[idx], layer_idx, batch_size), dtype=np.float64)

        for j in range(10):
            c_canon = (j + r) % 10
            raw_cls[idx, c_canon] = sub_l[:, j]
            cal_cls[idx, c_canon] = sub_l[:, j] - null_l[j]

    return raw_cls, cal_cls, rots, true_letters


def summarize_10way_from_scores(raw_scores, cal_scores, y_true_local, global_cids, n_classes, true_letters=None):
    """Per-class 10-way summary using exact tie-aware hits & class-level 95% bootstrap CI (n = n_classes)."""
    raw_hits = tie_aware_hits(raw_scores, y_true_local)
    cal_hits = tie_aware_hits(cal_scores, y_true_local)
    raw_cls = np.zeros(n_classes, dtype=np.float64)
    cal_cls = np.zeros(n_classes, dtype=np.float64)
    raw_cls_strat = np.zeros(n_classes, dtype=np.float64)
    cal_cls_strat = np.zeros(n_classes, dtype=np.float64)

    for c in range(n_classes):
        m = global_cids == c
        raw_cls[c] = float(raw_hits[m].mean())
        cal_cls[c] = float(cal_hits[m].mean())
        if true_letters is not None:
            tl_c = true_letters[m]
            r_l = [float(raw_hits[m][tl_c == j].mean()) for j in range(10) if np.any(tl_c == j)]
            c_l = [float(cal_hits[m][tl_c == j].mean()) for j in range(10) if np.any(tl_c == j)]
            raw_cls_strat[c] = float(np.mean(r_l))
            cal_cls_strat[c] = float(np.mean(c_l))

    rm, rse, rci = bootstrap_ci(raw_cls)
    cm, cse, cci = bootstrap_ci(cal_cls)
    out = {
        "raw": {"mean": rm, "se": rse, "ci95": rci, "n": n_classes, "per_class": raw_cls.tolist()},
        "cal": {"mean": cm, "se": cse, "ci95": cci, "n": n_classes, "per_class": cal_cls.tolist()},
    }
    if true_letters is not None:
        rsm, rsse, rsci = bootstrap_ci(raw_cls_strat)
        csm, csse, csci = bootstrap_ci(cal_cls_strat)
        out["raw_letter_stratified"] = {"mean": rsm, "se": rsse, "ci95": rsci, "n": n_classes}
        out["cal_letter_stratified"] = {"mean": csm, "se": csse, "ci95": csci, "n": n_classes}
    return out


def score_2way_diff(diff, is_c0):
    """Exact tie-aware 2-way accuracy: >0 favors c0, <0 favors c1, exact 0.0 gives 0.5 credit!
    Used identically in JSON aggregation AND per-clip CSVs!
    """
    diff = np.asarray(diff, dtype=np.float64)
    is_c0 = np.asarray(is_c0, dtype=bool)
    hits = np.where(diff > 1e-12, is_c0.astype(np.float64), np.where(diff < -1e-12, (~is_c0).astype(np.float64), 0.5))
    return hits


# ---------------------------------------------------------------------------
# LLM INJECTOR (Qwen2.5-7B-Instruct & Llama-3.1-8B-Instruct)
# ---------------------------------------------------------------------------

LLM_CONFIGS = {
    "qwen25_7b": {
        "repo": "Qwen/Qwen2.5-7B-Instruct",
        "cache_dir": str(BASE / "beans_bridge" / "icl_alignment" / "_hf_cache" / "hub"),
        "local_only": True,
        "max_scan_layer": 16,  # embed_tokens + L0..L14
        "use_chat_template": False,
    },
    "llama31_8b": {
        "repo": "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "cache_dir": str(BASE / "beans_bridge" / "fix_dec23" / "_tmp_llama_cache"),
        "local_only": False,
        "max_scan_layer": 16,  # embed_tokens + L0..L14
        "use_chat_template": True,
    },
}


def resolve_letter_token_ids(tok, letters):
    ids_bare = [tok.encode(ch, add_special_tokens=False) for ch in letters]
    ids_sp = [tok.encode(" " + ch, add_special_tokens=False) for ch in letters]
    bare = [x[0] for x in ids_bare] if all(len(x) == 1 for x in ids_bare) else None
    sp = [x[0] for x in ids_sp] if all(len(x) == 1 for x in ids_sp) else None
    return bare, sp


class LLMInjector:
    def __init__(self, model, tok, placeholder="something", use_chat_template=False):
        self.model = model
        self.tok = tok
        self.placeholder = placeholder
        self.use_chat_template = use_chat_template
        self.E_layer = model.get_input_embeddings()
        self.E_cpu = self.E_layer.weight.detach().float().cpu().numpy()
        self.n_layers = len(model.model.layers)
        self.dim = self.E_cpu.shape[1]

        if self.use_chat_template:
            raw_pref = tok.apply_chat_template(
                [{"role": "user", "content": "You hear a single sound:"}],
                tokenize=False,
                add_generation_prompt=False,
            )
            idx_end = raw_pref.rfind("You hear a single sound:")
            self.prefix_text = raw_pref[: idx_end + len("You hear a single sound:")]
            self.add_special = False
        else:
            self.prefix_text = "You hear a single sound:"
            self.add_special = True

        bare10, sp10 = resolve_letter_token_ids(tok, LETTERS_10)
        test_prompt = self.build_10way_prompt([f"sound {i}" for i in range(10)])
        inp_ids = torch.tensor([tok.encode(test_prompt, add_special_tokens=self.add_special)], device="cuda")
        with torch.no_grad():
            logits = model(input_ids=inp_ids).logits[0, -1].float().cpu().numpy()
        s_bare = float(np.max(logits[bare10])) if bare10 else -1e9
        s_sp = float(np.max(logits[sp10])) if sp10 else -1e9
        if s_bare >= s_sp and bare10 is not None:
            self.letter10_ids = bare10
            self.letter2_ids = bare10[:2]
            self.letter_mode = "bare"
        else:
            self.letter10_ids = sp10
            self.letter2_ids = sp10[:2]
            self.letter_mode = "space"
        print(
            f"  [LLM] dim={self.dim}, n_layers={self.n_layers}, chat={self.use_chat_template}, "
            f"letter_mode={self.letter_mode} (bare={s_bare:.2f}, sp={s_sp:.2f})",
            flush=True,
        )

    def _find_pos(self, prompt_text):
        assert prompt_text.startswith(self.prefix_text), f"Prefix mismatch: {prompt_text[:80]!r}"
        p_ids = self.tok.encode(self.prefix_text, add_special_tokens=self.add_special)
        full_ids = self.tok.encode(prompt_text, add_special_tokens=self.add_special)
        pos = len(p_ids)
        dec = self.tok.decode([full_ids[pos]]).strip().lower()
        assert self.placeholder in dec, f"Placeholder mismatch at pos={pos}: decoded={dec!r}"
        return full_ids, pos

    def build_10way_prompt(self, option_names):
        lines = [f"You hear a single sound: {self.placeholder}.", "Which of the following 10 sounds is this?"]
        for ch, name in zip(LETTERS_10, option_names):
            lines.append(f"{ch}. {name}")
        if self.use_chat_template:
            lines.append("Reply with only the single letter (A-J).")
            return self.tok.apply_chat_template(
                [{"role": "user", "content": "\n".join(lines)}],
                tokenize=False,
                add_generation_prompt=True,
            )
        lines.append("Answer with only the letter:\n")
        return "\n".join(lines)

    def build_2way_prompt(self, name_a, name_b):
        if self.use_chat_template:
            body = (
                f"You hear a single sound: {self.placeholder}.\n"
                f"Which of these 2 sounds is this?\n"
                f"A. {name_a}\n"
                f"B. {name_b}\n"
                f"Reply with only the single letter (A or B)."
            )
            return self.tok.apply_chat_template(
                [{"role": "user", "content": body}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return (
            f"You hear a single sound: {self.placeholder}.\n"
            f"Which of these 2 sounds is this?\n"
            f"A. {name_a}\n"
            f"B. {name_b}\n"
            f"Answer with only the letter:\n"
        )

    @torch.no_grad()
    def extract_prompt_ctx_reps(self, names, max_layer_count):
        """Returns (max_layer_count, len(names), dim) float32 array: [embed_tokens, L0, ..., L_{max-2}]."""
        reps = np.zeros((max_layer_count, len(names), self.dim), dtype=np.float32)
        for ci, name in enumerate(names):
            c_ids = self.tok.encode(" " + name, add_special_tokens=False)
            reps[0, ci] = self.E_cpu[c_ids].mean(axis=0)
            ids = torch.tensor([self.tok.encode(f"{self.prefix_text} {name}", add_special_tokens=self.add_special)], device="cuda")
            out = self.model(input_ids=ids, output_hidden_states=True)
            for l_idx in range(max_layer_count - 1):
                reps[l_idx + 1, ci] = out.hidden_states[l_idx + 1][0, -1, :].float().cpu().numpy()
        return reps

    @torch.no_grad()
    def verify_hook_parity(self):
        prompt = self.build_10way_prompt(["dog", "cat", "rain", "wind", "pig", "cow", "frog", "hen", "crow", "sheep"])
        prompt_real = prompt.replace(f": {self.placeholder}.", ": dog.")
        ids = self.tok.encode(prompt_real, add_special_tokens=self.add_special)
        pos = len(self.tok.encode(self.prefix_text, add_special_tokens=self.add_special))
        inp_t = torch.tensor([ids], device="cuda")
        out_ref = self.model(input_ids=inp_t, output_hidden_states=True)
        logits_ref = out_ref.logits[0, -1].float()

        embs = self.E_layer(inp_t).clone()
        out_emb = self.model(inputs_embeds=embs)
        diffs = {"embed_tokens": float((out_emb.logits[0, -1].float() - logits_ref).abs().max().item())}
        for l_idx in [0, 7, 14]:
            h_self = out_ref.hidden_states[l_idx + 1][:, pos, :].clone()
            def _hook(module, args, output, _pos=pos, _h=h_self):
                if isinstance(output, tuple):
                    hs = output[0].clone()
                    hs[:, _pos, :] = _h
                    return (hs,) + output[1:]
                hs = output.clone()
                hs[:, _pos, :] = _h
                return hs
            handle = self.model.model.layers[l_idx].register_forward_hook(_hook)
            try:
                out_h = self.model(input_ids=inp_t)
            finally:
                handle.remove()
            diffs[f"L{l_idx}"] = float((out_h.logits[0, -1].float() - logits_ref).abs().max().item())
        print(f"  [Parity] max abs logit diff: {diffs}", flush=True)
        assert max(diffs.values()) < 1e-4, f"Parity check failed: {diffs}"
        return diffs

    @torch.no_grad()
    def score_batch_single_prompt(self, prompt_text, inject_vecs, layer_idx, letter_ids, batch_size=64):
        full_ids, pos = self._find_pos(prompt_text)
        N = len(inject_vecs) if inject_vecs is not None else 1
        out_logits = np.zeros((N, len(letter_ids)), dtype=np.float64)
        base_ids = torch.tensor(full_ids, device="cuda", dtype=torch.long)

        if inject_vecs is None or layer_idx is None:
            logits = self.model(input_ids=base_ids[None]).logits[0, -1, letter_ids].float().cpu().numpy()
            out_logits[:] = logits[None, :]
            return out_logits

        vecs_t = torch.from_numpy(np.asarray(inject_vecs, dtype=np.float32)).to(device="cuda", dtype=self.model.dtype)
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            bs = end - start
            b_ids = base_ids[None, :].expand(bs, -1)
            b_vecs = vecs_t[start:end]
            if layer_idx == -1:
                embs = self.E_layer(b_ids).clone()
                embs[:, pos, :] = b_vecs
                logits = self.model(inputs_embeds=embs).logits[:, -1, letter_ids]
            else:
                def _hook(module, args, output, _pos=pos, _v=b_vecs):
                    if isinstance(output, tuple):
                        hs = output[0].clone()
                        hs[:, _pos, :] = _v
                        return (hs,) + output[1:]
                    hs = output.clone()
                    hs[:, _pos, :] = _v
                    return hs
                handle = self.model.model.layers[layer_idx].register_forward_hook(_hook)
                try:
                    logits = self.model(input_ids=b_ids).logits[:, -1, letter_ids]
                finally:
                    handle.remove()
            out_logits[start:end] = logits.float().cpu().numpy()
        return out_logits

    def score_10way(self, prompt_text, inject_vecs, layer_idx, batch_size=64):
        return self.score_batch_single_prompt(prompt_text, inject_vecs, layer_idx, self.letter10_ids, batch_size=batch_size)

    def eval_2way_pair(self, name0, name1, inject_vecs, layer_idx, batch_size=64):
        p_ab = self.build_2way_prompt(name0, name1)
        p_ba = self.build_2way_prompt(name1, name0)
        null_ab = self.score_batch_single_prompt(p_ab, None, None, self.letter2_ids)[0]
        null_ba = self.score_batch_single_prompt(p_ba, None, None, self.letter2_ids)[0]
        null_bal = 0.5 * ((null_ab[0] - null_ab[1]) + (null_ba[1] - null_ba[0]))

        if layer_idx is None:
            N = len(inject_vecs)
            diff_ab = np.full(N, float(null_ab[0] - null_ab[1]), dtype=np.float64)
            diff_ba = np.full(N, float(null_ba[1] - null_ba[0]), dtype=np.float64)
        else:
            l_ab = self.score_batch_single_prompt(p_ab, inject_vecs, layer_idx, self.letter2_ids, batch_size=batch_size)
            l_ba = self.score_batch_single_prompt(p_ba, inject_vecs, layer_idx, self.letter2_ids, batch_size=batch_size)
            diff_ab = l_ab[:, 0] - l_ab[:, 1]
            diff_ba = l_ba[:, 1] - l_ba[:, 0]

        raw_bal = 0.5 * (diff_ab + diff_ba)
        cal_bal = raw_bal - null_bal
        return {
            "diff_ab": diff_ab,
            "diff_ba": diff_ba,
            "raw_bal": raw_bal,
            "cal_bal": cal_bal,
            "null_bal": float(null_bal),
        }


# ---------------------------------------------------------------------------
# 873 CLEAN CONCEPTS LOADER & STRICT LEXICAL+COSINE PER-GROUP FILTER
# ---------------------------------------------------------------------------

def load_873_clean_dasheng_and_qwen():
    """Load the exact 873 clean non-ESC-50 synthetic concepts (163 Job 1 + 710 Job 6).
    Returns: names_873, domains_873, X_da_873 (873, 768), Y_qwen_873 (873, 16, 3584).
    """
    m873 = json.loads((BASE / "beans_bridge" / "overnight_dec23" / "job6_scale_1000" / "concepts_scaled_manifest.json").read_text())
    entries = m873["concepts"]
    names_873 = [e["concept"] for e in entries]
    domains_873 = [e["domain"] for e in entries]
    assert len(names_873) == 873

    f300 = np.load(BASE / "beans_bridge" / "concept_scaling_tta" / "audioldm2_300concepts_feats.npz", allow_pickle=True)
    q300 = np.load(BASE / "beans_bridge" / "concept_scaling_tta" / "qwen_300concepts_reps.npz", allow_pickle=True)
    fn = np.load(BASE / "beans_bridge" / "overnight_dec23" / "job6_scale_1000" / "new_concepts_audioldm2_feats.npz", allow_pickle=True)
    qn = np.load(BASE / "beans_bridge" / "overnight_dec23" / "job6_scale_1000" / "new_candidates_qwen_reps.npz", allow_pickle=True)

    c300 = [str(c) for c in f300["concepts"]]
    X300_da = l2_norm(np.array([f300["dasheng"][f300["concept_id"] == i].mean(axis=0) for i in range(300)], dtype=np.float64))
    Y300_q = np.asarray(q300["prompt_ctx"], dtype=np.float64)[:16].transpose(1, 0, 2)  # (300, 16, 3584)

    cn = [str(c) for c in fn["concepts"]]
    Xn_da = l2_norm(np.asarray(fn["dasheng_proto"], dtype=np.float64))
    Yn_q = np.asarray(qn["prompt_ctx"], dtype=np.float64)  # (928, 16, 3584)
    assert [str(c) for c in qn["concepts"]] == cn

    map300 = {c: i for i, c in enumerate(c300)}
    mapn = {c: i for i, c in enumerate(cn)}

    X_list, Y_list = [], []
    for name, dom in zip(names_873, domains_873):
        if dom == "job1_clean":
            i = map300[name]
            X_list.append(X300_da[i])
            Y_list.append(Y300_q[i])
        else:
            i = mapn[name]
            X_list.append(Xn_da[i])
            Y_list.append(Yn_q[i])
    return names_873, domains_873, np.stack(X_list, axis=0), np.stack(Y_list, axis=0)


def tokenize_stems(s):
    toks = re.findall(r"[a-z]+", s.lower())
    stop = {"and", "or", "the", "of", "on", "in", "a", "an", "sound", "playing", "hitting", "striking", "with", "etc"}
    stems = set()
    for t in toks:
        if t in stop or len(t) <= 2:
            continue
        stems.add(t)
        if len(t) >= 5 and t.endswith("ing"):
            stems.add(t[:-3])
        if len(t) >= 4 and t.endswith("s"):
            stems.add(t[:-1])
    return stems


def filter_873_for_group(names_873, Y_qwen_873, group_raw_labels, group_prompt_names, Y_qwen_group, extra_syn_map=None, cos_thresh=0.3335):
    """Filter the 873 synthetic concepts against one 10-way group's 10 classes using:
      1. Automatic stem overlap + conservative extra synonyms
      2. Qwen2.5-7B Emb & L8 centered semantic cosine <= cos_thresh (0.3335, identical to Job 1/2/6!)
    Uses ZERO real audio and ZERO test labels beyond the group's 10 text class names!
    """
    extra_syn_map = extra_syn_map or {}
    group_stems = set()
    extra_pats = []
    for raw, pn in zip(group_raw_labels, group_prompt_names):
        group_stems |= tokenize_stems(pn)
        group_stems |= tokenize_stems(raw.replace("_", " "))
        for pat in extra_syn_map.get(raw, []):
            extra_pats.append(pat.lower())

    lex_keep = []
    lex_drop = []
    for idx, cname in enumerate(names_873):
        clow = cname.lower()
        ov = tokenize_stems(cname) & group_stems
        syn_hit = [p for p in extra_pats if p in clow]
        if ov or syn_hit:
            lex_drop.append(idx)
        else:
            lex_keep.append(idx)

    # Centered cosine at Emb (li=0) and L8 (li=9) using mean of lex_keep synthetic concepts ONLY
    mu_e = Y_qwen_873[lex_keep, 0, :].mean(axis=0)
    mu_8 = Y_qwen_873[lex_keep, 9, :].mean(axis=0)
    ce = (l2_norm(Y_qwen_873[lex_keep, 0, :] - mu_e) @ l2_norm(Y_qwen_group[:, 0, :] - mu_e).T).max(axis=1)
    c8 = (l2_norm(Y_qwen_873[lex_keep, 9, :] - mu_8) @ l2_norm(Y_qwen_group[:, 9, :] - mu_8).T).max(axis=1)
    mcos = np.maximum(ce, c8)

    final_keep = [lex_keep[i] for i in range(len(lex_keep)) if mcos[i] <= cos_thresh]
    cos_drop = [lex_keep[i] for i in range(len(lex_keep)) if mcos[i] > cos_thresh]
    return {
        "n_start": len(names_873),
        "n_lex_dropped": len(lex_drop),
        "n_cos_dropped": len(cos_drop),
        "n_kept": len(final_keep),
        "kept_idx": final_keep,
    }
