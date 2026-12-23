"""Shared utilities for the 4-Stage Concept-Count Scaling & AudioLDM2 Zero-Real-Audio Scaling Experiment.

Matches beans_bridge/zero_example_align canonical 5 rotating stratified 40/10 ESC-50 splits
and statistical conventions (n=50 classes for 10-way/5-way, n=25 same-category pairs for 2-way).
"""
import json
import os
from pathlib import Path

import numpy as np
from scipy import stats

BASE_DIR = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT_DIR = BASE_DIR / "beans_bridge" / "concept_scaling_tta"
FEATS_PATH = BASE_DIR / "esc" / "feats.npz"
ESC_REPS_PATH = BASE_DIR / "beans_bridge" / "zero_example_align" / "all_layers_class_reps.npz"
QWEN_CACHE = BASE_DIR / "beans_bridge" / "icl_alignment" / "_hf_cache"
AUDIOLDM2_CACHE = OUT_DIR / "_audioldm2_cache"

LAMBDAS = [0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
CAT_NAMES = ["Animals", "Natural/Water", "Human non-speech", "Interior/Domestic", "Exterior/Urban"]
READABLE_INDICES = list(range(16))  # embed_tokens (0) .. L14 (15)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".partial.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def l2_norm(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def load_esc50():
    z = np.load(FEATS_PATH, allow_pickle=True)
    X_da = l2_norm(z["dasheng"].astype(np.float64).mean(axis=1))
    X_sm = l2_norm(z["songmae"].astype(np.float64).mean(axis=1))
    y = z["target"].astype(np.int64)
    fold = z["fold"].astype(np.int64)
    files = [str(f) for f in z["files"]]
    classes = [str(c).replace("_", " ") for c in z["classes"]]
    assert X_da.shape == (2000, 768) and X_sm.shape == (2000, 1536) and len(classes) == 50
    return dict(dasheng=X_da, songmae=X_sm), y, fold, files, classes


def load_esc_qwen_reps():
    z = np.load(ESC_REPS_PATH, allow_pickle=True)
    prompt_ctx = z["prompt_ctx"].astype(np.float64)
    standalone = z["standalone"].astype(np.float64)
    layer_names = [str(x) for x in z["layer_names"]]
    assert prompt_ctx.shape == (29, 50, 3584)
    return prompt_ctx, standalone, layer_names


def make_5_splits(y):
    """Canonical 5 rotating stratified 40/10 ESC-50 splits."""
    splits = []
    for s in range(5):
        unseen = [c for c in range(50) if c % 5 == s]
        seen = [c for c in range(50) if c % 5 != s]
        inner_folds = [[] for _ in range(4)]
        for g in range(5):
            cat_seen = [c for c in seen if 10 * g <= c < 10 * (g + 1)]
            assert len(cat_seen) == 8
            for f in range(4):
                inner_folds[f].append(cat_seen[f])
                inner_folds[f].append(cat_seen[f + 4])
        inner_folds = [sorted(f) for f in inner_folds]
        seen_idx = np.flatnonzero(np.isin(y, seen))
        unseen_idx = np.flatnonzero(np.isin(y, unseen))
        pairs = [(10 * g + s, 10 * g + s + 5) for g in range(5)]
        for c1, c2 in pairs:
            assert c1 in unseen and c2 in unseen and (c1 // 10) == (c2 // 10)
        splits.append(
            dict(
                split_id=s,
                seen_classes=seen,
                unseen_classes=unseen,
                seen_idx=seen_idx,
                unseen_idx=unseen_idx,
                inner_folds=inner_folds,
                pairs=pairs,
            )
        )
    return splits


def unit_stats(vec, n_boot=10000, seed=42):
    a = np.asarray(vec, dtype=np.float64)
    n = len(a)
    mean = float(np.mean(a))
    sd = float(np.std(a, ddof=1)) if n > 1 else 0.0
    se = float(sd / np.sqrt(n)) if n > 1 else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    ci_lo, ci_hi = np.percentile(a[idx].mean(axis=1), [2.5, 97.5])
    return dict(n=n, mean=mean, sd=sd, se=se, ci95=[float(ci_lo), float(ci_hi)])


def wilcoxon_vs_const(vec, const_val):
    diff = np.asarray(vec, dtype=np.float64) - float(const_val)
    if np.all(np.abs(diff) < 1e-12):
        return 1.0
    res = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    return float(res.pvalue)


def paired_wilcoxon(a, b):
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if np.all(np.abs(diff) < 1e-12):
        return 1.0
    res = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    return float(res.pvalue)


def decompose_10way_scores(scores_2000, y, splits, catsum_mode="sum"):
    """Compute per-class (n=50) and per-pair (n=25) metrics from (2000, 10) scores."""
    acc10_cls = np.zeros(50, dtype=np.float64)
    cat5_pred_cls = np.zeros(50, dtype=np.float64)
    cat5_sum_cls = np.zeros(50, dtype=np.float64)
    acc2_cls = np.zeros(50, dtype=np.float64)
    acc2_pair = np.zeros(25, dtype=np.float64)
    top3_list, rank_list = [], []

    for s, sp in enumerate(splits):
        unseen = sp["unseen_classes"]
        idx = sp["unseen_idx"]
        sc = scores_2000[idx]
        y_s = y[idx]
        c2l = {int(c): i for i, c in enumerate(unseen)}
        true_l = np.array([c2l[int(c)] for c in y_s], dtype=np.int64)
        true_cat = y_s // 10

        order = np.argsort(-sc, axis=1)
        pred_l = order[:, 0]
        pred_c = np.array([unseen[i] for i in pred_l], dtype=np.int64)
        pred_cat = pred_c // 10

        hits10 = (pred_l == true_l).astype(np.float64)
        hits_top3 = np.any(order[:, :3] == true_l[:, None], axis=1).astype(np.float64)
        ranks = np.array([int(np.flatnonzero(order[i] == true_l[i])[0]) + 1 for i in range(len(idx))], dtype=np.float64)
        top3_list.append(float(np.mean(hits_top3)))
        rank_list.append(float(np.mean(ranks)))

        hits_cat_pred = (pred_cat == true_cat).astype(np.float64)
        if catsum_mode == "softmax":
            z = sc - sc.max(axis=1, keepdims=True)
            probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
            cat_scores = probs.reshape(-1, 5, 2).sum(axis=2)
        else:
            cat_scores = sc.reshape(-1, 5, 2).sum(axis=2)
        hits_cat_sum = (np.argmax(cat_scores, axis=1) == true_cat).astype(np.float64)

        twin_l = true_l ^ 1
        margin2 = sc[np.arange(len(idx)), true_l] - sc[np.arange(len(idx)), twin_l]
        hits2 = np.where(margin2 > 0, 1.0, np.where(margin2 < 0, 0.0, 0.5))

        for li, c in enumerate(unseen):
            m = true_l == li
            acc10_cls[c] = float(np.mean(hits10[m]))
            cat5_pred_cls[c] = float(np.mean(hits_cat_pred[m]))
            cat5_sum_cls[c] = float(np.mean(hits_cat_sum[m]))
            acc2_cls[c] = float(np.mean(hits2[m]))

        for g in range(5):
            pid = s * 5 + g
            m = true_cat == g
            acc2_pair[pid] = float(np.mean(hits2[m]))

    return dict(
        acc10_cls=acc10_cls,
        cat5_pred_cls=cat5_pred_cls,
        cat5_sum_cls=cat5_sum_cls,
        acc2_cls=acc2_cls,
        acc2_pair=acc2_pair,
        top3_10way=float(np.mean(top3_list)),
        mean_rank_10way=float(np.mean(rank_list)),
    )


def summarize_decomp(dec):
    s10 = unit_stats(dec["acc10_cls"], seed=11)
    s5p = unit_stats(dec["cat5_pred_cls"], seed=22)
    s5s = unit_stats(dec["cat5_sum_cls"], seed=33)
    s2p = unit_stats(dec["acc2_pair"], seed=44)
    s2c = unit_stats(dec["acc2_cls"], seed=55)
    s2p["p_vs_50"] = wilcoxon_vs_const(dec["acc2_pair"], 0.5)
    s10["p_vs_10"] = wilcoxon_vs_const(dec["acc10_cls"], 0.1)
    s5p["p_vs_20"] = wilcoxon_vs_const(dec["cat5_pred_cls"], 0.2)
    return dict(
        top1_10way=s10,
        top3_10way=dec["top3_10way"],
        mean_rank_10way=dec["mean_rank_10way"],
        cat5_from_pred=s5p,
        cat5_from_catsum=s5s,
        way2_n25=s2p,
        way2_n50=s2c,
    )


def fit_ridge_svd(X_tr, Y_tr, lam):
    """Exact centered Ridge using SVD (fast for both n <= d and n > d)."""
    mu_x = X_tr.mean(axis=0)
    mu_y = Y_tr.mean(axis=0)
    Xc = X_tr - mu_x
    Yc = Y_tr - mu_y
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    coeff = s / (s ** 2 + lam)
    W = Vt.T @ (coeff[:, None] * (U.T @ Yc))
    return mu_x, mu_y, W


def fit_procrustes_svd(X_tr, Y_tr):
    """Exact centered orthogonal Procrustes with optimal isotropic scale."""
    mu_x = X_tr.mean(axis=0)
    mu_y = Y_tr.mean(axis=0)
    Xc = X_tr - mu_x
    Yc = Y_tr - mu_y
    u, s, vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    rk = int(np.sum(s > 1e-9 * s[0])) if len(s) > 0 and s[0] > 0 else 0
    if rk == 0:
        return mu_x, mu_y, np.zeros((X_tr.shape[1], Y_tr.shape[1]), dtype=np.float64)
    scale = float(np.sum(s[:rk]) / max(np.sum(Xc ** 2), 1e-12))
    W = (u[:, :rk] @ vt[:rk, :]) * scale
    return mu_x, mu_y, W
