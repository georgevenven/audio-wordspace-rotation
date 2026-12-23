"""Shared ESC-50 / BEANS-Next data loaders, exact 40/10 splits, closed-form maps, and metrics.

Matches beans_bridge/icl_alignment/experiment_core.py splits 100% identically so results
compare directly side-by-side without touching any existing sealed files.
"""
import json
import os
from pathlib import Path

import numpy as np

BASE_DIR = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
FEATS_PATH = BASE_DIR / "esc" / "feats.npz"
OUT_DIR = BASE_DIR / "beans_bridge" / "tta_alignment"

SEMANTIC_BRIDGE_NAMES = [
    "sheep",
    "thunderstorm",
    "rooster",
    "laughing",
    "helicopter",
    "church bells",
    "frog",
    "pouring water",
    "siren",
    "chainsaw",
]

# Official ESC-50 5 macro-categories (exact target // 10 mapping from Piczak 2015):
#   0..9   -> 0: Animals
#   10..19 -> 1: Natural soundscapes & water
#   20..29 -> 2: Human non-speech
#   30..39 -> 3: Interior/domestic
#   40..49 -> 4: Exterior/urban
MACRO_CATEGORIES = [
    "Animals",
    "Natural soundscapes and water",
    "Human non-speech",
    "Interior and domestic",
    "Exterior and urban",
]

# Official ESC-50 Animals (0..9) + Human non-speech (20..29) -> Living creature = 1
LIVING_MACRO_IDS = {0, 2}

# 6 natural prompt templates crafted from the class name alone (ZERO ESC-50 audio!)
PROMPT_TEMPLATES = [
    "clear audio recording of {cls}",
    "sound of {cls}",
    "{cls} sound effect",
    "realistic field recording of {cls}",
    "close-up sound of {cls}",
    "ambient audio of {cls}",
]

# Bonus Bioacoustics Stress Test: 4 broad wildlife taxa (6 natural prompts each)
BIO_TAXA = ["bird", "frog", "insect", "mammal"]
BIO_PROMPTS = {
    "bird": [
        "wild bird singing",
        "wild bird singing in the forest",
        "clear recording of wild bird singing",
        "wild bird chirping and singing outdoors",
        "field recording of wild bird singing",
        "close-up sound of wild bird singing",
    ],
    "frog": [
        "frog croaking at night",
        "wild frog croaking at night near water",
        "clear recording of frog croaking at night",
        "amphibian frog calling and croaking at night",
        "field recording of frog croaking at night",
        "close-up sound of frog croaking at night",
    ],
    "insect": [
        "insects and crickets chirping",
        "insects and crickets chirping at night",
        "clear recording of insects and crickets chirping",
        "wild insects buzzing and crickets chirping outdoors",
        "field recording of insects and crickets chirping",
        "close-up sound of insects and crickets chirping",
    ],
    "mammal": [
        "mammal animal calling",
        "wild mammal animal calling in nature",
        "clear recording of mammal animal calling",
        "wild mammal vocalizing and calling outdoors",
        "field recording of mammal animal calling",
        "close-up sound of mammal animal calling",
    ],
}

# ESC-50 animal subset mapped cleanly to the same 4 broad wildlife taxa for cross-check
ESC50_BIO_CLASS_TO_TAXON = {
    "chirping birds": 0, "crow": 0, "rooster": 0, "hen": 0,
    "frog": 1,
    "insects": 2, "crickets": 2,
    "dog": 3, "cat": 3, "cow": 3, "pig": 3, "sheep": 3,
}


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".partial.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def l2_norm(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def load_esc50_features():
    """Load real ESC-50 Dasheng (768d) and SongMAE (1536d) embeddings (mean over 50 steps, L2-norm)."""
    z = np.load(FEATS_PATH, allow_pickle=True)
    dash = l2_norm(z["dasheng"].astype(np.float64).mean(axis=1))
    song = l2_norm(z["songmae"].astype(np.float64).mean(axis=1))
    y = z["target"].astype(np.int64)
    fold = z["fold"].astype(np.int64)
    classes = [str(c).replace("_", " ") for c in z["classes"]]
    macro_y = y // 10
    living_y = np.isin(macro_y, list(LIVING_MACRO_IDS)).astype(np.int64)
    assert dash.shape == (2000, 768)
    assert song.shape == (2000, 1536)
    assert len(classes) == 50
    return dict(
        dasheng=dash,
        songmae=song,
        y=y,
        fold=fold,
        classes=classes,
        macro_y=macro_y,
        living_y=living_y,
    )


def make_splits(y, classes):
    """Exact 5 random 40/10 CV splits + 6th Semantic-Bridge split matching icl_alignment/experiment_core.py."""
    n_classes = len(classes)
    rng_cv = np.random.default_rng(20261223)
    perm = rng_cv.permutation(n_classes)

    splits = []
    for s in range(5):
        unseen_cls = sorted(int(c) for c in perm[s * 10 : (s + 1) * 10])
        seen_cls = sorted(c for c in range(n_classes) if c not in unseen_cls)
        splits.append(
            dict(
                split_id=f"split_{s}",
                split_seed=s,
                is_random_cv=True,
                seen_classes=seen_cls,
                unseen_classes=unseen_cls,
            )
        )

    bridge_unseen = sorted(classes.index(name) for name in SEMANTIC_BRIDGE_NAMES)
    bridge_seen = sorted(c for c in range(n_classes) if c not in bridge_unseen)
    splits.append(
        dict(
            split_id="semantic_bridge",
            split_seed=5,
            is_random_cv=False,
            seen_classes=bridge_seen,
            unseen_classes=bridge_unseen,
        )
    )

    for sp in splits:
        seed = 10000 + sp["split_seed"] * 97
        rng = np.random.default_rng(seed)

        # Match icl_alignment's exact per-class permutation so heldout_seen_idx is 100% identical!
        # Also keep the remaining 30 clips per seen class as disjoint real_fit_train_idx for Task 4.
        heldout_seen_idx = []
        real_fit_train_idx = []
        for c in sp["seen_classes"]:
            c_idx = np.flatnonzero(y == c)
            c_perm = rng.permutation(c_idx)
            heldout_seen_idx.append(c_perm[10:20])
            real_fit_train_idx.append(np.concatenate([c_perm[:10], c_perm[20:]]))
        sp["heldout_seen_idx"] = np.concatenate(heldout_seen_idx)
        sp["real_fit_train_idx"] = np.concatenate(real_fit_train_idx)
        assert len(sp["heldout_seen_idx"]) == 400
        assert len(sp["real_fit_train_idx"]) == 1200
        assert set(sp["heldout_seen_idx"]).isdisjoint(set(sp["real_fit_train_idx"]))

        # Consume exact same RNG steps for demos_by_n as experiment_core.py for exact unseen_idx parity
        for N in [0, 40, 200, 400]:
            k = N // 40
            if k > 0:
                _ = rng.permutation(40 * k)

        unseen_all = np.flatnonzero(np.isin(y, sp["unseen_classes"]))
        sp["unseen_idx"] = rng.permutation(unseen_all)
        assert len(sp["unseen_idx"]) == 400

        for c in sp["unseen_classes"]:
            _ = rng.permutation(np.flatnonzero(y == c))
        _ = rng.permutation(200)

        sp["all_seen_idx"] = np.flatnonzero(np.isin(y, sp["seen_classes"]))
        assert len(sp["all_seen_idx"]) == 1600

        # Strict derangement of the 40 seen class IDs for synth_shuffled control
        seen_arr = np.array(sp["seen_classes"], dtype=np.int64)
        while True:
            shuf = rng.permutation(seen_arr)
            if not np.any(shuf == seen_arr):
                break
        sp["shuffled_class_map"] = {int(orig): int(fake) for orig, fake in zip(seen_arr, shuf)}
        sp["unseen_mcq_order"] = [int(c) for c in rng.permutation(sp["unseen_classes"])]

        assert set(sp["seen_classes"]).isdisjoint(set(sp["unseen_classes"]))
        assert set(sp["all_seen_idx"]).isdisjoint(set(sp["unseen_idx"]))

    return splits


# ---------------------------------------------------------------------------
# Closed-Form Linear Alignment Maps (ZERO gradient training)
# ---------------------------------------------------------------------------


def fit_procrustes(X_train, Y_train):
    """Centered orthogonal Procrustes with optimal isotropic scale: X (N, dx) -> Y (N, dy)."""
    X_train = np.asarray(X_train, dtype=np.float64)
    Y_train = np.asarray(Y_train, dtype=np.float64)
    mu_x = X_train.mean(axis=0)
    mu_y = Y_train.mean(axis=0)
    Xc = X_train - mu_x
    Yc = Y_train - mu_y
    u, s, vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    scale = float(np.sum(s) / max(np.sum(Xc**2), 1e-12))
    W = (u @ vt) * scale
    return dict(mu_x=mu_x, mu_y=mu_y, W=W)


def solve_ridge(X_train, Y_train, lam):
    """Closed-form Ridge regression with intercept using dual/primal formulation."""
    X_train = np.asarray(X_train, dtype=np.float64)
    Y_train = np.asarray(Y_train, dtype=np.float64)
    mu_x = X_train.mean(axis=0)
    mu_y = Y_train.mean(axis=0)
    Xc = X_train - mu_x
    Yc = Y_train - mu_y
    n, d = Xc.shape
    if n <= d:
        K = Xc @ Xc.T
        K[np.diag_indices(n)] += lam
        alpha = np.linalg.solve(K, Yc)
        W = Xc.T @ alpha
    else:
        A = Xc.T @ Xc
        A[np.diag_indices(d)] += lam
        W = np.linalg.solve(A, Xc.T @ Yc)
    return dict(mu_x=mu_x, mu_y=mu_y, W=W)


def fit_ridge_loco_cv_prototypes(
    X_proto_40,
    Y_target_40,
    lambdas=(1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 100.0),
):
    """Select Ridge lambda by strict Leave-One-Seen-Class-Out (40-fold) CV on the 40 seen prototypes ONLY.
    ZERO peeking at unseen classes!
    Uses centered cosine similarity (centered on the 39 training targets' mean) to rank the held-out
    class among the 40 seen classes, selecting lambda maximizing LOCO top-1 + 0.1 * LOCO margin.
    """
    X = np.asarray(X_proto_40, dtype=np.float64)
    Y = np.asarray(Y_target_40, dtype=np.float64)
    N = len(X)
    assert N == len(Y)

    # Exact orthonormal basis for the 40 target vectors -> exact + 100x faster CV
    _, s_y, vt_y = np.linalg.svd(Y, full_matrices=False)
    r = int(np.sum(s_y > 1e-10 * s_y[0]))
    Q_y = vt_y[:r].T
    Y_proj = Y @ Q_y  # (N, r)

    best_lam = lambdas[0]
    best_score = -1e9
    cv_details = {}

    for lam in lambdas:
        hits = []
        margins = []
        cos_true = []
        for i in range(N):
            tr = np.arange(N) != i
            m = solve_ridge(X[tr], Y_proj[tr], lam)
            pred_c = l2_norm((X[i : i + 1] - m["mu_x"]) @ m["W"])[0]
            cand_c = l2_norm(Y_proj - m["mu_y"][None, :])
            sims = cand_c @ pred_c
            t_sim = float(sims[i])
            o_sim = float((sims.sum() - t_sim) / (N - 1))
            hits.append(float(int(np.argmax(sims)) == i))
            margins.append(t_sim - o_sim)
            cos_true.append(t_sim)
        acc = float(np.mean(hits))
        marg = float(np.mean(margins))
        ct = float(np.mean(cos_true))
        # Primary objective: centered cosine margin on held-out class + accuracy tie-breaker
        # (smooth & well-behaved with 40 prototypes)
        score = marg + 0.05 * acc
        cv_details[str(lam)] = dict(loco_40way_acc=acc, loco_margin=marg, loco_true_cos=ct)
        if score > best_score:
            best_score = score
            best_lam = lam

    final_map = solve_ridge(X, Y, best_lam)
    final_map["best_lambda"] = float(best_lam)
    final_map["cv_details"] = cv_details
    return final_map


def apply_map_scaled(X, fitted_map, target_norm=None, center_only=False):
    """Apply fitted linear map X -> Y_hat and optionally rescale each vector to exact target_norm."""
    X = np.asarray(X, dtype=np.float64)
    if center_only:
        Y_hat = (X - fitted_map["mu_x"]) @ fitted_map["W"]
    else:
        Y_hat = (X - fitted_map["mu_x"]) @ fitted_map["W"] + fitted_map["mu_y"]
    if target_norm is not None:
        norms = np.linalg.norm(Y_hat, axis=-1, keepdims=True)
        Y_hat = Y_hat * (float(target_norm) / np.maximum(norms, 1e-12))
    return Y_hat


def eval_kway_scores(score_matrix, true_local_idx):
    """Evaluate K-way classification metrics from an (M, K) higher-is-better score matrix."""
    M, K = score_matrix.shape
    order = np.argsort(-score_matrix, axis=1)
    top1 = float(np.mean(order[:, 0] == true_local_idx))
    top3 = float(np.mean(np.any(order[:, : min(3, K)] == true_local_idx[:, None], axis=1)))
    ranks = np.array([int(np.flatnonzero(order[i] == true_local_idx[i])[0]) + 1 for i in range(M)])
    mean_rank = float(np.mean(ranks))

    true_s = score_matrix[np.arange(M), true_local_idx]
    other_s = (score_matrix.sum(axis=1) - true_s) / max(K - 1, 1)
    margin = float(np.mean(true_s - other_s))

    centered = score_matrix - score_matrix.mean(axis=0, keepdims=True)
    cal_top1 = float(np.mean(np.argmax(centered, axis=1) == true_local_idx))

    preds = order[:, 0]
    counts = np.bincount(preds, minlength=K)
    max_pred_share = float(counts.max() / M)

    # Exact per-class recall macro average
    recalls = []
    for k in range(K):
        mask = true_local_idx == k
        if np.any(mask):
            recalls.append(float(np.mean(preds[mask] == k)))
    macro_acc = float(np.mean(recalls)) if recalls else top1

    return dict(
        top1=top1,
        macro_acc=macro_acc,
        top3=top3,
        mean_rank=mean_rank,
        margin=margin,
        cal_top1=cal_top1,
        max_pred_share=max_pred_share,
        n_queries=int(M),
        n_classes=int(K),
    )


def eval_binary_scores(yes_minus_no, true_binary):
    """Evaluate binary classification from log P(Yes) - log P(No) scores."""
    scores = np.asarray(yes_minus_no, dtype=np.float64)
    y = np.asarray(true_binary, dtype=np.int64)
    preds = (scores > 0.0).astype(np.int64)
    acc = float(np.mean(preds == y))

    pos = y == 1
    neg = y == 0
    tpr = float(np.mean(preds[pos] == 1)) if np.any(pos) else 0.0
    tnr = float(np.mean(preds[neg] == 0)) if np.any(neg) else 0.0
    bal_acc = 0.5 * (tpr + tnr)

    # Prior-calibrated (median/mean-centered) balanced accuracy
    cal_preds = (scores > np.median(scores)).astype(np.int64)
    cal_tpr = float(np.mean(cal_preds[pos] == 1)) if np.any(pos) else 0.0
    cal_tnr = float(np.mean(cal_preds[neg] == 0)) if np.any(neg) else 0.0
    cal_bal_acc = 0.5 * (cal_tpr + cal_tnr)

    # Exact ROC-AUC via rank statistic (zero extra deps)
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos > 0 and n_neg > 0:
        from scipy.stats import rankdata
        r = rankdata(scores)
        auc = float((r[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
    else:
        auc = 0.5

    return dict(
        acc=acc,
        bal_acc=bal_acc,
        cal_bal_acc=cal_bal_acc,
        roc_auc=auc,
        tpr=tpr,
        tnr=tnr,
        pos_rate=float(np.mean(y)),
        pred_yes_rate=float(np.mean(preds)),
        n_queries=int(len(y)),
    )


def bootstrap_ci(correct_bools, n_boot=2000, seed=42):
    arr = np.asarray(correct_bools, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
