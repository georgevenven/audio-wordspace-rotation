"""Phase 2: All-29-Layer CPU Nearest-Word Lookup + Strictly Seen-Class-Only Layer Selection
+ 100-Shuffle Null Investigation (Dasheng primary, SongMAE secondary, 5 canonical 40/10 splits).
Strict n=50 class-level statistics (SE, 10,000-resample bootstrap 95% CI, paired Wilcoxon & permutation p-values).
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats

BASE_DIR = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT_DIR = BASE_DIR / "beans_bridge" / "zero_example_align"
FEATS_PATH = BASE_DIR / "esc" / "feats.npz"
REPS_PATH = OUT_DIR / "all_layers_class_reps.npz"

LAMBDAS = [0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]


def l2_norm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def load_esc50_encoder(encoder="dasheng"):
    z = np.load(FEATS_PATH, allow_pickle=True)
    raw = z[encoder].astype(np.float64).mean(axis=1)
    X = l2_norm(raw)
    y = z["target"].astype(np.int64)
    classes = [str(c).replace("_", " ") for c in z["classes"]]
    assert X.shape[0] == 2000 and len(classes) == 50
    return X, y, classes


def make_5_splits(y):
    """5 canonical rotating stratified 40/10 splits: unseen(s) = {c : c % 5 == s}.
    Inside each split's 40 seen classes, define 4 deterministic stratified inner folds
    (10 held-out seen classes per fold, 2 from each of the 5 coarse ESC-50 categories).
    """
    splits = []
    for s in range(5):
        unseen = [c for c in range(50) if c % 5 == s]
        seen = [c for c in range(50) if c % 5 != s]
        # Each coarse category is [10*g, ..., 10*g + 9], having 8 seen classes (ordered)
        # Partition each coarse category's 8 seen classes into 4 inner folds of 2 classes each:
        # inner fold f gets local positions (f, f+4) within each coarse category -> 2*5 = 10 classes/fold
        inner_folds = [[] for _ in range(4)]
        for g in range(5):
            cat_seen = [c for c in seen if 10 * g <= c < 10 * (g + 1)]
            assert len(cat_seen) == 8
            for f in range(4):
                inner_folds[f].append(cat_seen[f])
                inner_folds[f].append(cat_seen[f + 4])
        for f in range(4):
            inner_folds[f] = sorted(inner_folds[f])
            assert len(inner_folds[f]) == 10
        assert sorted(sum(inner_folds, [])) == seen

        seen_idx = np.flatnonzero(np.isin(y, seen))
        unseen_idx = np.flatnonzero(np.isin(y, unseen))
        assert len(seen_idx) == 1600 and len(unseen_idx) == 400

        splits.append(
            dict(
                split_id=s,
                seen_classes=seen,
                unseen_classes=unseen,
                seen_idx=seen_idx,
                unseen_idx=unseen_idx,
                inner_folds=inner_folds,
            )
        )
    return splits


def class_level_stats(acc50, n_boot=10000, seed=42):
    """Strict n=50 class-level statistics."""
    a = np.asarray(acc50, dtype=np.float64)
    assert a.shape == (50,)
    mean = float(np.mean(a))
    sd = float(np.std(a, ddof=1))
    se = float(sd / np.sqrt(50))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, 50, size=(n_boot, 50))
    boot_means = a[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return dict(
        mean=mean,
        sd=sd,
        se=se,
        ci95=[float(ci_lo), float(ci_hi)],
        acc50=[float(x) for x in a],
    )


def paired_class_tests(acc50_a, acc50_b, n_perm=10000, seed=123):
    """Two-sided paired Wilcoxon signed-rank & exact-sign-flip permutation p-value on n=50 classes."""
    a = np.asarray(acc50_a, dtype=np.float64)
    b = np.asarray(acc50_b, dtype=np.float64)
    diff = a - b
    mean_diff = float(np.mean(diff))
    se_diff = float(np.std(diff, ddof=1) / np.sqrt(50))
    if np.allclose(diff, 0.0):
        return dict(mean_diff=0.0, se_diff=0.0, wilcoxon_p=1.0, perm_p=1.0)
    try:
        w_res = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        wilcox_p = float(w_res.pvalue)
    except Exception:
        wilcox_p = 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, 50))
    perm_means = (signs * diff[None, :]).mean(axis=1)
    perm_p = float((np.sum(np.abs(perm_means) >= abs(mean_diff) - 1e-12) + 1) / (n_perm + 1))
    return dict(
        mean_diff=mean_diff,
        se_diff=se_diff,
        wilcoxon_p=wilcox_p,
        perm_p=perm_p,
    )


class CachedLinearFold:
    """Precomputes SVD of centered X_train for ultra-fast exact Ridge & Procrustes across layers/lambdas."""

    def __init__(self, X_tr, y_tr, X_val, y_val, val_classes):
        self.mu_x = X_tr.mean(axis=0)
        self.Xc = X_tr - self.mu_x
        self.Xc_val = X_val - self.mu_x
        self.y_tr = y_tr
        self.y_val = y_val
        self.val_classes = np.array(val_classes, dtype=np.int64)
        c2l = {int(c): i for i, c in enumerate(val_classes)}
        self.true_local = np.array([c2l[int(c)] for c in y_val], dtype=np.int64)

        # Thin SVD of Xc: Xc = U diag(s) Vt
        U, s, Vt = np.linalg.svd(self.Xc, full_matrices=False)
        self.U = U  # (N_tr, r)
        self.s = s  # (r,)
        self.Vt = Vt  # (r, d)
        self.Xc_norm2 = float(np.sum(self.Xc ** 2))
        self.Xv_V = self.Xc_val @ Vt.T  # (N_val, r)

        # Precompute ridge projection matrices on validation: M_val[lam] = Xv_V * (s / (s^2 + lam))
        self.M_val = {lam: self.Xv_V * (s / (s ** 2 + lam))[None, :] for lam in LAMBDAS}

    def ridge_val_preds_centered(self, Y_tr, lam):
        mu_y = Y_tr.mean(axis=0)
        Yc = Y_tr - mu_y
        Ut_Yc = self.U.T @ Yc  # (r, D)
        Y_hat_c = self.M_val[lam] @ Ut_Yc  # (N_val, D)
        return mu_y, Y_hat_c

    def procrustes_val_preds_centered(self, Y_tr):
        mu_y = Y_tr.mean(axis=0)
        Yc = Y_tr - mu_y
        # Xc.T @ Yc = Vt.T @ (s[:, None] * (U.T @ Yc))
        # Exact Procrustes SVD on (d, D) can be done in rank-<=40 subspace of Yc!
        # Wait: let's do exact SVD of cross = Xc.T @ Yc via QR/SVD of Yc for exactness & speed.
        # Since Yc has rank <= 40 (at most 40 unique class vectors), let Qy be orthonormal basis of Yc^T.
        # Actually, cross = Xc.T @ Yc has shape (d, D); let's project Yc into its exact column/row span.
        # Wait: Yc is (N_tr, D) with at most 40 unique rows -> row space has dim <= 40!
        Ut_Yc = self.U.T @ Yc  # (r, D)
        # M_cross = Vt.T @ (s[:, None] * Ut_Yc) = Xc.T @ Yc
        # Since Vt has orthonormal rows, SVD(Xc.T @ Yc) has same singular values & V as SVD(diag(s) @ Ut_Yc)!
        # Let S_mat = s[:, None] * Ut_Yc  (shape r x D)
        # If S_mat = A diag(sig) Bt, then Xc.T @ Yc = (Vt.T @ A) diag(sig) Bt
        # And W = (Vt.T @ A @ Bt) * scale, so Xc_val @ W = (Xc_val @ Vt.T) @ (A @ Bt) * scale = Xv_V @ A @ Bt * scale!
        S_mat = self.s[:, None] * Ut_Yc  # (r, k)
        A, sig, Bt = np.linalg.svd(S_mat, full_matrices=False)
        rk = int(np.sum(sig > 1e-9 * sig[0])) if len(sig) > 0 and sig[0] > 0 else 0
        if rk == 0:
            return mu_y, np.zeros((self.Xc_val.shape[0], Y_tr.shape[1]), dtype=np.float64)
        scale = float(np.sum(sig[:rk]) / max(self.Xc_norm2, 1e-12))
        Y_hat_c = (self.Xv_V @ A[:, :rk]) @ Bt[:rk, :] * scale
        return mu_y, Y_hat_c


def score_10way_metrics(scores, true_local, val_classes, y_val):
    """Compute clip-level and per-class accuracy + hubness diagnostics."""
    M, C = scores.shape
    assert C == 10
    order = np.argsort(-scores, axis=1)
    preds = order[:, 0]
    hits1 = (preds == true_local).astype(np.float64)
    hits3 = np.any(order[:, :3] == true_local[:, None], axis=1).astype(np.float64)
    ranks = np.array([int(np.flatnonzero(order[i] == true_local[i])[0]) + 1 for i in range(M)], dtype=np.float64)

    per_class_acc = {}
    for li, c in enumerate(val_classes):
        mask = true_local == li
        per_class_acc[int(c)] = float(np.mean(hits1[mask]))

    counts = np.bincount(preds, minlength=C)
    probs = counts / M
    nz = probs[probs > 0]
    entropy = float(-np.sum(nz * np.log2(nz)))
    unique_pred = int(np.sum(counts > 0))
    max_share = float(counts.max() / M)

    true_s = scores[np.arange(M), true_local]
    other_s = (scores.sum(axis=1) - true_s) / (C - 1)
    margin = float(np.mean(true_s - other_s))

    return dict(
        top1=float(np.mean(hits1)),
        top3=float(np.mean(hits3)),
        mean_rank=float(np.mean(ranks)),
        margin=margin,
        per_class_acc=per_class_acc,
        unique_pred=unique_pred,
        max_pred_share=max_share,
        pred_entropy=entropy,
        mean_true_cos=float(np.mean(true_s)),
        mean_other_cos=float(np.mean(other_s)),
    )


def verify_svd_ridge_and_procrustes(X, y, tv_unit, sp):
    """Exactness check against brute-force Ridge and Procrustes."""
    X_tr, y_tr = X[sp["seen_idx"]], y[sp["seen_idx"]]
    X_te, y_te = X[sp["unseen_idx"]], y[sp["unseen_idx"]]
    Y_tr = tv_unit[y_tr]

    # Brute force Ridge
    lam = 10.0
    mu_x = X_tr.mean(axis=0)
    mu_y = Y_tr.mean(axis=0)
    Xc = X_tr - mu_x
    Yc = Y_tr - mu_y
    A = Xc.T @ Xc + lam * np.eye(Xc.shape[1])
    W_bf = np.linalg.solve(A, Xc.T @ Yc)
    pred_bf = (X_te - mu_x) @ W_bf

    fold = CachedLinearFold(X_tr, y_tr, X_te, y_te, sp["unseen_classes"])
    _, pred_fast = fold.ridge_val_preds_centered(Y_tr, lam)
    diff_r = float(np.max(np.abs(pred_bf - pred_fast)))
    assert diff_r < 1e-10, f"SVD Ridge mismatch: {diff_r}"

    # Brute force unique minimum-norm (rank-r) Procrustes
    u, s, vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    rk_bf = int(np.sum(s > 1e-9 * s[0]))
    scale = float(np.sum(s[:rk_bf]) / np.sum(Xc ** 2))
    W_p = (u[:, :rk_bf] @ vt[:rk_bf, :]) * scale
    pred_p_bf = (X_te - mu_x) @ W_p

    # Project Y_tr into exact orthonormal basis of all 50 class vectors (rank <= 50)
    _, sy, vty = np.linalg.svd(tv_unit, full_matrices=False)
    r = int(np.sum(sy > 1e-12 * sy[0]))
    Qy = vty[:r].T  # (D, r)
    _, pred_p_proj = fold.procrustes_val_preds_centered(Y_tr @ Qy)
    pred_p_fast = pred_p_proj @ Qy.T
    diff_p = float(np.max(np.abs(pred_p_bf - pred_p_fast)))
    assert diff_p < 1e-10, f"SVD Procrustes mismatch: {diff_p}"
    print(f"[verify] SVD Ridge max_diff={diff_r:.2e}, SVD Procrustes max_diff={diff_p:.2e}", flush=True)


def evaluate_encoder_29_layers(enc_name, X, y, splits, reps_29, layer_names):
    """Run all 29 layers x 5 splits for Procrustes and Ridge (with strictly seen-only inner 4-fold CV)."""
    t0 = time.time()
    n_layers = reps_29.shape[0]
    assert n_layers == 29

    # Precompute CachedLinearFold objects for all 5 outer splits and all 5*4=20 inner folds!
    outer_folds = []
    inner_folds_all = []  # [s][f]
    for sp in splits:
        outer_folds.append(
            CachedLinearFold(
                X[sp["seen_idx"]], y[sp["seen_idx"]],
                X[sp["unseen_idx"]], y[sp["unseen_idx"]],
                sp["unseen_classes"],
            )
        )
        sp_inner = []
        for f in range(4):
            val_cls = sp["inner_folds"][f]
            tr_cls = [c for c in sp["seen_classes"] if c not in val_cls]
            tr_idx = np.flatnonzero(np.isin(y, tr_cls))
            val_idx = np.flatnonzero(np.isin(y, val_cls))
            sp_inner.append(CachedLinearFold(X[tr_idx], y[tr_idx], X[val_idx], y[val_idx], val_cls))
        inner_folds_all.append(sp_inner)

    print(f"[{enc_name}] Precomputed 5 outer + 20 inner SVDs in {time.time()-t0:.1f}s", flush=True)

    # Storage per layer
    layer_results = {}
    # Also store per-split inner CV scores so we can pick BOTH global L* and per-split L*(s)
    inner_cv_ridge_by_split_layer = np.zeros((5, n_layers), dtype=np.float64)
    inner_cv_proc_by_split_layer = np.zeros((5, n_layers), dtype=np.float64)
    best_lam_by_split_layer = np.zeros((5, n_layers), dtype=np.float64)

    for li in range(n_layers):
        lname = layer_names[li]
        tv_raw = reps_29[li].astype(np.float64)  # (50, 3584)
        tv_unit = l2_norm(tv_raw)

        # Exact orthonormal basis of all 50 unit class vectors (rank <= 50 -> exact 100x speedup)
        _, sy, vty = np.linalg.svd(tv_unit, full_matrices=False)
        rk = int(np.sum(sy > 1e-12 * sy[0]))
        Qy = vty[:rk].T  # (D, rk)
        tv_proj = tv_unit @ Qy  # (50, rk)

        # Accumulators across 5 splits for n=50 class vectors
        proc_cen_acc50 = np.zeros(50, dtype=np.float64)
        proc_raw_acc50 = np.zeros(50, dtype=np.float64)
        ridge_cen_acc50 = np.zeros(50, dtype=np.float64)
        ridge_raw_acc50 = np.zeros(50, dtype=np.float64)

        proc_top3_splits, proc_rank_splits = [], []
        ridge_top3_splits, ridge_rank_splits = [], []
        proc_raw_top3_splits, ridge_raw_top3_splits = [], []
        ridge_uniq_splits, proc_uniq_splits = [], []

        for s, sp in enumerate(splits):
            # 1) Inner 4-fold SEEN-class CV for Ridge lambda selection & seen-only layer scoring
            lam_scores = {lam: [] for lam in LAMBDAS}
            proc_inner_scores = []

            for f in range(4):
                ifold = inner_folds_all[s][f]
                Y_tr_p = tv_proj[ifold.y_tr]
                cand_p = tv_proj[ifold.val_classes]

                # Procrustes on inner fold
                mu_yp, Yh_p = ifold.procrustes_val_preds_centered(Y_tr_p)
                scores_p = l2_norm(Yh_p) @ l2_norm(cand_p - mu_yp[None, :]).T
                proc_inner_scores.append(float(np.mean(np.argmax(scores_p, axis=1) == ifold.true_local)))

                # Ridge for each lambda on inner fold
                for lam in LAMBDAS:
                    mu_yr, Yh_r = ifold.ridge_val_preds_centered(Y_tr_p, lam)
                    scores_r = l2_norm(Yh_r) @ l2_norm(cand_p - mu_yr[None, :]).T
                    lam_scores[lam].append(float(np.mean(np.argmax(scores_r, axis=1) == ifold.true_local)))

            mean_lam_cv = {lam: float(np.mean(lam_scores[lam])) for lam in LAMBDAS}
            best_lam = max(LAMBDAS, key=lambda l: mean_lam_cv[l])
            best_lam_by_split_layer[s, li] = best_lam
            inner_cv_ridge_by_split_layer[s, li] = mean_lam_cv[best_lam]
            inner_cv_proc_by_split_layer[s, li] = float(np.mean(proc_inner_scores))

            # 2) Outer evaluation on the 10 UNSEEN classes (fit on all 40 seen classes)
            ofold = outer_folds[s]
            Y_tr_p = tv_proj[ofold.y_tr]
            cand_p = tv_proj[ofold.val_classes]

            # Procrustes
            mu_yp, Yh_p = ofold.procrustes_val_preds_centered(Y_tr_p)
            sc_p_cen = l2_norm(Yh_p) @ l2_norm(cand_p - mu_yp[None, :]).T
            sc_p_raw = l2_norm(Yh_p + mu_yp[None, :]) @ l2_norm(cand_p).T
            m_p_cen = score_10way_metrics(sc_p_cen, ofold.true_local, ofold.val_classes, ofold.y_val)
            m_p_raw = score_10way_metrics(sc_p_raw, ofold.true_local, ofold.val_classes, ofold.y_val)
            for c, acc in m_p_cen["per_class_acc"].items():
                proc_cen_acc50[c] = acc
            for c, acc in m_p_raw["per_class_acc"].items():
                proc_raw_acc50[c] = acc
            proc_top3_splits.append(m_p_cen["top3"])
            proc_rank_splits.append(m_p_cen["mean_rank"])
            proc_raw_top3_splits.append(m_p_raw["top3"])
            proc_uniq_splits.append(m_p_cen["unique_pred"])

            # Ridge (with strictly seen-CV-selected best_lam)
            mu_yr, Yh_r = ofold.ridge_val_preds_centered(Y_tr_p, best_lam)
            sc_r_cen = l2_norm(Yh_r) @ l2_norm(cand_p - mu_yr[None, :]).T
            sc_r_raw = l2_norm(Yh_r + mu_yr[None, :]) @ l2_norm(cand_p).T
            m_r_cen = score_10way_metrics(sc_r_cen, ofold.true_local, ofold.val_classes, ofold.y_val)
            m_r_raw = score_10way_metrics(sc_r_raw, ofold.true_local, ofold.val_classes, ofold.y_val)
            for c, acc in m_r_cen["per_class_acc"].items():
                ridge_cen_acc50[c] = acc
            for c, acc in m_r_raw["per_class_acc"].items():
                ridge_raw_acc50[c] = acc
            ridge_top3_splits.append(m_r_cen["top3"])
            ridge_rank_splits.append(m_r_cen["mean_rank"])
            ridge_raw_top3_splits.append(m_r_raw["top3"])
            ridge_uniq_splits.append(m_r_cen["unique_pred"])

        # Compute layer target norms & pairwise cosine stats for diagnostics
        norms = np.linalg.norm(tv_raw, axis=1)
        cos_mat = tv_unit @ tv_unit.T
        off_diag = cos_mat[~np.eye(50, dtype=bool)]

        layer_results[lname] = dict(
            layer_idx=li,
            target_norm_mean=float(np.mean(norms)),
            target_norm_sd=float(np.std(norms, ddof=1)),
            target_mean_offdiag_cos=float(np.mean(off_diag)),
            ridge=dict(
                inner_seen_cv_mean=float(np.mean(inner_cv_ridge_by_split_layer[:, li])),
                inner_seen_cv_by_split=[float(x) for x in inner_cv_ridge_by_split_layer[:, li]],
                best_lam_by_split=[float(x) for x in best_lam_by_split_layer[:, li]],
                unseen_centered=class_level_stats(ridge_cen_acc50, seed=100 + li),
                unseen_raw=class_level_stats(ridge_raw_acc50, seed=200 + li),
                unseen_top3=float(np.mean(ridge_top3_splits)),
                unseen_mean_rank=float(np.mean(ridge_rank_splits)),
                unseen_raw_top3=float(np.mean(ridge_raw_top3_splits)),
                unseen_unique_pred=float(np.mean(ridge_uniq_splits)),
            ),
            procrustes=dict(
                inner_seen_cv_mean=float(np.mean(inner_cv_proc_by_split_layer[:, li])),
                inner_seen_cv_by_split=[float(x) for x in inner_cv_proc_by_split_layer[:, li]],
                unseen_centered=class_level_stats(proc_cen_acc50, seed=300 + li),
                unseen_raw=class_level_stats(proc_raw_acc50, seed=400 + li),
                unseen_top3=float(np.mean(proc_top3_splits)),
                unseen_mean_rank=float(np.mean(proc_rank_splits)),
                unseen_raw_top3=float(np.mean(proc_raw_top3_splits)),
                unseen_unique_pred=float(np.mean(proc_uniq_splits)),
            ),
        )

    # Strictly seen-class-only layer selection (over hidden layers L0..L27, i.e., indices 1..28; and also overall 0..28)
    hidden_indices = list(range(1, n_layers))
    # Global seen-selected hidden layer L*
    mean_inner_ridge = inner_cv_ridge_by_split_layer.mean(axis=0)
    mean_inner_proc = inner_cv_proc_by_split_layer.mean(axis=0)

    Lstar_ridge_idx = int(max(hidden_indices, key=lambda i: mean_inner_ridge[i]))
    Lstar_proc_idx = int(max(hidden_indices, key=lambda i: mean_inner_proc[i]))
    Lstar_ridge_per_split = [int(max(hidden_indices, key=lambda i: inner_cv_ridge_by_split_layer[s, i])) for s in range(5)]
    Lstar_proc_per_split = [int(max(hidden_indices, key=lambda i: inner_cv_proc_by_split_layer[s, i])) for s in range(5)]

    # Compute exact per-split seen-selected nested-CV accuracy (each split uses its own L*(s)!)
    nested_ridge_acc50 = np.zeros(50, dtype=np.float64)
    nested_proc_acc50 = np.zeros(50, dtype=np.float64)
    for s, sp in enumerate(splits):
        ln_r = layer_names[Lstar_ridge_per_split[s]]
        ln_p = layer_names[Lstar_proc_per_split[s]]
        for c in sp["unseen_classes"]:
            nested_ridge_acc50[c] = layer_results[ln_r]["ridge"]["unseen_centered"]["acc50"][c]
            nested_proc_acc50[c] = layer_results[ln_p]["procrustes"]["unseen_centered"]["acc50"][c]

    selection = dict(
        ridge_global_Lstar_idx=Lstar_ridge_idx,
        ridge_global_Lstar_name=layer_names[Lstar_ridge_idx],
        ridge_per_split_Lstar_names=[layer_names[i] for i in Lstar_ridge_per_split],
        ridge_per_split_nested_unseen=class_level_stats(nested_ridge_acc50, seed=501),
        procrustes_global_Lstar_idx=Lstar_proc_idx,
        procrustes_global_Lstar_name=layer_names[Lstar_proc_idx],
        procrustes_per_split_Lstar_names=[layer_names[i] for i in Lstar_proc_per_split],
        procrustes_per_split_nested_unseen=class_level_stats(nested_proc_acc50, seed=502),
    )

    print(
        f"[{enc_name}] Finished 29 layers in {time.time()-t0:.1f}s | "
        f"Ridge seen-selected L*={selection['ridge_global_Lstar_name']} "
        f"(per-split={selection['ridge_per_split_Lstar_names']}) | "
        f"Proc seen-selected L*={selection['procrustes_global_Lstar_name']} "
        f"(per-split={selection['procrustes_per_split_Lstar_names']})",
        flush=True,
    )
    return layer_results, selection, outer_folds, best_lam_by_split_layer


def run_100_shuffle_null(enc_name, splits, outer_folds, reps_29, layer_names, target_layer_indices, best_lam_by_split_layer, n_shuffles=100):
    """Run 100 random seen-label permutations (BOTH unrestricted AND strict derangements)
    on embed_tokens, L14, and seen-selected L* for Procrustes and Ridge, with hubness &
    anti-correlation diagnostics explaining why a single shuffle can land at 5-6%.
    """
    t0 = time.time()
    out = {}
    unique_indices = []
    for idx in target_layer_indices:
        if idx not in unique_indices:
            unique_indices.append(idx)

    for li in unique_indices:
        lname = layer_names[li]
        tv_unit = l2_norm(reps_29[li].astype(np.float64))
        _, sy, vty = np.linalg.svd(tv_unit, full_matrices=False)
        rk = int(np.sum(sy > 1e-12 * sy[0]))
        Qy = vty[:rk].T
        tv_proj = tv_unit @ Qy

        out[lname] = {}
        for perm_mode in ["unrestricted", "derangement"]:
            rng = np.random.default_rng(77700 + li * 10 + (0 if perm_mode == "unrestricted" else 1))

            ridge_shuf_means = np.zeros(n_shuffles, dtype=np.float64)
            proc_shuf_means = np.zeros(n_shuffles, dtype=np.float64)
            ridge_raw_shuf_means = np.zeros(n_shuffles, dtype=np.float64)
            proc_raw_shuf_means = np.zeros(n_shuffles, dtype=np.float64)

            # Per-shuffle class-level 50-vectors for paired tests (average across 100 shuffles -> expected null per class)
            ridge_shuf_acc50_all = np.zeros((n_shuffles, 50), dtype=np.float64)
            proc_shuf_acc50_all = np.zeros((n_shuffles, 50), dtype=np.float64)

            # Diagnostics
            ridge_uniq, proc_uniq = [], []
            ridge_maxshare, proc_maxshare = [], []
            ridge_true_cos, ridge_other_cos = [], []
            proc_true_cos, proc_other_cos = [], []
            ridge_split_accs, proc_split_accs = [], []

            for k in range(n_shuffles):
                for s, sp in enumerate(splits):
                    ofold = outer_folds[s]
                    seen_arr = np.array(sp["seen_classes"], dtype=np.int64)
                    if perm_mode == "unrestricted":
                        shuf = rng.permutation(seen_arr)
                    else:
                        while True:
                            shuf = rng.permutation(seen_arr)
                            if not np.any(shuf == seen_arr):
                                break
                    cmap = {int(o): int(f) for o, f in zip(seen_arr, shuf)}
                    y_tr_shuf = np.array([cmap[int(c)] for c in ofold.y_tr], dtype=np.int64)
                    Y_tr_p = tv_proj[y_tr_shuf]
                    cand_p = tv_proj[ofold.val_classes]

                    # Ridge (using the real split's seen-CV lambda, AND let's note that fixed lambda is standard for null)
                    lam = float(best_lam_by_split_layer[s, li])
                    mu_yr, Yh_r = ofold.ridge_val_preds_centered(Y_tr_p, lam)
                    sc_r_cen = l2_norm(Yh_r) @ l2_norm(cand_p - mu_yr[None, :]).T
                    sc_r_raw = l2_norm(Yh_r + mu_yr[None, :]) @ l2_norm(cand_p).T
                    mr = score_10way_metrics(sc_r_cen, ofold.true_local, ofold.val_classes, ofold.y_val)
                    mr_raw = score_10way_metrics(sc_r_raw, ofold.true_local, ofold.val_classes, ofold.y_val)
                    for c, acc in mr["per_class_acc"].items():
                        ridge_shuf_acc50_all[k, c] = acc
                    ridge_uniq.append(mr["unique_pred"])
                    ridge_maxshare.append(mr["max_pred_share"])
                    ridge_true_cos.append(mr["mean_true_cos"])
                    ridge_other_cos.append(mr["mean_other_cos"])
                    ridge_split_accs.append(mr["top1"])

                    # Procrustes
                    mu_yp, Yh_p = ofold.procrustes_val_preds_centered(Y_tr_p)
                    sc_p_cen = l2_norm(Yh_p) @ l2_norm(cand_p - mu_yp[None, :]).T
                    sc_p_raw = l2_norm(Yh_p + mu_yp[None, :]) @ l2_norm(cand_p).T
                    mp = score_10way_metrics(sc_p_cen, ofold.true_local, ofold.val_classes, ofold.y_val)
                    mp_raw = score_10way_metrics(sc_p_raw, ofold.true_local, ofold.val_classes, ofold.y_val)
                    for c, acc in mp["per_class_acc"].items():
                        proc_shuf_acc50_all[k, c] = acc
                    proc_uniq.append(mp["unique_pred"])
                    proc_maxshare.append(mp["max_pred_share"])
                    proc_true_cos.append(mp["mean_true_cos"])
                    proc_other_cos.append(mp["mean_other_cos"])
                    proc_split_accs.append(mp["top1"])

                    ridge_raw_shuf_means[k] += mr_raw["top1"] / 5.0
                    proc_raw_shuf_means[k] += mp_raw["top1"] / 5.0

                ridge_shuf_means[k] = float(np.mean(ridge_shuf_acc50_all[k]))
                proc_shuf_means[k] = float(np.mean(proc_shuf_acc50_all[k]))

            def summarize_shuf(vals, raw_vals, acc50_all, uniq, maxsh, tcos, ocos, sp_accs):
                p2_5, p97_5 = np.percentile(vals, [2.5, 97.5])
                return dict(
                    n_shuffles=n_shuffles,
                    mean=float(np.mean(vals)),
                    sd=float(np.std(vals, ddof=1)),
                    min=float(np.min(vals)),
                    max=float(np.max(vals)),
                    ci95_interval=[float(p2_5), float(p97_5)],
                    frac_below_0_07=float(np.mean(vals < 0.07)),
                    frac_below_0_08=float(np.mean(vals < 0.08)),
                    single_split_sd=float(np.std(sp_accs, ddof=1)),
                    single_split_min=float(np.min(sp_accs)),
                    single_split_max=float(np.max(sp_accs)),
                    raw_uncentered_mean=float(np.mean(raw_vals)),
                    raw_uncentered_sd=float(np.std(raw_vals, ddof=1)),
                    mean_unique_pred_of_10=float(np.mean(uniq)),
                    mean_max_pred_share=float(np.mean(maxsh)),
                    mean_true_cos=float(np.mean(tcos)),
                    mean_other_cos=float(np.mean(ocos)),
                    mean_margin=float(np.mean(np.array(tcos) - np.array(ocos))),
                    mean_per_class_null_acc50=[float(x) for x in acc50_all.mean(axis=0)],
                    first_shuffle_acc50=[float(x) for x in acc50_all[0]],
                )

            out[lname][perm_mode] = dict(
                ridge=summarize_shuf(
                    ridge_shuf_means, ridge_raw_shuf_means, ridge_shuf_acc50_all,
                    ridge_uniq, ridge_maxshare, ridge_true_cos, ridge_other_cos, ridge_split_accs,
                ),
                procrustes=summarize_shuf(
                    proc_shuf_means, proc_raw_shuf_means, proc_shuf_acc50_all,
                    proc_uniq, proc_maxshare, proc_true_cos, proc_other_cos, proc_split_accs,
                ),
            )

    print(f"[{enc_name}] Finished 100-shuffle null analysis in {time.time()-t0:.1f}s", flush=True)
    return out


def main():
    t0 = time.time()
    reps_npz = np.load(REPS_PATH, allow_pickle=True)
    layer_names = [str(x) for x in reps_npz["layer_names"]]
    prompt_ctx = reps_npz["prompt_ctx"]  # (29, 50, 3584)
    standalone = reps_npz["standalone"]  # (29, 50, 3584)

    X_da, y, classes = load_esc50_encoder("dasheng")
    X_sm, y_sm, _ = load_esc50_encoder("songmae")
    assert np.array_equal(y, y_sm)
    splits = make_5_splits(y)

    # Exactness verification
    verify_svd_ridge_and_procrustes(X_da, y, l2_norm(prompt_ctx[15].astype(np.float64)), splits[0])

    all_out = dict(
        layer_names=layer_names,
        lambdas=LAMBDAS,
        reps={},
    )

    # Run BOTH prompt_ctx (primary) and standalone (continuity check) for Dasheng & SongMAE!
    for rep_name, reps_29 in [("prompt_ctx", prompt_ctx), ("standalone", standalone)]:
        all_out["reps"][rep_name] = {}
        for enc_name, X in [("dasheng", X_da), ("songmae", X_sm)]:
            layer_res, selection, outer_folds, best_lam = evaluate_encoder_29_layers(
                f"{rep_name}/{enc_name}", X, y, splits, reps_29, layer_names
            )
            # Run 100-shuffle null on embed_tokens (0), L14 (15), and seen-selected L* (ridge & proc)
            null_targets = [0, 15, selection["ridge_global_Lstar_idx"], selection["procrustes_global_Lstar_idx"]]
            null_res = run_100_shuffle_null(
                f"{rep_name}/{enc_name}", splits, outer_folds, reps_29, layer_names, null_targets, best_lam, n_shuffles=100
            )

            # Paired class-level p-values (n=50) vs 100-shuffle expected null & vs embed_tokens
            key_layers = sorted(set(null_targets))
            paired = {}
            for li in key_layers:
                ln = layer_names[li]
                r_acc50 = layer_res[ln]["ridge"]["unseen_centered"]["acc50"]
                p_acc50 = layer_res[ln]["procrustes"]["unseen_centered"]["acc50"]
                r_null50 = null_res[ln]["derangement"]["ridge"]["mean_per_class_null_acc50"]
                p_null50 = null_res[ln]["derangement"]["procrustes"]["mean_per_class_null_acc50"]
                paired[ln] = dict(
                    ridge_vs_null=paired_class_tests(r_acc50, r_null50, seed=1000 + li),
                    procrustes_vs_null=paired_class_tests(p_acc50, p_null50, seed=2000 + li),
                    ridge_vs_procrustes=paired_class_tests(r_acc50, p_acc50, seed=3000 + li),
                )
            # L* vs embed_tokens
            ln_rstar = selection["ridge_global_Lstar_name"]
            ln_pstar = selection["procrustes_global_Lstar_name"]
            paired["Lstar_vs_embed"] = dict(
                ridge=paired_class_tests(
                    layer_res[ln_rstar]["ridge"]["unseen_centered"]["acc50"],
                    layer_res["embed_tokens"]["ridge"]["unseen_centered"]["acc50"],
                    seed=4001,
                ),
                procrustes=paired_class_tests(
                    layer_res[ln_pstar]["procrustes"]["unseen_centered"]["acc50"],
                    layer_res["embed_tokens"]["procrustes"]["unseen_centered"]["acc50"],
                    seed=4002,
                ),
            )

            all_out["reps"][rep_name][enc_name] = dict(
                layers=layer_res,
                selection=selection,
                null_100_shuffles=null_res,
                paired_tests=paired,
            )

    out_path = OUT_DIR / "phase2_cpu_results.json"
    out_path.write_text(json.dumps(all_out, indent=2) + "\n")
    print(f"\n[phase2] Saved {out_path} in {time.time()-t0:.1f}s\n", flush=True)

    # Print full 29-layer summary for prompt_ctx / Dasheng and SongMAE
    for rep_name in ["prompt_ctx", "standalone"]:
        for enc_name in ["dasheng", "songmae"]:
            d = all_out["reps"][rep_name][enc_name]
            sel = d["selection"]
            print(f"\n================ {rep_name.upper()} | {enc_name.upper()} (29 LAYERS, n=50 CLASSES) ================")
            print(f"  Ridge seen-selected L* = {sel['ridge_global_Lstar_name']} (per-split: {sel['ridge_per_split_Lstar_names']})")
            print(f"    -> per-split nested unseen: {sel['ridge_per_split_nested_unseen']['mean']*100:.2f}% ± {sel['ridge_per_split_nested_unseen']['se']*100:.2f}% "
                  f"CI95=[{sel['ridge_per_split_nested_unseen']['ci95'][0]*100:.2f}, {sel['ridge_per_split_nested_unseen']['ci95'][1]*100:.2f}]%")
            print(f"  Proc  seen-selected L* = {sel['procrustes_global_Lstar_name']} (per-split: {sel['procrustes_per_split_Lstar_names']})")
            print(f"    -> per-split nested unseen: {sel['procrustes_per_split_nested_unseen']['mean']*100:.2f}% ± {sel['procrustes_per_split_nested_unseen']['se']*100:.2f}% "
                  f"CI95=[{sel['procrustes_per_split_nested_unseen']['ci95'][0]*100:.2f}, {sel['procrustes_per_split_nested_unseen']['ci95'][1]*100:.2f}]%")
            if rep_name == "prompt_ctx":
                print(f"  {'Layer':12s} | {'R-SeenCV':>8s} | {'R-Unseen (SE)':>15s} | {'R-Raw':>6s} | {'R-T3':>5s} | {'R-Rk':>4s} | {'P-SeenCV':>8s} | {'P-Unseen (SE)':>15s} | {'P-Raw':>6s}")
                for ln in layer_names:
                    lr = d["layers"][ln]
                    rr = lr["ridge"]
                    pp = lr["procrustes"]
                    mark = "*" if ln == sel["ridge_global_Lstar_name"] else " "
                    print(
                        f"  {ln:11s}{mark} | {rr['inner_seen_cv_mean']*100:7.2f}% | "
                        f"{rr['unseen_centered']['mean']*100:6.2f}±{rr['unseen_centered']['se']*100:4.2f}% | "
                        f"{rr['unseen_raw']['mean']*100:5.1f}% | {rr['unseen_top3']*100:4.1f}% | {rr['unseen_mean_rank']:4.2f} | "
                        f"{pp['inner_seen_cv_mean']*100:7.2f}% | "
                        f"{pp['unseen_centered']['mean']*100:6.2f}±{pp['unseen_centered']['se']*100:4.2f}% | "
                        f"{pp['unseen_raw']['mean']*100:5.1f}%"
                    )
            print("  --- 100-Shuffle Null Diagnostics ---")
            for ln, nd in d["null_100_shuffles"].items():
                for mode in ["unrestricted", "derangement"]:
                    for meth in ["ridge", "procrustes"]:
                        s = nd[mode][meth]
                        print(
                            f"    {ln:12s} {mode:12s} {meth:10s}: mean={s['mean']*100:5.2f}% sd={s['sd']*100:4.2f}% "
                            f"[{s['min']*100:4.1f}..{s['max']*100:4.1f}] 95%=[{s['ci95_interval'][0]*100:4.1f},{s['ci95_interval'][1]*100:4.1f}] "
                            f"raw={s['raw_uncentered_mean']*100:5.2f}% uniq={s['mean_unique_pred_of_10']:.2f}/10 "
                            f"maxSh={s['mean_max_pred_share']*100:4.1f}% margin={s['mean_margin']:+.4f}"
                        )


if __name__ == "__main__":
    main()
