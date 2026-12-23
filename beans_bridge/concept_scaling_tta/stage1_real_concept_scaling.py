"""Stage 1 (CPU ONLY): Real-Audio Concept-Count Scaling (M = 10, 20, 40 Seen Classes, Total Clips HELD FIXED = 400!)
Plus M = 40 x 40 = 1,600 clips full-data reference and unstratified sensitivity check for M = 10, 20.

Evaluates BOTH Dasheng (768d) and SongMAE (1536d), BOTH Ridge (inner CV lambda strictly inside M sampled seen classes)
and Procrustes, across ALL 5 canonical rotating 40/10 splits and 25 random subsets per split (= 125 fits per M), on:
  - Per-split nested readable layer (Emb..L14, chosen strictly inside the M sampled seen classes)
  - Fixed L8 (Dasheng) / L10 (SongMAE)
  - embed_tokens
Reports 10-way unseen Top-1, 5-way coarse category, and 2-way within-pair accuracy with both subset SD and
class-level n=50 / pair-level n=25 SE, 95% bootstrap CIs, and paired Wilcoxon p-values.
"""
import time
from pathlib import Path

import numpy as np

from common_scaling import (
    LAMBDAS,
    OUT_DIR,
    READABLE_INDICES,
    decompose_10way_scores,
    l2_norm,
    load_esc50,
    load_esc_qwen_reps,
    make_5_splits,
    paired_wilcoxon,
    save_json,
    unit_stats,
    wilcoxon_vs_const,
)


class FastLinearFold:
    """SVD-cached linear fold for ultra-fast multi-layer, multi-lambda Ridge & Procrustes."""

    def __init__(self, X_tr, y_tr, X_val, y_val, val_classes):
        self.mu_x = X_tr.mean(axis=0)
        self.Xc = X_tr - self.mu_x
        self.Xc_val = X_val - self.mu_x
        self.y_tr = y_tr
        self.y_val = y_val
        self.val_classes = np.array(val_classes, dtype=np.int64)
        c2l = {int(c): i for i, c in enumerate(val_classes)}
        self.true_local = np.array([c2l[int(c)] for c in y_val], dtype=np.int64)

        U, s, Vt = np.linalg.svd(self.Xc, full_matrices=False)
        self.U = U
        self.s = s
        self.Vt = Vt
        self.Xc_norm2 = float(np.sum(self.Xc ** 2))
        self.Xv_V = self.Xc_val @ Vt.T
        self.M_val = {lam: self.Xv_V * (s / (s ** 2 + lam))[None, :] for lam in LAMBDAS}

    def ridge_val_preds_c(self, Y_tr, lam):
        mu_y = Y_tr.mean(axis=0)
        Yc = Y_tr - mu_y
        return mu_y, self.M_val[lam] @ (self.U.T @ Yc)

    def proc_val_preds_c(self, Y_tr):
        mu_y = Y_tr.mean(axis=0)
        Yc = Y_tr - mu_y
        S_mat = self.s[:, None] * (self.U.T @ Yc)
        A, sig, Bt = np.linalg.svd(S_mat, full_matrices=False)
        rk = int(np.sum(sig > 1e-9 * sig[0])) if len(sig) > 0 and sig[0] > 0 else 0
        if rk == 0:
            return mu_y, np.zeros((self.Xc_val.shape[0], Y_tr.shape[1]), dtype=np.float64)
        scale = float(np.sum(sig[:rk]) / max(self.Xc_norm2, 1e-12))
        return mu_y, (self.Xv_V @ A[:, :rk]) @ Bt[:rk, :] * scale


def make_inner_class_folds(sampled_classes, stratified_mode, rng):
    """Partition M sampled seen classes into clean inner CV folds strictly inside the M classes:
      - M=40: 4 folds of 10 classes (2/cat, matching step1_cpu_nested_and_decomp.py)
      - M=20: 4 folds of 5 classes (1/cat if stratified)
      - M=10: 5 folds of 2 classes (2 distinct categories/fold if stratified)
    """
    M = len(sampled_classes)
    if M == 40:
        n_folds = 4
        folds = [[] for _ in range(n_folds)]
        for g in range(5):
            cat_c = sorted(c for c in sampled_classes if 10 * g <= c < 10 * (g + 1))
            for f in range(4):
                folds[f].append(cat_c[f])
                folds[f].append(cat_c[f + 4])
        return [sorted(f) for f in folds]
    elif M == 20:
        n_folds = 4
        if stratified_mode:
            folds = [[] for _ in range(n_folds)]
            for g in range(5):
                cat_c = sorted(c for c in sampled_classes if 10 * g <= c < 10 * (g + 1))
                assert len(cat_c) == 4
                for f in range(4):
                    folds[f].append(cat_c[f])
            return [sorted(f) for f in folds]
        else:
            perm = list(rng.permutation(sampled_classes))
            return [sorted(int(c) for c in perm[f * 5 : (f + 1) * 5]) for f in range(4)]
    elif M == 10:
        n_folds = 5
        if stratified_mode:
            # 2 classes per category: assign each fold 2 classes from 2 distinct categories
            by_cat = [sorted(c for c in sampled_classes if 10 * g <= c < 10 * (g + 1)) for g in range(5)]
            assert all(len(v) == 2 for v in by_cat)
            folds = [[by_cat[f][0], by_cat[(f + 1) % 5][1]] for f in range(5)]
            return [sorted(f) for f in folds]
        else:
            perm = list(rng.permutation(sampled_classes))
            return [sorted(int(c) for c in perm[f * 2 : (f + 1) * 2]) for f in range(5)]
    else:
        raise ValueError(f"Unsupported M={M}")


def sample_seen_subset(sp, y, M, clips_per_class, stratified_mode, rng):
    """Sample M seen classes from split sp's 40 seen classes, and clips_per_class clips per class."""
    seen = sp["seen_classes"]
    if M == 40:
        chosen_cls = list(seen)
    elif stratified_mode:
        per_cat = M // 5
        chosen_cls = []
        for g in range(5):
            cat_c = [c for c in seen if 10 * g <= c < 10 * (g + 1)]
            pick = rng.choice(cat_c, size=per_cat, replace=False)
            chosen_cls.extend(int(c) for c in pick)
        chosen_cls = sorted(chosen_cls)
    else:
        chosen_cls = sorted(int(c) for c in rng.choice(seen, size=M, replace=False))

    tr_idx_list = []
    for c in chosen_cls:
        c_idx = np.flatnonzero(y == c)
        if clips_per_class == len(c_idx):
            tr_idx_list.append(c_idx)
        else:
            tr_idx_list.append(rng.choice(c_idx, size=clips_per_class, replace=False))
    tr_idx = np.concatenate(tr_idx_list)
    assert len(tr_idx) == M * clips_per_class
    return chosen_cls, tr_idx


def evaluate_subset_on_split(X, y, sp, chosen_cls, tr_idx, tv_proj_16, fixed_li, stratified_mode, rng):
    """Strictly inside (chosen_cls, tr_idx), perform inner class-wise CV across Emb..L14 & LAMBDAS,
    then fit on all tr_idx and score sp['unseen_idx'] for:
      - ridge_nested_read, proc_nested_read
      - ridge_fixed, proc_fixed
      - ridge_embed, proc_embed
    Returns dict of (400, 10) score matrices and selected layers/lambdas.
    """
    inner_folds = make_inner_class_folds(chosen_cls, stratified_mode, rng)
    tr_y_all = y[tr_idx]

    # Build cached inner folds (strictly using clips inside tr_idx!)
    ifolds = []
    for vc in inner_folds:
        val_mask = np.isin(tr_y_all, vc)
        tr_mask = ~val_mask
        i_tr = tr_idx[tr_mask]
        i_va = tr_idx[val_mask]
        ifolds.append(FastLinearFold(X[i_tr], y[i_tr], X[i_va], y[i_va], vc))

    # Inner CV strictly across readable layers Emb..L14 (indices 0..15)
    # Criterion: mean held-out fold accuracy (exact parity with step1 on M=40; for M=10, 2-way fold acc + 0.05*cos_margin for tie-breaking)
    inner_r_score = np.zeros(len(READABLE_INDICES), dtype=np.float64)
    inner_p_score = np.zeros(len(READABLE_INDICES), dtype=np.float64)
    best_lam_by_l = np.zeros(len(READABLE_INDICES), dtype=np.float64)
    all_M_cls = np.array(chosen_cls, dtype=np.int64)
    M_count = len(chosen_cls)

    for li in READABLE_INDICES:
        tv_p = tv_proj_16[li]
        lam_scores = {lam: [] for lam in LAMBDAS}
        proc_scores = []
        for ifold in ifolds:
            Y_tr_p = tv_p[ifold.y_tr]
            cand_p = tv_p[ifold.val_classes]
            # Procrustes
            mu_yp, Yh_p = ifold.proc_val_preds_c(Y_tr_p)
            sc_p = l2_norm(Yh_p) @ l2_norm(cand_p - mu_yp[None, :]).T
            acc_p = float(np.mean(np.argmax(sc_p, axis=1) == ifold.true_local))
            if M_count == 10:
                # Smooth tie-breaker using centered cosine margin among held-out classes
                t_s = sc_p[np.arange(len(sc_p)), ifold.true_local]
                o_s = (sc_p.sum(axis=1) - t_s) / max(len(ifold.val_classes) - 1, 1)
                proc_scores.append(acc_p + 0.05 * float(np.mean(t_s - o_s)))
            else:
                proc_scores.append(acc_p)
            # Ridge
            for lam in LAMBDAS:
                mu_yr, Yh_r = ifold.ridge_val_preds_c(Y_tr_p, lam)
                sc_r = l2_norm(Yh_r) @ l2_norm(cand_p - mu_yr[None, :]).T
                acc_r = float(np.mean(np.argmax(sc_r, axis=1) == ifold.true_local))
                if M_count == 10:
                    t_s = sc_r[np.arange(len(sc_r)), ifold.true_local]
                    o_s = (sc_r.sum(axis=1) - t_s) / max(len(ifold.val_classes) - 1, 1)
                    lam_scores[lam].append(acc_r + 0.05 * float(np.mean(t_s - o_s)))
                else:
                    lam_scores[lam].append(acc_r)
        m_lam = {lam: float(np.mean(lam_scores[lam])) for lam in LAMBDAS}
        bl = max(LAMBDAS, key=lambda l: m_lam[l])
        best_lam_by_l[li] = bl
        inner_r_score[li] = m_lam[bl]
        inner_p_score[li] = float(np.mean(proc_scores))

    r_nested_li = int(np.argmax(inner_r_score))
    p_nested_li = int(np.argmax(inner_p_score))

    # Outer fit on ALL tr_idx -> evaluate on sp['unseen_idx']
    ofold = FastLinearFold(X[tr_idx], y[tr_idx], X[sp["unseen_idx"]], y[sp["unseen_idx"]], sp["unseen_classes"])

    def score_outer(li, method):
        tv_p = tv_proj_16[li]
        Y_tr_p = tv_p[ofold.y_tr]
        cand_p = tv_p[ofold.val_classes]
        if method == "ridge":
            mu_y, Yh = ofold.ridge_val_preds_c(Y_tr_p, float(best_lam_by_l[li]))
        else:
            mu_y, Yh = ofold.proc_val_preds_c(Y_tr_p)
        return l2_norm(Yh) @ l2_norm(cand_p - mu_y[None, :]).T

    out_scores = dict(
        ridge_nested_read=score_outer(r_nested_li, "ridge"),
        proc_nested_read=score_outer(p_nested_li, "procrustes"),
        ridge_fixed=score_outer(fixed_li, "ridge"),
        proc_fixed=score_outer(fixed_li, "procrustes"),
        ridge_embed=score_outer(0, "ridge"),
        proc_embed=score_outer(0, "procrustes"),
    )
    meta = dict(
        r_nested_li=r_nested_li,
        r_nested_lam=float(best_lam_by_l[r_nested_li]),
        p_nested_li=p_nested_li,
        r_fixed_lam=float(best_lam_by_l[fixed_li]),
        r_embed_lam=float(best_lam_by_l[0]),
    )
    return out_scores, meta


def aggregate_subsets(per_subset_decomps, layer_choices=None):
    """Aggregate R subset runs (each covering all 50 classes / 25 pairs).
    Returns BOTH subset-level mean±SD AND class-level (n=50) / pair-level (n=25) SE, 95% CI, and Wilcoxon p.
    """
    R = len(per_subset_decomps)
    acc10_mat = np.stack([d["acc10_cls"] for d in per_subset_decomps], axis=0)      # (R, 50)
    cat5p_mat = np.stack([d["cat5_pred_cls"] for d in per_subset_decomps], axis=0)  # (R, 50)
    cat5s_mat = np.stack([d["cat5_sum_cls"] for d in per_subset_decomps], axis=0)   # (R, 50)
    acc2p_mat = np.stack([d["acc2_pair"] for d in per_subset_decomps], axis=0)      # (R, 25)
    acc2c_mat = np.stack([d["acc2_cls"] for d in per_subset_decomps], axis=0)       # (R, 50)

    # Subset-level overall means across R runs
    sub10 = acc10_mat.mean(axis=1)
    sub5p = cat5p_mat.mean(axis=1)
    sub5s = cat5s_mat.mean(axis=1)
    sub2p = acc2p_mat.mean(axis=1)

    # Per-class (n=50) and per-pair (n=25) averages across R subsets
    cls10_bar = acc10_mat.mean(axis=0)
    cls5p_bar = cat5p_mat.mean(axis=0)
    cls5s_bar = cat5s_mat.mean(axis=0)
    pair2_bar = acc2p_mat.mean(axis=0)
    cls2_bar = acc2c_mat.mean(axis=0)

    s10 = unit_stats(cls10_bar, seed=11)
    s5p = unit_stats(cls5p_bar, seed=22)
    s5s = unit_stats(cls5s_bar, seed=33)
    s2p = unit_stats(pair2_bar, seed=44)
    s2c = unit_stats(cls2_bar, seed=55)

    s10["subset_sd"] = float(np.std(sub10, ddof=1)) if R > 1 else 0.0
    s5p["subset_sd"] = float(np.std(sub5p, ddof=1)) if R > 1 else 0.0
    s5s["subset_sd"] = float(np.std(sub5s, ddof=1)) if R > 1 else 0.0
    s2p["subset_sd"] = float(np.std(sub2p, ddof=1)) if R > 1 else 0.0
    s2p["p_vs_50"] = wilcoxon_vs_const(pair2_bar, 0.5)
    s10["p_vs_10"] = wilcoxon_vs_const(cls10_bar, 0.1)
    s5p["p_vs_20"] = wilcoxon_vs_const(cls5p_bar, 0.2)

    out = dict(
        n_subsets=R,
        top1_10way=s10,
        cat5_from_pred=s5p,
        cat5_from_catsum=s5s,
        way2_n25=s2p,
        way2_n50=s2c,
        top3_10way=float(np.mean([d["top3_10way"] for d in per_subset_decomps])),
        mean_rank_10way=float(np.mean([d["mean_rank_10way"] for d in per_subset_decomps])),
        _cls10_bar=cls10_bar,
        _pair2_bar=pair2_bar,
    )
    if layer_choices is not None:
        out["selected_layer_counts"] = layer_choices
    return out


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X_dict, y, fold, files, classes = load_esc50()
    splits = make_5_splits(y)
    reps_29, _, layer_names = load_esc_qwen_reps()

    # Precompute exact orthonormal projections for layers 0..15 (Emb..L14)
    tv_proj_16 = []
    for li in READABLE_INDICES:
        tv_unit = l2_norm(reps_29[li])
        _, sy, vty = np.linalg.svd(tv_unit, full_matrices=False)
        rk = int(np.sum(sy > 1e-12 * sy[0]))
        tv_proj_16.append(tv_unit @ vty[:rk].T)

    # Conditions: (name, M, clips_per_class, stratified, n_subsets)
    CONDITIONS = [
        ("M10_x40_N400_strat", 10, 40, True, 25),
        ("M20_x20_N400_strat", 20, 20, True, 25),
        ("M40_x10_N400_strat", 40, 10, True, 25),
        ("M40_x40_N1600_full", 40, 40, True, 1),
        ("M10_x40_N400_unstrat", 10, 40, False, 25),
        ("M20_x20_N400_unstrat", 20, 20, False, 25),
    ]
    ARMS = [
        "ridge_nested_read",
        "proc_nested_read",
        "ridge_fixed",
        "proc_fixed",
        "ridge_embed",
        "proc_embed",
    ]
    FIXED_LI = dict(dasheng=layer_names.index("L8"), songmae=layer_names.index("L10"))

    results = dict(
        description="Stage 1: Real-Audio Concept-Count Scaling (M=10,20,40 at fixed N_total=400 clips + M=40x40=1600 full ref)",
        fixed_layers=dict(dasheng="L8", songmae="L10"),
        readable_pool=[layer_names[i] for i in READABLE_INDICES],
        encoders={},
    )

    for enc_name in ["dasheng", "songmae"]:
        t_enc = time.time()
        X = X_dict[enc_name]
        fixed_li = FIXED_LI[enc_name]
        print(f"\n[Stage 1] === {enc_name.upper()} (fixed layer={layer_names[fixed_li]}) ===", flush=True)

        enc_res = dict(conditions={}, paired_tests={})
        cached_bars = {}

        for cname, M, k_clips, strat, n_sub in CONDITIONS:
            tc = time.time()
            decomps_by_arm = {a: [] for a in ARMS}
            r_layer_hist = {}
            p_layer_hist = {}

            for r in range(n_sub):
                scores_2000_by_arm = {a: np.zeros((2000, 10), dtype=np.float64) for a in ARMS}
                for s, sp in enumerate(splits):
                    seed = 100000 + (0 if enc_name == "dasheng" else 50000) + M * 1000 + (0 if strat else 500) + r * 17 + s
                    rng = np.random.default_rng(seed)
                    chosen_cls, tr_idx = sample_seen_subset(sp, y, M, k_clips, strat, rng)
                    out_sc, meta = evaluate_subset_on_split(
                        X, y, sp, chosen_cls, tr_idx, tv_proj_16, fixed_li, strat, rng
                    )
                    for a in ARMS:
                        scores_2000_by_arm[a][sp["unseen_idx"]] = out_sc[a]
                    rn = layer_names[meta["r_nested_li"]]
                    pn = layer_names[meta["p_nested_li"]]
                    r_layer_hist[rn] = r_layer_hist.get(rn, 0) + 1
                    p_layer_hist[pn] = p_layer_hist.get(pn, 0) + 1

                for a in ARMS:
                    decomps_by_arm[a].append(decompose_10way_scores(scores_2000_by_arm[a], y, splits))

            cond_out = dict(
                M=M,
                clips_per_class=k_clips,
                N_total_clips=M * k_clips,
                stratified=strat,
                n_subsets=n_sub,
                arms={},
            )
            for a in ARMS:
                lhist = r_layer_hist if a == "ridge_nested_read" else (p_layer_hist if a == "proc_nested_read" else None)
                agg = aggregate_subsets(decomps_by_arm[a], lhist)
                cached_bars[(cname, a)] = (agg.pop("_cls10_bar"), agg.pop("_pair2_bar"))
                cond_out["arms"][a] = agg

            enc_res["conditions"][cname] = cond_out

            rn = cond_out["arms"]["ridge_nested_read"]
            rf = cond_out["arms"]["ridge_fixed"]
            re = cond_out["arms"]["ridge_embed"]
            pn = cond_out["arms"]["proc_nested_read"]
            print(
                f"  {cname:22s} ({time.time()-tc:4.1f}s) | "
                f"Ridge-Nested: 10w={rn['top1_10way']['mean']*100:5.2f}±{rn['top1_10way']['se']*100:4.2f}% (sd={rn['top1_10way']['subset_sd']*100:4.2f}) "
                f"5w={rn['cat5_from_pred']['mean']*100:5.2f}% 2w={rn['way2_n25']['mean']*100:5.2f}% (p={rn['way2_n25']['p_vs_50']:.3g}) | "
                f"Ridge-{layer_names[fixed_li]}={rf['top1_10way']['mean']*100:5.2f}% | "
                f"Ridge-Emb={re['top1_10way']['mean']*100:5.2f}% | "
                f"Proc-Nested={pn['top1_10way']['mean']*100:5.2f}%",
                flush=True,
            )

        # Paired Wilcoxon tests across n=50 classes (10-way) and n=25 pairs (2-way) for key scaling steps
        for a in ["ridge_nested_read", "ridge_fixed", "ridge_embed", "proc_nested_read"]:
            pt = {}
            for c_hi, c_lo, label in [
                ("M20_x20_N400_strat", "M10_x40_N400_strat", "M20_vs_M10_strat"),
                ("M40_x10_N400_strat", "M20_x20_N400_strat", "M40_vs_M20_strat"),
                ("M40_x10_N400_strat", "M10_x40_N400_strat", "M40_vs_M10_strat"),
                ("M40_x40_N1600_full", "M40_x10_N400_strat", "N1600_vs_N400_at_M40"),
                ("M20_x20_N400_unstrat", "M10_x40_N400_unstrat", "M20_vs_M10_unstrat"),
                ("M40_x10_N400_strat", "M20_x20_N400_unstrat", "M40_vs_M20_unstrat"),
            ]:
                hi10, hi2 = cached_bars[(c_hi, a)]
                lo10, lo2 = cached_bars[(c_lo, a)]
                pt[label] = dict(
                    delta_10way=float(np.mean(hi10 - lo10)),
                    p_wilcoxon_10way_n50=paired_wilcoxon(hi10, lo10),
                    delta_2way=float(np.mean(hi2 - lo2)),
                    p_wilcoxon_2way_n25=paired_wilcoxon(hi2, lo2),
                )
            enc_res["paired_tests"][a] = pt

        print(f"  [{enc_name}] Paired scaling tests (Ridge-Nested, 10-way n=50):", flush=True)
        for k, v in enc_res["paired_tests"]["ridge_nested_read"].items():
            print(
                f"    {k:24s}: Δ10w={v['delta_10way']*100:+6.2f} pts (p={v['p_wilcoxon_10way_n50']:.3e}) | "
                f"Δ2w={v['delta_2way']*100:+6.2f} pts (p={v['p_wilcoxon_2way_n25']:.3e})",
                flush=True,
            )

        results["encoders"][enc_name] = enc_res
        print(f"[{enc_name}] Finished Stage 1 in {time.time()-t_enc:.1f}s", flush=True)

    results["elapsed_seconds"] = round(time.time() - t0, 1)
    save_json(OUT_DIR / "stage1_real_concept_scaling.json", results)
    print(f"\n[Stage 1 DONE] Saved {OUT_DIR / 'stage1_real_concept_scaling.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
