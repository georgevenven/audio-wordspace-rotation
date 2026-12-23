"""Step 1: Strictly Per-Split Nested CPU Alignment & Hierarchical Decomposition (10-way / 5-way / 2-way)
for Dasheng (primary) and SongMAE (replication) across all 5 canonical 40/10 ESC-50 splits.
Saves full per-clip 10-way score matrices for merging into predictions_10way_per_clip.csv
and computes 100-shuffle null distributions across 10-way, 5-way, and 2-way metrics.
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
PHASE2_PATH = OUT_DIR / "phase2_cpu_results.json"

LAMBDAS = [0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
CAT_NAMES = ["Animals", "Natural/Water", "Human non-speech", "Interior/Domestic", "Exterior/Urban"]


def l2_norm(v):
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


def make_5_splits(y):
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
        # 5 same-category pairs in this split: (10*g + s, 10*g + s + 5)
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


class CachedLinearFold:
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

    def ridge_val_preds_centered(self, Y_tr, lam):
        mu_y = Y_tr.mean(axis=0)
        Yc = Y_tr - mu_y
        Y_hat_c = self.M_val[lam] @ (self.U.T @ Yc)
        return mu_y, Y_hat_c

    def procrustes_val_preds_centered(self, Y_tr):
        mu_y = Y_tr.mean(axis=0)
        Yc = Y_tr - mu_y
        S_mat = self.s[:, None] * (self.U.T @ Yc)
        A, sig, Bt = np.linalg.svd(S_mat, full_matrices=False)
        rk = int(np.sum(sig > 1e-9 * sig[0])) if len(sig) > 0 and sig[0] > 0 else 0
        if rk == 0:
            return mu_y, np.zeros((self.Xc_val.shape[0], Y_tr.shape[1]), dtype=np.float64)
        scale = float(np.sum(sig[:rk]) / max(self.Xc_norm2, 1e-12))
        Y_hat_c = (self.Xv_V @ A[:, :rk]) @ Bt[:rk, :] * scale
        return mu_y, Y_hat_c


def unit_stats(vec, n_boot=10000, seed=42):
    a = np.asarray(vec, dtype=np.float64)
    n = len(a)
    mean = float(np.mean(a))
    sd = float(np.std(a, ddof=1))
    se = float(sd / np.sqrt(n))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    ci_lo, ci_hi = np.percentile(a[idx].mean(axis=1), [2.5, 97.5])
    return dict(n=n, mean=mean, sd=sd, se=se, ci95=[float(ci_lo), float(ci_hi)], values=[float(x) for x in a])


def decompose_10way_scores(scores_2000, y, splits, catsum_mode="sum"):
    """Given (2000, 10) scores (columns aligned to clip's split unseen_classes in sorted order),
    compute per-class (n=50) and per-pair (n=25) metrics for:
      - 10-way Top-1, Top-3, Mean Rank
      - 5-way coarse-category from pred (pred_10way // 10 == true // 10)
      - 5-way coarse-category from catsum (summing 2 classes per category: raw sum for cosine, softmax prob sum for logits)
      - 2-way within-category sliced from 10-way (true_class vs twin_class)
    """
    acc10_cls = np.zeros(50, dtype=np.float64)
    cat5_pred_cls = np.zeros(50, dtype=np.float64)
    cat5_sum_cls = np.zeros(50, dtype=np.float64)
    acc2_cls = np.zeros(50, dtype=np.float64)
    acc2_pair = np.zeros(25, dtype=np.float64)
    margin2_pair = np.zeros(25, dtype=np.float64)
    top3_list, rank_list = [], []

    for s, sp in enumerate(splits):
        unseen = sp["unseen_classes"]  # sorted: [s, s+5, 10+s, 10+s+5, ..., 40+s, 40+s+5]
        # Verify pairs are consecutive indices (2*g, 2*g+1)!
        for g in range(5):
            assert unseen[2 * g] == 10 * g + s and unseen[2 * g + 1] == 10 * g + s + 5

        idx = sp["unseen_idx"]
        sc = scores_2000[idx]  # (400, 10)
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

        # Category sum across the 2 classes in each coarse category
        if catsum_mode == "softmax":
            z = sc - sc.max(axis=1, keepdims=True)
            probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
            cat_scores = probs.reshape(-1, 5, 2).sum(axis=2)
        else:
            cat_scores = sc.reshape(-1, 5, 2).sum(axis=2)
        hits_cat_sum = (np.argmax(cat_scores, axis=1) == true_cat).astype(np.float64)

        # 2-way within-category sliced from 10-way: twin of local index l is l ^ 1!
        twin_l = true_l ^ 1
        true_sc = sc[np.arange(len(idx)), true_l]
        twin_sc = sc[np.arange(len(idx)), twin_l]
        margin2 = true_sc - twin_sc
        # Deterministic tie-break: strictly > wins (or 0.5 on exact tie; note float scores essentially never tie except null)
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
            margin2_pair[pid] = float(np.mean(margin2[m]))

    return dict(
        top1_10way=unit_stats(acc10_cls, seed=11),
        top3_10way=float(np.mean(top3_list)),
        mean_rank_10way=float(np.mean(rank_list)),
        cat5_from_pred=unit_stats(cat5_pred_cls, seed=22),
        cat5_from_catsum=unit_stats(cat5_sum_cls, seed=33),
        way2_from_10way_n25=unit_stats(acc2_pair, seed=44),
        way2_from_10way_n50=unit_stats(acc2_cls, seed=55),
        way2_margin_n25=[float(x) for x in margin2_pair],
    )


def main():
    t0 = time.time()
    X_dict, y, fold, files, classes = load_esc50()
    splits = make_5_splits(y)
    reps_npz = np.load(REPS_PATH, allow_pickle=True)
    reps_29 = reps_npz["prompt_ctx"].astype(np.float64)
    layer_names = [str(x) for x in reps_npz["layer_names"]]
    p2 = json.loads(PHASE2_PATH.read_text())

    # Precompute orthonormal basis per layer (exact speedup)
    tv_proj_29 = []
    for li in range(29):
        tv_unit = l2_norm(reps_29[li])
        _, sy, vty = np.linalg.svd(tv_unit, full_matrices=False)
        rk = int(np.sum(sy > 1e-12 * sy[0]))
        Qy = vty[:rk].T
        tv_proj_29.append(tv_unit @ Qy)

    # Readable pool indices: Emb..L14 = indices 0..15 (verified independently per split in Step 2 via Qwen seen-Oracle >= 80%)
    READABLE_INDICES = list(range(16))
    ALL29_INDICES = list(range(29))

    summary = dict(
        layer_names=layer_names,
        readable_pool_names=[layer_names[i] for i in READABLE_INDICES],
        cat_names=CAT_NAMES,
        pairs_meta=[],
        encoders={},
    )
    for s, sp in enumerate(splits):
        for g, (c1, c2) in enumerate(sp["pairs"]):
            summary["pairs_meta"].append(
                dict(
                    pair_id=s * 5 + g,
                    split=s,
                    category_id=g,
                    category_name=CAT_NAMES[g],
                    c1=c1,
                    c2=c2,
                    name1=classes[c1],
                    name2=classes[c2],
                    pair_label=f"{classes[c1]} vs {classes[c2]}",
                )
            )

    score_cache = {}

    for enc_name in ["dasheng", "songmae"]:
        t_enc = time.time()
        X = X_dict[enc_name]
        outer_folds = []
        inner_folds_all = []
        for sp in splits:
            outer_folds.append(
                CachedLinearFold(X[sp["seen_idx"]], y[sp["seen_idx"]], X[sp["unseen_idx"]], y[sp["unseen_idx"]], sp["unseen_classes"])
            )
            sp_in = []
            for f in range(4):
                vc = sp["inner_folds"][f]
                tc = [c for c in sp["seen_classes"] if c not in vc]
                sp_in.append(CachedLinearFold(X[np.flatnonzero(np.isin(y, tc))], y[np.flatnonzero(np.isin(y, tc))],
                                              X[np.flatnonzero(np.isin(y, vc))], y[np.flatnonzero(np.isin(y, vc))], vc))
            inner_folds_all.append(sp_in)

        # Compute exact inner 4-fold seen CV across ALL 29 layers for every split independently
        inner_ridge = np.zeros((5, 29), dtype=np.float64)
        inner_proc = np.zeros((5, 29), dtype=np.float64)
        best_lam = np.zeros((5, 29), dtype=np.float64)

        for li in range(29):
            tv_p = tv_proj_29[li]
            for s in range(5):
                lam_sc = {lam: [] for lam in LAMBDAS}
                proc_sc = []
                for f in range(4):
                    ifold = inner_folds_all[s][f]
                    Y_tr_p = tv_p[ifold.y_tr]
                    cand_p = tv_p[ifold.val_classes]
                    mu_yp, Yh_p = ifold.procrustes_val_preds_centered(Y_tr_p)
                    sc_p = l2_norm(Yh_p) @ l2_norm(cand_p - mu_yp[None, :]).T
                    proc_sc.append(float(np.mean(np.argmax(sc_p, axis=1) == ifold.true_local)))
                    for lam in LAMBDAS:
                        mu_yr, Yh_r = ifold.ridge_val_preds_centered(Y_tr_p, lam)
                        sc_r = l2_norm(Yh_r) @ l2_norm(cand_p - mu_yr[None, :]).T
                        lam_sc[lam].append(float(np.mean(np.argmax(sc_r, axis=1) == ifold.true_local)))
                m_lam = {lam: float(np.mean(lam_sc[lam])) for lam in LAMBDAS}
                bl = max(LAMBDAS, key=lambda l: m_lam[l])
                best_lam[s, li] = bl
                inner_ridge[s, li] = m_lam[bl]
                inner_proc[s, li] = float(np.mean(proc_sc))

        # Verify exact match with Phase 2 JSON!
        p2_layers = p2["reps"]["prompt_ctx"][enc_name]["layers"]
        for li, ln in enumerate(layer_names):
            for s in range(5):
                assert abs(inner_ridge[s, li] - p2_layers[ln]["ridge"]["inner_seen_cv_by_split"][s]) < 1e-10
                assert abs(best_lam[s, li] - p2_layers[ln]["ridge"]["best_lam_by_split"][s]) < 1e-10
        print(f"[{enc_name}] Verified exact 100% match with Phase 2 inner-CV across all 5 splits x 29 layers!", flush=True)

        # Strictly per-split selections
        per_split_sel = []
        for s in range(5):
            r_all29_li = int(max(ALL29_INDICES, key=lambda i: inner_ridge[s, i]))
            p_all29_li = int(max(ALL29_INDICES, key=lambda i: inner_proc[s, i]))
            r_read_ranked = sorted(READABLE_INDICES, key=lambda i: -inner_ridge[s, i])
            p_read_ranked = sorted(READABLE_INDICES, key=lambda i: -inner_proc[s, i])

            per_split_sel.append(
                dict(
                    split=s,
                    ridge_all29_li=r_all29_li,
                    ridge_all29_name=layer_names[r_all29_li],
                    ridge_all29_lam=float(best_lam[s, r_all29_li]),
                    ridge_all29_inner_cv=float(inner_ridge[s, r_all29_li]),
                    ridge_read_li=r_read_ranked[0],
                    ridge_read_name=layer_names[r_read_ranked[0]],
                    ridge_read_lam=float(best_lam[s, r_read_ranked[0]]),
                    ridge_read_inner_cv=float(inner_ridge[s, r_read_ranked[0]]),
                    ridge_read_top3=[
                        dict(li=int(i), name=layer_names[i], lam=float(best_lam[s, i]), inner_cv=float(inner_ridge[s, i]))
                        for i in r_read_ranked[:3]
                    ],
                    ridge_embed_lam=float(best_lam[s, 0]),
                    ridge_embed_inner_cv=float(inner_ridge[s, 0]),
                    proc_all29_li=p_all29_li,
                    proc_all29_name=layer_names[p_all29_li],
                    proc_all29_inner_cv=float(inner_proc[s, p_all29_li]),
                    proc_read_li=p_read_ranked[0],
                    proc_read_name=layer_names[p_read_ranked[0]],
                    proc_read_inner_cv=float(inner_proc[s, p_read_ranked[0]]),
                    proc_read_top3=[
                        dict(li=int(i), name=layer_names[i], inner_cv=float(inner_proc[s, i]))
                        for i in p_read_ranked[:3]
                    ],
                )
            )

        global_Lstar_name = p2["reps"]["prompt_ctx"][enc_name]["selection"]["ridge_global_Lstar_name"]
        global_Lstar_li = layer_names.index(global_Lstar_name)

        def eval_cpu_arm(layer_idx_by_split, method, shuffle_rng=None, derangement=False):
            scores_2000 = np.zeros((2000, 10), dtype=np.float64)
            for s, sp in enumerate(splits):
                ofold = outer_folds[s]
                li = layer_idx_by_split[s]
                tv_p = tv_proj_29[li]
                if shuffle_rng is not None:
                    seen_arr = np.array(sp["seen_classes"], dtype=np.int64)
                    while True:
                        shuf = shuffle_rng.permutation(seen_arr)
                        if (not derangement) or (not np.any(shuf == seen_arr)):
                            break
                    cmap = {int(o): int(f) for o, f in zip(seen_arr, shuf)}
                    y_tr_fit = np.array([cmap[int(c)] for c in ofold.y_tr], dtype=np.int64)
                else:
                    y_tr_fit = ofold.y_tr
                Y_tr_p = tv_p[y_tr_fit]
                cand_p = tv_p[ofold.val_classes]
                if method == "ridge":
                    lam = float(best_lam[s, li])
                    mu_y, Yh = ofold.ridge_val_preds_centered(Y_tr_p, lam)
                else:
                    mu_y, Yh = ofold.procrustes_val_preds_centered(Y_tr_p)
                scores_2000[sp["unseen_idx"]] = l2_norm(Yh) @ l2_norm(cand_p - mu_y[None, :]).T
            return scores_2000

        arm_specs = [
            ("nested_cpu_all29_ridge", [d["ridge_all29_li"] for d in per_split_sel], "ridge"),
            ("nested_cpu_all29_procrustes", [d["proc_all29_li"] for d in per_split_sel], "procrustes"),
            ("nested_cpu_readable_ridge", [d["ridge_read_li"] for d in per_split_sel], "ridge"),
            ("nested_cpu_readable_procrustes", [d["proc_read_li"] for d in per_split_sel], "procrustes"),
            ("cpu_embed_ridge", [0] * 5, "ridge"),
            ("cpu_embed_procrustes", [0] * 5, "procrustes"),
            (f"cpu_global_{global_Lstar_name}_ridge", [global_Lstar_li] * 5, "ridge"),
        ]

        enc_arms = {}
        for aname, li_list, meth in arm_specs:
            sc2000 = eval_cpu_arm(li_list, meth)
            score_cache[f"{enc_name}__{aname}"] = sc2000.astype(np.float32)
            dec = decompose_10way_scores(sc2000, y, splits, catsum_mode="sum")
            dec["layers_by_split"] = [layer_names[i] for i in li_list]
            dec["lams_by_split"] = [float(best_lam[s, li_list[s]]) if meth == "ridge" else None for s in range(5)]
            enc_arms[aname] = dec
            print(
                f"  [{enc_name}] {aname:32s} | 10w={dec['top1_10way']['mean']*100:5.2f}±{dec['top1_10way']['se']*100:4.2f}% | "
                f"5w(pred)={dec['cat5_from_pred']['mean']*100:5.2f}% 5w(sum)={dec['cat5_from_catsum']['mean']*100:5.2f}% | "
                f"2w(n25)={dec['way2_from_10way_n25']['mean']*100:5.2f}±{dec['way2_from_10way_n25']['se']*100:4.2f}% "
                f"(layers={dec['layers_by_split']})",
                flush=True,
            )

        # 100-shuffle nulls (unrestricted AND derangement) for nested_cpu_all29_ridge, nested_cpu_readable_ridge, cpu_embed_ridge
        enc_nulls = {}
        for null_name, li_list, meth in [
            ("nested_cpu_all29_ridge", [d["ridge_all29_li"] for d in per_split_sel], "ridge"),
            ("nested_cpu_readable_ridge", [d["ridge_read_li"] for d in per_split_sel], "ridge"),
            ("nested_cpu_readable_procrustes", [d["proc_read_li"] for d in per_split_sel], "procrustes"),
            ("cpu_embed_ridge", [0] * 5, "ridge"),
        ]:
            enc_nulls[null_name] = {}
            for mode, is_der in [("unrestricted", False), ("derangement", True)]:
                rng = np.random.default_rng(88000 + hash((enc_name, null_name, mode)) % 10000)
                n_shuf = 100
                m10 = np.zeros((n_shuf, 50), dtype=np.float64)
                m5p = np.zeros((n_shuf, 50), dtype=np.float64)
                m5s = np.zeros((n_shuf, 50), dtype=np.float64)
                m2_25 = np.zeros((n_shuf, 25), dtype=np.float64)
                m2_50 = np.zeros((n_shuf, 50), dtype=np.float64)
                for k in range(n_shuf):
                    sc_s = eval_cpu_arm(li_list, meth, shuffle_rng=rng, derangement=is_der)
                    d_s = decompose_10way_scores(sc_s, y, splits, catsum_mode="sum")
                    m10[k] = d_s["top1_10way"]["values"]
                    m5p[k] = d_s["cat5_from_pred"]["values"]
                    m5s[k] = d_s["cat5_from_catsum"]["values"]
                    m2_25[k] = d_s["way2_from_10way_n25"]["values"]
                    m2_50[k] = d_s["way2_from_10way_n50"]["values"]
                enc_nulls[null_name][mode] = dict(
                    n_shuffles=n_shuf,
                    top1_10way_mean=float(m10.mean()),
                    top1_10way_sd=float(m10.mean(axis=1).std(ddof=1)),
                    top1_10way_null50=[float(x) for x in m10.mean(axis=0)],
                    cat5_pred_mean=float(m5p.mean()),
                    cat5_pred_null50=[float(x) for x in m5p.mean(axis=0)],
                    cat5_sum_mean=float(m5s.mean()),
                    cat5_sum_null50=[float(x) for x in m5s.mean(axis=0)],
                    way2_n25_mean=float(m2_25.mean()),
                    way2_n25_sd=float(m2_25.mean(axis=1).std(ddof=1)),
                    way2_n25_null25=[float(x) for x in m2_25.mean(axis=0)],
                    way2_n50_null50=[float(x) for x in m2_50.mean(axis=0)],
                )
            u = enc_nulls[null_name]["unrestricted"]
            print(
                f"  [{enc_name}] NULL100 {null_name:28s} (unres) | "
                f"10w={u['top1_10way_mean']*100:.2f}% | 5w(p)={u['cat5_pred_mean']*100:.2f}% | 2w(n25)={u['way2_n25_mean']*100:.2f}%",
                flush=True,
            )

        summary["encoders"][enc_name] = dict(
            global_Lstar_name=global_Lstar_name,
            per_split_selection=per_split_sel,
            best_lam_by_split_layer=best_lam.tolist(),
            inner_ridge_cv_by_split_layer=inner_ridge.tolist(),
            inner_proc_cv_by_split_layer=inner_proc.tolist(),
            arms=enc_arms,
            null_100_shuffles=enc_nulls,
        )
        print(f"[{enc_name}] CPU step1 done in {time.time()-t_enc:.1f}s\n", flush=True)

    np.savez_compressed(OUT_DIR / "step1_cpu_scores.npz", **score_cache)
    (OUT_DIR / "step1_cpu_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[step1] Saved step1_cpu_scores.npz and step1_cpu_summary.json in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
