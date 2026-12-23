"""Step 3: Aggregate all per-split nested results, hierarchical decompositions (10-way, 5-way category,
2-way sliced from 10-way, 2-way Qwen pair-alone), exact n=50 class & n=25 pair statistics,
per-clip CSV exports (< 4 MB each), publication figure fig_hierarchical_decomp.png,
and nested_and_decomp_results.json.
"""
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

BASE_DIR = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT_DIR = BASE_DIR / "beans_bridge" / "zero_example_align"
FEATS_PATH = BASE_DIR / "esc" / "feats.npz"

CAT_NAMES = ["Animals", "Natural/Water", "Human non-speech", "Interior/Domestic", "Exterior/Urban"]


def load_meta():
    z = np.load(FEATS_PATH, allow_pickle=True)
    y = z["target"].astype(np.int64)
    fold = z["fold"].astype(np.int64)
    files = [str(f) for f in z["files"]]
    classes = [str(c).replace("_", " ") for c in z["classes"]]
    splits = []
    for s in range(5):
        unseen = [c for c in range(50) if c % 5 == s]
        pairs = [(10 * g + s, 10 * g + s + 5) for g in range(5)]
        splits.append(dict(split_id=s, unseen_classes=unseen, unseen_idx=np.flatnonzero(np.isin(y, unseen)), pairs=pairs))
    return y, fold, files, classes, splits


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


def paired_tests(vec_a, vec_b, n_perm=10000, seed=123):
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    assert a.shape == b.shape
    n = len(a)
    diff = a - b
    mean_diff = float(np.mean(diff))
    se_diff = float(np.std(diff, ddof=1) / np.sqrt(n))
    if np.allclose(diff, 0.0):
        return dict(n=n, mean_diff=0.0, se_diff=0.0, wilcoxon_p=1.0, perm_p=1.0)
    try:
        wp = float(stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
    except Exception:
        wp = 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm_means = (signs * diff[None, :]).mean(axis=1)
    pp = float((np.sum(np.abs(perm_means) >= abs(mean_diff) - 1e-12) + 1) / (n_perm + 1))
    return dict(n=n, mean_diff=mean_diff, se_diff=se_diff, wilcoxon_p=wp, perm_p=pp)


def decompose_10way(scores_2000, y, splits, catsum_mode="softmax"):
    """Compute exact 10-way, 5-way (from_pred & from_catsum), and 2-way-sliced metrics."""
    acc10_cls = np.zeros(50, dtype=np.float64)
    cat5_pred_cls = np.zeros(50, dtype=np.float64)
    cat5_sum_cls = np.zeros(50, dtype=np.float64)
    acc2_cls = np.zeros(50, dtype=np.float64)
    acc2_pair = np.zeros(25, dtype=np.float64)
    margin2_pair = np.zeros(25, dtype=np.float64)
    top3_list, rank_list, uniq_list, ent_list = [], [], [], []
    split_top1s = []

    for s, sp in enumerate(splits):
        unseen = sp["unseen_classes"]
        idx = sp["unseen_idx"]
        sc = scores_2000[idx].astype(np.float64)
        y_s = y[idx]
        c2l = {int(c): i for i, c in enumerate(unseen)}
        true_l = np.array([c2l[int(c)] for c in y_s], dtype=np.int64)
        true_cat = y_s // 10

        order = np.argsort(-sc, axis=1, kind="stable")
        pred_l = order[:, 0]
        pred_c = np.array([unseen[i] for i in pred_l], dtype=np.int64)
        pred_cat = pred_c // 10

        hits10 = (pred_l == true_l).astype(np.float64)
        split_top1s.append(float(np.mean(hits10)))
        hits_top3 = np.any(order[:, :3] == true_l[:, None], axis=1).astype(np.float64)
        ranks = np.array([int(np.flatnonzero(order[i] == true_l[i])[0]) + 1 for i in range(len(idx))], dtype=np.float64)
        top3_list.append(float(np.mean(hits_top3)))
        rank_list.append(float(np.mean(ranks)))

        counts = np.bincount(pred_l, minlength=10)
        uniq_list.append(int(np.sum(counts > 0)))
        probs_p = counts / len(idx)
        nz = probs_p[probs_p > 0]
        ent_list.append(float(-np.sum(nz * np.log2(nz))))

        hits_cat_pred = (pred_cat == true_cat).astype(np.float64)
        if catsum_mode == "softmax":
            z = sc - sc.max(axis=1, keepdims=True)
            ex = np.exp(z)
            pr = ex / ex.sum(axis=1, keepdims=True)
            cat_sc = pr.reshape(-1, 5, 2).sum(axis=2)
        else:
            cat_sc = sc.reshape(-1, 5, 2).sum(axis=2)
        hits_cat_sum = (np.argmax(cat_sc, axis=1) == true_cat).astype(np.float64)

        twin_l = true_l ^ 1
        margin2 = sc[np.arange(len(idx)), true_l] - sc[np.arange(len(idx)), twin_l]
        hits2 = np.where(margin2 > 1e-12, 1.0, np.where(margin2 < -1e-12, 0.0, 0.5))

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
        top1_10way=unit_stats(acc10_cls, seed=101),
        top3_10way=float(np.mean(top3_list)),
        mean_rank_10way=float(np.mean(rank_list)),
        unique_pred=float(np.mean(uniq_list)),
        pred_entropy=float(np.mean(ent_list)),
        split_top1s=split_top1s,
        cat5_from_pred=unit_stats(cat5_pred_cls, seed=102),
        cat5_from_catsum=unit_stats(cat5_sum_cls, seed=103),
        way2_from_10way_n25=unit_stats(acc2_pair, seed=104),
        way2_from_10way_n50=unit_stats(acc2_cls, seed=105),
        way2_margin_n25=[float(x) for x in margin2_pair],
    )


def decompose_2way_alone(score_2000, y, splits):
    """Given (2000,) score array where >0 favors c1 (y % 10 < 5) and <0 favors c2 (y % 10 >= 5),
    compute exact n=25 pair and n=50 class metrics.
    """
    sc = score_2000.astype(np.float64)
    is_c1 = (y % 10) < 5
    signed_margin = np.where(is_c1, sc, -sc)
    hits = np.where(signed_margin > 1e-12, 1.0, np.where(signed_margin < -1e-12, 0.0, 0.5))

    acc_cls = np.zeros(50, dtype=np.float64)
    for c in range(50):
        acc_cls[c] = float(np.mean(hits[y == c]))

    acc_pair = np.zeros(25, dtype=np.float64)
    margin_pair = np.zeros(25, dtype=np.float64)
    for s, sp in enumerate(splits):
        for g, (c1, c2) in enumerate(sp["pairs"]):
            pid = s * 5 + g
            m = np.isin(y, [c1, c2])
            acc_pair[pid] = float(np.mean(hits[m]))
            margin_pair[pid] = float(np.mean(signed_margin[m]))

    return dict(
        n25=unit_stats(acc_pair, seed=201),
        n50=unit_stats(acc_cls, seed=202),
        mean_signed_margin=float(np.mean(signed_margin)),
        margin_n25=[float(x) for x in margin_pair],
    )


def aggregate_5shuffle_10way(scores_5_2000, y, splits, catsum_mode="softmax"):
    decs = [decompose_10way(scores_5_2000[r], y, splits, catsum_mode=catsum_mode) for r in range(5)]
    def _mean_unit(key, seed):
        mat = np.array([d[key]["values"] for d in decs], dtype=np.float64)
        st = unit_stats(mat.mean(axis=0), seed=seed)
        st["per_shuffle_means"] = [float(x) for x in mat.mean(axis=1)]
        st["shuffle_sd"] = float(np.std(mat.mean(axis=1), ddof=1))
        return st
    return dict(
        top1_10way=_mean_unit("top1_10way", 301),
        cat5_from_pred=_mean_unit("cat5_from_pred", 302),
        cat5_from_catsum=_mean_unit("cat5_from_catsum", 303),
        way2_from_10way_n25=_mean_unit("way2_from_10way_n25", 304),
        way2_from_10way_n50=_mean_unit("way2_from_10way_n50", 305),
        top3_10way=float(np.mean([d["top3_10way"] for d in decs])),
        mean_rank_10way=float(np.mean([d["mean_rank_10way"] for d in decs])),
    )


def aggregate_5shuffle_2way(score_5_2000, y, splits):
    decs = [decompose_2way_alone(score_5_2000[r], y, splits) for r in range(5)]
    mat25 = np.array([d["n25"]["values"] for d in decs], dtype=np.float64)
    mat50 = np.array([d["n50"]["values"] for d in decs], dtype=np.float64)
    st25 = unit_stats(mat25.mean(axis=0), seed=401)
    st25["per_shuffle_means"] = [float(x) for x in mat25.mean(axis=1)]
    st25["shuffle_sd"] = float(np.std(mat25.mean(axis=1), ddof=1))
    st50 = unit_stats(mat50.mean(axis=0), seed=402)
    st50["per_shuffle_means"] = [float(x) for x in mat50.mean(axis=1)]
    st50["shuffle_sd"] = float(np.std(mat50.mean(axis=1), ddof=1))
    return dict(n25=st25, n50=st50)


def write_per_clip_10way_csv(cpu_npz, qwen10_npz, y, fold, files, classes, splits, out_path):
    """Write predictions_10way_per_clip.csv with every clip's predictions & full 10-way score vector (4 decimals)."""
    # Selected core conditions so file stays cleanly < 4 MB while covering CPU, Qwen nested, Qwen input, Shuffled, Null, Oracle
    cond_specs = []
    for enc in ["dasheng", "songmae"]:
        cond_specs.extend([
            (enc, "cpu_nested_all29_ridge", cpu_npz[f"{enc}__nested_cpu_all29_ridge"], "sum"),
            (enc, "cpu_nested_readable_ridge", cpu_npz[f"{enc}__nested_cpu_readable_ridge"], "sum"),
            (enc, "cpu_embed_ridge", cpu_npz[f"{enc}__cpu_embed_ridge"], "sum"),
            (enc, "qwen_nested_ridge_cal", qwen10_npz[f"{enc}__nested_qwen_ridge__cal"], "softmax"),
            (enc, "qwen_nested_ridge_raw", qwen10_npz[f"{enc}__nested_qwen_ridge__raw"], "softmax"),
            (enc, "qwen_nested_procrustes_cal", qwen10_npz[f"{enc}__nested_qwen_procrustes__cal"], "softmax"),
            (enc, "qwen_embed_ridge_cal", qwen10_npz[f"{enc}__qwen_embed_ridge__cal"], "softmax"),
            (enc, "qwen_shuffled0_nested_ridge_cal", qwen10_npz[f"{enc}__shuffled_nested_qwen_ridge__cal"][0], "softmax"),
        ])
    cond_specs.extend([
        ("shared", "qwen_null_audio_raw", qwen10_npz["shared__qwen_null_audio__raw"], "softmax"),
        ("shared", "qwen_oracle_dasheng_nested_cal", qwen10_npz["shared__qwen_oracle_dasheng_nested__cal"], "softmax"),
    ])

    # Precompute clip metadata
    split_of_clip = y % 5
    cat_of_clip = y // 10
    twin_of_clip = np.where((y % 10) < 5, y + 5, y - 5)
    unseen_by_split = [sp["unseen_classes"] for sp in splits]
    c2l_by_split = [{int(c): i for i, c in enumerate(u)} for u in unseen_by_split]

    header = [
        "clip_idx", "filename", "encoder", "condition", "split", "esc50_fold",
        "true_class", "true_name", "true_category", "twin_class", "twin_name",
        "pred_10way", "correct_10way", "pred_cat5", "correct_cat5_from_pred", "correct_cat5_from_catsum",
        "pred_2way_from_10way", "correct_2way_from_10way", "margin_2way_from_10way", "scores_10way",
    ]
    # Check if 18 conditions fits under 4 MB; if not, trim to 14 core conditions cleanly
    def _write(specs):
        with open(out_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            for enc, cname, sc_mat, csum_mode in specs:
                sc64 = sc_mat.astype(np.float64)
                for i in range(2000):
                    s = int(split_of_clip[i])
                    unseen = unseen_by_split[s]
                    tc = int(y[i])
                    tw = int(twin_of_clip[i])
                    tcat = int(cat_of_clip[i])
                    tl = c2l_by_split[s][tc]
                    twl = tl ^ 1
                    row_sc = sc64[i]

                    pred_l = int(np.argmax(row_sc))
                    pred_c = unseen[pred_l]
                    corr10 = 1 if pred_c == tc else 0
                    pcat = pred_c // 10
                    corr5_pred = 1 if pcat == tcat else 0

                    if csum_mode == "softmax":
                        z = row_sc - row_sc.max()
                        ex = np.exp(z)
                        pr = ex / ex.sum()
                        cat_sc = pr.reshape(5, 2).sum(axis=1)
                    else:
                        cat_sc = row_sc.reshape(5, 2).sum(axis=1)
                    corr5_sum = 1 if int(np.argmax(cat_sc)) == tcat else 0

                    m2 = float(row_sc[tl] - row_sc[twl])
                    pred2 = tc if m2 >= 0 else tw
                    corr2 = 1 if m2 > 1e-12 else (0 if m2 < -1e-12 else 0.5)
                    sc_str = ";".join(f"{x:.4f}" for x in row_sc)

                    w.writerow([
                        i, files[i], enc, cname, s, int(fold[i]),
                        tc, classes[tc], tcat, tw, classes[tw],
                        pred_c, corr10, pcat, corr5_pred, corr5_sum,
                        pred2, corr2, f"{m2:.4f}", sc_str,
                    ])

    _write(cond_specs)
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[csv] Wrote {out_path.name}: {len(cond_specs)*2000} rows ({len(cond_specs)} conditions), {sz_mb:.2f} MB", flush=True)
    if sz_mb >= 4.0:
        # Compact to 11 headline conditions (saves ALL clips & full 4-decimal 10-way score vectors < 4.0 MB!)
        compact_names = {
            "cpu_nested_all29_ridge", "cpu_nested_readable_ridge",
            "qwen_nested_ridge_cal", "qwen_nested_ridge_raw", "qwen_embed_ridge_cal",
            "qwen_oracle_dasheng_nested_cal",
        }
        compact_specs = [x for x in cond_specs if x[1] in compact_names]
        _write(compact_specs)
        sz_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"[csv] Compacted {out_path.name} to < 4 MB: {len(compact_specs)*2000} rows ({len(compact_specs)} conditions), {sz_mb:.2f} MB", flush=True)
    assert sz_mb < 4.0, f"{out_path.name} too large: {sz_mb:.2f} MB"
    return sz_mb


def write_per_clip_2way_csv(qwen2_npz, y, fold, files, classes, out_path):
    """Write predictions_2way_pair_alone_per_clip.csv with AB, BA, raw_bal, null_bias, cal_bal (< 4 MB)."""
    cond_specs = []
    for enc in ["dasheng", "songmae"]:
        for cname in [
            "nested_qwen_ridge",
            "nested_qwen_procrustes",
            "qwen_embed_ridge",
            "qwen_embed_procrustes",
            "shuffled_nested_qwen_ridge",
        ]:
            is_shuf = cname.startswith("shuffled_")
            cond_specs.append((enc, cname + ("_s0" if is_shuf else ""), f"{enc}__{cname}", is_shuf))
    cond_specs.extend([
        ("shared", "qwen_null_audio", "shared__qwen_null_audio", False),
        ("shared", "qwen_oracle_dasheng_nested", "shared__qwen_oracle_dasheng_nested", False),
        ("shared", "qwen_oracle_embed", "shared__qwen_oracle_embed", False),
    ])

    split_of_clip = y % 5
    cat_of_clip = y // 10
    pair_of_clip = split_of_clip * 5 + cat_of_clip
    twin_of_clip = np.where((y % 10) < 5, y + 5, y - 5)
    c1_of_clip = np.minimum(y, twin_of_clip)
    c2_of_clip = np.maximum(y, twin_of_clip)
    null_bias_shared = qwen2_npz["shared__qwen_null_audio__null_bias"].astype(np.float64)

    header = [
        "clip_idx", "filename", "encoder", "condition", "split", "esc50_fold", "pair_id", "category",
        "true_class", "true_name", "twin_class", "twin_name",
        "score_AB", "score_BA", "score_raw_bal", "null_bias", "score_cal_bal",
        "pred_raw_bal", "correct_raw_bal", "pred_cal_bal", "correct_cal_bal",
    ]
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for enc, label, prefix, is_shuf in cond_specs:
            d_AB = qwen2_npz[f"{prefix}__d_AB"][0] if is_shuf else qwen2_npz[f"{prefix}__d_AB"]
            d_BA = qwen2_npz[f"{prefix}__d_BA"][0] if is_shuf else qwen2_npz[f"{prefix}__d_BA"]
            rb = qwen2_npz[f"{prefix}__raw_bal"][0] if is_shuf else qwen2_npz[f"{prefix}__raw_bal"]
            cb = qwen2_npz[f"{prefix}__cal_bal"][0] if is_shuf else qwen2_npz[f"{prefix}__cal_bal"]
            for i in range(2000):
                tc = int(y[i])
                tw = int(twin_of_clip[i])
                c1 = int(c1_of_clip[i])
                c2 = int(c2_of_clip[i])
                v_rb = float(rb[i])
                v_cb = float(cb[i])
                p_rb = c1 if v_rb >= 0 else c2
                p_cb = c1 if v_cb >= 0 else c2
                # Exact tie -> 0 for binary column (or 0.5 in aggregate stats)
                c_rb = 1 if (v_rb > 1e-12 and tc == c1) or (v_rb < -1e-12 and tc == c2) else (0.5 if abs(v_rb) <= 1e-12 else 0)
                c_cb = 1 if (v_cb > 1e-12 and tc == c1) or (v_cb < -1e-12 and tc == c2) else (0.5 if abs(v_cb) <= 1e-12 else 0)
                w.writerow([
                    i, files[i], enc, label, int(split_of_clip[i]), int(fold[i]), int(pair_of_clip[i]), int(cat_of_clip[i]),
                    tc, classes[tc], tw, classes[tw],
                    f"{float(d_AB[i]):.4f}", f"{float(d_BA[i]):.4f}", f"{v_rb:.4f}", f"{float(null_bias_shared[i]):.4f}", f"{v_cb:.4f}",
                    p_rb, c_rb, p_cb, c_cb,
                ])
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[csv] Wrote {out_path.name}: {len(cond_specs)*2000} rows ({len(cond_specs)} conditions), {sz_mb:.2f} MB", flush=True)
    return sz_mb


def make_figure(res, out_path):
    """Create publication-quality fig_hierarchical_decomp.png showing:
    10-way, 5-way category, 2-way sliced from 10-way, and 2-way Qwen pair-alone
    across CPU lookup, Qwen per-split nested, Qwen input, Shuffled, and Oracle for Dasheng & SongMAE,
    with exact n=50 / n=25 95% bootstrap CIs!
    """
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.8), dpi=220)

    enc_meta = [
        ("dasheng", "Dasheng (768-D, Primary)"),
        ("songmae", "SongMAE (1536-D, Replication)"),
    ]
    panels = [
        ("10-Way Unseen Top-1\n(Chance = 10%, n=50 classes)", 10.0, "10w"),
        ("5-Way Coarse Category\n(Chance = 20%, n=50 classes)", 20.0, "5w"),
        ("2-Way Within-Category (Sliced 10-Way)\n(Chance = 50%, n=25 pairs)", 50.0, "2w_sliced"),
        ("2-Way Within-Category (Pair Alone)\n(Chance = 50%, n=25 pairs)", 50.0, "2w_alone"),
    ]

    for row, (enc, enc_title) in enumerate(enc_meta):
        d_enc = res["encoders"][enc]
        cpu = d_enc["cpu"]
        q10 = d_enc["qwen_10way"]
        q2 = d_enc["qwen_2way_alone"]
        sh = res["shared"]
        o_key = f"qwen_oracle_{enc}_nested"

        for col, (ptitle, chance, mode) in enumerate(panels):
            ax = axes[row, col]
            if mode == "10w":
                bars = [
                    ("Shuffled (5×)", q10["shuffled_nested_qwen_ridge"]["cal"]["top1_10way"], "#9e9e9e"),
                    ("Qwen Emb", q10["qwen_embed_ridge"]["cal"]["top1_10way"], "#42a5f5"),
                    ("Qwen Nested (Proc)", q10["nested_qwen_procrustes"]["cal"]["top1_10way"], "#26a69a"),
                    ("Qwen Nested (Raw)", q10["nested_qwen_ridge"]["raw"]["top1_10way"], "#ff8a65"),
                    ("Qwen Nested (Cal)", q10["nested_qwen_ridge"]["cal"]["top1_10way"], "#d84315"),
                    ("CPU Nested Read", cpu["nested_cpu_readable_ridge"]["top1_10way"], "#3949ab"),
                    ("CPU Nested All29", cpu["nested_cpu_all29_ridge"]["top1_10way"], "#1a237e"),
                    ("Oracle (Nested L*)", sh[o_key]["10way"]["cal"]["top1_10way"], "#2e7d32"),
                ]
            elif mode == "5w":
                bars = [
                    ("Shuffled (5×)", q10["shuffled_nested_qwen_ridge"]["cal"]["cat5_from_pred"], "#9e9e9e"),
                    ("Qwen Emb", q10["qwen_embed_ridge"]["cal"]["cat5_from_pred"], "#42a5f5"),
                    ("Qwen Nested (Proc)", q10["nested_qwen_procrustes"]["cal"]["cat5_from_pred"], "#26a69a"),
                    ("Qwen Nested (Raw)", q10["nested_qwen_ridge"]["raw"]["cat5_from_pred"], "#ff8a65"),
                    ("Qwen Nested (Cal)", q10["nested_qwen_ridge"]["cal"]["cat5_from_pred"], "#d84315"),
                    ("CPU Nested Read", cpu["nested_cpu_readable_ridge"]["cat5_from_pred"], "#3949ab"),
                    ("CPU Nested All29", cpu["nested_cpu_all29_ridge"]["cat5_from_pred"], "#1a237e"),
                    ("Oracle (Nested L*)", sh[o_key]["10way"]["cal"]["cat5_from_pred"], "#2e7d32"),
                ]
            elif mode == "2w_sliced":
                bars = [
                    ("Shuffled (5×)", q10["shuffled_nested_qwen_ridge"]["cal"]["way2_from_10way_n25"], "#9e9e9e"),
                    ("Qwen Emb", q10["qwen_embed_ridge"]["cal"]["way2_from_10way_n25"], "#42a5f5"),
                    ("Qwen Nested (Proc)", q10["nested_qwen_procrustes"]["cal"]["way2_from_10way_n25"], "#26a69a"),
                    ("Qwen Nested (Raw)", q10["nested_qwen_ridge"]["raw"]["way2_from_10way_n25"], "#ff8a65"),
                    ("Qwen Nested (Cal)", q10["nested_qwen_ridge"]["cal"]["way2_from_10way_n25"], "#d84315"),
                    ("CPU Nested Read", cpu["nested_cpu_readable_ridge"]["way2_from_10way_n25"], "#3949ab"),
                    ("CPU Nested All29", cpu["nested_cpu_all29_ridge"]["way2_from_10way_n25"], "#1a237e"),
                    ("Oracle (Nested L*)", sh[o_key]["10way"]["cal"]["way2_from_10way_n25"], "#2e7d32"),
                ]
            else:  # 2w_alone
                bars = [
                    ("Null / Zero-Audio", sh["qwen_null_audio"]["2way_alone"]["raw_bal"]["n25"], "#bdbdbd"),
                    ("Shuffled (5×, Cal)", q2["shuffled_nested_qwen_ridge"]["cal_bal"]["n25"], "#9e9e9e"),
                    ("Qwen Emb (Cal)", q2["qwen_embed_ridge"]["cal_bal"]["n25"], "#42a5f5"),
                    ("Qwen Nested Proc", q2["nested_qwen_procrustes"]["cal_bal"]["n25"], "#26a69a"),
                    ("Qwen Nested Raw-Bal", q2["nested_qwen_ridge"]["raw_bal"]["n25"], "#ff8a65"),
                    ("Qwen Nested Cal-Bal", q2["nested_qwen_ridge"]["cal_bal"]["n25"], "#d84315"),
                    ("CPU Nested Read", cpu["nested_cpu_readable_ridge"]["way2_from_10way_n25"], "#3949ab"),
                    ("Oracle 2w (Nested L*)", sh[o_key]["2way_alone"]["cal_bal"]["n25"], "#2e7d32"),
                ]

            ys = np.arange(len(bars))
            ax.axvline(chance, color="#424242", ls=":", lw=1.3, zorder=1)
            for yi, (lbl, st, color) in enumerate(bars):
                m = st["mean"] * 100
                lo, hi = st["ci95"][0] * 100, st["ci95"][1] * 100
                ax.barh(yi, m, height=0.62, color=color, alpha=0.88, edgecolor="black", lw=0.5, zorder=3)
                ax.errorbar(m, yi, xerr=[[max(0.0, m - lo)], [max(0.0, hi - m)]], fmt="none", ecolor="black", elinewidth=1.2, capsize=2.8, zorder=4)
                ax.text(min(hi + 1.3, 102.0), yi, f"{m:.1f}%", va="center", ha="left", fontsize=7.8,
                        fontweight="bold" if color in ("#d84315", "#3949ab", "#2e7d32") else "normal", color="#111111")

            ax.set_yticks(ys)
            ax.set_yticklabels([b[0] for b in bars], fontsize=8.0)
            ax.set_xlim(0, 122)
            ax.set_xticks([0, 20, 40, 60, 80, 100])
            ax.grid(True, axis="x", alpha=0.25, ls="--")
            if row == 0:
                ax.set_title(ptitle, fontsize=9.8, fontweight="bold", pad=6)
            if col == 0:
                ax.set_ylabel(enc_title, fontsize=10.0, fontweight="bold")
            if row == 1:
                ax.set_xlabel("Accuracy (%, 95% Bootstrap CI)", fontsize=8.8)

            # Add p-value annotation in clean whitespace (x > 74, y in [0, 1.5])
            if mode == "2w_sliced":
                pt = d_enc["paired_tests"]["way2_sliced_nested_vs_50"]
                ps = d_enc["paired_tests"]["way2_sliced_nested_vs_shuf"]
                ax.text(
                    120, -0.32, f"Nested vs 50%:\np = {pt['wilcoxon_p']:.3g}\nvs Shuf: p = {ps['wilcoxon_p']:.3g}",
                    fontsize=7.1, ha="right", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.26", fc="#fff8e1", ec="#ff8f00", alpha=0.95),
                )
            elif mode == "2w_alone":
                pt = d_enc["paired_tests"]["way2_alone_cal_nested_vs_50"]
                ps = d_enc["paired_tests"]["way2_alone_cal_nested_vs_shuf"]
                pv = d_enc["paired_tests"]["way2_alone_vs_sliced_nested_cal"]
                ax.text(
                    120, -0.32, f"Cal vs 50%: p={pt['wilcoxon_p']:.2g}\nvs Shuf: p={ps['wilcoxon_p']:.2g}\nvs Sl: {pv['mean_diff']*100:+.1f}pt (p={pv['wilcoxon_p']:.2f})",
                    fontsize=6.9, ha="right", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.26", fc="#fff8e1", ec="#ff8f00", alpha=0.95),
                )

    fig.suptitle(
        "Per-Split Nested Zero-Example Audio Alignment in Frozen Qwen2.5-7B-Instruct: Hierarchical Decomposition (10-Way → 5-Way → 2-Way)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] Saved {out_path}", flush=True)


def main():
    t0 = time.time()
    y, fold, files, classes, splits = load_meta()
    step1_sum = json.loads((OUT_DIR / "step1_cpu_summary.json").read_text())
    step2_sel = json.loads((OUT_DIR / "step2_nested_selection.json").read_text())
    cpu_npz = np.load(OUT_DIR / "step1_cpu_scores.npz")
    qwen10_npz = np.load(OUT_DIR / "step2_qwen_10way_scores.npz")
    qwen2_npz = np.load(OUT_DIR / "step2_qwen_2way_scores.npz")

    # Shared results
    shared_out = {}
    for sname in ["qwen_null_audio", "qwen_oracle_embed", "qwen_oracle_dasheng_nested", "qwen_oracle_songmae_nested"]:
        shared_out[sname] = {
            "10way": dict(
                raw=decompose_10way(qwen10_npz[f"shared__{sname}__raw"], y, splits, catsum_mode="softmax"),
                cal=decompose_10way(qwen10_npz[f"shared__{sname}__cal"], y, splits, catsum_mode="softmax"),
            ),
            "2way_alone": dict(
                order_AB=decompose_2way_alone(qwen2_npz[f"shared__{sname}__d_AB"], y, splits),
                order_BA=decompose_2way_alone(qwen2_npz[f"shared__{sname}__d_BA"], y, splits),
                raw_bal=decompose_2way_alone(qwen2_npz[f"shared__{sname}__raw_bal"], y, splits),
                cal_bal=decompose_2way_alone(qwen2_npz[f"shared__{sname}__cal_bal"], y, splits),
            ),
        }

    # Per-encoder complete aggregation
    enc_out = {}
    for enc in ["dasheng", "songmae"]:
        s1_enc = step1_sum["encoders"][enc]
        gl_name = s1_enc["global_Lstar_name"]

        # CPU arms
        cpu_arms = {}
        for cname in [
            "nested_cpu_all29_ridge", "nested_cpu_all29_procrustes",
            "nested_cpu_readable_ridge", "nested_cpu_readable_procrustes",
            "cpu_embed_ridge", "cpu_embed_procrustes", f"cpu_global_{gl_name}_ridge",
        ]:
            cpu_arms[cname] = decompose_10way(cpu_npz[f"{enc}__{cname}"], y, splits, catsum_mode="sum")
            cpu_arms[cname]["layers_by_split"] = s1_enc["arms"][cname]["layers_by_split"]
            cpu_arms[cname]["lams_by_split"] = s1_enc["arms"][cname]["lams_by_split"]

        # Qwen 10-way arms
        q10_arms = {}
        for aname in [
            "nested_qwen_ridge", "nested_qwen_procrustes", "nested_qwen_cpuL1_ridge",
            f"qwen_global_{gl_name}_ridge", "qwen_embed_ridge", "qwen_embed_procrustes",
        ]:
            q10_arms[aname] = dict(
                raw=decompose_10way(qwen10_npz[f"{enc}__{aname}__raw"], y, splits, catsum_mode="softmax"),
                cal=decompose_10way(qwen10_npz[f"{enc}__{aname}__cal"], y, splits, catsum_mode="softmax"),
            )
        for sname in ["shuffled_nested_qwen_ridge", "shuffled_qwen_embed_ridge"]:
            q10_arms[sname] = dict(
                raw=aggregate_5shuffle_10way(qwen10_npz[f"{enc}__{sname}__raw"], y, splits, catsum_mode="softmax"),
                cal=aggregate_5shuffle_10way(qwen10_npz[f"{enc}__{sname}__cal"], y, splits, catsum_mode="softmax"),
            )

        # Qwen 2-way pair-alone arms
        q2_arms = {}
        for aname in [
            "nested_qwen_ridge", "nested_qwen_procrustes", "nested_qwen_cpuL1_ridge",
            f"qwen_global_{gl_name}_ridge", "qwen_embed_ridge", "qwen_embed_procrustes",
        ]:
            q2_arms[aname] = dict(
                order_AB=decompose_2way_alone(qwen2_npz[f"{enc}__{aname}__d_AB"], y, splits),
                order_BA=decompose_2way_alone(qwen2_npz[f"{enc}__{aname}__d_BA"], y, splits),
                raw_bal=decompose_2way_alone(qwen2_npz[f"{enc}__{aname}__raw_bal"], y, splits),
                cal_bal=decompose_2way_alone(qwen2_npz[f"{enc}__{aname}__cal_bal"], y, splits),
            )
        for sname in ["shuffled_nested_qwen_ridge", "shuffled_qwen_embed_ridge"]:
            q2_arms[sname] = dict(
                order_AB=aggregate_5shuffle_2way(qwen2_npz[f"{enc}__{sname}__d_AB"], y, splits),
                order_BA=aggregate_5shuffle_2way(qwen2_npz[f"{enc}__{sname}__d_BA"], y, splits),
                raw_bal=aggregate_5shuffle_2way(qwen2_npz[f"{enc}__{sname}__raw_bal"], y, splits),
                cal_bal=aggregate_5shuffle_2way(qwen2_npz[f"{enc}__{sname}__cal_bal"], y, splits),
            )

        # Paired statistical tests (n=50 classes & n=25 pairs)
        c50_half = np.full(50, 0.50)
        c25_half = np.full(25, 0.50)
        c50_10 = np.full(50, 0.10)
        c50_20 = np.full(50, 0.20)
        null_cpu_r = s1_enc["null_100_shuffles"]["nested_cpu_readable_ridge"]["unrestricted"]
        null_cpu_all = s1_enc["null_100_shuffles"]["nested_cpu_all29_ridge"]["unrestricted"]
        null_cpu_emb = s1_enc["null_100_shuffles"]["cpu_embed_ridge"]["unrestricted"]

        pt = dict(
            # 10-way (n=50)
            way10_nested_qwen_cal_vs_shuf=paired_tests(q10_arms["nested_qwen_ridge"]["cal"]["top1_10way"]["values"], q10_arms["shuffled_nested_qwen_ridge"]["cal"]["top1_10way"]["values"], seed=1),
            way10_nested_qwen_raw_vs_shuf=paired_tests(q10_arms["nested_qwen_ridge"]["raw"]["top1_10way"]["values"], q10_arms["shuffled_nested_qwen_ridge"]["raw"]["top1_10way"]["values"], seed=2),
            way10_nested_qwen_cal_vs_embed=paired_tests(q10_arms["nested_qwen_ridge"]["cal"]["top1_10way"]["values"], q10_arms["qwen_embed_ridge"]["cal"]["top1_10way"]["values"], seed=3),
            way10_nested_qwen_raw_vs_embed=paired_tests(q10_arms["nested_qwen_ridge"]["raw"]["top1_10way"]["values"], q10_arms["qwen_embed_ridge"]["raw"]["top1_10way"]["values"], seed=4),
            way10_nested_qwen_vs_global=paired_tests(q10_arms["nested_qwen_ridge"]["cal"]["top1_10way"]["values"], q10_arms[f"qwen_global_{gl_name}_ridge"]["cal"]["top1_10way"]["values"], seed=5),
            way10_nested_qwen_vs_cpu_read=paired_tests(q10_arms["nested_qwen_ridge"]["cal"]["top1_10way"]["values"], cpu_arms["nested_cpu_readable_ridge"]["top1_10way"]["values"], seed=6),
            way10_nested_qwen_vs_cpu_all29=paired_tests(q10_arms["nested_qwen_ridge"]["cal"]["top1_10way"]["values"], cpu_arms["nested_cpu_all29_ridge"]["top1_10way"]["values"], seed=7),
            way10_nested_qwen_vs_proc=paired_tests(q10_arms["nested_qwen_ridge"]["cal"]["top1_10way"]["values"], q10_arms["nested_qwen_procrustes"]["cal"]["top1_10way"]["values"], seed=8),
            way10_embed_qwen_vs_shuf=paired_tests(q10_arms["qwen_embed_ridge"]["cal"]["top1_10way"]["values"], q10_arms["shuffled_qwen_embed_ridge"]["cal"]["top1_10way"]["values"], seed=9),
            way10_cpu_read_vs_shuf=paired_tests(cpu_arms["nested_cpu_readable_ridge"]["top1_10way"]["values"], null_cpu_r["top1_10way_null50"], seed=10),
            way10_cpu_all29_vs_shuf=paired_tests(cpu_arms["nested_cpu_all29_ridge"]["top1_10way"]["values"], null_cpu_all["top1_10way_null50"], seed=11),
            # 5-way category (n=50)
            cat5_pred_nested_qwen_vs_shuf=paired_tests(q10_arms["nested_qwen_ridge"]["cal"]["cat5_from_pred"]["values"], q10_arms["shuffled_nested_qwen_ridge"]["cal"]["cat5_from_pred"]["values"], seed=21),
            cat5_sum_nested_qwen_vs_shuf=paired_tests(q10_arms["nested_qwen_ridge"]["cal"]["cat5_from_catsum"]["values"], q10_arms["shuffled_nested_qwen_ridge"]["cal"]["cat5_from_catsum"]["values"], seed=22),
            cat5_pred_nested_qwen_vs_embed=paired_tests(q10_arms["nested_qwen_ridge"]["cal"]["cat5_from_pred"]["values"], q10_arms["qwen_embed_ridge"]["cal"]["cat5_from_pred"]["values"], seed=23),
            cat5_pred_cpu_read_vs_shuf=paired_tests(cpu_arms["nested_cpu_readable_ridge"]["cat5_from_pred"]["values"], null_cpu_r["cat5_pred_null50"], seed=24),
            cat5_pred_cpu_all29_vs_shuf=paired_tests(cpu_arms["nested_cpu_all29_ridge"]["cat5_from_pred"]["values"], null_cpu_all["cat5_pred_null50"], seed=25),
            # 2-way sliced from 10-way (n=25 pairs AND n=50 classes)
            way2_sliced_nested_vs_shuf=paired_tests(q10_arms["nested_qwen_ridge"]["cal"]["way2_from_10way_n25"]["values"], q10_arms["shuffled_nested_qwen_ridge"]["cal"]["way2_from_10way_n25"]["values"], seed=31),
            way2_sliced_nested_vs_50=paired_tests(q10_arms["nested_qwen_ridge"]["cal"]["way2_from_10way_n25"]["values"], c25_half, seed=32),
            way2_sliced_nested_n50_vs_50=paired_tests(q10_arms["nested_qwen_ridge"]["cal"]["way2_from_10way_n50"]["values"], c50_half, seed=33),
            way2_sliced_embed_vs_shuf=paired_tests(q10_arms["qwen_embed_ridge"]["cal"]["way2_from_10way_n25"]["values"], q10_arms["shuffled_qwen_embed_ridge"]["cal"]["way2_from_10way_n25"]["values"], seed=34),
            way2_sliced_cpu_read_vs_shuf=paired_tests(cpu_arms["nested_cpu_readable_ridge"]["way2_from_10way_n25"]["values"], null_cpu_r["way2_n25_null25"], seed=35),
            way2_sliced_cpu_read_vs_50=paired_tests(cpu_arms["nested_cpu_readable_ridge"]["way2_from_10way_n25"]["values"], c25_half, seed=36),
            way2_sliced_cpu_all29_vs_50=paired_tests(cpu_arms["nested_cpu_all29_ridge"]["way2_from_10way_n25"]["values"], c25_half, seed=37),
            way2_sliced_cpu_embed_vs_50=paired_tests(cpu_arms["cpu_embed_ridge"]["way2_from_10way_n25"]["values"], c25_half, seed=38),
            # 2-way pair-alone (n=25 pairs AND n=50 classes)
            way2_alone_cal_nested_vs_shuf=paired_tests(q2_arms["nested_qwen_ridge"]["cal_bal"]["n25"]["values"], q2_arms["shuffled_nested_qwen_ridge"]["cal_bal"]["n25"]["values"], seed=41),
            way2_alone_cal_nested_vs_50=paired_tests(q2_arms["nested_qwen_ridge"]["cal_bal"]["n25"]["values"], c25_half, seed=42),
            way2_alone_cal_nested_n50_vs_50=paired_tests(q2_arms["nested_qwen_ridge"]["cal_bal"]["n50"]["values"], c50_half, seed=43),
            way2_alone_raw_nested_vs_shuf=paired_tests(q2_arms["nested_qwen_ridge"]["raw_bal"]["n25"]["values"], q2_arms["shuffled_nested_qwen_ridge"]["raw_bal"]["n25"]["values"], seed=44),
            way2_alone_raw_nested_vs_50=paired_tests(q2_arms["nested_qwen_ridge"]["raw_bal"]["n25"]["values"], c25_half, seed=45),
            way2_alone_cal_proc_vs_50=paired_tests(q2_arms["nested_qwen_procrustes"]["cal_bal"]["n25"]["values"], c25_half, seed=46),
            way2_alone_cal_embed_vs_shuf=paired_tests(q2_arms["qwen_embed_ridge"]["cal_bal"]["n25"]["values"], q2_arms["shuffled_qwen_embed_ridge"]["cal_bal"]["n25"]["values"], seed=47),
            way2_alone_cal_embed_vs_50=paired_tests(q2_arms["qwen_embed_ridge"]["cal_bal"]["n25"]["values"], c25_half, seed=48),
            way2_alone_nested_vs_embed=paired_tests(q2_arms["nested_qwen_ridge"]["cal_bal"]["n25"]["values"], q2_arms["qwen_embed_ridge"]["cal_bal"]["n25"]["values"], seed=49),
            way2_alone_vs_sliced_nested_cal=paired_tests(q2_arms["nested_qwen_ridge"]["cal_bal"]["n25"]["values"], q10_arms["nested_qwen_ridge"]["cal"]["way2_from_10way_n25"]["values"], seed=50),
            way2_alone_vs_sliced_nested_raw=paired_tests(q2_arms["nested_qwen_ridge"]["raw_bal"]["n25"]["values"], q10_arms["nested_qwen_ridge"]["raw"]["way2_from_10way_n25"]["values"], seed=51),
            way2_alone_vs_cpu_read=paired_tests(q2_arms["nested_qwen_ridge"]["cal_bal"]["n25"]["values"], cpu_arms["nested_cpu_readable_ridge"]["way2_from_10way_n25"]["values"], seed=52),
        )

        # Clean per-split selection summary table
        per_split_table = []
        for s in range(5):
            s1s = s1_enc["per_split_selection"][s]
            s2s = step2_sel["per_split_nested_qwen_cv"][enc]["splits"][s]
            per_split_table.append(
                dict(
                    split=s,
                    unseen_classes=[classes[c] for c in splits[s]["unseen_classes"]],
                    cpu_all29_layer=s1s["ridge_all29_name"],
                    cpu_all29_lam=s1s["ridge_all29_lam"],
                    cpu_all29_inner_cv=s1s["ridge_all29_inner_cv"],
                    cpu_read_layer=s1s["ridge_read_name"],
                    cpu_read_lam=s1s["ridge_read_lam"],
                    cpu_read_inner_cv=s1s["ridge_read_inner_cv"],
                    qwen_nested_ridge=s2s["nested_qwen_ridge"],
                    qwen_nested_cpuL1_ridge=s2s["nested_qwen_cpuL1_ridge"],
                    qwen_embed_ridge=s2s["qwen_embed_ridge"],
                    qwen_nested_procrustes=s2s["nested_qwen_procrustes"],
                    qwen_embed_procrustes=s2s["qwen_embed_procrustes"],
                )
            )

        enc_out[enc] = dict(
            global_Lstar_name=gl_name,
            per_split_table=per_split_table,
            cpu=cpu_arms,
            cpu_null_100=s1_enc["null_100_shuffles"],
            qwen_10way=q10_arms,
            qwen_2way_alone=q2_arms,
            paired_tests=pt,
        )

    # Full 25-pair breakdown table
    null_bias_all = qwen2_npz["shared__qwen_null_audio__null_bias"].astype(np.float64)
    pairs_25 = []
    for pm in step1_sum["pairs_meta"]:
        pid = pm["pair_id"]
        c1, c2 = pm["c1"], pm["c2"]
        m_pair = np.isin(y, [c1, c2])
        nb_val = float(np.mean(null_bias_all[m_pair]))
        entry = dict(
            **pm,
            null_bias_c1_minus_c2=nb_val,
            oracle_2w_alone_cal=shared_out["qwen_oracle_dasheng_nested"]["2way_alone"]["cal_bal"]["n25"]["values"][pid],
        )
        for enc in ["dasheng", "songmae"]:
            e = enc_out[enc]
            entry[enc] = dict(
                cpu_all29_2w=e["cpu"]["nested_cpu_all29_ridge"]["way2_from_10way_n25"]["values"][pid],
                cpu_read_2w=e["cpu"]["nested_cpu_readable_ridge"]["way2_from_10way_n25"]["values"][pid],
                qwen_nested_10w_sliced_cal=e["qwen_10way"]["nested_qwen_ridge"]["cal"]["way2_from_10way_n25"]["values"][pid],
                qwen_nested_2w_alone_raw_bal=e["qwen_2way_alone"]["nested_qwen_ridge"]["raw_bal"]["n25"]["values"][pid],
                qwen_nested_2w_alone_cal_bal=e["qwen_2way_alone"]["nested_qwen_ridge"]["cal_bal"]["n25"]["values"][pid],
                qwen_embed_2w_alone_cal_bal=e["qwen_2way_alone"]["qwen_embed_ridge"]["cal_bal"]["n25"]["values"][pid],
                qwen_shuf_2w_alone_cal_bal=e["qwen_2way_alone"]["shuffled_nested_qwen_ridge"]["cal_bal"]["n25"]["values"][pid],
            )
        pairs_25.append(entry)

    unified = dict(
        meta=dict(
            experiment="Per-Split Nested Zero-Example Real-Audio Alignment & Hierarchical Decomposition in Frozen Qwen2.5-7B-Instruct",
            split_scheme="5 canonical rotating stratified 40/10 splits (2,000 clips, 50 classes, 25 same-category pairs)",
            leakage_protocol="100% strictly per-split nested: Oracle readable pool, layer L*(s), lambda*(s), and radial recipe*(s) chosen strictly inside split s's 40 seen classes",
        ),
        per_split_seen_oracle=step2_sel["per_split_seen_oracle"],
        shared=shared_out,
        encoders=enc_out,
        pairs_25_breakdown=pairs_25,
    )

    json_path = OUT_DIR / "nested_and_decomp_results.json"
    json_path.write_text(json.dumps(unified, indent=2) + "\n")
    print(f"[step3] Saved {json_path.name} ({json_path.stat().st_size/(1024*1024):.2f} MB)", flush=True)

    write_per_clip_10way_csv(cpu_npz, qwen10_npz, y, fold, files, classes, splits, OUT_DIR / "predictions_10way_per_clip.csv")
    write_per_clip_2way_csv(qwen2_npz, y, fold, files, classes, OUT_DIR / "predictions_2way_pair_alone_per_clip.csv")
    make_figure(unified, OUT_DIR / "fig_hierarchical_decomp.png")

    # Print comprehensive console tables so we can write a crisp, exact RESULTS_NESTED_DECOMP.md
    for enc in ["dasheng", "songmae"]:
        e = enc_out[enc]
        gl = e["global_Lstar_name"]
        print(f"\n================ {enc.upper()} PER-SPLIT NESTED CHOICES ================")
        for r in e["per_split_table"]:
            nr = r["qwen_nested_ridge"]
            np_ = r["qwen_nested_procrustes"]
            er = r["qwen_embed_ridge"]
            print(
                f"  Split {r['split']} | CPU all29={r['cpu_all29_layer']:3s}(lam={r['cpu_all29_lam']}) "
                f"| CPU read={r['cpu_read_layer']:3s}(lam={r['cpu_read_lam']}) "
                f"| Qwen nested R=({nr['layer_name']}, lam={nr['lam']}, {nr['recipe']}, inCal={nr['qwen_inner_cal']*100:.1f}%) "
                f"| Qwen nested P=({np_['layer_name']}, {np_['recipe']}) "
                f"| Qwen emb R=({er['recipe']})"
            )

        print(f"\n================ {enc.upper()} HIERARCHICAL DECOMPOSITION ================")
        print(f"  {'Condition':32s} | {'10w (n=50)':>14s} | {'5w pred':>8s} | {'5w sum':>8s} | {'2w sl(n25)':>14s} | {'2w alone raw':>14s} | {'2w alone cal':>14s}")
        def _fmt(st):
            return f"{st['mean']*100:5.2f}±{st['se']*100:4.2f}%"
        for cname in ["nested_cpu_all29_ridge", "nested_cpu_readable_ridge", "cpu_embed_ridge", f"cpu_global_{gl}_ridge", "nested_cpu_readable_procrustes"]:
            c = e["cpu"][cname]
            print(f"  {cname:32s} | {_fmt(c['top1_10way']):>14s} | {c['cat5_from_pred']['mean']*100:7.2f}% | {c['cat5_from_catsum']['mean']*100:7.2f}% | {_fmt(c['way2_from_10way_n25']):>14s} | {'(same)':>14s} | {'(same)':>14s}")
        for aname in ["nested_qwen_ridge", "nested_qwen_cpuL1_ridge", f"qwen_global_{gl}_ridge", "nested_qwen_procrustes", "qwen_embed_ridge", "qwen_embed_procrustes", "shuffled_nested_qwen_ridge", "shuffled_qwen_embed_ridge"]:
            q10_c = e["qwen_10way"][aname]["cal"]
            q10_r = e["qwen_10way"][aname]["raw"]
            q2_rb = e["qwen_2way_alone"][aname]["raw_bal"]["n25"]
            q2_cb = e["qwen_2way_alone"][aname]["cal_bal"]["n25"]
            print(f"  {aname + ' [cal]':32s} | {_fmt(q10_c['top1_10way']):>14s} | {q10_c['cat5_from_pred']['mean']*100:7.2f}% | {q10_c['cat5_from_catsum']['mean']*100:7.2f}% | {_fmt(q10_c['way2_from_10way_n25']):>14s} | {_fmt(q2_rb):>14s} | {_fmt(q2_cb):>14s}")
            if aname in ("nested_qwen_ridge", "qwen_embed_ridge"):
                print(f"  {aname + ' [raw]':32s} | {_fmt(q10_r['top1_10way']):>14s} | {q10_r['cat5_from_pred']['mean']*100:7.2f}% | {q10_r['cat5_from_catsum']['mean']*100:7.2f}% | {_fmt(q10_r['way2_from_10way_n25']):>14s} | {'---':>14s} | {'---':>14s}")

        print(f"\n  --- Key Paired Tests ({enc.upper()}) ---")
        for k, v in e["paired_tests"].items():
            print(f"    {k:36s}: diff={v['mean_diff']*100:+6.2f}±{v['se_diff']*100:4.2f}% | wilcox_p={v['wilcoxon_p']:.3e} | perm_p={v['perm_p']:.4f}")

    print("\n================ SHARED CONTROLS ================")
    for sname in ["qwen_null_audio", "qwen_oracle_embed", "qwen_oracle_dasheng_nested", "qwen_oracle_songmae_nested"]:
        s10 = shared_out[sname]["10way"]
        s2 = shared_out[sname]["2way_alone"]
        print(
            f"  {sname:28s} | 10w raw={s10['raw']['top1_10way']['mean']*100:5.2f}% cal={s10['cal']['top1_10way']['mean']*100:5.2f}% | "
            f"5w cal={s10['cal']['cat5_from_pred']['mean']*100:5.2f}% | 2w_sl cal={s10['cal']['way2_from_10way_n25']['mean']*100:5.2f}% | "
            f"2w_alone raw_bal={s2['raw_bal']['n25']['mean']*100:5.2f}% cal_bal={s2['cal_bal']['n25']['mean']*100:5.2f}%"
        )

    print(f"\n[step3] Done in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
