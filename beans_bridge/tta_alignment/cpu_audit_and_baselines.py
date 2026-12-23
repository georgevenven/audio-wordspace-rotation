"""Pure-CPU audit & embedding-space alignment baselines (ZERO GPU usage!).

Addresses user-mandated fixes (3), (4), and (5) BEFORE any further GPU runs:
  (3) Leakage-free separate-centering synthetic->real audit across ESC-50 5-fold CV
      (for each test fold f in 1..5, real test clips are centered ONLY by the mean of
      the 1,600 unlabeled real clips strictly outside fold f: fold != f).
  (4) Five rotating 40/10 splits partitioning all 50 ESC-50 classes into 5 disjoint
      10-class held-out blocks — BOTH exact icl_alignment splits AND stratified (c % 5 == s)
      — plus seen-only nested hyperparameter/target selection (ZERO peeking at unseen classes!).
  (5) CPU embedding-space Procrustes & LOCO-CV Ridge on frozen Qwen2.5-7B embed_tokens
      (loaded read-only from icl_alignment/_hf_cache safetensors on CPU!) comparing:
        - real_procrustes / real_ridge (fitted on 40 real seen classes)
        - synth_procrustes / synth_ridge (raw vs leakage-free separate centering on unlabeled seen real clips)
        - synth_shuffled_procrustes / synth_shuffled_ridge (deranged control)
      for both Dasheng (768d) and SongMAE (1536d).
"""
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Strictly CPU-only!
os.environ["TOKENIZERS_PARALLELISM"] = "false"

BASE_DIR = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT_DIR = BASE_DIR / "beans_bridge" / "tta_alignment"
QWEN_SNAP_GLOB = BASE_DIR / "beans_bridge" / "icl_alignment" / "_hf_cache" / "hub" / "models--Qwen--Qwen2.5-7B-Instruct" / "snapshots"

sys.path.insert(0, str(OUT_DIR))

import numpy as np
from safetensors import safe_open
from transformers import AutoTokenizer

from common_tta import (
    BIO_TAXA,
    ESC50_BIO_CLASS_TO_TAXON,
    MACRO_CATEGORIES,
    bootstrap_ci,
    eval_kway_scores,
    fit_procrustes,
    fit_ridge_loco_cv_prototypes,
    l2_norm,
    load_esc50_features,
    make_splits,
    save_json,
)


def load_qwen_embed_tokens_cpu(classes):
    """Read ONLY model.embed_tokens.weight and tokenizer from icl_alignment's cached snapshot on CPU."""
    snaps = sorted(QWEN_SNAP_GLOB.glob("*"))
    assert len(snaps) >= 1, f"No Qwen2.5-7B snapshot found under {QWEN_SNAP_GLOB}"
    snap = snaps[0]
    index = json.loads((snap / "model.safetensors.index.json").read_text())
    shard_name = index["weight_map"]["model.embed_tokens.weight"]
    with safe_open(str(snap / shard_name), framework="pt", device="cpu") as f:
        E_cpu = f.get_tensor("model.embed_tokens.weight").float().numpy()

    tokenizer = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)

    V = E_cpu.shape[0]
    row_norms = np.linalg.norm(E_cpu, axis=1)
    lo, hi = min(1024, V // 10), int(V * 0.90)
    pool = np.flatnonzero(row_norms[lo:hi] > 1e-6) + lo
    rng = np.random.default_rng(35188)
    pool_ids = rng.choice(pool, size=min(4096, len(pool)), replace=False)
    median_norm = float(np.median(row_norms[pool_ids]))

    ctx_base = tokenizer.encode("Listen to this sound:", add_special_tokens=False)
    embed_mean = []
    embed_unit_avg = []
    for cname in classes:
        full = tokenizer.encode(f"Listen to this sound: {cname}", add_special_tokens=False)
        assert full[: len(ctx_base)] == ctx_base
        toks = full[len(ctx_base) :]
        vecs = E_cpu[toks].astype(np.float64)
        embed_mean.append(vecs.mean(axis=0))
        embed_unit_avg.append(l2_norm(l2_norm(vecs).mean(axis=0)) * median_norm)

    macro_embed = []
    for mname in MACRO_CATEGORIES:
        full = tokenizer.encode(f"Listen to this sound: {mname}", add_special_tokens=False)
        toks = full[len(ctx_base) :]
        macro_embed.append(E_cpu[toks].astype(np.float64).mean(axis=0))

    bio_embed = []
    for tname in BIO_TAXA:
        full = tokenizer.encode(f"Listen to this sound: {tname}", add_special_tokens=False)
        toks = full[len(ctx_base) :]
        bio_embed.append(E_cpu[toks].astype(np.float64).mean(axis=0))

    return dict(
        snapshot=str(snap),
        median_norm=median_norm,
        embed_mean=np.stack(embed_mean, axis=0),
        embed_unit_avg=np.stack(embed_unit_avg, axis=0),
        macro_embed=np.stack(macro_embed, axis=0),
        bio_embed=np.stack(bio_embed, axis=0),
    )


def make_stratified_mod5_splits(y, classes):
    """5 rotating 40/10 splits via c % 5 == s (exact 2 classes per ESC-50 macro-category in every split)."""
    splits = []
    for s in range(5):
        unseen_cls = sorted(c for c in range(50) if c % 5 == s)
        seen_cls = sorted(c for c in range(50) if c % 5 != s)
        rng = np.random.default_rng(50000 + s * 97)
        heldout_seen_idx, real_fit_train_idx = [], []
        for c in seen_cls:
            c_perm = rng.permutation(np.flatnonzero(y == c))
            heldout_seen_idx.append(c_perm[10:20])
            real_fit_train_idx.append(np.concatenate([c_perm[:10], c_perm[20:]]))
        unseen_idx = rng.permutation(np.flatnonzero(np.isin(y, unseen_cls)))
        all_seen_idx = np.flatnonzero(np.isin(y, seen_cls))
        seen_arr = np.array(seen_cls, dtype=np.int64)
        while True:
            shuf = rng.permutation(seen_arr)
            if not np.any(shuf == seen_arr):
                break
        splits.append(
            dict(
                split_id=f"mod5_split_{s}",
                split_seed=s,
                is_random_cv=True,
                seen_classes=seen_cls,
                unseen_classes=unseen_cls,
                heldout_seen_idx=np.concatenate(heldout_seen_idx),
                real_fit_train_idx=np.concatenate(real_fit_train_idx),
                unseen_idx=unseen_idx,
                all_seen_idx=all_seen_idx,
                shuffled_class_map={int(a): int(b) for a, b in zip(seen_arr, shuf)},
            )
        )
    return splits


# =============================================================================
# PART (3): LEAKAGE-FREE SEPARATE-CENTERING SYNTHETIC->REAL AUDIT
# =============================================================================


def audit_leakage_free_5fold(synth_vecs, synth_y, real_vecs, real_y, fold_arr, classes, enc_name):
    """Compare raw vs leakage-free 5-fold separate centering on ESC-50 (2,000 real clips).
    For each ESC-50 test fold f in 1..5:
      - Synthetic prototypes centered by mu_synth = mean(synth_protos)
      - Real test clips (fold == f) centered ONLY by mu_real_tr(f) = mean(X_real[fold != f])
        (1,600 unlabeled real clips strictly outside fold f — ZERO test-fold leakage, ZERO labels!)
    """
    n_cls = len(classes)
    synth_protos = l2_norm(np.stack([synth_vecs[synth_y == c].mean(0) for c in range(n_cls)]))
    mu_synth_proto = synth_protos.mean(axis=0, keepdims=True)
    mu_synth_clips = synth_vecs.mean(axis=0, keepdims=True)
    synth_protos_c = l2_norm(synth_protos - mu_synth_proto)
    synth_protos_c_clipmu = l2_norm(synth_protos - mu_synth_clips)

    # 1. Raw (uncentered)
    sims_raw = real_vecs @ synth_protos.T
    pred_raw = np.argmax(sims_raw, axis=1)
    top5_raw = np.array([real_y[i] in np.argsort(-sims_raw[i])[:5] for i in range(len(real_y))], dtype=np.float64)
    real_cents_all = l2_norm(np.stack([real_vecs[real_y == c].mean(0) for c in range(n_cls)]))
    cos_raw = synth_protos @ real_cents_all.T
    off_mask = ~np.eye(n_cls, dtype=bool)

    raw_fold_accs = [float(np.mean(pred_raw[fold_arr == f] == real_y[fold_arr == f])) for f in range(1, 6)]

    # 2. Leakage-free 5-fold separate centering (strictly fold != f unlabeled real mean!)
    sims_lf = np.zeros_like(sims_raw)
    sims_lf_clipmu = np.zeros_like(sims_raw)
    lf_fold_accs = []
    lf_fold_top5 = []
    lf_fold_macro = []
    lf_diag_cos = []
    lf_off_cos = []
    lf_proto_match1 = []
    lf_proto_match5 = []

    for f in range(1, 6):
        te = fold_arr == f
        tr = ~te
        assert np.sum(te) == 400 and np.sum(tr) == 1600
        # Strictly unlabeled mean of non-test folds!
        mu_real_tr = real_vecs[tr].mean(axis=0, keepdims=True)
        X_te_c = l2_norm(real_vecs[te] - mu_real_tr)

        sf = X_te_c @ synth_protos_c.T
        sims_lf[te] = sf
        sims_lf_clipmu[te] = X_te_c @ synth_protos_c_clipmu.T

        p_f = np.argmax(sf, axis=1)
        y_f = real_y[te]
        lf_fold_accs.append(float(np.mean(p_f == y_f)))
        lf_fold_top5.append(float(np.mean([y_f[i] in np.argsort(-sf[i])[:5] for i in range(len(y_f))])))
        lf_fold_macro.append(float(np.mean((p_f // 10) == (y_f // 10))))

        # Fold-test real centroids centered by training-fold unlabeled mean
        rc_f = l2_norm(np.stack([X_te_c[y_f == c].mean(0) for c in range(n_cls)]))
        cm_f = synth_protos_c @ rc_f.T
        lf_diag_cos.append(float(np.diag(cm_f).mean()))
        lf_off_cos.append(float(cm_f[off_mask].mean()))
        lf_proto_match1.append(float(np.mean(np.argmax(cm_f, axis=1) == np.arange(n_cls))))
        lf_proto_match5.append(float(np.mean([c in np.argsort(-cm_f[c])[:5] for c in range(n_cls)])))

    pred_lf = np.argmax(sims_lf, axis=1)
    top5_lf = np.array([real_y[i] in np.argsort(-sims_lf[i])[:5] for i in range(len(real_y))], dtype=np.float64)
    pred_lf_clipmu = np.argmax(sims_lf_clipmu, axis=1)

    # Diagnostic comparison: real-centroid 5-fold CV upper bound (real->real)
    real_upper_raw = []
    real_upper_cen = []
    for f in range(1, 6):
        te = fold_arr == f
        tr = ~te
        rc_tr = l2_norm(np.stack([real_vecs[tr & (real_y == c)].mean(0) for c in range(n_cls)]))
        real_upper_raw.append(float(np.mean(np.argmax(real_vecs[te] @ rc_tr.T, axis=1) == real_y[te])))
        mu_tr = real_vecs[tr].mean(axis=0, keepdims=True)
        rc_tr_c = l2_norm(rc_tr - mu_tr)
        X_te_c = l2_norm(real_vecs[te] - mu_tr)
        real_upper_cen.append(float(np.mean(np.argmax(X_te_c @ rc_tr_c.T, axis=1) == real_y[te])))

    return dict(
        encoder=enc_name,
        raw=dict(
            acc_50way=float(np.mean(pred_raw == real_y)),
            acc_50way_ci95=list(bootstrap_ci(pred_raw == real_y)),
            fold_sd=float(np.std(raw_fold_accs, ddof=1)),
            per_fold=[round(x, 4) for x in raw_fold_accs],
            top5_50way=float(np.mean(top5_raw)),
            macro_5way=float(np.mean((pred_raw // 10) == (real_y // 10))),
            diag_cos=float(np.diag(cos_raw).mean()),
            off_diag_cos=float(cos_raw[off_mask].mean()),
            cos_gap=float(np.diag(cos_raw).mean() - cos_raw[off_mask].mean()),
            proto_match1=float(np.mean(np.argmax(cos_raw, axis=1) == np.arange(n_cls))),
            proto_match5=float(np.mean([c in np.argsort(-cos_raw[c])[:5] for c in range(n_cls)])),
        ),
        leakage_free_separate_centered=dict(
            acc_50way=float(np.mean(pred_lf == real_y)),
            acc_50way_ci95=list(bootstrap_ci(pred_lf == real_y)),
            acc_50way_clipmu=float(np.mean(pred_lf_clipmu == real_y)),
            fold_sd=float(np.std(lf_fold_accs, ddof=1)),
            per_fold=[round(x, 4) for x in lf_fold_accs],
            top5_50way=float(np.mean(top5_lf)),
            macro_5way=float(np.mean((pred_lf // 10) == (real_y // 10))),
            diag_cos=float(np.mean(lf_diag_cos)),
            off_diag_cos=float(np.mean(lf_off_cos)),
            cos_gap=float(np.mean(lf_diag_cos) - np.mean(lf_off_cos)),
            proto_match1=float(np.mean(lf_proto_match1)),
            proto_match5=float(np.mean(lf_proto_match5)),
        ),
        real_5fold_centroid_upper_bound=dict(
            raw_50way=float(np.mean(real_upper_raw)),
            centered_50way=float(np.mean(real_upper_cen)),
        ),
    )


def audit_bio_leakage_free(bio_synth_vecs, bio_synth_y, real_vecs, real_y):
    """5-fold stratified leakage-free separate-centering audit on 4-way wildlife taxon."""
    synth_protos = l2_norm(np.stack([bio_synth_vecs[bio_synth_y == t].mean(0) for t in range(4)]))
    synth_protos_c = l2_norm(synth_protos - synth_protos.mean(0, keepdims=True))

    pred_raw = np.argmax(real_vecs @ synth_protos.T, axis=1)
    # Build deterministic 5-fold stratified folds
    fold_arr = np.zeros(len(real_y), dtype=np.int64)
    for t in range(4):
        idx = np.flatnonzero(real_y == t)
        for i, pos in enumerate(idx):
            fold_arr[pos] = i % 5

    pred_lf = np.zeros(len(real_y), dtype=np.int64)
    real_upper = np.zeros(len(real_y), dtype=np.int64)
    for f in range(5):
        te = fold_arr == f
        tr = ~te
        mu_tr = real_vecs[tr].mean(0, keepdims=True)
        X_te_c = l2_norm(real_vecs[te] - mu_tr)
        pred_lf[te] = np.argmax(X_te_c @ synth_protos_c.T, axis=1)
        rc_tr_c = l2_norm(np.stack([real_vecs[tr & (real_y == t)].mean(0) for t in range(4)]) - mu_tr)
        real_upper[te] = np.argmax(X_te_c @ rc_tr_c.T, axis=1)

    return dict(
        n_clips=int(len(real_y)),
        raw_4way=float(np.mean(pred_raw == real_y)),
        leakage_free_sep_cen_4way=float(np.mean(pred_lf == real_y)),
        real_5fold_centroid_4way=float(np.mean(real_upper == real_y)),
    )


# =============================================================================
# PART (4) & (5): CPU EMBEDDING-SPACE PROCRUSTES & RIDGE ON 5 ROTATING SPLITS
# =============================================================================


def eval_map_cosine(X_test, true_local, cand_Y, fitted_map, test_mu_x=None):
    """Apply fitted_map (centered on test_mu_x if provided, else fitted_map['mu_x']) and
    evaluate seen-mean-centered cosine (using ONLY fitted_map['mu_y']) and raw cosine.
    """
    mu_in = fitted_map["mu_x"] if test_mu_x is None else test_mu_x
    Y_hat_c = l2_norm((X_test - mu_in) @ fitted_map["W"])
    cand_c = l2_norm(cand_Y - fitted_map["mu_y"][None, :])
    m_cen = eval_kway_scores(Y_hat_c @ cand_c.T, true_local)
    preds_cen = np.argmax(Y_hat_c @ cand_c.T, axis=1)

    Y_hat_raw = l2_norm((X_test - mu_in) @ fitted_map["W"] + fitted_map["mu_y"][None, :])
    cand_raw = l2_norm(cand_Y)
    m_raw = eval_kway_scores(Y_hat_raw @ cand_raw.T, true_local)

    m_cen["raw_cos_top1"] = m_raw["top1"]
    m_cen["raw_cos_rank"] = m_raw["mean_rank"]
    return m_cen, (preds_cen == true_local)


def eval_partition_cpu(X_real, y, macro_y, synth_protos, target_vecs, macro_vecs, splits, enc_name, part_name):
    """Evaluate real-audio & synthetic-audio Procrustes & Ridge across all 5 rotating 40/10 splits on CPU.

    Leakage-free separate centering for synthetic maps:
      - Synthetic prototypes are centered on mu_synth_seen = mean(synth_protos[seen_cls])
      - Real unseen test clips are centered ONLY on mu_real_seen = mean(X_real[all_seen_idx])
        (1,600 unlabeled real clips strictly from the 40 seen classes — ZERO unseen clips, ZERO labels!)
    """
    methods = [
        "real_procrustes",
        "real_ridge",
        "synth_procrustes_raw",
        "synth_procrustes_sep_cen",
        "synth_ridge_raw",
        "synth_ridge_sep_cen",
        "synth_shuffled_procrustes_raw",
        "synth_shuffled_procrustes_sep_cen",
        "synth_shuffled_ridge_sep_cen",
    ]
    per_split = {}
    agg_hits_10 = {m: [] for m in methods}
    agg_hits_macro = {m: [] for m in methods}
    agg_hits_40seen = {m: [] for m in methods}
    agg_metrics_10 = {m: [] for m in methods}
    agg_metrics_macro = {m: [] for m in methods}
    agg_metrics_40seen = {m: [] for m in methods}

    for sp in splits:
        sid = sp["split_id"]
        seen_cls = sp["seen_classes"]
        unseen_cls = sp["unseen_classes"]
        seen_arr = np.array(seen_cls, dtype=np.int64)
        shuf_arr = np.array([sp["shuffled_class_map"][int(c)] for c in seen_cls], dtype=np.int64)

        # Unlabeled real mean strictly from the 40 SEEN classes (ZERO unseen clips!)
        mu_real_seen = X_real[sp["all_seen_idx"]].mean(axis=0)
        # Real seen class centroids (40 classes, ZERO unseen clips!)
        real_cents_seen = l2_norm(np.stack([X_real[y == c].mean(0) for c in seen_cls]))
        # Real disjoint seen class centroids for Task 4 (30 train clips/class disjoint from 10 heldout_seen_idx)
        r_tr = sp["real_fit_train_idx"]
        real_cents_disjoint = l2_norm(np.stack([X_real[r_tr[y[r_tr] == c]].mean(0) for c in seen_cls]))
        mu_real_disjoint = X_real[r_tr].mean(axis=0)

        X_s = synth_protos[seen_arr]
        Y_true = target_vecs[seen_arr]
        Y_shuf = target_vecs[shuf_arr]

        # Fit closed-form maps on 40 seen classes ONLY
        m_real_p = fit_procrustes(real_cents_seen, Y_true)
        m_real_r = fit_ridge_loco_cv_prototypes(real_cents_seen, Y_true)
        m_real_p_t4 = fit_procrustes(real_cents_disjoint, Y_true)
        m_real_r_t4 = fit_ridge_loco_cv_prototypes(real_cents_disjoint, Y_true)

        m_synth_p = fit_procrustes(X_s, Y_true)
        m_synth_r = fit_ridge_loco_cv_prototypes(X_s, Y_true)
        m_shuf_p = fit_procrustes(X_s, Y_shuf)
        m_shuf_r = fit_ridge_loco_cv_prototypes(X_s, Y_shuf)

        # Test sets
        u_idx = sp["unseen_idx"]
        X_u = X_real[u_idx]
        c2l_u = {int(c): i for i, c in enumerate(unseen_cls)}
        y_u_local = np.array([c2l_u[int(c)] for c in y[u_idx]], dtype=np.int64)
        y_u_macro = macro_y[u_idx]
        Y_unseen = target_vecs[unseen_cls]

        h_idx = sp["heldout_seen_idx"]
        X_h = X_real[h_idx]
        c2l_s = {int(c): i for i, c in enumerate(seen_cls)}
        y_h_local = np.array([c2l_s[int(c)] for c in y[h_idx]], dtype=np.int64)

        # Also test centering real centroids by mu_real_seen vs centroid mean (note: with balanced 40 clips/class,
        # real_cents_seen.mean(0) is nearly identical to mu_real_seen, and both use strictly seen classes!)
        specs = [
            ("real_procrustes", m_real_p, None, m_real_p_t4, None),
            ("real_ridge", m_real_r, None, m_real_r_t4, None),
            ("synth_procrustes_raw", m_synth_p, None, m_synth_p, None),
            ("synth_procrustes_sep_cen", m_synth_p, mu_real_seen, m_synth_p, mu_real_disjoint),
            ("synth_ridge_raw", m_synth_r, None, m_synth_r, None),
            ("synth_ridge_sep_cen", m_synth_r, mu_real_seen, m_synth_r, mu_real_disjoint),
            ("synth_shuffled_procrustes_raw", m_shuf_p, None, m_shuf_p, None),
            ("synth_shuffled_procrustes_sep_cen", m_shuf_p, mu_real_seen, m_shuf_p, mu_real_disjoint),
            ("synth_shuffled_ridge_sep_cen", m_shuf_r, mu_real_seen, m_shuf_r, mu_real_disjoint),
        ]

        sp_res = dict(
            split_id=sid,
            unseen_classes=unseen_cls,
            ridge_lambdas=dict(
                real=m_real_r["best_lambda"],
                synth=m_synth_r["best_lambda"],
                shuf=m_shuf_r["best_lambda"],
            ),
            methods={},
        )
        for mname, fm_u, mu_u, fm_h, mu_h in specs:
            m10, h10 = eval_map_cosine(X_u, y_u_local, Y_unseen, fm_u, test_mu_x=mu_u)
            mmac, hmac = eval_map_cosine(X_u, y_u_macro, macro_vecs, fm_u, test_mu_x=mu_u)
            m40, h40 = eval_map_cosine(X_h, y_h_local, Y_true, fm_h, test_mu_x=mu_h)
            sp_res["methods"][mname] = dict(unseen_10way=m10, unseen_5way_macro=mmac, seen_40way=m40)
            agg_hits_10[mname].append(h10)
            agg_hits_macro[mname].append(hmac)
            agg_hits_40seen[mname].append(h40)
            agg_metrics_10[mname].append(m10)
            agg_metrics_macro[mname].append(mmac)
            agg_metrics_40seen[mname].append(m40)

        per_split[sid] = sp_res

    summary = {}
    for mname in methods:
        h10_all = np.concatenate(agg_hits_10[mname])
        hmac_all = np.concatenate(agg_hits_macro[mname])
        h40_all = np.concatenate(agg_hits_40seen[mname])
        t1_10 = [x["top1"] for x in agg_metrics_10[mname]]
        t3_10 = [x["top3"] for x in agg_metrics_10[mname]]
        rk_10 = [x["mean_rank"] for x in agg_metrics_10[mname]]
        cal_10 = [x["cal_top1"] for x in agg_metrics_10[mname]]
        raw_10 = [x["raw_cos_top1"] for x in agg_metrics_10[mname]]
        t1_mac = [x["top1"] for x in agg_metrics_macro[mname]]
        t1_40 = [x["top1"] for x in agg_metrics_40seen[mname]]

        summary[mname] = dict(
            unseen_10way_top1=float(np.mean(t1_10)),
            unseen_10way_sd=float(np.std(t1_10, ddof=1)),
            unseen_10way_ci95=[round(x, 4) for x in bootstrap_ci(h10_all)],
            unseen_10way_per_split=[round(x, 4) for x in t1_10],
            unseen_10way_top3=float(np.mean(t3_10)),
            unseen_10way_mean_rank=float(np.mean(rk_10)),
            unseen_10way_cal_top1=float(np.mean(cal_10)),
            unseen_10way_raw_cos_top1=float(np.mean(raw_10)),
            unseen_5way_macro_top1=float(np.mean(t1_mac)),
            unseen_5way_macro_ci95=[round(x, 4) for x in bootstrap_ci(hmac_all)],
            seen_40way_top1=float(np.mean(t1_40)),
            seen_40way_ci95=[round(x, 4) for x in bootstrap_ci(h40_all)],
            n_total_unseen=int(len(h10_all)),
        )

    return dict(encoder=enc_name, partition=part_name, summary=summary, splits=per_split)


def nested_seen_only_target_selection(X_real, y, synth_protos, targets, sp0):
    """Demonstrate strict SEEN-ONLY nested 5-fold CV (32 seen -> 8 held-out SEEN classes)
    for choosing target representation (embed_mean vs embed_unit_avg) with ZERO peeking at unseen classes!
    """
    seen_cls = sp0["seen_classes"]
    rng = np.random.default_rng(777)
    perm = rng.permutation(seen_cls)
    res = {}
    for tname in ["embed_mean", "embed_unit_avg"]:
        Y_all = targets[tname]
        accs_real_p, accs_real_r, accs_synth_p, accs_synth_r = [], [], [], []
        for f in range(5):
            val_cls = sorted(int(c) for c in perm[f * 8 : (f + 1) * 8])
            tr_cls = sorted(int(c) for c in seen_cls if c not in val_cls)
            tr_arr = np.array(tr_cls, dtype=np.int64)
            rc_tr = l2_norm(np.stack([X_real[y == c].mean(0) for c in tr_cls]))
            mu_tr = X_real[np.isin(y, tr_cls)].mean(0)
            Y_tr = Y_all[tr_arr]
            Y_val = Y_all[val_cls]

            val_idx = np.flatnonzero(np.isin(y, val_cls))
            X_val = X_real[val_idx]
            c2l = {int(c): i for i, c in enumerate(val_cls)}
            y_val = np.array([c2l[int(c)] for c in y[val_idx]], dtype=np.int64)

            mrp = fit_procrustes(rc_tr, Y_tr)
            mrr = fit_ridge_loco_cv_prototypes(rc_tr, Y_tr)
            msp = fit_procrustes(synth_protos[tr_arr], Y_tr)
            msr = fit_ridge_loco_cv_prototypes(synth_protos[tr_arr], Y_tr)

            accs_real_p.append(eval_map_cosine(X_val, y_val, Y_val, mrp)[0]["top1"])
            accs_real_r.append(eval_map_cosine(X_val, y_val, Y_val, mrr)[0]["top1"])
            accs_synth_p.append(eval_map_cosine(X_val, y_val, Y_val, msp, test_mu_x=mu_tr)[0]["top1"])
            accs_synth_r.append(eval_map_cosine(X_val, y_val, Y_val, msr, test_mu_x=mu_tr)[0]["top1"])

        res[tname] = dict(
            real_procrustes_8way=float(np.mean(accs_real_p)),
            real_ridge_8way=float(np.mean(accs_real_r)),
            synth_procrustes_sep_8way=float(np.mean(accs_synth_p)),
            synth_ridge_sep_8way=float(np.mean(accs_synth_r)),
        )
    return res


def main():
    esc = load_esc50_features()
    classes = esc["classes"]
    sz = np.load(OUT_DIR / "synth_features.npz", allow_pickle=True)
    synth_dash = sz["dasheng"].astype(np.float64)
    synth_song = sz["songmae"].astype(np.float64)
    synth_y = sz["target"].astype(np.int64)

    bz = np.load(OUT_DIR / "bio_features.npz", allow_pickle=True)
    bio_synth_dash = bz["synth_dasheng"].astype(np.float64)
    bio_synth_y = bz["synth_y"].astype(np.int64)
    beans_real_dash = bz["beans_real_dasheng"].astype(np.float64)
    beans_real_y = bz["beans_real_y"].astype(np.int64)

    # -------------------------------------------------------------------------
    # (3) Leakage-free separate-centering synthetic->real audit (AudioLDM1 on disk)
    # -------------------------------------------------------------------------
    print("=" * 80)
    print("ITEM (3): LEAKAGE-FREE 5-FOLD SEPARATE-CENTERING AUDIT (AudioLDM1 on disk)")
    print("=" * 80)
    aud_dash = audit_leakage_free_5fold(synth_dash, synth_y, esc["dasheng"], esc["y"], esc["fold"], classes, "dasheng")
    aud_song = audit_leakage_free_5fold(synth_song, synth_y, esc["songmae"], esc["y"], esc["fold"], classes, "songmae")

    for name, a in [("Dasheng (768d)", aud_dash), ("SongMAE (1536d)", aud_song)]:
        r = a["raw"]
        c = a["leakage_free_separate_centered"]
        u = a["real_5fold_centroid_upper_bound"]
        print(
            f"{name}:\n"
            f"  RAW (uncentered):          50-way={100*r['acc_50way']:.2f}% (top5={100*r['top5_50way']:.2f}%, 5-macro={100*r['macro_5way']:.2f}%, diag_cos={r['diag_cos']:.4f}, off={r['off_diag_cos']:.4f}, gap=+{r['cos_gap']:.4f}, proto@1={100*r['proto_match1']:.1f}%)\n"
            f"  LEAKAGE-FREE SEP-CENTERED: 50-way={100*c['acc_50way']:.2f}% ± {100*c['fold_sd']:.2f}% (clip-mu={100*c['acc_50way_clipmu']:.2f}%, top5={100*c['top5_50way']:.2f}%, 5-macro={100*c['macro_5way']:.2f}%, diag_cos={c['diag_cos']:.4f}, off={c['off_diag_cos']:.4f}, gap=+{c['cos_gap']:.4f}, proto@1={100*c['proto_match1']:.1f}%)\n"
            f"    Per-fold 50-way (LF-cen): {[round(100*x, 1) for x in c['per_fold']]}\n"
            f"  Real->Real 5-fold centroid upper bound: raw={100*u['raw_50way']:.2f}%, cen={100*u['centered_50way']:.2f}%"
        )

    # Bioacoustics leakage-free audit
    esc_bio_idx, esc_bio_y = [], []
    for cid, cname in enumerate(classes):
        if cname in ESC50_BIO_CLASS_TO_TAXON:
            idx = np.flatnonzero(esc["y"] == cid)
            esc_bio_idx.append(idx)
            esc_bio_y.append(np.full(len(idx), ESC50_BIO_CLASS_TO_TAXON[cname], dtype=np.int64))
    esc_bio_idx = np.concatenate(esc_bio_idx)
    esc_bio_y = np.concatenate(esc_bio_y)

    bio_aud_beans = audit_bio_leakage_free(bio_synth_dash, bio_synth_y, beans_real_dash, beans_real_y)
    bio_aud_esc = audit_bio_leakage_free(bio_synth_dash, bio_synth_y, esc["dasheng"][esc_bio_idx], esc_bio_y)
    print(
        f"Bioacoustics 4-Taxon (Dasheng, chance=25%):\n"
        f"  BEANS-Next (200):   raw={100*bio_aud_beans['raw_4way']:.1f}%, LF sep-cen={100*bio_aud_beans['leakage_free_sep_cen_4way']:.1f}%, real 5-fold={100*bio_aud_beans['real_5fold_centroid_4way']:.1f}%\n"
        f"  ESC-50 Anim (480):  raw={100*bio_aud_esc['raw_4way']:.1f}%, LF sep-cen={100*bio_aud_esc['leakage_free_sep_cen_4way']:.1f}%, real 5-fold={100*bio_aud_esc['real_5fold_centroid_4way']:.1f}%"
    )

    # -------------------------------------------------------------------------
    # (4) & (5): CPU Embedding-Space Alignment on Qwen2.5-7B embed_tokens
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("ITEMS (4) & (5): CPU QWEN2.5-7B EMBED_TOKENS ALIGNMENT (5 ROTATING 40/10 SPLITS)")
    print("=" * 80)
    targets = load_qwen_embed_tokens_cpu(classes)
    print(f"Loaded Qwen2.5-7B embed_tokens on CPU from {targets['snapshot']} (median_norm={targets['median_norm']:.4f})")

    synth_dash_protos = l2_norm(np.stack([synth_dash[synth_y == c].mean(0) for c in range(50)]))
    synth_song_protos = l2_norm(np.stack([synth_song[synth_y == c].mean(0) for c in range(50)]))

    splits_icl = make_splits(esc["y"], classes)[:5]  # Exact 5 rotating 40/10 splits matching icl_alignment!
    splits_mod5 = make_stratified_mod5_splits(esc["y"], classes)  # Stratified c % 5 == s rotating 40/10 splits!

    # Strict seen-only nested CV target check (32 seen -> 8 held-out SEEN classes)
    seen_only_check = nested_seen_only_target_selection(esc["dasheng"], esc["y"], synth_dash_protos, targets, splits_icl[0])
    print("\nStrict SEEN-ONLY Nested CV (Split 0: 32 seen -> 8 held-out SEEN, ZERO unseen peeking):")
    for tname, d in seen_only_check.items():
        print(
            f"  {tname:<15}: real_P={100*d['real_procrustes_8way']:.2f}%, real_R={100*d['real_ridge_8way']:.2f}%, "
            f"synth_P_sep={100*d['synth_procrustes_sep_8way']:.2f}%, synth_R_sep={100*d['synth_ridge_sep_8way']:.2f}%"
        )

    res_dash_icl = eval_partition_cpu(
        esc["dasheng"], esc["y"], esc["macro_y"], synth_dash_protos,
        targets["embed_mean"], targets["macro_embed"], splits_icl, "dasheng", "icl_alignment_5rot"
    )
    res_dash_mod5 = eval_partition_cpu(
        esc["dasheng"], esc["y"], esc["macro_y"], synth_dash_protos,
        targets["embed_mean"], targets["macro_embed"], splits_mod5, "dasheng", "stratified_mod5_5rot"
    )
    res_song_icl = eval_partition_cpu(
        esc["songmae"], esc["y"], esc["macro_y"], synth_song_protos,
        targets["embed_mean"], targets["macro_embed"], splits_icl, "songmae", "icl_alignment_5rot"
    )
    res_dash_icl_unit = eval_partition_cpu(
        esc["dasheng"], esc["y"], esc["macro_y"], synth_dash_protos,
        targets["embed_unit_avg"], targets["macro_embed"], splits_icl, "dasheng_unit_avg", "icl_alignment_5rot"
    )

    for label, res in [
        ("Dasheng (768d) — Exact icl_alignment 5 Rotating 40/10 Splits (embed_mean)", res_dash_icl),
        ("Dasheng (768d) — Stratified c%5==s 5 Rotating 40/10 Splits (embed_mean)", res_dash_mod5),
        ("SongMAE (1536d) — Exact icl_alignment 5 Rotating 40/10 Splits (embed_mean)", res_song_icl),
        ("Dasheng (768d) — Exact icl_alignment 5 Rotating 40/10 Splits (embed_unit_avg)", res_dash_icl_unit),
    ]:
        print(f"\n--- {label} (2,000 real unseen clips, chance=10.0%) ---")
        print(f"{'Method':<34} | {'10-Unseen':>14} | {'95% CI':>15} | {'Top3':>6} | {'Rank':>5} | {'5-Macro':>7} | {'40-Seen':>7}")
        print("-" * 104)
        for mname, d in res["summary"].items():
            ci = f"[{100*d['unseen_10way_ci95'][0]:.1f},{100*d['unseen_10way_ci95'][1]:.1f}]"
            print(
                f"{mname:<34} | {100*d['unseen_10way_top1']:5.2f}% ± {100*d['unseen_10way_sd']:4.2f}% | "
                f"{ci:>15} | {100*d['unseen_10way_top3']:5.1f}% | {d['unseen_10way_mean_rank']:5.2f} | "
                f"{100*d['unseen_5way_macro_top1']:6.1f}% | {100*d['seen_40way_top1']:6.1f}%"
            )

    # Check if icl_alignment also saved real-audio hidden_l14 fitted-map reference in fitted_maps.json
    icl_fm_path = BASE_DIR / "beans_bridge" / "icl_alignment" / "fitted_maps.json"
    icl_fm_summary = {}
    if icl_fm_path.exists():
        fm = json.loads(icl_fm_path.read_text())
        for rep in ["embed_tokens", "hidden_l14", "hidden_l27"]:
            if rep in fm["split_0"]:
                for n_key in ["40", "400"]:
                    if n_key in fm["split_0"][rep]:
                        p_vals = [fm[f"split_{i}"][rep][n_key]["fitted_procrustes"]["top1"] for i in range(5)]
                        r_vals = [fm[f"split_{i}"][rep][n_key]["fitted_ridge"]["top1"] for i in range(5)]
                        icl_fm_summary[f"{rep}_N{n_key}"] = dict(
                            procrustes_mean=float(np.mean(p_vals)),
                            ridge_mean=float(np.mean(r_vals)),
                        )
        print("\nReference from icl_alignment/fitted_maps.json (real audio, 5 rotating splits):")
        for k, v in icl_fm_summary.items():
            print(f"  {k:<22}: Procrustes={100*v['procrustes_mean']:.2f}%, Ridge={100*v['ridge_mean']:.2f}%")

    out = dict(
        tta_model_on_disk="cvssp/audioldm-s-full-v2",
        item3_leakage_free_audit=dict(
            dasheng=aud_dash,
            songmae=aud_song,
            bio_beans_200=bio_aud_beans,
            bio_esc50_480=bio_aud_esc,
        ),
        item4_seen_only_nested_cv=seen_only_check,
        item5_cpu_embed_tokens_alignment=dict(
            dasheng_icl_5rot=res_dash_icl,
            dasheng_mod5_5rot=res_dash_mod5,
            songmae_icl_5rot=res_song_icl,
            dasheng_icl_5rot_unit_avg=res_dash_icl_unit,
        ),
        icl_alignment_fitted_maps_reference=icl_fm_summary,
    )
    save_json(OUT_DIR / "cpu_audit_and_baselines.json", out)
    print(f"\nSaved CPU results to {OUT_DIR / 'cpu_audit_and_baselines.json'}")


if __name__ == "__main__":
    main()
