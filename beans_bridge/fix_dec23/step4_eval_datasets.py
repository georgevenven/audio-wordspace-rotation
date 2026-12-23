"""Steps 4 & 5 (beans_bridge/fix_dec23): Evaluate locked synthetic-only settings from chosen_settings.json
on:
  - Step 4 (labeled "rerun_after_bug_fix", NOT a fresh test): esc50 (n=50) & fsd50k_eval (n=90)
  - Step 5 (labeled "fresh_test_once"): fsd50k_dev (n=100 unused single-leaf classes)

Dasheng only, BOTH Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct, 873 clean concepts (filtered per
FSD50K group against that group's 10 classes with zero real audio).

All required arms (raw AND calibrated, 95% class-level bootstrap CIs, per-clip CSVs):
  1. mid_mode_b:                  Locked mid-layer, cross-dataset unlabeled centering
  2. mid_mode_c_zero_real:        Locked mid-layer, synthetic-only centering (strict zero real audio)
  3. input_mode_b:                Locked embed_tokens, cross-dataset unlabeled centering
  4. input_mode_c_zero_real:      Locked embed_tokens, synthetic-only centering (strict zero real audio)
  5. cpu_lookup_mid_mode_b/c:     CPU cosine lookup with the EXACT same fitted mid-layer map
  6. cpu_lookup_input_mode_b/c:   CPU cosine lookup with the EXACT same fitted input-layer map
  7. shuffled_0..4_mid_mode_b:    5 independent name shuffles (same locked mid-layer map & recipe)
  8. no_audio_null:               Zero-audio prompt baseline
  9. real_audio_mid (+ cpu):      Map fitted on real labeled audio from OTHER classes (same locked layer & recipe)
 10. text_oracle_mid & input:     Text oracle at locked mid-layer and embed_tokens
Plus same-category / same-parent 2-way pairs (both sliced from 10-way AND dedicated AB+BA pair-alone,
with exact 0.5 tie-breaking identical in JSON and CSV).
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT = BASE / "beans_bridge" / "fix_dec23"
sys.path.insert(0, str(OUT))

from eval_core import (
    LLM_CONFIGS,
    RIDGE_LAMBDAS,
    SEED,
    LLMInjector,
    bootstrap_ci,
    cpu_cosine_scores,
    eval_10way_group_balanced,
    fit_map,
    l2_norm,
    load_873_clean_dasheng_and_qwen,
    paired_stat,
    project_for_injection,
    score_2way_diff,
    summarize_10way_from_scores,
    tie_aware_hits,
)


def select_real_ridge_lam(X_proto, Y_proto):
    """Strictly inner-CV Ridge lambda on seen real classes ONLY (zero test leakage!)."""
    n = len(X_proto)
    rng = np.random.default_rng(SEED + 919)
    perm = rng.permutation(n)
    k = min(5, max(2, n // 10))
    folds = np.array_split(perm, k)
    best_lam, best_acc = 1.0, -1.0
    for lam in RIDGE_LAMBDAS:
        hits = []
        for f in range(k):
            val = folds[f]
            tr = np.concatenate([folds[j] for j in range(k) if j != f])
            fit = fit_map(X_proto[tr], Y_proto[tr], "ridge", lam=lam)
            sc = cpu_cosine_scores(X_proto[val] - fit["mu_x"], fit, Y_proto[val])
            hits.extend(tie_aware_hits(sc, np.arange(len(val))).tolist())
        acc = float(np.mean(hits))
        if acc > best_acc:
            best_acc, best_lam = acc, lam
    return float(best_lam)


def run_one_dataset(inj, llm_tag, ds_name, role_label, X_873, Y_873, X_test, y_test, Y_test, mu_other_ds, groups_spec, locked_mid, locked_inp, files_test, names_test, batch_size=64):
    t_ds = time.time()
    n_classes = len(names_test)
    N = len(y_test)

    li_m = int(locked_mid["li"])
    hook_m = int(locked_mid["hook_l"])
    meth_m = locked_mid["method"]
    lam_m = locked_mid["lam"]
    rec_m = locked_mid["recipe"]

    meth_i = locked_inp["method"]
    lam_i = locked_inp["lam"]
    rec_i = locked_inp["recipe"]

    arm_names = [
        "mid_mode_b",
        "mid_mode_c_zero_real",
        "input_mode_b",
        "input_mode_c_zero_real",
        "cpu_lookup_mid_mode_b",
        "cpu_lookup_mid_mode_c_zero_real",
        "cpu_lookup_input_mode_b",
        "cpu_lookup_input_mode_c_zero_real",
        "real_audio_mid",
        "cpu_lookup_real_audio_mid",
        "no_audio_null",
        "text_oracle_mid",
        "text_oracle_input",
    ] + [f"shuffled_{k}_mid_mode_b" for k in range(5)]

    raw_10 = {a: np.zeros((N, 10), dtype=np.float64) for a in arm_names}
    cal_10 = {a: np.zeros((N, 10), dtype=np.float64) for a in arm_names}
    y_local_10 = np.zeros(N, dtype=np.int64)
    grp_of_clip = np.zeros(N, dtype=np.int64)
    rot_of_clip = np.zeros(N, dtype=np.int64)
    tlet_of_clip = np.zeros(N, dtype=np.int64)

    pair_arms = [
        "mid_mode_b",
        "mid_mode_c_zero_real",
        "input_mode_b",
        "real_audio_mid",
        "cpu_lookup_mid_mode_b",
        "cpu_lookup_real_audio_mid",
        "no_audio_null",
        "text_oracle_mid",
    ] + [f"shuffled_{k}_mid_mode_b" for k in range(5)]

    pair_acc_raw = {a: [] for a in pair_arms}
    pair_acc_cal = {a: [] for a in pair_arms}
    pair_acc_sliced = {a: [] for a in arm_names}
    pair_meta = []
    pair_rows_csv = []
    real_lams_used = []
    null_cache_10 = {}

    for g_spec in groups_spec:
        gid = g_spec["group_id"]
        cids = g_spec["class_ids"]
        opt_names = [names_test[c] for c in cids]
        kept_idx = g_spec["kept_synth_idx"]

        tmask = np.isin(y_test, cids)
        tidx = np.flatnonzero(tmask)
        grp_of_clip[tidx] = gid
        cid_to_loc = {c: j for j, c in enumerate(cids)}
        yloc = np.array([cid_to_loc[int(y_test[i])] for i in tidx], dtype=np.int64)
        y_local_10[tidx] = yloc

        # 1. Fit synthetic maps (mid & input) strictly on group's filtered clean concepts
        fit_m = fit_map(X_873[kept_idx], Y_873[kept_idx, li_m, :], meth_m, lam=lam_m)
        fit_i = fit_map(X_873[kept_idx], Y_873[kept_idx, 0, :], meth_i, lam=lam_i)

        Xc_b = X_test[tidx] - mu_other_ds
        Xc_mc = X_test[tidx] - fit_m["mu_x"]
        Xc_ic = X_test[tidx] - fit_i["mu_x"]

        # 2. Fit real-labeled-audio map strictly on OTHER classes of the same dataset (zero test leakage!)
        other_mask = ~tmask
        other_cids = sorted(set(int(c) for c in y_test[other_mask]))
        X_real_tr = l2_norm(np.array([X_test[y_test == c].mean(axis=0) for c in other_cids], dtype=np.float64))
        Y_real_tr = Y_test[other_cids, li_m, :]
        if meth_m == "ridge":
            lam_r = select_real_ridge_lam(X_real_tr, Y_real_tr)
            real_lams_used.append(lam_r)
            fit_real = fit_map(X_real_tr, Y_real_tr, "ridge", lam=lam_r)
        else:
            fit_real = fit_map(X_real_tr, Y_real_tr, "procrustes")
        Xc_real = X_test[tidx] - X_test[other_mask].mean(axis=0)

        # Build injection vectors
        v_mb = project_for_injection(Xc_b, fit_m, rec_m)
        v_mc = project_for_injection(Xc_mc, fit_m, rec_m)
        v_ib = project_for_injection(Xc_b, fit_i, rec_i)
        v_ic = project_for_injection(Xc_ic, fit_i, rec_i)
        v_real = project_for_injection(Xc_real, fit_real, rec_m)
        ora_m = Y_test[cids, li_m, :]
        ora_i = Y_test[cids, 0, :]

        # Evaluate 10-way LLM arms with FIXED per-class balanced rotations!
        def _run10(arm_key, vecs, h_l):
            rc, cc, rots, tlet = eval_10way_group_balanced(
                inj.score_10way, inj.build_10way_prompt, opt_names, vecs, yloc, h_l,
                batch_size=batch_size, null_cache=null_cache_10,
            )
            raw_10[arm_key][tidx] = rc
            cal_10[arm_key][tidx] = cc
            return rots, tlet

        rots, tlet = _run10("mid_mode_b", v_mb, hook_m)
        rot_of_clip[tidx] = rots
        tlet_of_clip[tidx] = tlet
        _run10("mid_mode_c_zero_real", v_mc, hook_m)
        _run10("input_mode_b", v_ib, -1)
        _run10("input_mode_c_zero_real", v_ic, -1)
        _run10("real_audio_mid", v_real, hook_m)
        _run10("no_audio_null", np.zeros((len(tidx), 1), dtype=np.float64), None)
        _run10("text_oracle_mid", ora_m[yloc], hook_m)
        _run10("text_oracle_input", ora_i[yloc], -1)

        # CPU lookup arms using the EXACT same fitted maps!
        s_mb = cpu_cosine_scores(Xc_b, fit_m, Y_test[cids, li_m, :])
        s_mc = cpu_cosine_scores(Xc_mc, fit_m, Y_test[cids, li_m, :])
        s_ib = cpu_cosine_scores(Xc_b, fit_i, Y_test[cids, 0, :])
        s_ic = cpu_cosine_scores(Xc_ic, fit_i, Y_test[cids, 0, :])
        s_rl = cpu_cosine_scores(Xc_real, fit_real, Y_test[cids, li_m, :])
        for a, sc in [
            ("cpu_lookup_mid_mode_b", s_mb),
            ("cpu_lookup_mid_mode_c_zero_real", s_mc),
            ("cpu_lookup_input_mode_b", s_ib),
            ("cpu_lookup_input_mode_c_zero_real", s_ic),
            ("cpu_lookup_real_audio_mid", s_rl),
        ]:
            raw_10[a][tidx] = sc
            cal_10[a][tidx] = sc

        # 5 independent name shuffles at locked mid-layer (Mode b)
        shuf_fits = []
        for k in range(5):
            rng_s = np.random.default_rng(SEED + 5000 + gid * 100 + k)
            perm_s = rng_s.permutation(len(kept_idx))
            Y_shuf = Y_873[np.array(kept_idx)[perm_s], li_m, :]
            fit_s = fit_map(X_873[kept_idx], Y_shuf, meth_m, lam=lam_m)
            shuf_fits.append(fit_s)
            v_s = project_for_injection(Xc_b, fit_s, rec_m)
            _run10(f"shuffled_{k}_mid_mode_b", v_s, hook_m)

        # 2-way same-category / same-parent pairs (sliced + dedicated AB+BA pair-alone!)
        for pr in g_spec["pairs"]:
            c0, c1 = pr["c0_id"], pr["c1_id"]
            i0, i1 = cid_to_loc[c0], cid_to_loc[c1]
            pmask = (y_test[tidx] == c0) | (y_test[tidx] == c1)
            p_clip_idx = tidx[pmask]
            p_y0 = (y_test[p_clip_idx] == c0)
            n0, n1 = names_test[c0], names_test[c1]
            pid = len(pair_meta)
            pair_meta.append({"pair_id": pid, "group_id": gid, "c0": c0, "c1": c1, "name0": n0, "name1": n1, "parent": pr.get("parent", "")})

            # Sliced 2-way from 10-way calibrated (exact tie-aware!)
            for a in arm_names:
                sc = cal_10[a][p_clip_idx]
                h2 = score_2way_diff(sc[:, i0] - sc[:, i1], p_y0)
                pair_acc_sliced[a].append(float(0.5 * (h2[p_y0].mean() + h2[~p_y0].mean())))

            # Dedicated 2-way pair-alone AB+BA
            p_ora = np.where(p_y0[:, None], ora_m[i0][None, :], ora_m[i1][None, :])
            d_mb = inj.eval_2way_pair(n0, n1, v_mb[pmask], hook_m, batch_size=batch_size)
            d_mc = inj.eval_2way_pair(n0, n1, v_mc[pmask], hook_m, batch_size=batch_size)
            d_ib = inj.eval_2way_pair(n0, n1, v_ib[pmask], -1, batch_size=batch_size)
            d_rl = inj.eval_2way_pair(n0, n1, v_real[pmask], hook_m, batch_size=batch_size)
            d_nu = inj.eval_2way_pair(n0, n1, np.zeros((len(p_clip_idx), 1), dtype=np.float64), None, batch_size=batch_size)
            d_or = inj.eval_2way_pair(n0, n1, p_ora, hook_m, batch_size=batch_size)

            cd_mb = s_mb[pmask, i0] - s_mb[pmask, i1]
            cd_rl = s_rl[pmask, i0] - s_rl[pmask, i1]
            pair_evals = {
                "mid_mode_b": d_mb,
                "mid_mode_c_zero_real": d_mc,
                "input_mode_b": d_ib,
                "real_audio_mid": d_rl,
                "cpu_lookup_mid_mode_b": {"raw_bal": cd_mb, "cal_bal": cd_mb},
                "cpu_lookup_real_audio_mid": {"raw_bal": cd_rl, "cal_bal": cd_rl},
                "no_audio_null": d_nu,
                "text_oracle_mid": d_or,
            }
            for k in range(5):
                vs = project_for_injection(Xc_b[pmask], shuf_fits[k], rec_m)
                pair_evals[f"shuffled_{k}_mid_mode_b"] = inj.eval_2way_pair(n0, n1, vs, hook_m, batch_size=batch_size)

            for a, dobj in pair_evals.items():
                hr = score_2way_diff(dobj["raw_bal"], p_y0)
                hc = score_2way_diff(dobj["cal_bal"], p_y0)
                pair_acc_raw[a].append(float(0.5 * (hr[p_y0].mean() + hr[~p_y0].mean())))
                pair_acc_cal[a].append(float(0.5 * (hc[p_y0].mean() + hc[~p_y0].mean())))

            # Per-clip 2-way CSV rows using exact same tie-aware score_2way_diff!
            hr_mb = score_2way_diff(d_mb["raw_bal"], p_y0)
            hc_mb = score_2way_diff(d_mb["cal_bal"], p_y0)
            hc_mc = score_2way_diff(d_mc["cal_bal"], p_y0)
            hc_ib = score_2way_diff(d_ib["cal_bal"], p_y0)
            hc_rl = score_2way_diff(d_rl["cal_bal"], p_y0)
            hc_cpu = score_2way_diff(cd_mb, p_y0)
            hc_r_cpu = score_2way_diff(cd_rl, p_y0)
            hc_nu = score_2way_diff(d_nu["cal_bal"], p_y0)
            hc_or = score_2way_diff(d_or["cal_bal"], p_y0)
            for j_c, g_ci in enumerate(p_clip_idx):
                tc = int(y_test[g_ci])
                pair_rows_csv.append(
                    f"{int(g_ci)},{files_test[g_ci]},{gid},{pid},{tc},{names_test[tc]},{c0},{c1},"
                    f"{d_mb['raw_bal'][j_c]:.6f},{hr_mb[j_c]:.1f},{d_mb['cal_bal'][j_c]:.6f},{hc_mb[j_c]:.1f},"
                    f"{d_mc['cal_bal'][j_c]:.6f},{hc_mc[j_c]:.1f},{d_ib['cal_bal'][j_c]:.6f},{hc_ib[j_c]:.1f},"
                    f"{d_rl['cal_bal'][j_c]:.6f},{hc_rl[j_c]:.1f},{cd_mb[j_c]:.6f},{hc_cpu[j_c]:.1f},"
                    f"{cd_rl[j_c]:.6f},{hc_r_cpu[j_c]:.1f},{hc_nu[j_c]:.1f},{hc_or[j_c]:.1f}"
                )

    # Summarize all 10-way arms
    arms_10 = {}
    for a in arm_names:
        arms_10[a] = summarize_10way_from_scores(raw_10[a], cal_10[a], y_local_10, y_test, n_classes, true_letters=tlet_of_clip)

    # 5-shuffle aggregate (mean across 5 shuffles per class, then class-level CI!)
    sh_r = np.mean([arms_10[f"shuffled_{k}_mid_mode_b"]["raw"]["per_class"] for k in range(5)], axis=0)
    sh_c = np.mean([arms_10[f"shuffled_{k}_mid_mode_b"]["cal"]["per_class"] for k in range(5)], axis=0)
    arms_10["shuffled_5x_mid_mean"] = {
        "raw": {"mean": bootstrap_ci(sh_r)[0], "se": bootstrap_ci(sh_r)[1], "ci95": bootstrap_ci(sh_r)[2], "n": n_classes, "per_class": sh_r.tolist()},
        "cal": {"mean": bootstrap_ci(sh_c)[0], "se": bootstrap_ci(sh_c)[1], "ci95": bootstrap_ci(sh_c)[2], "n": n_classes, "per_class": sh_c.tolist()},
    }

    # Key paired contrasts (n = n_classes) — exact same map, layer, and clips for LLM vs lookup!
    p_mb = np.array(arms_10["mid_mode_b"]["cal"]["per_class"])
    p_mc = np.array(arms_10["mid_mode_c_zero_real"]["cal"]["per_class"])
    p_ib = np.array(arms_10["input_mode_b"]["cal"]["per_class"])
    p_ic = np.array(arms_10["input_mode_c_zero_real"]["cal"]["per_class"])
    p_cpu_mb = np.array(arms_10["cpu_lookup_mid_mode_b"]["cal"]["per_class"])
    p_cpu_mc = np.array(arms_10["cpu_lookup_mid_mode_c_zero_real"]["cal"]["per_class"])
    p_cpu_ib = np.array(arms_10["cpu_lookup_input_mode_b"]["cal"]["per_class"])
    p_cpu_ic = np.array(arms_10["cpu_lookup_input_mode_c_zero_real"]["cal"]["per_class"])
    p_rl = np.array(arms_10["real_audio_mid"]["cal"]["per_class"])
    p_cpu_rl = np.array(arms_10["cpu_lookup_real_audio_mid"]["cal"]["per_class"])
    contrasts_10 = {
        "mid_b_minus_shuf5": paired_stat(p_mb, sh_c),
        "mid_c_minus_shuf5": paired_stat(p_mc, sh_c),
        "mid_b_minus_input_b": paired_stat(p_mb, p_ib),
        "mid_c_minus_input_c": paired_stat(p_mc, p_ic),
        "mid_b_minus_cpu_mid_b_same_map": paired_stat(p_mb, p_cpu_mb),
        "mid_c_minus_cpu_mid_c_same_map": paired_stat(p_mc, p_cpu_mc),
        "input_b_minus_cpu_input_b_same_map": paired_stat(p_ib, p_cpu_ib),
        "input_c_minus_cpu_input_c_same_map": paired_stat(p_ic, p_cpu_ic),
        "real_mid_minus_cpu_real_mid_same_map": paired_stat(p_rl, p_cpu_rl),
        "mid_c_minus_mid_b": paired_stat(p_mc, p_mb),
        "mid_b_minus_real_audio_mid": paired_stat(p_mb, p_rl),
    }

    # Pre-registered hidden-vs-input subset analyses from text-only both_layers_readable_classes.json!
    subset_analyses = {}
    sub_p = OUT / "both_layers_readable_classes.json"
    if sub_p.exists():
        sub_all = json.loads(sub_p.read_text())["llms"][llm_tag][ds_name]
        p_mb_raw = np.array(arms_10["mid_mode_b"]["raw"]["per_class"])
        p_ib_raw = np.array(arms_10["input_mode_b"]["raw"]["per_class"])
        for sub_key, id_field in [
            ("both_readable_cal_ge8_of_10", "both_readable_cal_ge8_ids"),
            ("both_readable_raw_ge8_of_10", "both_readable_raw_ge8_ids"),
            ("single_token_names", "single_token_ids"),
        ]:
            sids = sub_all[id_field]
            if len(sids) >= 2:
                idx_s = np.array(sids, dtype=np.int64)
                mb_m, mb_se, mb_ci = bootstrap_ci(p_mb[idx_s])
                ib_m, ib_se, ib_ci = bootstrap_ci(p_ib[idx_s])
                mc_m, mc_se, mc_ci = bootstrap_ci(p_mc[idx_s])
                ic_m, ic_se, ic_ci = bootstrap_ci(p_ic[idx_s])
                mbr_m, _, mbr_ci = bootstrap_ci(p_mb_raw[idx_s])
                ibr_m, _, ibr_ci = bootstrap_ci(p_ib_raw[idx_s])
                subset_analyses[sub_key] = {
                    "n_classes": len(sids),
                    "mid_mode_b_cal": {"mean": mb_m, "se": mb_se, "ci95": mb_ci},
                    "input_mode_b_cal": {"mean": ib_m, "se": ib_se, "ci95": ib_ci},
                    "mid_mode_b_raw": {"mean": mbr_m, "ci95": mbr_ci},
                    "input_mode_b_raw": {"mean": ibr_m, "ci95": ibr_ci},
                    "mid_mode_c_cal": {"mean": mc_m, "se": mc_se, "ci95": mc_ci},
                    "input_mode_c_cal": {"mean": ic_m, "se": ic_se, "ci95": ic_ci},
                    "diff_mid_b_minus_input_b_cal": paired_stat(p_mb[idx_s], p_ib[idx_s]),
                    "diff_mid_c_minus_input_c_cal": paired_stat(p_mc[idx_s], p_ic[idx_s]),
                    "diff_mid_b_minus_cpu_mid_b_cal": paired_stat(p_mb[idx_s], p_cpu_mb[idx_s]),
                }
                if sub_key == "both_readable_cal_ge8_of_10" or (sub_key == "single_token_names" and len(sids) >= 20):
                    d_mi = subset_analyses[sub_key]["diff_mid_b_minus_input_b_cal"]
                    print(
                        f"    [Subset {sub_key:28s} n={len(sids):2d}] "
                        f"Mid(b)={mb_m*100:5.2f}% vs Input(b)={ib_m*100:5.2f}% | "
                        f"Delta={d_mi['diff']*100:+5.2f} pp [{d_mi['ci95'][0]*100:+.1f},{d_mi['ci95'][1]*100:+.1f}] (p={d_mi['wilcoxon_p']:.4g})",
                        flush=True,
                    )

    # Summarize 2-way pairs
    n_pairs = len(pair_meta)
    pairs_out = {"n_pairs": n_pairs, "pair_alone": {}, "sliced_from_10way_cal": {}}
    if n_pairs > 0:
        for a in pair_arms:
            rm, rse, rci = bootstrap_ci(pair_acc_raw[a])
            cm, cse, cci = bootstrap_ci(pair_acc_cal[a])
            pairs_out["pair_alone"][a] = {
                "raw_bal": {"mean": rm, "se": rse, "ci95": rci, "n": n_pairs, "per_pair": pair_acc_raw[a]},
                "cal_bal": {"mean": cm, "se": cse, "ci95": cci, "n": n_pairs, "per_pair": pair_acc_cal[a]},
            }
        sp_r = np.mean([pair_acc_raw[f"shuffled_{k}_mid_mode_b"] for k in range(5)], axis=0)
        sp_c = np.mean([pair_acc_cal[f"shuffled_{k}_mid_mode_b"] for k in range(5)], axis=0)
        pairs_out["pair_alone"]["shuffled_5x_mid_mean"] = {
            "raw_bal": {"mean": bootstrap_ci(sp_r)[0], "se": bootstrap_ci(sp_r)[1], "ci95": bootstrap_ci(sp_r)[2], "n": n_pairs},
            "cal_bal": {"mean": bootstrap_ci(sp_c)[0], "se": bootstrap_ci(sp_c)[1], "ci95": bootstrap_ci(sp_c)[2], "n": n_pairs},
        }
        for a in ["mid_mode_b", "mid_mode_c_zero_real", "input_mode_b", "real_audio_mid", "cpu_lookup_mid_mode_b", "cpu_lookup_real_audio_mid"]:
            cm, cse, cci = bootstrap_ci(pair_acc_sliced[a])
            pairs_out["sliced_from_10way_cal"][a] = {"mean": cm, "se": cse, "ci95": cci, "n": n_pairs}

    # Save COMPLETE per-clip 10-way CSV covering EVERY arm (exact tie-aware hits!)
    csv_arms = [
        "mid_mode_b", "mid_mode_c_zero_real", "input_mode_b", "input_mode_c_zero_real",
        "cpu_lookup_mid_mode_b", "cpu_lookup_mid_mode_c_zero_real",
        "cpu_lookup_input_mode_b", "cpu_lookup_input_mode_c_zero_real",
        "real_audio_mid", "cpu_lookup_real_audio_mid",
        "no_audio_null", "text_oracle_mid", "text_oracle_input",
        "shuffled_0_mid_mode_b", "shuffled_1_mid_mode_b", "shuffled_2_mid_mode_b",
        "shuffled_3_mid_mode_b", "shuffled_4_mid_mode_b",
    ]
    hits_raw_all = {a: tie_aware_hits(raw_10[a], y_local_10) for a in csv_arms}
    hits_cal_all = {a: tie_aware_hits(cal_10[a], y_local_10) for a in csv_arms}
    gid_to_cids = {g["group_id"]: g["class_ids"] for g in groups_spec}

    hdr = "clip_idx,file,group_id,true_class,true_name,assigned_rot,true_letter," + ",".join(
        f"{a}_raw_hit,{a}_cal_hit" for a in csv_arms
    ) + ",pred_mid_b_cal,pred_mid_c_cal,pred_cpu_mid_b,pred_real_mid_cal"
    rows10 = [hdr]
    for i in range(N):
        gid = int(grp_of_clip[i])
        cids = gid_to_cids[gid]
        tc = int(y_test[i])
        parts = [str(i), str(files_test[i]), str(gid), str(tc), str(names_test[tc]).replace(",", ";"), str(int(rot_of_clip[i])), str(int(tlet_of_clip[i]))]
        for a in csv_arms:
            parts.append(f"{hits_raw_all[a][i]:.4f}")
            parts.append(f"{hits_cal_all[a][i]:.4f}")
        parts.append(str(cids[int(np.argmax(cal_10["mid_mode_b"][i]))]))
        parts.append(str(cids[int(np.argmax(cal_10["mid_mode_c_zero_real"][i]))]))
        parts.append(str(cids[int(np.argmax(cal_10["cpu_lookup_mid_mode_b"][i]))]))
        parts.append(str(cids[int(np.argmax(cal_10["real_audio_mid"][i]))]))
        rows10.append(",".join(parts))
    csv10_p = OUT / f"per_clip_{llm_tag}_{ds_name}_10way.csv"
    csv10_p.write_text("\n".join(rows10) + "\n")

    if pair_rows_csv:
        hdr2 = "clip_idx,file,group_id,pair_id,true_class,true_name,c0,c1,mid_b_raw_diff,mid_b_raw_hit,mid_b_cal_diff,mid_b_cal_hit,mid_c_cal_diff,mid_c_cal_hit,inp_b_cal_diff,inp_b_cal_hit,real_cal_diff,real_cal_hit,cpu_diff,cpu_hit,real_cpu_diff,real_cpu_hit,null_cal_hit,ora_cal_hit"
        (OUT / f"per_clip_{llm_tag}_{ds_name}_2way.csv").write_text(hdr2 + "\n" + "\n".join(pair_rows_csv) + "\n")

    # Console summary
    print(f"\n  === [{role_label}] {llm_tag} | dasheng | {ds_name} (n={n_classes} classes, {n_pairs} pairs; mid={locked_mid['layer']}/{meth_m}/{rec_m}, inp=embed/{meth_i}/{rec_i}) ===", flush=True)
    for label, key in [
        ("Mid Mode (b) cross-ds", "mid_mode_b"),
        ("Mid Mode (c) ZERO-REAL", "mid_mode_c_zero_real"),
        ("Input Embed Mode (b)", "input_mode_b"),
        ("Input Embed Mode (c) ZERO-REAL", "input_mode_c_zero_real"),
        ("CPU Lookup Mid Mode (b)", "cpu_lookup_mid_mode_b"),
        ("CPU Lookup Mid Mode (c)", "cpu_lookup_mid_mode_c_zero_real"),
        ("CPU Lookup Input Mode (b)", "cpu_lookup_input_mode_b"),
        ("Real-Audio Fitted Mid", "real_audio_mid"),
        ("Real-Audio CPU Lookup Mid", "cpu_lookup_real_audio_mid"),
        ("Shuffled 5x Mid Mean", "shuffled_5x_mid_mean"),
        ("No-Audio Null", "no_audio_null"),
        ("Text Oracle Mid", "text_oracle_mid"),
        ("Text Oracle Input", "text_oracle_input"),
    ]:
        r = arms_10[key]["raw"]
        c = arms_10[key]["cal"]
        print(
            f"    {label:32s} | raw={r['mean']*100:5.2f}% [{r['ci95'][0]*100:4.1f},{r['ci95'][1]*100:4.1f}] | "
            f"cal={c['mean']*100:5.2f}% [{c['ci95'][0]*100:4.1f},{c['ci95'][1]*100:4.1f}]",
            flush=True,
        )
    if n_pairs > 0:
        for lbl, k in [("Mid(b)", "mid_mode_b"), ("Mid(c)", "mid_mode_c_zero_real"), ("Input(b)", "input_mode_b"), ("Real", "real_audio_mid"), ("CPU(b)", "cpu_lookup_mid_mode_b"), ("Shuf5", "shuffled_5x_mid_mean")]:
            d = pairs_out["pair_alone"][k]
            print(f"    2-way Pair-Alone {lbl:9s}: raw={d['raw_bal']['mean']*100:5.1f}% cal={d['cal_bal']['mean']*100:5.1f}% {np.round(np.array(d['cal_bal']['ci95'])*100,1).tolist()}", flush=True)

    return {
        "llm": llm_tag,
        "dataset": ds_name,
        "role": role_label,
        "n_classes": n_classes,
        "n_clips": N,
        "locked_mid": locked_mid,
        "locked_input": locked_inp,
        "real_audio_ridge_lams": real_lams_used if real_lams_used else None,
        "arms_10way": arms_10,
        "contrasts_10way": contrasts_10,
        "hidden_vs_input_subsets": subset_analyses,
        "pairs": pairs_out,
        "elapsed_sec": round(time.time() - t_ds, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True, choices=["qwen25_7b", "llama31_8b"])
    ap.add_argument("--datasets", nargs="+", required=True, choices=["esc50", "fsd50k_eval", "fsd50k_dev"])
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    t0 = time.time()
    chosen = json.loads((OUT / "chosen_settings.json").read_text())
    locked_mid = chosen["llms"][args.llm]["locked_mid"]
    locked_inp = chosen["llms"][args.llm]["locked_input"]
    cfg = LLM_CONFIGS[args.llm]
    max_l = cfg["max_scan_layer"]

    names_873, _, X_873, Y_qwen_873 = load_873_clean_dasheng_and_qwen()

    # Load audio datasets
    esc_real = np.load(BASE / "esc" / "feats.npz", allow_pickle=True)
    X_esc = l2_norm(np.asarray(esc_real["dasheng"], dtype=np.float64).mean(axis=1))
    y_esc = np.asarray(esc_real["target"], dtype=np.int64)
    esc_classes = [str(c) for c in esc_real["classes"]]
    esc_files = [str(f) for f in esc_real["files"]]

    fsd_eval = np.load(BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "fsd50k_eval_feats.npz", allow_pickle=True)
    X_fev = l2_norm(np.asarray(fsd_eval["dasheng"], dtype=np.float64))
    y_fev = np.asarray(fsd_eval["class_id"], dtype=np.int64)
    fev_names = [str(c) for c in fsd_eval["prompt_names"]]
    fev_files = [str(f) for f in fsd_eval["fnames"]]

    # Load text reps for this LLM
    if args.llm == "qwen25_7b":
        Y_873 = Y_qwen_873
        Y_esc = np.asarray(np.load(BASE / "beans_bridge" / "zero_example_align" / "all_layers_class_reps.npz", allow_pickle=True)["prompt_ctx"], dtype=np.float64)[:max_l].transpose(1, 0, 2)
        Y_fev = np.asarray(np.load(BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "qwen_fsd50k_reps.npz", allow_pickle=True)["prompt_ctx"], dtype=np.float64)[:max_l].transpose(1, 0, 2)
        Y_fdv = np.asarray(np.load(OUT / "qwen_fsd50k_dev_reps.npz", allow_pickle=True)["prompt_ctx"], dtype=np.float64)[:max_l].transpose(1, 0, 2)
    else:
        z = np.load(OUT / f"{args.llm}_all_text_reps.npz", allow_pickle=True)
        Y_873 = np.asarray(z["Y_873"], dtype=np.float64)
        Y_esc = np.asarray(z["Y_esc"], dtype=np.float64)
        Y_fev = np.asarray(z["Y_fsd_eval"], dtype=np.float64)
        Y_fdv = np.asarray(z["Y_fsd_dev"], dtype=np.float64)

    # Load LLM
    local_only = True if Path(cfg["cache_dir"]).exists() and any(Path(cfg["cache_dir"]).iterdir()) else cfg["local_only"]
    print(f"\n================ [Eval] {args.llm} on {args.datasets} (local_only={local_only}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(cfg["repo"], cache_dir=cfg["cache_dir"], local_files_only=local_only)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["repo"], dtype=torch.bfloat16, device_map="cuda", cache_dir=cfg["cache_dir"], local_files_only=local_only
    ).eval()
    inj = LLMInjector(model, tok, use_chat_template=cfg["use_chat_template"])

    for ds in args.datasets:
        if ds == "esc50":
            groups = []
            for s in range(5):
                cids = [c for c in range(50) if c % 5 == s]
                pairs = [{"c0_id": [c for c in cids if c // 10 == cat][0], "c1_id": [c for c in cids if c // 10 == cat][1], "parent": f"cat_{cat}"} for cat in range(5)]
                groups.append({"group_id": s, "class_ids": cids, "kept_synth_idx": list(range(873)), "pairs": pairs})
            res = run_one_dataset(
                inj, args.llm, "esc50", "rerun_after_bug_fix",
                X_873, Y_873, X_esc, y_esc, Y_esc, X_fev.mean(axis=0), groups,
                locked_mid, locked_inp, esc_files, esc_classes, batch_size=args.batch_size,
            )
            (OUT / f"step4_rerun_{args.llm}_esc50.json").write_text(json.dumps(res, indent=2))

        elif ds == "fsd50k_eval":
            locked_eval = json.loads((BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "fsd50k_groups_locked.json").read_text())
            eval_masks = json.loads((OUT / "fsd50k_eval_873_masks.json").read_text())
            groups = []
            for g in range(9):
                cids = list(range(g * 10, (g + 1) * 10))
                raw_to_cid = {locked_eval["groups"][g]["classes"][k]["raw_label"]: cids[k] for k in range(10)}
                pairs = [{"c0_id": raw_to_cid[pr["c0"]], "c1_id": raw_to_cid[pr["c1"]], "parent": pr["parent"]} for pr in locked_eval["groups"][g]["same_parent_pairs"]]
                groups.append({"group_id": g, "class_ids": cids, "kept_synth_idx": eval_masks[g]["kept_idx"], "pairs": pairs})
            res = run_one_dataset(
                inj, args.llm, "fsd50k_eval", "rerun_after_bug_fix",
                X_873, Y_873, X_fev, y_fev, Y_fev, X_esc.mean(axis=0), groups,
                locked_mid, locked_inp, fev_files, fev_names, batch_size=args.batch_size,
            )
            (OUT / f"step4_rerun_{args.llm}_fsd50k_eval.json").write_text(json.dumps(res, indent=2))

        elif ds == "fsd50k_dev":
            locked_dev = json.loads((OUT / "fsd50k_dev_groups_locked.json").read_text())
            dev_masks = json.loads((OUT / "fsd50k_dev_873_masks.json").read_text())
            fsd_dev = np.load(OUT / "fsd50k_dev_dasheng_feats.npz", allow_pickle=True)
            X_fdv = l2_norm(np.asarray(fsd_dev["dasheng"], dtype=np.float64))
            y_fdv = np.asarray(fsd_dev["class_id"], dtype=np.int64)
            fdv_names = [str(c) for c in fsd_dev["prompt_names"]]
            fdv_files = [str(f) for f in fsd_dev["fnames"]]
            groups = []
            for g in range(locked_dev["n_groups"]):
                cids = list(range(g * 10, (g + 1) * 10))
                raw_to_cid = {locked_dev["groups"][g]["classes"][k]["raw_label"]: cids[k] for k in range(10)}
                pairs = [{"c0_id": raw_to_cid[pr["c0"]], "c1_id": raw_to_cid[pr["c1"]], "parent": pr["parent"]} for pr in locked_dev["groups"][g]["same_parent_pairs"]]
                groups.append({"group_id": g, "class_ids": cids, "kept_synth_idx": dev_masks[g]["kept_idx"], "pairs": pairs})
            res = run_one_dataset(
                inj, args.llm, "fsd50k_dev", "fresh_test_once",
                X_873, Y_873, X_fdv, y_fdv, Y_fdv, X_esc.mean(axis=0), groups,
                locked_mid, locked_inp, fdv_files, fdv_names, batch_size=args.batch_size,
            )
            (OUT / f"step5_fresh_{args.llm}_fsd50k_dev.json").write_text(json.dumps(res, indent=2))

    del model, tok, inj
    gc.collect()
    torch.cuda.empty_cache()
    print(f"\n[Eval] {args.llm} {args.datasets} COMPLETE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
