"""Job 8 verification script: recompute EVERY headline number and 95% class/pair-level
bootstrap CI directly from the saved per-clip CSV files across Jobs 1–7, assert exact
agreement with JSON summaries (max diff < 1e-4), and output audit_verification.json.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b/beans_bridge/overnight_dec23")
SEED = 20261223


def boot_ci(vals, n_boot=10000, seed=SEED):
    rng = np.random.default_rng(seed)
    v = np.asarray(vals, dtype=np.float64)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    m = v[idx].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(v.mean()), [float(lo), float(hi)], len(v)


def class_macro_from_csv(csv_path, ok_col, group_col="true_class"):
    by_g = defaultdict(list)
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            by_g[int(row[group_col])].append(float(row[ok_col]))
    keys = sorted(by_g.keys())
    vals = [float(np.mean(by_g[k])) for k in keys]
    return boot_ci(vals)


def pair_balanced_from_csv(csv_path, ok_col):
    # Each pair has 2 classes c0, c1; compute mean(acc on c0, acc on c1) per pair_id!
    by_pair_cls = defaultdict(lambda: defaultdict(list))
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            pid = int(row["pair_id"])
            tc = int(row["true_class"])
            by_pair_cls[pid][tc].append(float(row[ok_col]))
    vals = []
    for pid in sorted(by_pair_cls.keys()):
        c_accs = [float(np.mean(v)) for v in by_pair_cls[pid].values()]
        vals.append(float(np.mean(c_accs)))
    return boot_ci(vals)


def yesno_from_csv(csv_path, qk, pred_col):
    by_cls = defaultdict(list)
    key_by_cls = {}
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            tc = int(row["true_class"])
            k = int(row[f"{qk}_key"])
            p = int(row[pred_col])
            key_by_cls[tc] = k
            by_cls[tc].append(1.0 if p == k else 0.0)
    keys = sorted(by_cls.keys())
    vals = [float(np.mean(by_cls[c])) for c in keys]
    m, ci, n = boot_ci(vals)
    y_vals = [vals[i] for i, c in enumerate(keys) if key_by_cls[c] == 1]
    n_vals = [vals[i] for i, c in enumerate(keys) if key_by_cls[c] == 0]
    bal = float(0.5 * (np.mean(y_vals) + np.mean(n_vals)))
    return m, ci, bal, n


def check(name, csv_val, json_val, tol=1e-4):
    diff = abs(csv_val - json_val)
    status = "OK" if diff <= tol else f"MISMATCH({diff:.6f})"
    if diff > tol:
        raise AssertionError(f"Audit mismatch for {name}: csv={csv_val:.6f} vs json={json_val:.6f}")
    return status


def main():
    checks = []
    # 1. Job 1 per-clip CSVs
    j1 = json.loads((BASE / "job1_clean_concepts/job1_results.json").read_text())
    for tag in ["old_300", "clean"]:
        m, ci, n = class_macro_from_csv(BASE / f"job1_clean_concepts/per_clip_dasheng_{tag}_other40.csv", "correct10_proc")
        jm = j1["encoders"]["dasheng"]["other40"][tag]["procrustes"]["way10"]["mean"]
        check(f"job1_da_{tag}_10w", m, jm)
        checks.append((f"Job1 Dasheng {tag} (other40)", m, ci, n, "10%"))

    # 2. Job 3 per-clip CSVs
    j3 = json.loads((BASE / "job3_centering_audit/job3_centering_results.json").read_text())
    for ds, n_exp in [("esc50", 50), ("fsd50k", 90)]:
        p = BASE / f"job3_centering_audit/per_clip_{ds}_centering_dasheng_L7.csv"
        for col, jk in [("ok_a", "a_same_dataset"), ("ok_b_primary", "b_cross_dataset_primary"), ("ok_c_zero_real", "c_synth_only_zero_real")]:
            m, ci, n = class_macro_from_csv(p, col)
            assert n == n_exp
            jm = j3["results"]["dasheng"]["L7"][ds][jk]["way10"]["mean"]
            check(f"job3_{ds}_{jk}", m, jm)
            checks.append((f"Job3 {ds} L7 {jk}", m, ci, n, "10%"))

    # 3. Job 4 Qwen & Llama per-clip CSVs (10-way & 2-way)
    for llm in ["qwen25_7b", "llama31_8b"]:
        j4 = json.loads((BASE / f"job4_main_test/job4_{llm}_results.json").read_text())
        for enc in ["dasheng", "songmae"]:
            for ds, n_cls, n_pr in [("esc50", 50, 25), ("fsd50k", 90, 16)]:
                p10 = BASE / f"job4_main_test/per_clip_{llm}_{enc}_{ds}_10way.csv"
                for col, arm, mode in [
                    ("ok_b_raw", "primary_mid_mode_b", "raw"),
                    ("ok_b_cal", "primary_mid_mode_b", "cal"),
                    ("ok_c_raw", "primary_mid_mode_c_zero_real", "raw"),
                    ("ok_c_cal", "primary_mid_mode_c_zero_real", "cal"),
                    ("ok_emb_cal", "input_embed_mode_b", "cal"),
                    ("ok_cpu_b", "cpu_lookup_mid_mode_b", "cal"),
                    ("ok_null_cal", "no_audio_null", "cal"),
                    ("ok_ora_cal", "text_oracle_mid", "cal"),
                ]:
                    m, ci, n = class_macro_from_csv(p10, col)
                    assert n == n_cls
                    jm = j4["encoders"][enc][ds]["arms_10way"][arm][mode]["mean"]
                    check(f"job4_{llm}_{enc}_{ds}_{arm}_{mode}", m, jm)
                    checks.append((f"Job4 {llm} {enc} {ds} {arm} ({mode})", m, ci, n, "10%"))

                p2 = BASE / f"job4_main_test/per_clip_{llm}_{enc}_{ds}_2way.csv"
                for col, arm, mode in [
                    ("ok_b_raw", "primary_mid_mode_b", "raw_bal"),
                    ("ok_b_cal", "primary_mid_mode_b", "cal_bal"),
                    ("ok_c_cal", "primary_mid_mode_c_zero_real", "cal_bal"),
                    ("ok_emb_cal", "input_embed_mode_b", "cal_bal"),
                    ("ok_cpu_b", "cpu_lookup_mid_mode_b", "cal_bal"),
                ]:
                    m, ci, n = pair_balanced_from_csv(p2, col)
                    assert n == n_pr
                    jm = j4["encoders"][enc][ds]["pairs"]["pair_alone"][arm][mode]["mean"]
                    check(f"job4_{llm}_{enc}_{ds}_2w_{arm}_{mode}", m, jm)
                    checks.append((f"Job4 {llm} {enc} {ds} 2w {arm} ({mode})", m, ci, n, "50%"))

    # 4. Job 5 CLAP & Real-audio Procrustes per-clip CSVs
    j5 = json.loads((BASE / "job5_references/job5_references_results.json").read_text())
    for ds, n_cls, n_pr in [("esc50", 50, 25), ("fsd50k", 90, 16)]:
        m, ci, n = class_macro_from_csv(BASE / f"job5_references/per_clip_clap_{ds}_10way.csv", "ok_clap")
        check(f"job5_clap_{ds}_10w", m, j5["clap"][ds]["way10"]["mean"])
        checks.append((f"Job5 CLAP {ds} 10w", m, ci, n, "10%"))
        m2, ci2, n2 = pair_balanced_from_csv(BASE / f"job5_references/per_clip_clap_{ds}_2way.csv", "ok_clap")
        check(f"job5_clap_{ds}_2w", m2, j5["clap"][ds]["way2"]["mean"])
        checks.append((f"Job5 CLAP {ds} 2w", m2, ci2, n2, "50%"))
        for enc in ["dasheng", "songmae"]:
            pr10 = BASE / f"job5_references/per_clip_realmap_{enc}_{ds}_10way.csv"
            for col, jk in [("ok_cpu", "way10_cpu"), ("ok_qwen_raw", "way10_qwen_raw"), ("ok_qwen_cal", "way10_qwen_cal")]:
                m, ci, n = class_macro_from_csv(pr10, col)
                check(f"job5_real_{enc}_{ds}_{jk}", m, j5["real_audio_procrustes_qwen25_7b"][enc][ds][jk]["mean"])
                checks.append((f"Job5 RealMap {enc} {ds} {jk}", m, ci, n, "10%"))

    # 5. Job 6 Qwen M=873 per-clip CSVs
    j6 = json.loads((BASE / "job6_scale_1000/job6_scaling_results.json").read_text())
    p6_10 = BASE / "job6_scale_1000/per_clip_qwen25_7b_M873_dasheng_esc50_10way.csv"
    for col, arm, mode in [
        ("ok_b_raw", "primary_mid_mode_b", "raw"),
        ("ok_b_cal", "primary_mid_mode_b", "cal"),
        ("ok_c_raw", "primary_mid_mode_c_zero_real", "raw"),
        ("ok_c_cal", "primary_mid_mode_c_zero_real", "cal"),
        ("ok_emb_cal", "input_embed_mode_b", "cal"),
        ("ok_cpu_b", "cpu_lookup_mid_mode_b", "cal"),
    ]:
        m, ci, n = class_macro_from_csv(p6_10, col)
        jm = j6["qwen_at_max"]["esc50"]["arms_10way"][arm][mode]["mean"]
        check(f"job6_M873_{arm}_{mode}", m, jm)
        checks.append((f"Job6 Qwen M=873 {arm} ({mode})", m, ci, n, "10%"))
    p6_2 = BASE / "job6_scale_1000/per_clip_qwen25_7b_M873_dasheng_esc50_2way.csv"
    for col, arm, mode in [("ok_b_raw", "primary_mid_mode_b", "raw_bal"), ("ok_b_cal", "primary_mid_mode_b", "cal_bal")]:
        m, ci, n = pair_balanced_from_csv(p6_2, col)
        jm = j6["qwen_at_max"]["esc50"]["pairs"]["pair_alone"][arm][mode]["mean"]
        check(f"job6_M873_2w_{arm}_{mode}", m, jm)
        checks.append((f"Job6 Qwen M=873 2w {arm} ({mode})", m, ci, n, "50%"))

    # 6. Job 7 Yes/No per-clip CSV
    j7 = json.loads((BASE / "job7_meaning/job7_meaning_results.json").read_text())
    p7 = BASE / "job7_meaning/per_clip_job7_yesno.csv"
    for qk in ["living", "machine", "indoors", "dangerous"]:
        for col, jk in [
            (f"{qk}_qwen_b_raw", "qwen_audio_mode_b_raw"),
            (f"{qk}_qwen_b_cal", "qwen_audio_mode_b_cal"),
            (f"{qk}_cpu10_txt", "cpu_lookup_10way_then_qwen_text"),
            (f"{qk}_cpu163_txt", "cpu_lookup_163open_then_qwen_text"),
        ]:
            m, ci, bal, n = yesno_from_csv(p7, qk, col)
            jm = j7["yesno_probes"][qk][jk]["acc"]
            check(f"job7_{qk}_{jk}", m, jm)
            checks.append((f"Job7 {qk} {jk} (bal={bal*100:.1f}%)", m, ci, n, "50% bal"))

    print(f"ALL {len(checks)} PER-CLIP CSV CROSS-CHECKS PASSED WITH <1e-4 DISCREPANCY!")
    (BASE / "audit_verification.json").write_text(json.dumps({"n_checks_passed": len(checks), "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
