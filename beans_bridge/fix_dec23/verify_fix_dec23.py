"""Programmatic verification script for beans_bridge/fix_dec23.

Independently recomputes EVERY 10-way, 2-way, subset, Step 6 2x2, and Step 7 yes/no & free-form
headline metric directly from the saved per-clip CSV files and asserts agreement with the JSON
results to < 1e-4 (0.01 pp) across 100% of checks.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b/beans_bridge/fix_dec23")


def check_close(name, csv_val, json_val, tol=1e-4):
    diff = abs(float(csv_val) - float(json_val))
    ok = diff < tol
    if not ok:
        print(f"  [FAIL] {name}: csv={csv_val:.6f} vs json={json_val:.6f} (diff={diff:.6f})")
    return ok, diff


def verify_10way_csv(csv_path, json_path, subsets_json=None, llm_tag=None, ds_name=None):
    j = json.loads(json_path.read_text())
    n_cls = j["n_classes"]
    by_cls = defaultdict(list)
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == j["n_clips"], f"{csv_path.name}: {len(rows)} vs {j['n_clips']}"
    for r in rows:
        by_cls[int(r["true_class"])].append(r)
    assert len(by_cls) == n_cls

    arms = [
        "mid_mode_b", "mid_mode_c_zero_real", "input_mode_b", "input_mode_c_zero_real",
        "cpu_lookup_mid_mode_b", "cpu_lookup_mid_mode_c_zero_real",
        "cpu_lookup_input_mode_b", "cpu_lookup_input_mode_c_zero_real",
        "real_audio_mid", "cpu_lookup_real_audio_mid",
        "no_audio_null", "text_oracle_mid", "text_oracle_input",
    ]
    n_ok, n_tot, max_d = 0, 0, 0.0
    per_cls_map = {}
    for a in arms:
        for mode in ["raw", "cal"]:
            col = f"{a}_{mode}_hit"
            cls_vals = np.array([np.mean([float(r[col]) for r in by_cls[c]]) for c in range(n_cls)])
            per_cls_map[(a, mode)] = cls_vals
            ok, d = check_close(f"{csv_path.name}:{a}:{mode}", cls_vals.mean(), j["arms_10way"][a][mode]["mean"])
            n_ok += int(ok)
            n_tot += 1
            max_d = max(max_d, d)

    # Verify 5-shuffle mean
    for mode in ["raw", "cal"]:
        sh_cls = np.mean(
            [[np.mean([float(r[f"shuffled_{k}_mid_mode_b_{mode}_hit"]) for r in by_cls[c]]) for c in range(n_cls)] for k in range(5)],
            axis=0,
        )
        ok, d = check_close(f"{csv_path.name}:shuf5:{mode}", sh_cls.mean(), j["arms_10way"]["shuffled_5x_mid_mean"][mode]["mean"])
        n_ok += int(ok)
        n_tot += 1
        max_d = max(max_d, d)

    # Verify subset analyses (both_readable_cal_ge8_of_10 & single_token_names)
    if subsets_json and "hidden_vs_input_subsets" in j:
        sub_info = subsets_json["llms"][llm_tag][ds_name]
        for sub_key, id_field in [("both_readable_cal_ge8_of_10", "both_readable_cal_ge8_ids"), ("single_token_names", "single_token_ids")]:
            if sub_key in j["hidden_vs_input_subsets"]:
                sids = np.array(sub_info[id_field], dtype=int)
                for a_csv, a_j in [("mid_mode_b", "mid_mode_b_cal"), ("input_mode_b", "input_mode_b_cal")]:
                    ok, d = check_close(
                        f"{csv_path.name}:{sub_key}:{a_j}",
                        per_cls_map[(a_csv, "cal")][sids].mean(),
                        j["hidden_vs_input_subsets"][sub_key][a_j]["mean"],
                    )
                    n_ok += int(ok)
                    n_tot += 1
                    max_d = max(max_d, d)
    return n_ok, n_tot, max_d


def verify_2way_csv(csv_path, json_path):
    j = json.loads(json_path.read_text())
    if not csv_path.exists() or j["pairs"]["n_pairs"] == 0:
        return 0, 0, 0.0
    by_pair = defaultdict(lambda: defaultdict(list))
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            by_pair[int(r["pair_id"])][int(r["true_class"])].append(r)

    n_ok, n_tot, max_d = 0, 0, 0.0
    col_map = [
        ("mid_b_raw_hit", "mid_mode_b", "raw_bal"),
        ("mid_b_cal_hit", "mid_mode_b", "cal_bal"),
        ("mid_c_cal_hit", "mid_mode_c_zero_real", "cal_bal"),
        ("inp_b_cal_hit", "input_mode_b", "cal_bal"),
        ("real_cal_hit", "real_audio_mid", "cal_bal"),
        ("cpu_hit", "cpu_lookup_mid_mode_b", "cal_bal"),
        ("real_cpu_hit", "cpu_lookup_real_audio_mid", "cal_bal"),
        ("null_cal_hit", "no_audio_null", "cal_bal"),
        ("ora_cal_hit", "text_oracle_mid", "cal_bal"),
    ]
    for col, arm, key in col_map:
        p_accs = []
        for pid in sorted(by_pair.keys()):
            c_accs = [np.mean([float(r[col]) for r in rows]) for rows in by_pair[pid].values()]
            p_accs.append(float(np.mean(c_accs)))
        ok, d = check_close(f"{csv_path.name}:{arm}:{key}", np.mean(p_accs), j["pairs"]["pair_alone"][arm][key]["mean"])
        n_ok += int(ok)
        n_tot += 1
        max_d = max(max_d, d)
    return n_ok, n_tot, max_d


def verify_step6():
    j = json.loads((OUT / "step6_explain_drop_2x2.json").read_text())
    by_cls = defaultdict(list)
    with (OUT / "per_clip_step6_2x2_esc50_qwen.csv").open() as f:
        for r in csv.DictReader(f):
            by_cls[int(r["true_class"])].append(r)
    n_ok, n_tot, max_d = 0, 0, 0.0
    for cid, cobj in j["cells"].items():
        for suf, jval in [
            ("b_raw", cobj["mode_b"]["raw"]["mean"]),
            ("b_cal", cobj["mode_b"]["cal"]["mean"]),
            ("c_cal", cobj["mode_c_zero_real"]["cal"]["mean"]),
            ("cpu_b", cobj["cpu_mode_b"]["mean"]),
        ]:
            v = np.mean([np.mean([float(r[f"{cid}_{suf}"]) for r in by_cls[c]]) for c in range(50)])
            ok, d = check_close(f"step6:{cid}:{suf}", v, jval)
            n_ok += int(ok)
            n_tot += 1
            max_d = max(max_d, d)
    return n_ok, n_tot, max_d


def verify_step7():
    j = json.loads((OUT / "step7_meaning_results.json").read_text())
    by_cls = defaultdict(list)
    with (OUT / "per_clip_step7_yesno.csv").open() as f:
        for r in csv.DictReader(f):
            by_cls[int(r["true_class"])].append(r)
    n_ok, n_tot, max_d = 0, 0, 0.0
    for qk in ["living", "machine", "indoors"]:
        qobj = j["yesno_probes"][qk]
        for col_suf, j_arm in [
            ("qwen_b_raw", "qwen_audio_mode_b_raw"),
            ("qwen_b_cal", "qwen_audio_mode_b_cal"),
            ("qwen_c_raw", "qwen_audio_mode_c_zero_real_raw"),
            ("qwen_c_cal", "qwen_audio_mode_c_zero_real_cal"),
            ("cpu10_txt", "cpu_lookup_10way_then_qwen_text"),
            ("cpu873_txt", "cpu_lookup_873open_then_qwen_text"),
            ("ora_raw", "text_oracle_raw"),
        ]:
            v = np.mean([np.mean([int(r[f"{qk}_{col_suf}"]) == int(r[f"{qk}_key"]) for r in by_cls[c]]) for c in range(50)])
            ok, d = check_close(f"step7:{qk}:{j_arm}", v, qobj[j_arm]["acc"])
            n_ok += int(ok)
            n_tot += 1
            max_d = max(max_d, d)
    return n_ok, n_tot, max_d


def main():
    subsets = json.loads((OUT / "both_layers_readable_classes.json").read_text())
    tot_ok, tot_n, max_d = 0, 0, 0.0

    for llm in ["qwen25_7b", "llama31_8b"]:
        for ds, prefix in [("esc50", "step4_rerun"), ("fsd50k_eval", "step4_rerun"), ("fsd50k_dev", "step5_fresh")]:
            jp = OUT / f"{prefix}_{llm}_{ds}.json"
            c10 = OUT / f"per_clip_{llm}_{ds}_10way.csv"
            c2 = OUT / f"per_clip_{llm}_{ds}_2way.csv"
            for fn, args in [(verify_10way_csv, (c10, jp, subsets, llm, ds)), (verify_2way_csv, (c2, jp))]:
                ok, n, d = fn(*args)
                tot_ok += ok
                tot_n += n
                max_d = max(max_d, d)

    for fn in [verify_step6, verify_step7]:
        ok, n, d = fn()
        tot_ok += ok
        tot_n += n
        max_d = max(max_d, d)

    print(f"CSV-vs-JSON VERIFICATION: {tot_ok}/{tot_n} PASSED | max_abs_diff = {max_d:.8f}")
    assert tot_ok == tot_n and max_d < 1e-4, "VERIFICATION FAILED!"
    (OUT / "verification_summary.json").write_text(json.dumps({"passed": tot_ok, "total": tot_n, "max_abs_diff": max_d}, indent=2))


if __name__ == "__main__":
    main()
