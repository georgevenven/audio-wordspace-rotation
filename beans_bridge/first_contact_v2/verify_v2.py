"""Programmatic verification for beans_bridge/first_contact_v2/ (Test A & Test B).
Recomputes EVERY reported Test A and Test B metric directly from the saved per-clip / per-trial
CSVs and asserts max_abs_diff < 1e-4 across 100% of checks.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

V2 = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b/beans_bridge/first_contact_v2")


def check_close(name, a, b, tol=1e-4):
    d = abs(float(a) - float(b))
    ok = d < tol
    if not ok:
        print(f"  [FAIL] {name}: csv={a:.6f} vs json={b:.6f} (diff={d:.6f})")
    return ok, d


def main():
    n_ok, n_tot, max_d = 0, 0, 0.0

    for llm in ["qwen25_7b", "llama31_8b"]:
        # Test A
        ja_p = V2 / f"testA_{llm}_results.json"
        ca_p = V2 / f"per_clip_testA_{llm}_esc50.csv"
        if ja_p.exists() and ca_p.exists():
            ja = json.loads(ja_p.read_text())
            by_c = defaultdict(list)
            with ca_p.open() as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 2000
            for r in rows:
                by_c[int(r["true_class"])].append(r)
            for col, jval in [
                ("a_raw", ja["forward_10way"]["a_true_description"]["raw"]["mean"]),
                ("a_cal", ja["forward_10way"]["a_true_description"]["cal"]["mean"]),
                ("b_raw", ja["forward_10way"]["b_other_class_description"]["raw"]["mean"]),
                ("b_cal", ja["forward_10way"]["b_other_class_description"]["cal"]["mean"]),
                ("c_raw", ja["forward_10way"]["c_no_description"]["raw"]["mean"]),
                ("c_cal", ja["forward_10way"]["c_no_description"]["cal"]["mean"]),
                ("reverse_cpu_hit", ja["reverse_cpu_match"]["mean"]),
            ]:
                v = np.mean([np.mean([float(r[col]) for r in by_c[c]]) for c in range(50)])
                ok, d = check_close(f"testA:{llm}:{col}", v, jval)
                n_ok += int(ok)
                n_tot += 1
                max_d = max(max_d, d)

        # Test B
        jb_p = V2 / f"testB_{llm}_results.json"
        if jb_p.exists():
            jb = json.loads(jb_p.read_text())
            for task, csv_name in [("samediff", f"per_trial_testB_{llm}_samediff.csv"), ("odd4", f"per_trial_testB_{llm}_odd4.csv")]:
                by_lv = defaultdict(lambda: defaultdict(list))
                with (V2 / csv_name).open() as f:
                    for r in csv.DictReader(f):
                        by_lv[r["level"]][int(r["class_id"])].append(r)
                for lv, lobj in jb[task].items():
                    for col, arm, mode in [
                        ("rot_in_raw", "rotated_in_subspace", "raw"),
                        ("rot_in_cal", "rotated_in_subspace", "cal"),
                        ("out_sub_cal", "outside_subspace", "cal"),
                        ("destroyed_cal", "destroyed_class_structure", "cal"),
                        ("no_sig_cal", "no_signal", "cal"),
                        ("real_words_cal", "real_words", "cal"),
                        ("cpu_cos_hit", "cpu_cosine", "cal"),
                    ]:
                        v = np.mean([np.mean([float(r[col]) for r in by_lv[lv][c]]) for c in range(50)])
                        ok, d = check_close(f"testB:{llm}:{task}:{lv}:{col}", v, lobj[arm][mode]["mean"])
                        n_ok += int(ok)
                        n_tot += 1
                        max_d = max(max_d, d)

    print(f"FIRST CONTACT V2 CSV-vs-JSON VERIFICATION: {n_ok}/{n_tot} PASSED | max_abs_diff = {max_d:.8f}")
    assert n_ok == n_tot and max_d < 1e-4
    (V2 / "verification_v2_summary.json").write_text(json.dumps({"passed": n_ok, "total": n_tot, "max_abs_diff": max_d}, indent=2))


if __name__ == "__main__":
    main()
