"""Programmatic verification for beans_bridge/first_contact/.
Recomputes every reported Stage 1 & Ceiling metric directly from per-clip CSVs and asserts
max_abs_diff < 1e-4 across 100% of checks.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b/beans_bridge/first_contact")


def check_close(name, a, b, tol=1e-4):
    d = abs(float(a) - float(b))
    ok = d < tol
    if not ok:
        print(f"  [FAIL] {name}: csv={a:.6f} vs json={b:.6f} (diff={d:.6f})")
    return ok, d


def main():
    n_ok, n_tot, max_d = 0, 0, 0.0

    # 1. Verify Ceiling CSV vs JSON
    cj = json.loads((OUT / "stage1_ceiling_results.json").read_text())
    by_cls = defaultdict(list)
    with (OUT / "per_clip_stage1_ceiling.csv").open() as f:
        for r in csv.DictReader(f):
            by_cls[int(r["true_class"])].append(r)
    for k, v in cj["results"].items():
        val = np.mean([np.mean([float(r[k]) for r in by_cls[c]]) for c in range(50)])
        ok, d = check_close(f"ceiling:{k}", val, v["mean"])
        n_ok += int(ok)
        n_tot += 1
        max_d = max(max_d, d)

    # 2. Verify every Stage 1 LLM CSV vs JSON
    arms = ["a_letters_only", "b_letters_quiet_dot", "c_shuffled_letters", "d_other_class_string", "e_no_pattern"]
    for jp in sorted(OUT.glob("stage1_esc50_*.json")):
        j = json.loads(jp.read_text())
        llm = j["llm"]
        cp = OUT / f"per_clip_stage1_{llm}_esc50.csv"
        by_c = defaultdict(list)
        with cp.open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2000
        for r in rows:
            by_c[int(r["true_class"])].append(r)
        cls_cal_map = {}
        for a in arms:
            for mode in ["raw", "cal"]:
                col = f"{a}_{mode}"
                c_means = np.array([np.mean([float(r[col]) for r in by_c[c]]) for c in range(50)])
                if mode == "cal":
                    cls_cal_map[a] = c_means
                ok, d = check_close(f"{llm}:{a}:{mode}", c_means.mean(), j["arms_10way"][a][mode]["mean"])
                n_ok += int(ok)
                n_tot += 1
                max_d = max(max_d, d)
        # Verify Gate 1 contrast (a - c) cal directly from CSV!
        g1_csv = float((cls_cal_map["a_letters_only"] - cls_cal_map["c_shuffled_letters"]).mean())
        ok, d = check_close(f"{llm}:GATE1_a_minus_c_cal", g1_csv, j["contrasts"]["GATE1_a_minus_c_cal"]["diff"])
        n_ok += int(ok)
        n_tot += 1
        max_d = max(max_d, d)

    print(f"FIRST CONTACT CSV-vs-JSON VERIFICATION: {n_ok}/{n_tot} PASSED | max_abs_diff = {max_d:.8f}")
    assert n_ok == n_tot and max_d < 1e-4
    (OUT / "verification_summary.json").write_text(json.dumps({"passed": n_ok, "total": n_tot, "max_abs_diff": max_d}, indent=2))


if __name__ == "__main__":
    main()
