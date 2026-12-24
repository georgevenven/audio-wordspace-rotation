"""Programmatic end-to-end audit for beans_bridge/first_contact_v3/:
Recomputes EVERY reported accuracy from raw saved per-trial logits in every CSV
(never trusting pre-computed hit columns alone!) and verifies < 1e-4 exact agreement
against every summary JSON across Tasks 2, 3, 4, 5, 6, and 7.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

V3_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(V3_DIR))

from v3_core import MODEL_ORDER, tie_aware_hits

TOL = 1e-4


def class_mean_from_hits(hits, cids):
    hits = np.asarray(hits, dtype=np.float64)
    cids = np.asarray(cids, dtype=np.int64)
    uniq = np.unique(cids)
    return float(np.mean([hits[cids == c].mean() for c in uniq]))


def check_close(label, a, b, stats):
    diff = abs(float(a) - float(b))
    stats["n_checks"] += 1
    stats["max_diff"] = max(stats["max_diff"], diff)
    if diff > TOL:
        stats["failures"].append({"label": label, "csv": float(a), "json": float(b), "diff": diff})


def tie_aware_hits_csv(scores_2d, y_true, tie_tol=1e-5):
    """Same tie-aware hit rule as v3_core, with tie_tol=1e-5 to account for 6-decimal CSV formatting of bf16 exact ties."""
    scores_2d = np.asarray(scores_2d, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    mx = np.max(scores_2d, axis=1, keepdims=True)
    is_max = np.abs(scores_2d - mx) <= tie_tol
    n_ties = np.sum(is_max, axis=1).astype(np.float64)
    hit_true = is_max[np.arange(len(y_true)), y_true].astype(np.float64)
    return hit_true / np.maximum(n_ties, 1.0)


def audit_abx_rows(rows):
    l1_o1 = np.array([float(r["l1_o1"]) for r in rows])
    l2_o1 = np.array([float(r["l2_o1"]) for r in rows])
    l1_o2 = np.array([float(r["l1_o2"]) for r in rows])
    l2_o2 = np.array([float(r["l2_o2"]) for r in rows])
    ns1 = np.array([float(r["nosig_1"]) for r in rows])
    ns2 = np.array([float(r["nosig_2"]) for r in rows])
    y1 = np.array([int(r["true_slot_o1"]) for r in rows])
    cids = np.array([int(r["class_id"]) for r in rows])

    mA = 0.5 * ((l1_o1 - l2_o1) + (l2_o2 - l1_o2))
    h_p = tie_aware_hits_csv(np.stack([mA, -mA], axis=1), y1)
    h_sr = 0.5 * (tie_aware_hits_csv(np.stack([l1_o1, l2_o1], axis=1), y1) + tie_aware_hits_csv(np.stack([l1_o2, l2_o2], axis=1), 1 - y1))
    h_sc = 0.5 * (tie_aware_hits_csv(np.stack([l1_o1 - ns1, l2_o1 - ns2], axis=1), y1) + tie_aware_hits_csv(np.stack([l1_o2 - ns1, l2_o2 - ns2], axis=1), 1 - y1))
    return (
        class_mean_from_hits(h_p, cids),
        class_mean_from_hits(h_sr, cids),
        class_mean_from_hits(h_sc, cids),
    )


def audit_multi_rows(rows, l_cols, ns_cols, y_col):
    L = np.array([[float(r[c]) for c in l_cols] for r in rows])
    NS = np.array([[float(r[c]) for c in ns_cols] for r in rows])
    y = np.array([int(r[y_col]) for r in rows])
    cids = np.array([int(r["class_id"]) for r in rows])
    h_r = tie_aware_hits_csv(L, y)
    h_c = tie_aware_hits_csv(L - NS, y)
    return class_mean_from_hits(h_r, cids), class_mean_from_hits(h_c, cids)


def main():
    stats = {"n_checks": 0, "max_diff": 0.0, "failures": []}

    # 1. Tasks 2 & 3 (all 4 LLMs on FSD50K dev)
    for mk in MODEL_ORDER:
        j = json.loads((V3_DIR / f"task2_3_{mk}_fsd50k.json").read_text())
        # ABX CSV
        by_key = defaultdict(list)
        with (V3_DIR / f"per_trial_abx_{mk}_fsd50k.csv").open() as f:
            for r in csv.DictReader(f):
                by_key[(r["level"], r["arm"])].append(r)
        for (lv, arm), rows in by_key.items():
            mp, msr, msc = audit_abx_rows(rows)
            if arm in j["abx"][lv]:
                ref = j["abx"][lv][arm]
            else:
                ref = j["subspace_3x2_abx"][lv][arm]
            check_close(f"T23_ABX_{mk}_{lv}_{arm}_paired", mp, ref["paired"]["mean"], stats)
            check_close(f"T23_ABX_{mk}_{lv}_{arm}_sraw", msr, ref["single_raw"]["mean"], stats)
            check_close(f"T23_ABX_{mk}_{lv}_{arm}_scal", msc, ref["single_cal"]["mean"], stats)

        # Odd4 CSV
        by_key = defaultdict(list)
        with (V3_DIR / f"per_trial_odd4_{mk}_fsd50k.csv").open() as f:
            for r in csv.DictReader(f):
                by_key[(r["level"], r["arm"])].append(r)
        for (lv, arm), rows in by_key.items():
            mr, mc = audit_multi_rows(rows, ["l1", "l2", "l3", "l4"], ["nosig_1", "nosig_2", "nosig_3", "nosig_4"], "odd_pos")
            if arm in j["odd4"][lv]:
                ref = j["odd4"][lv][arm]
            else:
                ref = j["subspace_3x2_odd4"][lv][arm]
            check_close(f"T23_ODD4_{mk}_{lv}_{arm}_raw", mr, ref["raw"]["mean"], stats)
            check_close(f"T23_ODD4_{mk}_{lv}_{arm}_cal", mc, ref["cal"]["mean"], stats)

    # 2. Task 4 (cosine gap curves)
    j4 = json.loads((V3_DIR / "task4_cosine_gap_curve.json").read_text())
    for mk in MODEL_ORDER:
        for arm in ["word_with_mean", "destroyed"]:
            gaps, ch = [], []
            with (V3_DIR / f"per_trial_abx_{mk}_fsd50k.csv").open() as f:
                for r in csv.DictReader(f):
                    if r["level"] != "L3_same_class" or r["arm"] != arm:
                        continue
                    cA, cB = float(r["cos_x_candA"]), float(r["cos_x_candB"])
                    mA = 0.5 * ((float(r["l1_o1"]) - float(r["l2_o1"])) + (float(r["l2_o2"]) - float(r["l1_o2"])))
                    gaps.extend([cA - cB, cB - cA])
                    ch.extend([1.0 if mA > 0 else (0.5 if mA == 0 else 0.0), 1.0 if -mA > 0 else (0.5 if mA == 0 else 0.0)])
            rho, _ = spearmanr(gaps, ch)
            check_close(f"T4_rho_{mk}_{arm}", rho, j4["models"][mk][arm]["spearman_rho_paired"], stats)

    # 3. Task 6 (Qwen mechanism)
    j6 = json.loads((V3_DIR / "step6_mechanism_qwen.json").read_text())
    by_k6a = defaultdict(list)
    with (V3_DIR / "per_trial_step6_abx_qwen.csv").open() as f:
        for r in csv.DictReader(f):
            by_k6a[(r["condition"], r["level"])].append(r)
    for (cn, lv), rows in by_k6a.items():
        mp, msr, msc = audit_abx_rows(rows)
        ref = j6["conditions"][cn][f"abx_{lv}"]
        check_close(f"T6_ABX_{cn}_{lv}_paired", mp, ref["paired"]["mean"], stats)
        check_close(f"T6_ABX_{cn}_{lv}_sraw", msr, ref["single_raw"]["mean"], stats)
        check_close(f"T6_ABX_{cn}_{lv}_scal", msc, ref["single_cal"]["mean"], stats)

    by_k6o = defaultdict(list)
    with (V3_DIR / "per_trial_step6_odd4_qwen.csv").open() as f:
        for r in csv.DictReader(f):
            by_k6o[r["condition"]].append(r)
    for cn, rows in by_k6o.items():
        mr, mc = audit_multi_rows(rows, ["l1", "l2", "l3", "l4"], ["nosig_1", "nosig_2", "nosig_3", "nosig_4"], "odd_pos")
        ref = j6["conditions"][cn]["odd4_L3_same_class"]
        check_close(f"T6_ODD4_{cn}_raw", mr, ref["raw"]["mean"], stats)
        check_close(f"T6_ODD4_{cn}_cal", mc, ref["cal"]["mean"], stats)

    by_k6m = defaultdict(list)
    with (V3_DIR / "per_trial_step6_text_mcq_qwen.csv").open() as f:
        for r in csv.DictReader(f):
            by_k6m[r["condition"]].append(r)
    for cn, rows in by_k6m.items():
        L = np.array([[float(r[c]) for c in ["l1", "l2", "l3", "l4"]] for r in rows])
        y = np.array([int(r["ans_idx"]) for r in rows])
        acc = float(tie_aware_hits(L, y).mean())
        check_close(f"T6_MCQ50_{cn}", acc, j6["conditions"][cn]["text_ordinary_mcq_50"], stats)

    # 4. Task 5 (4 senders x 4 LLMs)
    for mk in MODEL_ORDER:
        j5 = json.loads((V3_DIR / f"task5_{mk}.json").read_text())
        by_k5 = defaultdict(list)
        with (V3_DIR / f"per_trial_task5_{mk}.csv").open() as f:
            for r in csv.DictReader(f):
                by_k5[(r["sender"], r["level"], r["arm"])].append(r)
        for (sn, lv, arm), rows in by_k5.items():
            mp, msr, msc = audit_abx_rows(rows)
            ref = j5["senders"][sn]["levels"][lv][arm]
            check_close(f"T5_{mk}_{sn}_{lv}_{arm}_paired", mp, ref["paired"]["mean"], stats)
            check_close(f"T5_{mk}_{sn}_{lv}_{arm}_sraw", msr, ref["single_raw"]["mean"], stats)
            check_close(f"T5_{mk}_{sn}_{lv}_{arm}_scal", msc, ref["single_cal"]["mean"], stats)

    # 5. Task 7 (exploratory next rung)
    for p7 in sorted(V3_DIR.glob("task7_*.json")):
        j7 = json.loads(p7.read_text())
        mk = j7["model"]
        by_7a = defaultdict(list)
        with (V3_DIR / f"per_trial_task7a_sort6_{mk}.csv").open() as f:
            for r in csv.DictReader(f):
                by_7a[(r["level"], r["arm"])].append(r)
        for (lv, arm), rows in by_7a.items():
            mr, mc = audit_multi_rows(rows, [f"l_{k}" for k in "ABCDEFGHIJ"], [f"ns_{k}" for k in "ABCDEFGHIJ"], "true_opt")
            ref = j7["task7a_sort6"][lv][arm]
            check_close(f"T7a_{mk}_{lv}_{arm}_raw", mr, ref["raw"]["mean"], stats)
            check_close(f"T7a_{mk}_{lv}_{arm}_cal", mc, ref["cal"]["mean"], stats)

        by_7b = defaultdict(list)
        with (V3_DIR / f"per_trial_task7b_match3_{mk}.csv").open() as f:
            for r in csv.DictReader(f):
                by_7b[(r["mode"], r["level"], r["arm"])].append(r)
        for (mode, lv, arm), rows in by_7b.items():
            mr, mc = audit_multi_rows(rows, [f"l_{k}" for k in "123456"], [f"ns_{k}" for k in "123456"], "true_opt")
            ref = j7[mode][lv][arm]
            check_close(f"T7b_{mk}_{mode}_{lv}_{arm}_raw", mr, ref["raw"]["mean"], stats)
            check_close(f"T7b_{mk}_{mode}_{lv}_{arm}_cal", mc, ref["cal"]["mean"], stats)

    summary = {
        "status": "PASS" if not stats["failures"] else "FAIL",
        "n_checks": stats["n_checks"],
        "max_abs_diff": stats["max_diff"],
        "n_failures": len(stats["failures"]),
        "failures": stats["failures"][:20],
    }
    (V3_DIR / "verification_v3_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    assert not stats["failures"], f"Verification FAILED with {len(stats['failures'])} mismatches!"


if __name__ == "__main__":
    main()
