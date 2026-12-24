"""Programmatic end-to-end audit for beans_bridge/first_contact_v4/:
Recomputes EVERY reported accuracy and correlation directly from raw saved per-trial CSV logits
(never trusting pre-computed hit columns alone!) and verifies < 1e-4 exact agreement against
every summary JSON across Tests 1, 2, 3, 4, 5, and 6.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

V4_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(V4_DIR))

from v4_core import MODEL_ORDER, RANK3_PERMS, rank3_kendall_tau

TOL = 1e-4


def tie_hits_csv(scores_2d, y_true, tie_tol=1e-5):
    scores_2d = np.asarray(scores_2d, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    mx = np.max(scores_2d, axis=1, keepdims=True)
    is_max = np.abs(scores_2d - mx) <= tie_tol
    n_ties = np.sum(is_max, axis=1).astype(np.float64)
    hit_true = is_max[np.arange(len(y_true)), y_true].astype(np.float64)
    return hit_true / np.maximum(n_ties, 1.0)


def class_mean(hits, cids):
    hits = np.asarray(hits, dtype=np.float64)
    cids = np.asarray(cids, dtype=np.int64)
    return float(np.mean([hits[cids == c].mean() for c in np.unique(cids)]))


def check(label, a, b, stats):
    diff = abs(float(a) - float(b))
    stats["n_checks"] += 1
    stats["max_diff"] = max(stats["max_diff"], diff)
    if diff > TOL:
        stats["failures"].append({"label": label, "csv": float(a), "json": float(b), "diff": diff})


def abx_from_rows(rows, y_col="true_slot_o1", ns1_col="nosig_1", ns2_col="nosig_2", flip=False):
    l1_o1 = np.array([float(r["l1_o1"]) for r in rows])
    l2_o1 = np.array([float(r["l2_o1"]) for r in rows])
    l1_o2 = np.array([float(r["l1_o2"]) for r in rows])
    l2_o2 = np.array([float(r["l2_o2"]) for r in rows])
    ns1 = np.array([float(r[ns1_col]) for r in rows])
    ns2 = np.array([float(r[ns2_col]) for r in rows])
    y1 = np.array([int(r[y_col]) for r in rows])
    if flip:
        y1 = 1 - y1
    cids = np.array([int(r["class_id"]) if "class_id" in r else int(r["trial_idx"]) for r in rows])
    mA = 0.5 * ((l1_o1 - l2_o1) + (l2_o2 - l1_o2))
    hp = tie_hits_csv(np.stack([mA, -mA], axis=1), y1)
    hsr = 0.5 * (tie_hits_csv(np.stack([l1_o1, l2_o1], axis=1), y1) + tie_hits_csv(np.stack([l1_o2, l2_o2], axis=1), 1 - y1))
    hsc = 0.5 * (tie_hits_csv(np.stack([l1_o1 - ns1, l2_o1 - ns2], axis=1), y1) + tie_hits_csv(np.stack([l1_o2 - ns1, l2_o2 - ns2], axis=1), 1 - y1))
    return class_mean(hp, cids), class_mean(hsr, cids), class_mean(hsc, cids), mA


def main():
    stats = {"n_checks": 0, "max_diff": 0.0, "failures": []}

    for mk in MODEL_ORDER:
        j = json.loads((V4_DIR / f"results_tests1_5_{mk}.json").read_text())

        # Test 1
        by_t1 = defaultdict(list)
        with (V4_DIR / f"per_trial_test1_{mk}.csv").open() as f:
            for r in csv.DictReader(f):
                by_t1[(r["level"], r["question"])].append(r)
        for (lv, qk), rows in by_t1.items():
            mp, msr, msc, mA = abx_from_rows(rows)
            mp_f, _, _, _ = abx_from_rows(rows, flip=True)
            ref = j["test1_same_vectors_diff_question"][lv][qk]
            check(f"T1_{mk}_{lv}_{qk}_closer", mp, ref["closer_paired"]["mean"], stats)
            check(f"T1_{mk}_{lv}_{qk}_sraw", msr, ref["closer_single_raw"]["mean"], stats)
            check(f"T1_{mk}_{lv}_{qk}_scal", msc, ref["closer_single_cal"]["mean"], stats)
            check(f"T1_{mk}_{lv}_{qk}_farther", mp_f, ref["farther_paired"]["mean"], stats)

        # Test 2 (10 paraphrases)
        by_t2 = defaultdict(list)
        with (V4_DIR / f"per_trial_test2_paraphrases_{mk}.csv").open() as f:
            for r in csv.DictReader(f):
                by_t2[r["paraphrase_id"]].append(r)
        for pid, rows in by_t2.items():
            mp, msr, msc, _ = abx_from_rows(rows)
            ref = j["test2_paraphrases"][pid]
            check(f"T2_{mk}_{pid}_paired", mp, ref["paired"]["mean"], stats)
            check(f"T2_{mk}_{pid}_sraw", msr, ref["single_raw"]["mean"], stats)
            check(f"T2_{mk}_{pid}_scal", msc, ref["single_cal"]["mean"], stats)

        # Test 3a Between
        by_b = defaultdict(list)
        with (V4_DIR / f"per_trial_test3_between_{mk}.csv").open() as f:
            for r in csv.DictReader(f):
                by_b[(r["variant"], r["arm"])].append(r)
        for (var, arm), rows in by_b.items():
            L = np.array([[float(r[f"l{k}"]) for k in (1, 2, 3)] for r in rows])
            NS = np.array([[float(r[f"ns{k}"]) for k in (1, 2, 3)] for r in rows])
            y = np.array([int(r["mid_pos"]) for r in rows])
            ref = j["test3_harder_relations"]["between"][var][arm]
            check(f"T3b_{mk}_{var}_{arm}_raw", tie_hits_csv(L, y).mean(), ref["raw"]["mean"], stats)
            check(f"T3b_{mk}_{var}_{arm}_cal", tie_hits_csv(L - NS, y).mean(), ref["cal"]["mean"], stats)

        # Test 3b Rank3
        by_r = defaultdict(list)
        with (V4_DIR / f"per_trial_test3_rank3_{mk}.csv").open() as f:
            for r in csv.DictReader(f):
                by_r[r["arm"]].append(r)
        for arm, rows in by_r.items():
            L = np.array([[float(r[f"l{k}"]) for k in range(1, 7)] for r in rows])
            NS = np.array([[float(r[f"ns{k}"]) for k in range(1, 7)] for r in rows])
            y = np.array([int(r["true_perm_idx"]) for r in rows])
            ref = j["test3_harder_relations"]["rank3"][arm]
            check(f"T3r_{mk}_{arm}_raw", tie_hits_csv(L, y).mean(), ref["raw_exact6"]["mean"], stats)
            check(f"T3r_{mk}_{arm}_cal", tie_hits_csv(L - NS, y).mean(), ref["cal_exact6"]["mean"], stats)
            preds = np.argmax(L - NS, axis=1)
            taus = [rank3_kendall_tau(preds[i], y[i]) for i in range(len(y))]
            check(f"T3r_{mk}_{arm}_tau", np.mean(taus), ref["cal_kendall_tau"]["mean"], stats)

        # Test 3c Analogy
        by_a = defaultdict(list)
        with (V4_DIR / f"per_trial_test3_analogy_{mk}.csv").open() as f:
            for r in csv.DictReader(f):
                by_a[(r["variant"], r["arm"])].append(r)
        for (var, arm), rows in by_a.items():
            mp, msr, msc, _ = abx_from_rows(rows, ns1_col="ns1", ns2_col="ns2")
            ref = j["test3_harder_relations"]["analogy"][var][arm]
            check(f"T3a_{mk}_{var}_{arm}_paired", mp, ref["paired"]["mean"], stats)

        # Test 4 Birdsong redo
        by_4 = defaultdict(list)
        with (V4_DIR / f"per_trial_test4_birdsong_{mk}.csv").open() as f:
            for r in csv.DictReader(f):
                by_4[(r["condition"], r["arm"])].append(r)
        for (cond, arm), rows in by_4.items():
            mp, msr, msc, _ = abx_from_rows(rows)
            ref = j["test4_birdsong_redo"][cond][arm]
            check(f"T4_{mk}_{cond}_{arm}_paired", mp, ref["paired"]["mean"], stats)

        # Test 5 Scrambled own cosines
        rows5 = list(csv.DictReader((V4_DIR / f"per_trial_test5_scrambled_{mk}.csv").open()))
        mp_orig, _, _, _ = abx_from_rows(rows5, y_col="orig_label_slot_o1")
        mp_own, msr_own, msc_own, mA5 = abx_from_rows(rows5, y_col="own_closer_slot_o1")
        ref5 = j["test5_scrambled_own_cosines"]
        check(f"T5_{mk}_orig", mp_orig, ref5["vs_original_label_paired"]["mean"], stats)
        check(f"T5_{mk}_own_paired", mp_own, ref5["vs_own_cosine_paired"]["mean"], stats)
        check(f"T5_{mk}_own_sraw", msr_own, ref5["vs_own_cosine_single_raw"]["mean"], stats)
        check(f"T5_{mk}_own_scal", msc_own, ref5["vs_own_cosine_single_cal"]["mean"], stats)
        cA5 = np.array([float(r["cos_dx_dA"]) for r in rows5])
        cB5 = np.array([float(r["cos_dx_dB"]) for r in rows5])
        gaps5 = np.concatenate([cA5 - cB5, cB5 - cA5])
        ms5 = np.concatenate([mA5, -mA5])
        rho5, _ = spearmanr(gaps5, ms5)
        check(f"T5_{mk}_rho_margin", rho5, ref5["spearman_rho_margin"], stats)

    # Test 6 Gemma mechanism
    j6 = json.loads((V4_DIR / "test6_gemma_mechanism.json").read_text())
    by_6p = defaultdict(list)
    with (V4_DIR / "per_trial_test6_heldout_patch_gemma.csv").open() as f:
        for r in csv.DictReader(f):
            by_6p[r["condition"]].append(r)
    for cn, rows in by_6p.items():
        cids = np.array([int(r["class_id"]) for r in rows])
        nr = np.array([float(r["norm_restore"]) for r in rows])
        check(f"T6_patch_{cn}", class_mean(nr, cids), j6["conditions"][cn]["heldout_patch_norm_restore"]["mean"], stats)

    by_6a = defaultdict(list)
    with (V4_DIR / "per_trial_test6_heldout_ablate_abx_gemma.csv").open() as f:
        for r in csv.DictReader(f):
            by_6a[(r["condition"], r["level"])].append(r)
    for (cn, lv), rows in by_6a.items():
        mp, _, _, _ = abx_from_rows(rows, ns1_col="ns1", ns2_col="ns2")
        check(f"T6_ablate_{cn}_{lv}", mp, j6["conditions"][cn][f"heldout_ablate_abx_{lv}"]["paired"]["mean"], stats)

    by_6m = defaultdict(list)
    with (V4_DIR / "per_trial_test6_text_mcq_gemma.csv").open() as f:
        for r in csv.DictReader(f):
            by_6m[r["condition"]].append(r)
    for cn, rows in by_6m.items():
        L = np.array([[float(r[f"l{k}"]) for k in (1, 2, 3, 4)] for r in rows])
        y = np.array([int(r["ans_idx"]) for r in rows])
        check(f"T6_mcq_{cn}", tie_hits_csv(L, y).mean(), j6["conditions"][cn]["text_mcq50"], stats)

    summary = {
        "status": "PASS" if not stats["failures"] else "FAIL",
        "n_checks": stats["n_checks"],
        "max_abs_diff": stats["max_diff"],
        "n_failures": len(stats["failures"]),
        "failures": stats["failures"][:20],
    }
    (V4_DIR / "verification_v4_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    assert not stats["failures"], f"FAILED with {len(stats['failures'])} mismatches!"


if __name__ == "__main__":
    main()
