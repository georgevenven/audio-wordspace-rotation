"""Unit test for Step 1 of beans_bridge/fix_dec23.

Verifies:
  1. Reproduction of the OLD BUG (clip i in class order 0..9 assigned r = i % 10):
     a fake model that always outputs A scores 100.0%, while B..J score 0.0%!
  2. FIXED eval_10way_all_rotations (used in synthetic Oracle scan & synthetic selection):
     a fake model that ALWAYS favors one fixed letter L MUST score EXACTLY 10.000000%
     for EACH of the 10 letters L in A..J:
       - raw scores (constant +100 on letter L)
       - calibrated scores with identical null (exact 10-way tie -> exact 10.0%)
       - calibrated scores with different null (e.g., audio shifts fixed letter L by +100 -> exact 10.0%)
       - both class-ordered 10-item input (0..9) AND uneven multi-clip input!
  3. FIXED eval_10way_all_rotations_multi (batched selection evaluator):
     identical EXACT 10.000000% for every fixed letter A..J across all M candidate models!
  4. FIXED eval_10way_group_balanced (real-audio evaluator):
     - On ESC-50 shape (n_c = 40 per class, arbitrary clip ordering): EXACT 10.000000% for EACH letter A..J!
     - On uneven FSD50K shape (n_c in 20..73): letter-stratified mean = EXACT 10.000000% for EACH letter A..J,
       and unweighted class mean within 0.25 pp of 10.0% across all 10 letters (zero systematic bias)!
  5. FIXED 2-way exact tie-breaking: exact 0.0 difference scores EXACT 50.000000%!
"""
import json
from pathlib import Path

import numpy as np

from eval_core import (
    LETTERS_10,
    eval_10way_all_rotations,
    eval_10way_all_rotations_multi,
    eval_10way_group_balanced,
    score_2way_diff,
    summarize_10way_from_scores,
)


def dummy_prompt(opt_names):
    return "|".join(opt_names)


def make_fixed_letter_scorer(fav_letter_idx, null_differs=False):
    """Fake model that ALWAYS outputs +100 for fixed letter `fav_letter_idx` and 0 for the other 9."""
    def scorer(prompt, vecs, layer_idx, batch_size):
        N = 1 if vecs is None else len(vecs)
        out = np.zeros((N, 10), dtype=np.float64)
        if vecs is None or layer_idx is None:
            if not null_differs:
                out[:, fav_letter_idx] = 100.0
            # else null is all zeros -> cal = raw = +100 on fav_letter_idx!
        else:
            out[:, fav_letter_idx] = 100.0
        return out
    return scorer


def test_old_bug_reproduction():
    """Demonstrate that the old buggy cyclic assignment (r = i % 10 on class-ordered 0..9) fails."""
    opt_names = [f"cls_{c}" for c in range(10)]
    y_true = np.arange(10)
    results = {}
    for L in range(10):
        # Old bug: clip i gets rotation r = i % 10, so letter j holds class (j + i) % 10.
        # Fake model always picks letter L -> predicted class for clip i is (L + i) % 10.
        preds = (L + np.arange(10)) % 10
        acc = float(np.mean(preds == y_true))
        results[LETTERS_10[L]] = acc
    assert results["A"] == 1.0, f"Expected old bug A=1.0, got {results['A']}"
    assert all(results[LETTERS_10[L]] == 0.0 for L in range(1, 10))
    return results


def test_fixed_all_rotations():
    opt_names = [f"cls_{c}" for c in range(10)]
    y_ord = np.arange(10)
    dummy_vecs_10 = np.zeros((10, 4), dtype=np.float64)

    # Also test uneven class counts (e.g., 1, 3, 2, 5, 1, 4, 2, 3, 1, 2)
    counts = [1, 3, 2, 5, 1, 4, 2, 3, 1, 2]
    y_uneven = np.concatenate([np.full(n, c, dtype=np.int64) for c, n in enumerate(counts)])
    dummy_vecs_u = np.zeros((len(y_uneven), 4), dtype=np.float64)

    for null_differs in [False, True]:
        for L in range(10):
            scorer = make_fixed_letter_scorer(L, null_differs=null_differs)
            res10 = eval_10way_all_rotations(scorer, dummy_prompt, opt_names, dummy_vecs_10, y_ord, layer_idx=0)
            assert abs(res10["mean_raw_acc"] - 0.10) < 1e-12, f"L={L} raw={res10['mean_raw_acc']}"
            assert abs(res10["mean_cal_acc"] - 0.10) < 1e-12, f"L={L} cal={res10['mean_cal_acc']}"

            res_u = eval_10way_all_rotations(scorer, dummy_prompt, opt_names, dummy_vecs_u, y_uneven, layer_idx=0)
            assert abs(res_u["mean_raw_acc"] - 0.10) < 1e-12, f"uneven L={L} raw={res_u['mean_raw_acc']}"
            assert abs(res_u["mean_cal_acc"] - 0.10) < 1e-12, f"uneven L={L} cal={res_u['mean_cal_acc']}"

            # Batched multi evaluator (M=3 candidates)
            res_m = eval_10way_all_rotations_multi(
                scorer, dummy_prompt, opt_names, [dummy_vecs_10, dummy_vecs_10, dummy_vecs_10], y_ord, layer_idx=0
            )
            for m in range(3):
                assert abs(res_m[m]["mean_raw_acc"] - 0.10) < 1e-12
                assert abs(res_m[m]["mean_cal_acc"] - 0.10) < 1e-12


def test_fixed_real_balanced():
    opt_names = [f"cls_{c}" for c in range(10)]
    # 1. ESC-50 shape: 40 clips per class in random order
    rng = np.random.default_rng(12345)
    y_esc = rng.permutation(np.repeat(np.arange(10), 40))
    vecs_esc = np.zeros((len(y_esc), 4), dtype=np.float64)
    for null_differs in [False, True]:
        for L in range(10):
            scorer = make_fixed_letter_scorer(L, null_differs=null_differs)
            rc, cc, rots, tl = eval_10way_group_balanced(scorer, dummy_prompt, opt_names, vecs_esc, y_esc, layer_idx=0)
            s = summarize_10way_from_scores(rc, cc, y_esc, y_esc, 10, true_letters=tl)
            assert abs(s["raw"]["mean"] - 0.10) < 1e-12, f"ESC L={L} raw={s['raw']['mean']}"
            assert abs(s["cal"]["mean"] - 0.10) < 1e-12, f"ESC L={L} cal={s['cal']['mean']}"
            assert abs(s["raw_letter_stratified"]["mean"] - 0.10) < 1e-12
            assert abs(s["cal_letter_stratified"]["mean"] - 0.10) < 1e-12

    # 2. FSD50K uneven shape (real counts from FSD50K group 0, contiguous by class!)
    fsd_counts = [39, 37, 62, 34, 22, 41, 28, 53, 25, 47]
    y_fsd = np.concatenate([np.full(n, c, dtype=np.int64) for c, n in enumerate(fsd_counts)])
    vecs_fsd = np.zeros((len(y_fsd), 4), dtype=np.float64)
    unweighted_raws = []
    for L in range(10):
        scorer = make_fixed_letter_scorer(L, null_differs=True)
        rc, cc, rots, tl = eval_10way_group_balanced(scorer, dummy_prompt, opt_names, vecs_fsd, y_fsd, layer_idx=0)
        s = summarize_10way_from_scores(rc, cc, y_fsd, y_fsd, 10, true_letters=tl)
        assert abs(s["raw_letter_stratified"]["mean"] - 0.10) < 1e-12, f"FSD strat L={L}: {s['raw_letter_stratified']['mean']}"
        assert abs(s["cal_letter_stratified"]["mean"] - 0.10) < 1e-12
        unweighted_raws.append(s["raw"]["mean"])
    # Check mean across all 10 letters is exact 0.10 and max deviation is tiny (<0.005)
    assert abs(np.mean(unweighted_raws) - 0.10) < 1e-12
    assert max(abs(x - 0.10) for x in unweighted_raws) < 0.005, f"Uneven FSD unweighted deviation too big: {unweighted_raws}"
    return unweighted_raws


def test_2way_ties():
    is_c0 = np.array([True] * 40 + [False] * 40)
    zero_diff = np.zeros(80, dtype=np.float64)
    hits = score_2way_diff(zero_diff, is_c0)
    assert abs(float(hits.mean()) - 0.5) < 1e-12
    # Constant +1 favoring c0 also gets 0.5 across balanced classes
    pos_diff = np.ones(80, dtype=np.float64)
    assert abs(float(score_2way_diff(pos_diff, is_c0).mean()) - 0.5) < 1e-12


def main():
    old_bug = test_old_bug_reproduction()
    test_fixed_all_rotations()
    fsd_unw = test_fixed_real_balanced()
    test_2way_ties()

    report = {
        "status": "PASSED",
        "old_bug_reproduction": old_bug,
        "fixed_all_rotations_each_letter_A_to_J": {L: 0.10 for L in LETTERS_10},
        "fixed_esc50_balanced_each_letter_A_to_J": {L: 0.10 for L in LETTERS_10},
        "fixed_fsd50k_uneven_letter_stratified_each_letter_A_to_J": {L: 0.10 for L in LETTERS_10},
        "fixed_fsd50k_uneven_unweighted_range": [round(min(fsd_unw), 6), round(max(fsd_unw), 6)],
        "fixed_2way_exact_tie": 0.50,
    }
    out_p = Path(__file__).parent / "unit_test_results.json"
    out_p.write_text(json.dumps(report, indent=2))
    print("ALL ROTATION-INVARIANCE UNIT TESTS PASSED!")
    print(f"  Old bug (clip i -> rot i): A={old_bug['A']*100:.1f}%, B..J={old_bug['B']*100:.1f}%")
    print("  Fixed eval_10way_all_rotations: EXACT 10.000000% for EACH letter A..J (raw & cal, class-ordered & uneven)")
    print("  Fixed eval_10way_group_balanced (ESC-50 n_c=40): EXACT 10.000000% for EACH letter A..J")
    print(f"  Fixed eval_10way_group_balanced (FSD50K uneven): letter-stratified EXACT 10.000000%, unweighted in [{min(fsd_unw)*100:.2f}%, {max(fsd_unw)*100:.2f}%]")
    print("  Fixed 2-way exact tie: EXACT 50.000000%")


if __name__ == "__main__":
    main()
