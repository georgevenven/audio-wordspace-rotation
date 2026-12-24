"""Unit tests for PROJECT: First Contact (beans_bridge/first_contact/).

Verifies BEFORE any ESC-50 test:
  1. Fixed-letter fake model scores EXACTLY 10.000000% for EACH of the 10 letters A..J
     under eval_10way_all_rotations_items (both raw and calibrated, with identical or differing null).
  2. Random orthogonal rotation into the LLM word subspace preserves ALL pairwise cosine
     similarities between steps before and after rotation to < 1e-12 (both inside and outside
     the word subspace!).
  3. Digital silence trimming strips exact leading/trailing zeros cleanly.
  4. Within-clip clustering names first non-quiet cluster 'A', order-of-appearance only,
     and shuffle_pattern_string preserves exact length and letter multiset.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from fc_core import (
    LETTERS_10,
    build_word_subspace,
    cluster_clip_to_letters,
    eval_10way_all_rotations_items,
    l2_norm,
    rotate_steps_to_subspace,
    shuffle_pattern_string,
    trim_digital_silence,
)


def test_fixed_letter_fake_model():
    opt_names = [f"sound_{i}" for i in range(10)]
    # Uneven class counts AND class-ordered input
    y_ord = np.arange(10)
    items_10 = [f"PAT_{i}" for i in range(10)]
    y_multi = np.repeat(np.arange(10), 4)
    items_40 = [f"PAT_{i}" for i in range(40)]

    for null_differs in [False, True]:
        for L in range(10):
            def score_rot_fn(rot_names, items, _L=L, _nd=null_differs):
                raw = np.zeros((len(items), 10), dtype=np.float64)
                raw[:, _L] = 100.0
                null = np.zeros(10, dtype=np.float64)
                if not _nd:
                    null[_L] = 100.0
                return raw, null

            r10 = eval_10way_all_rotations_items(score_rot_fn, opt_names, items_10, y_ord)
            assert abs(r10["mean_raw_acc"] - 0.10) < 1e-12, f"10-item L={L} raw={r10['mean_raw_acc']}"
            assert abs(r10["mean_cal_acc"] - 0.10) < 1e-12, f"10-item L={L} cal={r10['mean_cal_acc']}"

            r40 = eval_10way_all_rotations_items(score_rot_fn, opt_names, items_40, y_multi)
            assert abs(r40["mean_raw_acc"] - 0.10) < 1e-12, f"40-item L={L} raw={r40['mean_raw_acc']}"
            assert abs(r40["mean_cal_acc"] - 0.10) < 1e-12, f"40-item L={L} cal={r40['mean_cal_acc']}"


def test_rotation_preserves_cosine_similarities():
    rng = np.random.default_rng(42)
    fake_E = rng.standard_normal((2000, 1024)) + 0.5
    sub = build_word_subspace(fake_E, d_in=64, seed=42)
    steps = rng.standard_normal((35, 64))
    cos_before = l2_norm(steps) @ l2_norm(steps).T

    max_err_in = 0.0
    max_err_out = 0.0
    for trial in range(5):
        rot_in = rotate_steps_to_subspace(steps, sub["U_in"], sub["mu_w"], sub["med_dev_norm"], rng, add_mean=True)
        # Centered cosine similarities in LLM space MUST match before-rotation cosine similarities!
        c_in = rot_in - sub["mu_w"][None, :]
        cos_after_in = l2_norm(c_in) @ l2_norm(c_in).T
        max_err_in = max(max_err_in, float(np.max(np.abs(cos_before - cos_after_in))))

        rot_out = rotate_steps_to_subspace(steps, sub["U_out"], sub["mu_w"], sub["med_dev_norm"], rng, add_mean=True)
        c_out = rot_out - sub["mu_w"][None, :]
        cos_after_out = l2_norm(c_out) @ l2_norm(c_out).T
        max_err_out = max(max_err_out, float(np.max(np.abs(cos_before - cos_after_out))))

    assert max_err_in < 1e-12, f"Word-subspace rotation cosine error: {max_err_in}"
    assert max_err_out < 1e-12, f"Outside-subspace rotation cosine error: {max_err_out}"
    return max_err_in, max_err_out


def test_trim_and_clustering():
    # Digital silence trimming
    sig = np.concatenate([np.zeros(8000), np.ones(16000) * 0.25, np.zeros(12000)]).astype(np.float32)
    trimmed = trim_digital_silence(sig)
    assert len(trimmed) == 16000

    # Clustering order of appearance & shuffle invariance
    rng = np.random.default_rng(7)
    a = rng.standard_normal(32)
    b = rng.standard_normal(32)
    # Construct pattern: 3x a, 2x b, 3x a -> should give AAABBAAA!
    steps = np.stack([a, a + 0.01 * rng.standard_normal(32), a, b, b, a, a, a], axis=0)
    pat, cids = cluster_clip_to_letters(steps, cos_thresh=0.80)
    assert pat == "AAABBAAA", f"Expected AAABBAAA, got {pat}"
    shuf = shuffle_pattern_string(pat, seed=99)
    assert len(shuf) == len(pat) and Counter(shuf) == Counter(pat)

    # Quiet steps with '.' -> first non-quiet letter is still 'A'
    db = np.array([-60.0, -50.0, 0.0, -5.0, -45.0, -2.0, -1.0, 0.0], dtype=np.float32)
    pat_b, _ = cluster_clip_to_letters(steps, cos_thresh=0.80, step_db=db, quiet_db=-35.0)
    assert pat_b.startswith("..A"), f"Expected '..A...', got {pat_b}"


def main():
    test_fixed_letter_fake_model()
    err_in, err_out = test_rotation_preserves_cosine_similarities()
    test_trim_and_clustering()

    res = {
        "status": "PASSED",
        "fixed_letter_fake_model_each_A_to_J": {L: 0.10 for L in LETTERS_10},
        "rotation_cosine_max_abs_err_word_subspace": err_in,
        "rotation_cosine_max_abs_err_outside_subspace": err_out,
        "trim_and_clustering_checks": "PASSED",
    }
    (Path(__file__).parent / "unit_test_results.json").write_text(json.dumps(res, indent=2))
    print("ALL FIRST CONTACT UNIT TESTS PASSED!")
    print("  1. Fixed-letter fake model: EXACT 10.000000% for EACH letter A..J (raw & calibrated)")
    print(f"  2. Rotation cosine invariance: max_err_in={err_in:.2e}, max_err_out={err_out:.2e} (< 1e-12)")
    print("  3. Digital silence trimming, order-of-appearance clustering, & shuffle multiset invariance: PASSED")


if __name__ == "__main__":
    main()
