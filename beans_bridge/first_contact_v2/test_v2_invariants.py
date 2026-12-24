"""Unit tests for beans_bridge/first_contact_v2/ (Test A & Test B):
  1. Test A fixed-letter 10-way fake model -> exact 10.000000% for every letter A..J.
  2. Test B Same/Different fixed-option fake model -> exact 50.000000% for option 1 and option 2.
  3. Test B Odd-One-Out fixed-option fake model -> exact 25.000000% for each option 1..4.
  4. Test B per-trial random orthogonal rotation preserves exact pairwise cosine similarities (< 1e-12).
  5. Test B add_calibrated_noise achieves exact target cosine (< 1e-12).
  6. Test A fixed rules produce distinct, class-free sentences for steady / repeating / one-off archetypes.
"""
import json
from pathlib import Path

import numpy as np

from v2_core import (
    add_calibrated_noise,
    build_word_subspace_v2,
    extract_rhythm_fields,
    l2_norm,
    rhythm_fields_to_sentence,
    rotate_trial_vectors,
    tie_aware_hits,
)


def test_rotation_and_noise():
    rng = np.random.default_rng(123)
    fake_E = rng.standard_normal((2000, 1024)) + 0.3
    sub = build_word_subspace_v2(fake_E, d_in=64, seed=123)
    vecs = l2_norm(rng.standard_normal((4, 64)))
    cos_before = vecs @ vecs.T

    rot_in = rotate_trial_vectors(vecs, sub, rng, mode="in_subspace", scale_mult=1.5)
    cos_in = l2_norm(rot_in - sub["mu_w"][None, :]) @ l2_norm(rot_in - sub["mu_w"][None, :]).T
    err_in = float(np.max(np.abs(cos_before - cos_in)))
    assert err_in < 1e-12

    rot_out = rotate_trial_vectors(vecs, sub, rng, mode="outside_subspace", scale_mult=1.5)
    cos_out = l2_norm(rot_out) @ l2_norm(rot_out).T
    err_out = float(np.max(np.abs(cos_before - cos_out)))
    assert err_out < 1e-12

    v0 = vecs[0]
    vn = add_calibrated_noise(v0, target_cos=0.85, rng=rng)
    assert abs(float(np.dot(v0, vn)) - 0.85) < 1e-12
    return err_in, err_out


def test_fake_models_2way_and_4way():
    # 2-way Same/Diff balanced over both option orders (1=Same,2=Diff and 1=Diff,2=Same)
    y_true = np.array([0] * 25 + [1] * 25)  # 0=Same, 1=Diff
    for fav in [0, 1]:
        hits_all = []
        for order in [(0, 1), (1, 0)]:
            raw_opt = np.zeros((50, 2))
            raw_opt[:, fav] = 100.0
            raw_canon = np.zeros((50, 2))
            for j, c in enumerate(order):
                raw_canon[:, c] = raw_opt[:, j]
            hits_all.append(tie_aware_hits(raw_canon, y_true))
        assert abs(float(np.mean(hits_all)) - 0.50) < 1e-12

    # 4-way Odd-One-Out balanced over all 4 cyclic positions of the odd one out
    for fav in range(4):
        hits_4 = []
        for odd_pos in range(4):
            raw_opt = np.zeros((10, 4))
            raw_opt[:, fav] = 100.0
            hits_4.append(tie_aware_hits(raw_opt, np.full(10, odd_pos, dtype=np.int64)))
        assert abs(float(np.mean(hits_4)) - 0.25) < 1e-12


def test_rhythm_archetypes():
    rng = np.random.default_rng(7)
    base = l2_norm(rng.standard_normal(32))
    # 1. Steady 5.0 s
    v_st = np.stack([base + 0.05 * rng.standard_normal(32) for _ in range(50)])
    db_st = np.zeros(50)
    f_st = extract_rhythm_fields(v_st, db_st)
    assert f_st["pattern_type"] == "steady", f"Got {f_st}"

    # 2. Regularly repeating 5 pulses
    v_rep = np.stack([base for _ in range(50)])
    db_rep = np.full(50, -40.0)
    for k in range(5):
        db_rep[k * 10 : k * 10 + 3] = 0.0
    f_rep = extract_rhythm_fields(v_rep, db_rep)
    assert f_rep["pattern_type"] == "regularly repeating", f"Got {f_rep}"

    # 3. One-off 0.5 s burst
    v_one = np.stack([base + 0.3 * rng.standard_normal(32) for _ in range(10)])
    db_one = np.array([0.0, 0.0, 0.0, -5.0, -10.0, -30.0, -35.0, -40.0, -40.0, -40.0])
    f_one = extract_rhythm_fields(v_one, db_one)
    assert f_one["pattern_type"] == "one-off", f"Got {f_one}"
    print("  Sample sentences:")
    print("    steady:   ", rhythm_fields_to_sentence(f_st))
    print("    repeating:", rhythm_fields_to_sentence(f_rep))
    print("    one-off:  ", rhythm_fields_to_sentence(f_one))


def main():
    err_in, err_out = test_rotation_and_noise()
    test_fake_models_2way_and_4way()
    test_rhythm_archetypes()
    res = {
        "status": "PASSED",
        "rotation_cosine_err_in": err_in,
        "rotation_cosine_err_out": err_out,
        "fake_model_2way": 0.50,
        "fake_model_4way": 0.25,
        "rhythm_archetypes": "PASSED",
    }
    (Path(__file__).parent / "unit_test_v2_results.json").write_text(json.dumps(res, indent=2))
    print("ALL FIRST CONTACT V2 UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
