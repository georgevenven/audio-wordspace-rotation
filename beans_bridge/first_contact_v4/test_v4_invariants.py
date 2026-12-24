"""Unit tests for beans_bridge/first_contact_v4/ geometric and scoring invariants."""
import json
import sys
from pathlib import Path

import numpy as np

V4_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(V4_DIR))

from v4_core import (
    SEED,
    generate_analogy_trials,
    generate_between_trials,
    generate_rank3_trials,
    rank3_kendall_tau,
    score_abx_both_orders_metrics,
    tie_aware_hits,
)


def main():
    # 1. Between geometry (orthogonal & geodesic)
    b_orth = generate_between_trials(n_trials=30, d=768, endpoint_cos=0.0)
    err_b_ab = max(abs(t["cos_ab"] - 0.0) for t in b_orth)
    err_b_m = max(max(abs(t["cos_ma"] - 1.0 / np.sqrt(2)), abs(t["cos_mb"] - 1.0 / np.sqrt(2))) for t in b_orth)
    assert err_b_ab < 1e-12 and err_b_m < 1e-12

    b_geod = generate_between_trials(n_trials=30, d=768, endpoint_cos=0.3)
    target_m = float(np.sqrt((1.0 + 0.3) / 2.0))
    err_bg_ab = max(abs(t["cos_ab"] - 0.3) for t in b_geod)
    err_bg_m = max(max(abs(t["cos_ma"] - target_m), abs(t["cos_mb"] - target_m)) for t in b_geod)
    assert err_bg_ab < 1e-12 and err_bg_m < 1e-12

    # 2. Rank-3 geometry
    r3 = generate_rank3_trials(n_trials=36, d=768, target_cos=(0.90, 0.55, 0.15))
    err_r3 = 0.0
    for t in r3:
        sorted_c = sorted(t["cos_x_abc"], reverse=True)
        err_r3 = max(err_r3, max(abs(a - b) for a, b in zip(sorted_c, [0.90, 0.55, 0.15])))
    assert err_r3 < 1e-12
    assert abs(rank3_kendall_tau(0, 0) - 1.0) < 1e-12
    assert abs(rank3_kendall_tau(0, 5) - (-1.0)) < 1e-12

    # 3. Analogy geometry (orth & signed): C MUST be strictly equidistant to D_true and D_foil!
    ao = generate_analogy_trials(n_trials=40, d=768, mode="orth")
    err_ao_eq = max(abs(t["cos_C_Dtrue"] - t["cos_C_Dfoil"]) for t in ao)
    target_orth_off = 0.5 / (2.0 - np.sqrt(2.0))  # exact spherical chord cosine = 0.85355339
    err_ao_off = max(max(abs(t["cos_off_true"] - target_orth_off), abs(t["cos_off_foil"] - 0.0)) for t in ao)
    assert err_ao_eq < 1e-12 and err_ao_off < 1e-12

    asg = generate_analogy_trials(n_trials=40, d=768, mode="signed")
    err_as_eq = max(abs(t["cos_C_Dtrue"] - t["cos_C_Dfoil"]) for t in asg)
    target_signed_off = 1.0 / np.sqrt(4.0 - 2.0 * np.sqrt(2.0))  # exact cos(pi/8) = 0.92387953
    err_as_off = max(max(abs(t["cos_off_true"] - target_signed_off), abs(t["cos_off_foil"] - (-target_signed_off))) for t in asg)
    assert err_as_eq < 1e-12 and err_as_off < 1e-12

    # 4. Fixed-option fake model exact chance on ABX (more & less), between (33.33%), rank3 (16.67%)
    cids = np.repeat(np.arange(100), 10)
    y1 = np.tile(np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]), 100)
    fake_l1 = np.full(1000, 7.5)
    fake_l2 = np.full(1000, 1.2)
    m_more = score_abx_both_orders_metrics(fake_l1, fake_l2, fake_l1, fake_l2, y1, cids, [7.5, 1.2], n_classes=100)
    m_less = score_abx_both_orders_metrics(fake_l1, fake_l2, fake_l1, fake_l2, 1 - y1, cids, [7.5, 1.2], n_classes=100)
    assert abs(m_more["paired"]["mean"] - 0.5) < 1e-12
    assert abs(m_less["paired"]["mean"] - 0.5) < 1e-12

    fake_b = float(tie_aware_hits(np.tile([5.0, 1.0, 2.0], (30, 1)), [t["mid_pos"] for t in b_orth]).mean())
    fake_r = float(tie_aware_hits(np.tile([5.0, 1.0, 2.0, 3.0, 0.0, 4.0], (36, 1)), [t["true_perm_idx"] for t in r3]).mean())
    assert abs(fake_b - 1.0 / 3.0) < 1e-12
    assert abs(fake_r - 1.0 / 6.0) < 1e-12

    res = {
        "status": "PASS",
        "between_orth_err": [err_b_ab, err_b_m],
        "between_geod_err": [err_bg_ab, err_bg_m],
        "rank3_cos_err": err_r3,
        "analogy_orth_equidist_err": err_ao_eq,
        "analogy_orth_offset_err": err_ao_off,
        "analogy_signed_equidist_err": err_as_eq,
        "analogy_signed_offset_err": err_as_off,
        "fake_abx_more": m_more["paired"]["mean"],
        "fake_abx_less": m_less["paired"]["mean"],
        "fake_between": fake_b,
        "fake_rank3": fake_r,
    }
    (V4_DIR / "unit_test_v4_results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
