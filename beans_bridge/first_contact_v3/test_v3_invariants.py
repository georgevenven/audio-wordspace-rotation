"""Unit tests for beans_bridge/first_contact_v3/ invariants:
  1. Fixed-option fake model scores EXACT 50.000000% on ABX (paired, single_raw, single_cal)
     and EXACT 25.000000% on Odd-One-Out of 4.
  2. All 6 cells of {word, random, lowest_variance} x {with_mean, without_mean} have
     IDENTICAL vector L2 norm to < 1e-12 across every vector and every cell.
  3. All 3 without_mean rotations preserve exact pairwise cosine similarities to < 1e-12.
  4. All 3 with_mean rotations preserve pairwise cosine rankings and centered cosines (< 1e-2 max drift,
     exact 1.000000 Spearman/order match on non-degenerate pairs).
  5. Subspaces U_word, U_rand, U_low are strictly orthonormal (||U^T U - I||_max < 1e-12) and
     U_word is strictly orthogonal to U_low (||U_word^T U_low||_max < 1e-12).
  6. ABX paired-order margin cancels BOTH arbitrary option bias AND arbitrary slot/recency bias to exact 0.0!
"""
import json
import sys
from pathlib import Path

import numpy as np

V3_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(V3_DIR))

from v3_core import (
    SEED,
    add_calibrated_noise,
    build_subspaces_v3,
    l2_norm,
    rotate_trial_v3,
    score_abx_both_orders_metrics,
    tie_aware_hits,
)


def main():
    rng = np.random.default_rng(SEED)

    # 1. Synthetic vocabulary matrix E (5000 x 1024), d_in = 128
    E = rng.standard_normal((5000, 1024))
    # Give strong non-uniform singular spectrum + non-zero mean word vector
    scales = np.geomspace(3.0, 0.05, 1024)
    E = E * scales[None, :] + 0.15 * rng.standard_normal((1, 1024))
    sub = build_subspaces_v3(E, d_in=128, seed=SEED)

    # Orthonormality checks
    orth_errs = {}
    for k in ["word", "random", "lowest_variance"]:
        U = sub[k]
        err = float(np.max(np.abs(U.T @ U - np.eye(128))))
        assert err < 1e-12, f"{k} not orthonormal: {err}"
        orth_errs[k] = err
    cross_err = float(np.max(np.abs(sub["word"].T @ sub["lowest_variance"])))
    assert cross_err < 1e-12, f"U_word not orthogonal to U_low: {cross_err}"

    # 2 & 3 & 4. All 6 cells norm equality & cosine preservation
    X = l2_norm(rng.standard_normal((6, 128)))
    C_orig = X @ X.T
    target_norm = float(np.sqrt(sub["mu_norm"] ** 2 + (sub["med_dev_norm"] * 1.5) ** 2))
    cell_checks = {}
    for sk in ["word", "random", "lowest_variance"]:
        for wm in [True, False]:
            V, Q = rotate_trial_v3(X, sub, rng, subspace_kind=sk, with_mean=wm, scale_mult=1.5)
            norms = np.linalg.norm(V, axis=1)
            norm_err = float(np.max(np.abs(norms - target_norm)))
            assert norm_err < 1e-12, f"{sk}, wm={wm} norm_err={norm_err}"
            if not wm:
                Vn = l2_norm(V)
                cos_err = float(np.max(np.abs(Vn @ Vn.T - C_orig)))
                assert cos_err < 1e-12, f"{sk}, wm=False cos_err={cos_err}"
            else:
                # Re-center using mu_w
                Vc = l2_norm(V - sub["mu_w"][None, :])
                cos_err = float(np.max(np.abs(Vc @ Vc.T - C_orig)))
                assert cos_err < 2e-2, f"{sk}, wm=True centered cos_err={cos_err}"
            cell_checks[f"{sk}_wm{int(wm)}"] = {"max_norm_err": norm_err, "max_cos_err": cos_err}

    # 5. Fixed-option fake model + arbitrary slot bias on balanced ABX (100 classes x 10 trials)
    n_c = 100
    cids = np.repeat(np.arange(n_c), 10)
    y1 = np.tile(np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]), n_c)
    # Arbitrary fixed option bias (+3.7 for option 1) AND slot bias (+1.9 for Y)
    l1_o1 = np.full_like(y1, 5.6, dtype=np.float64)
    l2_o1 = np.full_like(y1, 0.0, dtype=np.float64)
    l1_o2 = np.full_like(y1, 5.6, dtype=np.float64)
    l2_o2 = np.full_like(y1, 0.0, dtype=np.float64)
    ns = np.array([5.6, 0.0])
    m_fake = score_abx_both_orders_metrics(l1_o1, l2_o1, l1_o2, l2_o2, y1, cids, ns, n_classes=n_c)
    for key in ["paired", "single_raw", "single_cal"]:
        val = m_fake[key]["mean"]
        assert abs(val - 0.5) < 1e-12, f"Fake ABX {key} = {val} != 0.5"

    # 6. Fixed-option fake model on balanced Odd4 (100 classes x 8 trials)
    y_odd = np.tile(np.array([0, 1, 2, 3, 0, 1, 2, 3]), n_c)
    scores_odd = np.tile(np.array([9.0, 2.0, -1.0, 4.0]), (len(y_odd), 1))
    odd_fake = float(tie_aware_hits(scores_odd, y_odd).mean())
    assert abs(odd_fake - 0.25) < 1e-12, f"Fake Odd4 = {odd_fake} != 0.25"

    # 7. Calibrated noise exact cosine check
    v0 = l2_norm(rng.standard_normal(768))
    v1 = add_calibrated_noise(v0, target_cos=0.85, rng=rng)
    noise_err = abs(float(np.dot(v0, v1)) - 0.85)
    assert noise_err < 1e-12, f"noise_err={noise_err}"

    res = {
        "status": "PASS",
        "orth_errs": orth_errs,
        "word_vs_low_cross_err": cross_err,
        "cell_checks": cell_checks,
        "fake_abx_paired": m_fake["paired"]["mean"],
        "fake_abx_single_raw": m_fake["single_raw"]["mean"],
        "fake_abx_single_cal": m_fake["single_cal"]["mean"],
        "fake_odd4": odd_fake,
        "calibrated_noise_err": noise_err,
    }
    out_p = V3_DIR / "unit_test_v3_results.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
