"""Classical & statistical 50-way K-shot baselines on ESC-50 (Dasheng & SongMAE).

Evaluates identical 5 official folds x 3 seeds x K in {1, 2, 4, 8, 16} splits:
  - cosine_1nn (raw L2-normalized AND support-centered L2-normalized)
  - nearest_centroid (raw AND support-centered)
  - knn_weighted (cosine distance-weighted k-NN with k = min(5, K) for K>=2, equals 1-NN at K=1)
  - logistic_regression (L2-regularized multinomial LogReg, C=10.0 and C=1.0)
Saves per-split predictions & summary metrics to beans_bridge/esc50_fewshot/baselines.json.
"""
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from common_esc50 import (
    ESC_DIR,
    FOLDS,
    K_LIST,
    N_CLASSES,
    SEEDS,
    compute_ece_from_probs,
    load_esc50_features,
    make_split,
    unit64,
)


def run_baselines():
    t0 = time.monotonic()
    data = load_esc50_features()
    target = data["target"]
    fold_arr = data["fold"]

    results = {}
    for enc in ("dasheng", "songmae"):
        X_all = data[enc]
        enc_res = {}
        print(f"\n=== Classical Baselines: {enc} (shape={X_all.shape}) ===", flush=True)
        for K in K_LIST:
            k_splits = []
            for f in FOLDS:
                for s in SEEDS:
                    sp = make_split(target, fold_arr, f, s, K)
                    X_sup = X_all[sp["sup_idx"]]
                    y_sup = sp["sup_y"]
                    X_test = X_all[sp["test_idx"]]
                    y_test = sp["test_y"]

                    # Centered versions (exact same centering used by Procrustes)
                    mu = X_sup.mean(axis=0, keepdims=True)
                    S_c = unit64(X_sup - mu)
                    T_c = unit64(X_test - mu)

                    # 1. cosine_1nn (raw & centered)
                    sims_raw = X_test @ X_sup.T
                    pred_1nn = y_sup[np.argmax(sims_raw, axis=1)]
                    sims_c = T_c @ S_c.T
                    pred_1nn_c = y_sup[np.argmax(sims_c, axis=1)]

                    # 2. nearest_centroid (raw & centered)
                    cents = np.zeros((N_CLASSES, X_all.shape[1]), dtype=np.float64)
                    cents_c = np.zeros((N_CLASSES, X_all.shape[1]), dtype=np.float64)
                    for c in range(N_CLASSES):
                        cents[c] = X_sup[y_sup == c].mean(axis=0)
                        cents_c[c] = S_c[y_sup == c].mean(axis=0)
                    cents = unit64(cents)
                    cents_c = unit64(cents_c)
                    sim_cent = X_test @ cents.T
                    pred_cent = np.argmax(sim_cent, axis=1)
                    top5_cent = np.any(np.argpartition(-sim_cent, kth=4, axis=1)[:, :5] == y_test[:, None], axis=1)

                    sim_cent_c = T_c @ cents_c.T
                    pred_cent_c = np.argmax(sim_cent_c, axis=1)

                    # 3. knn_weighted (k = min(5, K) for K >= 2, equals 1-NN at K=1)
                    if K == 1:
                        pred_knn = pred_1nn.copy()
                    else:
                        k_nn = min(5, K)
                        knn = KNeighborsClassifier(n_neighbors=k_nn, metric="cosine", weights="distance")
                        knn.fit(X_sup, y_sup)
                        pred_knn = knn.predict(X_test)

                    # 4. logistic_regression (C=10.0 and C=1.0)
                    lr10 = LogisticRegression(C=10.0, max_iter=1000, solver="lbfgs")
                    lr10.fit(X_sup, y_sup)
                    probs_lr10 = lr10.predict_proba(X_test)
                    pred_lr10 = np.argmax(probs_lr10, axis=1)
                    top5_lr10 = np.any(np.argpartition(-probs_lr10, kth=4, axis=1)[:, :5] == y_test[:, None], axis=1)
                    p_true_lr10 = probs_lr10[np.arange(len(y_test)), y_test]
                    nll_lr10 = float(np.mean(-np.log(np.clip(p_true_lr10, 1e-12, 1.0))))
                    ece_lr10 = compute_ece_from_probs(probs_lr10, y_test)

                    lr1 = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
                    lr1.fit(X_sup, y_sup)
                    pred_lr1 = lr1.predict(X_test)

                    k_splits.append(dict(
                        fold=f,
                        seed=s,
                        K=K,
                        cosine_1nn=dict(top1=float(np.mean(pred_1nn == y_test)), pred=pred_1nn.astype(np.int16).tolist()),
                        cosine_1nn_centered=dict(top1=float(np.mean(pred_1nn_c == y_test)), pred=pred_1nn_c.astype(np.int16).tolist()),
                        nearest_centroid=dict(
                            top1=float(np.mean(pred_cent == y_test)),
                            top5=float(np.mean(top5_cent)),
                            pred=pred_cent.astype(np.int16).tolist(),
                        ),
                        nearest_centroid_centered=dict(
                            top1=float(np.mean(pred_cent_c == y_test)),
                            pred=pred_cent_c.astype(np.int16).tolist(),
                        ),
                        knn_weighted=dict(top1=float(np.mean(pred_knn == y_test)), pred=pred_knn.astype(np.int16).tolist()),
                        logistic_regression=dict(
                            top1=float(np.mean(pred_lr10 == y_test)),
                            top5=float(np.mean(top5_lr10)),
                            mean_p_true=float(np.mean(p_true_lr10)),
                            nll=nll_lr10,
                            ece15=ece_lr10,
                            pred=pred_lr10.astype(np.int16).tolist(),
                        ),
                        logistic_regression_c1=dict(
                            top1=float(np.mean(pred_lr1 == y_test)),
                            pred=pred_lr1.astype(np.int16).tolist(),
                        ),
                    ))

            summary = {}
            for m in ("cosine_1nn", "cosine_1nn_centered", "nearest_centroid", "nearest_centroid_centered", "knn_weighted", "logistic_regression", "logistic_regression_c1"):
                vals = [r[m]["top1"] for r in k_splits]
                summary[m] = dict(mean=float(np.mean(vals)), std=float(np.std(vals, ddof=1)))
            print(
                f"  K={K:2d} | 1NN={summary['cosine_1nn']['mean']*100:5.2f}% (c:{summary['cosine_1nn_centered']['mean']*100:5.2f}%) "
                f"| Cent={summary['nearest_centroid']['mean']*100:5.2f}% (c:{summary['nearest_centroid_centered']['mean']*100:5.2f}%) "
                f"| kNNw={summary['knn_weighted']['mean']*100:5.2f}% "
                f"| LR10={summary['logistic_regression']['mean']*100:5.2f}% (LR1={summary['logistic_regression_c1']['mean']*100:5.2f}%)",
                flush=True,
            )
            enc_res[str(K)] = dict(summary=summary, splits=k_splits)
        results[enc] = enc_res

    out_path = ESC_DIR / "baselines.json"
    out_path.write_text(json.dumps(results))
    print(f"\nSaved {out_path} in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    run_baselines()
