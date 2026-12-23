"""Aggregate all ESC-50 50-Way K-Shot results and generate deliverables:
  - scores.json
  - curves.csv
  - disagreement_analysis.json
  - audit.json
  - esc50_50way_kshot.png
  - REPORT.md
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common_esc50 import (
    ESC_DIR,
    FOLDS,
    K_LIST,
    N_CLASSES,
    SEEDS,
    compute_disagreement_stats,
    load_esc50_features,
    make_split,
)

MODEL_FILES = [
    ("glimmer_30b", "Muse Glimmer 1.5 30B (Q4_K, 5x)", ESC_DIR / "glimmer_results.json"),
    ("qwen25_7b", "Qwen2.5-7B-Instruct (bf16, 1x)", ESC_DIR / "qwen25_7b_results.json"),
    ("gemma2_9b", "Gemma-2-9B-IT (bf16, 1x)", ESC_DIR / "gemma2_9b_results.json"),
]

LLM_CONDITIONS = [
    "our_per_ref",
    "our_diverse_anchors",
    "random_rotation",
    "icrl_ot_embed",
    "scrambled_extra_labels",
    "scrambled_extra_labels_per_ref",
]

BASELINE_METHODS = [
    "cosine_1nn",
    "cosine_1nn_centered",
    "nearest_centroid",
    "nearest_centroid_centered",
    "knn_weighted",
    "logistic_regression",
    "logistic_regression_c1",
]


def summarize_vals(vals):
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = std / np.sqrt(n) if n > 0 else 0.0
    # 95% CI using t-approx (1.96 for n>=15, 2.776 for n=5)
    t_mult = 2.145 if n == 15 else (2.776 if n == 5 else 1.96)
    return dict(
        mean=mean,
        std=std,
        se=se,
        ci95_lo=mean - t_mult * se,
        ci95_hi=mean + t_mult * se,
        n_splits=n,
    )


def main():
    data = load_esc50_features()
    target = data["target"]
    fold_arr = data["fold"]

    baselines = json.loads((ESC_DIR / "baselines.json").read_text())

    # Index baseline per-split dicts by (enc, K, f, s)
    base_idx = {}
    for enc in ("dasheng", "songmae"):
        for K in K_LIST:
            for sp in baselines[enc][str(K)]["splits"]:
                base_idx[(enc, K, sp["fold"], sp["seed"])] = sp

    loaded_models = []
    for tag, label, path in MODEL_FILES:
        if path.exists():
            loaded_models.append((tag, label, json.loads(path.read_text())))

    assert len(loaded_models) > 0, "No LLM result files found!"

    # 1. Build scores.json, curves.csv, audit.json, disagreement_analysis.json
    scores = dict(baselines={}, models={})
    curves_rows = []
    audit = dict(models={})
    disagreement = {}

    # Classical baselines summary
    for enc in ("dasheng", "songmae"):
        scores["baselines"][enc] = {}
        for K in K_LIST:
            k_str = str(K)
            splits = baselines[enc][k_str]["splits"]
            entry = {}
            for m in BASELINE_METHODS:
                top1s = [r[m]["top1"] for r in splits]
                d_m = dict(top1=summarize_vals(top1s))
                if "top5" in splits[0][m]:
                    d_m["top5"] = summarize_vals([r[m]["top5"] for r in splits])
                if "mean_p_true" in splits[0][m]:
                    d_m["mean_p_true"] = summarize_vals([r[m]["mean_p_true"] for r in splits])
                    d_m["nll"] = summarize_vals([r[m]["nll"] for r in splits])
                    d_m["ece15"] = summarize_vals([r[m]["ece15"] for r in splits])
                entry[m] = d_m
                curves_rows.append(dict(
                    model="classical",
                    encoder=enc,
                    method=m,
                    K=K,
                    n_splits=len(splits),
                    top1_mean=d_m["top1"]["mean"],
                    top1_std=d_m["top1"]["std"],
                    top1_unr_mean="",
                    valid_mass_mean="",
                    top5_mean=d_m["top5"]["mean"] if "top5" in d_m else "",
                    mean_p_true=d_m["mean_p_true"]["mean"] if "mean_p_true" in d_m else "",
                    nll=d_m["nll"]["mean"] if "nll" in d_m else "",
                    ece15=d_m["ece15"]["mean"] if "ece15" in d_m else "",
                ))
            scores["baselines"][enc][k_str] = entry

    # LLM models summary
    for tag, label, raw in loaded_models:
        scores["models"][tag] = dict(label=label, meta=raw.get("meta", {}), encoders={})
        disagreement[tag] = {}

        # Audit stats across all runs
        max_cos_errs = {}
        max_norm_errs = {}
        total_evals = 0

        for enc, enc_runs in raw.get("runs", {}).items():
            scores["models"][tag]["encoders"][enc] = {}
            disagreement[tag][enc] = {}

            for K in K_LIST:
                k_str = str(K)
                if k_str not in enc_runs or not enc_runs[k_str]:
                    continue
                split_dicts = sorted(enc_runs[k_str].values(), key=lambda x: (x["fold"], x["seed"]))
                k_entry = {}

                # Track max audit errors
                for sd in split_dicts:
                    for cond, aud in sd.get("audit", {}).items():
                        if "max_cos_err" in aud:
                            max_cos_errs[cond] = max(max_cos_errs.get(cond, 0.0), aud["max_cos_err"])
                        if "max_norm_err" in aud:
                            max_norm_errs[cond] = max(max_norm_errs.get(cond, 0.0), aud["max_norm_err"])

                for cond in LLM_CONDITIONS:
                    present = [sd for sd in split_dicts if cond in sd["conditions"]]
                    if not present:
                        continue
                    total_evals += len(present) * 400
                    metrics_block = {}
                    for mkey in ("top1_cond", "top1_unrestricted", "valid_top1_rate", "valid_mass", "top5", "mean_p_true", "nll", "ece15"):
                        metrics_block[mkey] = summarize_vals([sd["conditions"][cond][mkey] for sd in present])

                    # Paired delta vs cosine_1nn on identical splits
                    deltas_1nn = [
                        sd["conditions"][cond]["top1_cond"] - base_idx[(enc, K, sd["fold"], sd["seed"])]["cosine_1nn"]["top1"]
                        for sd in present
                    ]
                    deltas_cent = [
                        sd["conditions"][cond]["top1_cond"] - base_idx[(enc, K, sd["fold"], sd["seed"])]["nearest_centroid"]["top1"]
                        for sd in present
                    ]
                    metrics_block["delta_vs_1nn"] = summarize_vals(deltas_1nn)
                    metrics_block["delta_vs_centroid"] = summarize_vals(deltas_cent)
                    k_entry[cond] = metrics_block

                    curves_rows.append(dict(
                        model=tag,
                        encoder=enc,
                        method=cond,
                        K=K,
                        n_splits=len(present),
                        top1_mean=metrics_block["top1_cond"]["mean"],
                        top1_std=metrics_block["top1_cond"]["std"],
                        top1_unr_mean=metrics_block["top1_unrestricted"]["mean"],
                        valid_mass_mean=metrics_block["valid_mass"]["mean"],
                        top5_mean=metrics_block["top5"]["mean"],
                        mean_p_true=metrics_block["mean_p_true"]["mean"],
                        nll=metrics_block["nll"]["mean"],
                        ece15=metrics_block["ece15"]["mean"],
                    ))

                scores["models"][tag]["encoders"][enc][k_str] = k_entry

                # Disagreement analysis for K >= 2 on our_per_ref, our_diverse_anchors, random_rotation, icrl_ot_embed
                if K >= 2:
                    dis_k = {}
                    for cond in ("our_per_ref", "our_diverse_anchors", "random_rotation", "icrl_ot_embed"):
                        present = [sd for sd in split_dicts if cond in sd["conditions"]]
                        if not present:
                            continue
                        all_llm, all_1nn, all_cent, all_lr, all_y = [], [], [], [], []
                        for sd in present:
                            f, s = sd["fold"], sd["seed"]
                            b = base_idx[(enc, K, f, s)]
                            sp = make_split(target, fold_arr, f, s, K)
                            all_llm.extend(sd["conditions"][cond]["pred_cond"])
                            all_1nn.extend(b["cosine_1nn"]["pred"])
                            all_cent.extend(b["nearest_centroid"]["pred"])
                            all_lr.extend(b["logistic_regression"]["pred"])
                            all_y.extend(sp["test_y"].tolist())
                        dis_k[cond] = compute_disagreement_stats(all_llm, all_1nn, all_cent, all_lr, all_y)
                    disagreement[tag][enc][k_str] = dis_k

        audit["models"][tag] = dict(
            label=label,
            preflight=raw.get("preflight", {}),
            meta=raw.get("meta", {}),
            max_cos_err_by_cond=max_cos_errs,
            max_norm_err_by_cond=max_norm_errs,
            total_query_evals=total_evals,
            total_elapsed_sec=raw.get("total_elapsed_sec"),
        )

    # Save JSONs & CSV
    (ESC_DIR / "scores.json").write_text(json.dumps(scores, indent=2))
    (ESC_DIR / "disagreement_analysis.json").write_text(json.dumps(disagreement, indent=2))
    (ESC_DIR / "audit.json").write_text(json.dumps(audit, indent=2))

    fieldnames = [
        "model", "encoder", "method", "K", "n_splits",
        "top1_mean", "top1_std", "top1_unr_mean", "valid_mass_mean",
        "top5_mean", "mean_p_true", "nll", "ece15",
    ]
    with (ESC_DIR / "curves.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(curves_rows)

    # 2. Generate publication-grade 4-panel PNG chart
    make_plot(scores, disagreement, loaded_models)

    # 3. Generate crisp REPORT.md
    write_report(scores, disagreement, audit, loaded_models)
    print("Generated scores.json, curves.csv, disagreement_analysis.json, audit.json, esc50_50way_kshot.png, REPORT.md")


def best_our_cond(enc_scores, K_str="16"):
    """Pick the higher of our_diverse_anchors vs our_per_ref at K=16 (or max available K)."""
    ks = sorted(enc_scores.keys(), key=int)
    k_use = K_str if K_str in enc_scores else ks[-1]
    d = enc_scores[k_use]
    a = d.get("our_diverse_anchors", {}).get("top1_cond", {}).get("mean", -1)
    b = d.get("our_per_ref", {}).get("top1_cond", {}).get("mean", -1)
    return "our_diverse_anchors" if a >= b else "our_per_ref"


def make_plot(scores, disagreement, loaded_models):
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "figure.dpi": 200,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.8))
    ks_arr = np.array(K_LIST, dtype=float)
    x_pos = np.arange(len(K_LIST))

    model_colors = {
        "glimmer_30b": "#1f77b4",
        "gemma2_9b": "#d62728",
        "qwen25_7b": "#2ca02c",
    }
    model_short = {
        "glimmer_30b": "Glimmer-30B (Q4_K)",
        "gemma2_9b": "Gemma-2-9B (bf16)",
        "qwen25_7b": "Qwen2.5-7B (bf16)",
    }

    # Panels A & B: Top-1 Accuracy vs K for Dasheng (A) and SongMAE (B)
    for ax_idx, (enc, title) in enumerate([("dasheng", "A. ESC-50 50-Way K-Shot — Dasheng (768d)"),
                                           ("songmae", "B. ESC-50 50-Way K-Shot — SongMAE (1536d)")]):
        ax = axes[0, ax_idx]
        b = scores["baselines"][enc]
        for m, lbl, ls, col in [
            ("logistic_regression", "LogReg (C=10)", "--", "#333333"),
            ("cosine_1nn", "Cosine 1-NN", ":", "#666666"),
            ("nearest_centroid", "Nearest Centroid", "-.", "#999999"),
        ]:
            ys = [b[str(K)][m]["top1"]["mean"] * 100 for K in K_LIST]
            ax.plot(x_pos, ys, linestyle=ls, color=col, linewidth=1.6, marker="s", markersize=4, label=lbl)

        for tag, _, _ in loaded_models:
            enc_s = scores["models"][tag]["encoders"].get(enc, {})
            if not enc_s:
                continue
            col = model_colors.get(tag, "#8c564b")
            sname = model_short.get(tag, tag)
            best_c = best_our_cond(enc_s)
            ks_avail = [i for i, K in enumerate(K_LIST) if str(K) in enc_s]
            ys_ours = [enc_s[str(K_LIST[i])][best_c]["top1_cond"]["mean"] * 100 for i in ks_avail]
            es_ours = [enc_s[str(K_LIST[i])][best_c]["top1_cond"]["std"] * 100 for i in ks_avail]
            c_tag = "div" if best_c == "our_diverse_anchors" else "ref"
            ax.errorbar(ks_avail, ys_ours, yerr=es_ours, color=col, linewidth=2.2, marker="o", markersize=5.5, capsize=3,
                        label=f"{sname} Ours ({c_tag})")
            # Random rotation dashed in lighter alpha
            ys_rand = [enc_s[str(K_LIST[i])]["random_rotation"]["top1_cond"]["mean"] * 100 for i in ks_avail]
            ax.plot(ks_avail, ys_rand, color=col, linestyle="--", alpha=0.55, linewidth=1.3, marker="^", markersize=4,
                    label=f"{sname} RandRot")
            # ICRL OT-Embed dotted
            ys_ot = [enc_s[str(K_LIST[i])]["icrl_ot_embed"]["top1_cond"]["mean"] * 100 for i in ks_avail]
            ax.plot(ks_avail, ys_ot, color=col, linestyle=":", alpha=0.65, linewidth=1.3, marker="x", markersize=4,
                    label=f"{sname} OT-Embed")

        ax.axhline(2.0, color="#cccccc", linestyle="-", linewidth=0.9, label="Chance (2.0%)")
        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(K) for K in K_LIST])
        ax.set_xlabel("Shots per class (K)  [Total demos = 50K]")
        ax.set_ylabel("50-Way Top-1 Accuracy (%)")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, alpha=0.25)
        ax.set_ylim(0, 82)
        ax.legend(loc="upper left", ncol=2, framealpha=0.9, fontsize=7.2)

    # Panel C: Scrambled-Extra-Labels Control & True-Class Probability (Dasheng)
    ax = axes[1, 0]
    ax2 = ax.twinx()
    for tag, _, _ in loaded_models:
        enc_s = scores["models"][tag]["encoders"].get("dasheng", {})
        if not enc_s:
            continue
        col = model_colors.get(tag, "#8c564b")
        sname = model_short.get(tag, tag)
        best_c = best_our_cond(enc_s)
        scr_c = "scrambled_extra_labels" if best_c == "our_diverse_anchors" else "scrambled_extra_labels_per_ref"
        ks_avail = [i for i, K in enumerate(K_LIST) if str(K) in enc_s]
        ys_true = [enc_s[str(K_LIST[i])][best_c]["top1_cond"]["mean"] * 100 for i in ks_avail]
        ax.plot(ks_avail, ys_true, color=col, linewidth=2.2, marker="o", label=f"{sname} True Labels")
        ks_scr = [i for i in ks_avail if K_LIST[i] >= 2 and scr_c in enc_s[str(K_LIST[i])]]
        if ks_scr:
            ys_scr = [enc_s[str(K_LIST[i])][scr_c]["top1_cond"]["mean"] * 100 for i in ks_scr]
            ax.plot(ks_scr, ys_scr, color=col, linestyle="--", marker="v", alpha=0.75, label=f"{sname} Scrambled (K-1)")
        # NLL on right axis
        nlls = [enc_s[str(K_LIST[i])][best_c]["nll"]["mean"] for i in ks_avail]
        ax2.plot(ks_avail, nlls, color=col, linestyle=":", marker="d", markersize=4, alpha=0.7, label=f"{sname} NLL (right)")

    ax.axhline(2.0, color="#cccccc", linestyle="-", linewidth=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(K) for K in K_LIST])
    ax.set_xlabel("Shots per class (K)")
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax2.set_ylabel("Cross-Entropy Loss / NLL (nats)", color="#444444")
    ax.set_title("C. True vs. Scrambled-Extra-Labels Control & NLL (Dasheng)", fontweight="bold")
    ax.grid(True, alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center left", fontsize=7.2, framealpha=0.9)

    # Panel D: 1-NN vs Centroid Disagreement Diagnostic (Subset A: Centroid RIGHT & 1-NN WRONG)
    ax = axes[1, 1]
    ks_dis = [2, 4, 8, 16]
    xd = np.arange(len(ks_dis))
    for tag, _, _ in loaded_models:
        dis_enc = disagreement.get(tag, {}).get("dasheng", {})
        enc_s = scores["models"][tag]["encoders"].get("dasheng", {})
        if not dis_enc or not enc_s:
            continue
        col = model_colors.get(tag, "#8c564b")
        sname = model_short.get(tag, tag)
        best_c = best_our_cond(enc_s)
        xs, ag_cent, ag_1nn, ov_cent, ov_1nn = [], [], [], [], []
        for idx, K in enumerate(ks_dis):
            if str(K) in dis_enc and best_c in dis_enc[str(K)]:
                d = dis_enc[str(K)][best_c]
                xs.append(idx)
                ag_cent.append((d["subset_A_cent_right_1nn_wrong"]["agree_centroid"] or 0.0) * 100)
                ag_1nn.append((d["subset_A_cent_right_1nn_wrong"]["agree_1nn"] or 0.0) * 100)
                ov_cent.append(d["agree_centroid"] * 100)
                ov_1nn.append(d["agree_1nn"] * 100)
        if xs:
            ax.plot(xs, ag_cent, color=col, linewidth=2.2, marker="o", label=f"{sname}: SubA=Centroid (RIGHT)")
            ax.plot(xs, ag_1nn, color=col, linewidth=1.6, linestyle="--", marker="x", alpha=0.75, label=f"{sname}: SubA=1-NN (WRONG)")

    ax.set_xticks(xd)
    ax.set_xticklabels([str(K) for K in ks_dis])
    ax.set_xlabel("Shots per class (K)")
    ax.set_ylabel("Agreement on Subset A: Centroid RIGHT & 1-NN WRONG (%)")
    ax.set_title("D. 1-NN vs. Prototype Transition (Dasheng Subset A)", fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=7.5, framealpha=0.9)

    plt.suptitle("50-Way K-Shot Audio In-Context Classification on ESC-50 (Frozen Encoders, Training-Free Rotation)",
                 fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    plt.savefig(ESC_DIR / "esc50_50way_kshot.png", dpi=200)
    plt.close(fig)


def fmt_pct(d):
    return f"{d['mean']*100:.2f}% ± {d['std']*100:.2f}%"


def write_report(scores, disagreement, audit, loaded_models):
    lines = []
    lines.append("# 50-Way $K$-Shot In-Context Audio Classification on ESC-50")
    lines.append("")
    lines.append("Training-free orthogonal Procrustes rotation of frozen clip-level audio features (`Dasheng` 768d and `SongMAE` 1536d from `esc/feats.npz`) evaluated across official ESC-50 folds × random seeds with exact KV-cache prefix reuse and zero test or class-label leakage.")
    lines.append("")

    # Preflight & Audit Table
    lines.append("## 1. Preflight Verification & Geometry Audit")
    lines.append("")
    lines.append("| Model | Scale | Pure-Text 50-Way 1-Shot (Cond / Unr) | Pure-Text Valid Mass | KV-Cache Parity (Prob Max Diff) | Max Cosine Isometry Err | Total Query Evals |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for tag, label, _ in loaded_models:
        a = audit["models"][tag]
        pf = a["preflight"]
        pt = pf.get("pure_text_50way_1shot", {})
        prob_err = pf.get("kv_parity_max_prob_50", pf.get("kv_parity_b4_prob_50", 0.0))
        max_cos = max(a["max_cos_err_by_cond"].values()) if a["max_cos_err_by_cond"] else 0.0
        scale_str = f"{a['meta'].get('target_norm', 0)/max(a['meta'].get('median_norm', 1), 1e-9):.1f}×"
        lines.append(
            f"| {label} | `{scale_str}` | **{pt.get('top1_cond', 0)*100:.2f}%** / {pt.get('top1_unrestricted', 0)*100:.2f}% | "
            f"{pt.get('valid_mass', 0)*100:.1f}% | `{prob_err:.2e}` | `{max_cos:.2e}` | {a['total_query_evals']:,} |"
        )
    lines.append("")

    # Main Accuracy Tables for Dasheng and SongMAE
    for enc, enc_title in [("dasheng", "Dasheng (768d)"), ("songmae", "SongMAE (1536d)")]:
        lines.append(f"## 2. 50-Way $K$-Shot Accuracy — {enc_title} (Chance = 2.00%)")
        lines.append("")
        lines.append("### Classical & Statistical Baselines (5 folds × 3 seeds = 6,000 test evals / $K$)")
        lines.append("")
        lines.append("| Method | $K=1$ | $K=2$ | $K=4$ | $K=8$ | $K=16$ |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        b = scores["baselines"][enc]
        for m, mlabel in [
            ("cosine_1nn", "Cosine 1-NN (raw)"),
            ("cosine_1nn_centered", "Cosine 1-NN (support-centered)"),
            ("nearest_centroid", "Nearest Centroid (raw)"),
            ("nearest_centroid_centered", "Nearest Centroid (support-centered)"),
            ("knn_weighted", "Distance-Weighted $k$-NN ($k=\\min(5,K)$)"),
            ("logistic_regression", "Multinomial LogReg ($C=10.0$)"),
            ("logistic_regression_c1", "Multinomial LogReg ($C=1.0$)"),
        ]:
            vals = [fmt_pct(b[str(K)][m]["top1"]) for K in K_LIST]
            lines.append(f"| {mlabel} | " + " | ".join(vals) + " |")
        lines.append("")

        for tag, label, _ in loaded_models:
            enc_s = scores["models"][tag]["encoders"].get(enc, {})
            if not enc_s:
                continue
            n_sp = next(iter(enc_s.values()))["our_per_ref"]["top1_cond"]["n_splits"]
            lines.append(f"### {label} (`{n_sp}` splits × 400 queries = `{n_sp*400:,}` test evals / $K$)")
            lines.append("")
            lines.append("| Method | $K=1$ | $K=2$ | $K=4$ | $K=8$ | $K=16$ |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for cond, clabel in [
                ("our_per_ref", "**Ours: Per-Ref Procrustes** (`our_per_ref`)"),
                ("our_diverse_anchors", "**Ours: Diverse-Anchor Procrustes** (`our_diverse_anchors`, $M=64$)"),
                ("random_rotation", "Random Orthogonal Rotation (`random_rotation`)"),
                ("icrl_ot_embed", "ICRL OT-Embed (`icrl_ot_embed`)"),
                ("scrambled_extra_labels", "Control: Scrambled Extra $(K-1)$ Labels (`diverse`)"),
                ("scrambled_extra_labels_per_ref", "Control: Scrambled Extra $(K-1)$ Labels (`per_ref`)"),
            ]:
                row = []
                for K in K_LIST:
                    k_s = str(K)
                    if k_s in enc_s and cond in enc_s[k_s]:
                        row.append(fmt_pct(enc_s[k_s][cond]["top1_cond"]))
                    else:
                        row.append("—")
                lines.append(f"| {clabel} | " + " | ".join(row) + " |")
            lines.append("")

            # Probabilistic & calibration breakdown for best of our_diverse_anchors / our_per_ref
            best_c = best_our_cond(enc_s)
            lines.append(f"#### Probabilistic Calibration & Unrestricted Metrics — {label} (`{best_c}`)")
            lines.append("")
            lines.append("| $K$ | Top-1 (Cond) | Top-1 (Unrestricted) | Valid Class Mass | Top-5 | Mean $P(y_{\\text{true}})$ | NLL (nats) | ECE (15-bin) | $\\Delta$ vs. 1-NN |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for K in K_LIST:
                k_s = str(K)
                if k_s not in enc_s or best_c not in enc_s[k_s]:
                    continue
                m = enc_s[k_s][best_c]
                lines.append(
                    f"| {K} | **{m['top1_cond']['mean']*100:.2f}%** | {m['top1_unrestricted']['mean']*100:.2f}% | "
                    f"{m['valid_mass']['mean']*100:.1f}% | {m['top5']['mean']*100:.2f}% | "
                    f"{m['mean_p_true']['mean']:.4f} | {m['nll']['mean']:.3f} | {m['ece15']['mean']:.4f} | "
                    f"{m['delta_vs_1nn']['mean']*100:+.2f} pp |"
                )
            lines.append("")

    # 1-NN vs Statistical Classifier Transition Diagnostic
    lines.append("## 3. 1-NN vs. Statistical Prototype / LogReg Transition Diagnostic ($K \\in \\{2, 4, 8, 16\\}$)")
    lines.append("")
    for enc, enc_title in [("dasheng", "Dasheng"), ("songmae", "SongMAE")]:
        lines.append(f"### {enc_title}")
        lines.append("")
        lines.append("| Model (Condition) | $K$ | Agree 1-NN | Agree Centroid | Agree LogReg | SubA (Cent✓ 1NN✗): $n$ / Agree Cent / Agree 1NN | SubB (1NN✓ Cent✗): $n$ / Agree 1NN / Agree Cent | LLM vs. 1-NN |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for tag, label, _ in loaded_models:
            enc_s = scores["models"][tag]["encoders"].get(enc, {})
            dis_enc = disagreement.get(tag, {}).get(enc, {})
            if not enc_s or not dis_enc:
                continue
            best_c = best_our_cond(enc_s)
            for K in [2, 4, 8, 16]:
                k_s = str(K)
                if k_s not in dis_enc or best_c not in dis_enc[k_s]:
                    continue
                d = dis_enc[k_s][best_c]
                sa = d["subset_A_cent_right_1nn_wrong"]
                sb = d["subset_B_1nn_right_cent_wrong"]
                delta_1nn = enc_s[k_s][best_c]["delta_vs_1nn"]["mean"] * 100
                lines.append(
                    f"| {label} (`{best_c}`) | {K} | {d['agree_1nn']*100:.1f}% | {d['agree_centroid']*100:.1f}% | {d['agree_logreg']*100:.1f}% | "
                    f"{sa['n']} / {sa['agree_centroid']*100:.1f}% / {sa['agree_1nn']*100:.1f}% | "
                    f"{sb['n']} / {sb['agree_1nn']*100:.1f}% / {sb['agree_centroid']*100:.1f}% | "
                    f"{delta_1nn:+.2f} pp |"
                )
        lines.append("")

    (ESC_DIR / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
