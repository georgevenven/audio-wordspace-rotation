"""Phase 5: Generate publication-quality figures from results.json:
  1) fig_layer_curve.png: 29-layer alignment curves (Dasheng & SongMAE, Seen CV vs Unseen ± SE,
     100-shuffle null band, seen-selected L*, Qwen GPU overlay) + 29-layer Qwen Oracle read-out cliff.
  2) fig_zero_example_qwen.png: Comparison of (a)-(e) + shuffled controls + Null + Oracle
     with strict n=50 class-level 95% bootstrap CIs for both Dasheng and SongMAE.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b/beans_bridge/zero_example_align")
RES_PATH = OUT_DIR / "results.json"


def make_fig_layer_curve(res):
    p2 = res["phase2_cpu_29layers"]["reps"]["prompt_ctx"]
    p3 = res["phase3_seen_only_selection"]
    p4 = res["phase4_qwen_unseen"]["encoders"]
    layer_names = res["phase2_cpu_29layers"]["layer_names"]
    xs = np.arange(len(layer_names))
    short_labels = ["Emb"] + [f"{i}" for i in range(28)]

    fig = plt.figure(figsize=(14.5, 8.2), dpi=220)
    gs = fig.add_gridspec(2, 2, height_ratios=[2.3, 1.15], hspace=0.34, wspace=0.16)

    enc_meta = [
        ("dasheng", "Dasheng (768-D, Primary)", "L8", 0),
        ("songmae", "SongMAE (1536-D, Replication)", "L10", 1),
    ]

    for enc_key, title, lstar_name, col in enc_meta:
        ax = fig.add_subplot(gs[0, col])
        d_layers = p2[enc_key]["layers"]
        lstar_idx = layer_names.index(lstar_name)

        r_seen = np.array([d_layers[ln]["ridge"]["inner_seen_cv_mean"] * 100 for ln in layer_names])
        r_unseen = np.array([d_layers[ln]["ridge"]["unseen_centered"]["mean"] * 100 for ln in layer_names])
        r_se = np.array([d_layers[ln]["ridge"]["unseen_centered"]["se"] * 100 for ln in layer_names])

        p_seen = np.array([d_layers[ln]["procrustes"]["inner_seen_cv_mean"] * 100 for ln in layer_names])
        p_unseen = np.array([d_layers[ln]["procrustes"]["unseen_centered"]["mean"] * 100 for ln in layer_names])
        p_se = np.array([d_layers[ln]["procrustes"]["unseen_centered"]["se"] * 100 for ln in layer_names])

        # 100-shuffle null band (unrestricted Ridge at L*)
        null_d = p2[enc_key]["null_100_shuffles"][lstar_name]["unrestricted"]["ridge"]
        n_lo, n_hi = null_d["ci95_interval"][0] * 100, null_d["ci95_interval"][1] * 100
        ax.axhspan(n_lo, n_hi, color="#9e9e9e", alpha=0.22, label=f"100-shuffle 95% null [{n_lo:.1f}–{n_hi:.1f}%]")
        ax.axhline(10.0, color="#616161", ls=":", lw=1.1)

        # Shade unreadable MCQ region (L15..L27)
        ax.axvspan(15.5, 28.5, color="#ffebee", alpha=0.45, zorder=0)

        # CPU Lookup curves
        ax.fill_between(xs, r_unseen - r_se, r_unseen + r_se, color="#1565c0", alpha=0.14)
        ax.plot(xs, r_unseen, color="#1565c0", lw=2.2, marker="o", ms=3.5, label="CPU Ridge (unseen ± 1 SE, n=50)")
        ax.plot(xs, r_seen, color="#1565c0", lw=1.5, ls="--", alpha=0.8, label="CPU Ridge (inner seen-only CV)")

        ax.fill_between(xs, p_unseen - p_se, p_unseen + p_se, color="#2e7d32", alpha=0.12)
        ax.plot(xs, p_unseen, color="#2e7d32", lw=1.9, marker="s", ms=3.0, label="CPU Procrustes (unseen ± 1 SE)")
        ax.plot(xs, p_seen, color="#2e7d32", lw=1.3, ls="--", alpha=0.75, label="CPU Procrustes (inner seen-only CV)")

        # Qwen GPU zero-example cal points overlaid at Emb, L*, L14
        q_arms = p4[enc_key]["arms"]
        q_pts_x = [0, lstar_idx, 15]
        q_pts_y = [
            q_arms["ridge_embed"]["cal"]["mean"] * 100,
            q_arms[f"ridge_{lstar_name}"]["cal"]["mean"] * 100,
            q_arms["ridge_L14"]["cal"]["mean"] * 100,
        ]
        q_pts_se = [
            q_arms["ridge_embed"]["cal"]["se"] * 100,
            q_arms[f"ridge_{lstar_name}"]["cal"]["se"] * 100,
            q_arms["ridge_L14"]["cal"]["se"] * 100,
        ]
        ax.errorbar(
            q_pts_x, q_pts_y, yerr=q_pts_se,
            fmt="*", color="#d84315", mfc="#ff5722", mec="#7f0000", ms=11, lw=1.6, capsize=3, zorder=6,
            label="Frozen Qwen GPU Ridge (cal ± 1 SE)",
        )

        # Vertical line for strictly seen-selected L*
        ax.axvline(lstar_idx, color="#bf360c", ls="-.", lw=1.4, alpha=0.85)
        ax.text(
            lstar_idx - 0.35, 43.8,
            f"Seen-selected $L^*$ = {lstar_name}\nCPU: {r_unseen[lstar_idx]:.1f}% | Qwen: {q_pts_y[1]:.1f}%",
            fontsize=8.3, fontweight="bold", color="#bf360c", va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bf360c", alpha=0.92),
        )
        ax.text(22.2, 43.8, "L15–L27:\nMCQ Read-out Cliff", fontsize=8.2, color="#b71c1c", ha="center", va="top", style="italic")

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xticks(xs[::2])
        ax.set_xticklabels([short_labels[i] for i in xs[::2]], fontsize=8.5)
        ax.set_xlim(-0.7, 28.7)
        ax.set_ylim(3.5, 45.5)
        ax.set_xlabel("Qwen2.5-7B-Instruct Target Layer (Emb = embed_tokens, 0–27 = Transformer blocks)", fontsize=9)
        if col == 0:
            ax.set_ylabel("10-Way Unseen Top-1 Accuracy (%)", fontsize=10)
        ax.grid(True, alpha=0.25, ls="--")
        if col == 0:
            ax.legend(loc="lower left", fontsize=7.6, framealpha=0.92, ncol=1)

    # Bottom panel: 29-Layer Qwen Oracle Read-Out Curve (Split-0 SEEN classes)
    ax_o = fig.add_subplot(gs[1, :])
    o29 = p3["oracle_29layers_seen"]
    oa_raw = [o29[ln]["prompt_A_raw"] * 100 for ln in layer_names]
    oa_cal = [o29[ln]["prompt_A_cal"] * 100 for ln in layer_names]
    ob_cal = [o29[ln]["prompt_B_cal"] * 100 for ln in layer_names]

    ax_o.axvspan(-0.7, 15.5, color="#e8f5e9", alpha=0.45, zorder=0)
    ax_o.axvspan(15.5, 28.7, color="#ffebee", alpha=0.55, zorder=0)
    ax_o.axhline(10.0, color="#616161", ls=":", lw=1.0)
    ax_o.plot(xs, oa_cal, color="#1565c0", lw=2.3, marker="o", ms=4.5, label="Oracle Prompt A (MCQ, null-calibrated)")
    ax_o.plot(xs, oa_raw, color="#42a5f5", lw=1.6, ls="--", marker="^", ms=3.8, label="Oracle Prompt A (MCQ, raw uncalibrated)")
    ax_o.plot(xs, ob_cal, color="#6a1b9a", lw=1.8, ls="-.", marker="s", ms=3.5, label="Oracle Prompt B (Direct log-prob, null-calibrated)")

    ax_o.axvline(9, color="#bf360c", ls="-.", lw=1.2, alpha=0.7)
    ax_o.axvline(11, color="#00695c", ls="-.", lw=1.2, alpha=0.7)
    ax_o.annotate(
        "Sharp MCQ read-out cliff:\nL14 (97%) → L15 (33%) → L17 (16%)",
        xy=(16, 33), xytext=(17.6, 26),
        arrowprops=dict(arrowstyle="->", color="#b71c1c", lw=1.4),
        fontsize=8.6, fontweight="bold", color="#b71c1c",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#b71c1c", alpha=0.94),
    )
    ax_o.text(6.5, 42, "Readable MCQ Zone (L0–L14)\nOracle = 96–100% cal", fontsize=8.8, color="#1b5e20", ha="center", fontweight="bold")
    ax_o.set_title("Qwen2.5-7B-Instruct Single-Token Causal Read-Out Window (Oracle Text Injection on Split-0 Seen Classes)", fontsize=10.8, fontweight="bold", pad=6)
    ax_o.set_xticks(xs)
    ax_o.set_xticklabels(short_labels, fontsize=8.2)
    ax_o.set_xlim(-0.7, 28.7)
    ax_o.set_ylim(0, 108)
    ax_o.set_ylabel("Oracle Top-1 (%)", fontsize=9.5)
    ax_o.set_xlabel("Injection Layer in Frozen Qwen2.5-7B-Instruct", fontsize=9.5)
    ax_o.grid(True, alpha=0.25, ls="--")
    ax_o.legend(loc="lower left", fontsize=8.2, framealpha=0.93, ncol=3)

    fig.suptitle(
        "29-Layer Audio→Qwen Alignment vs. Causal Read-Out Window (ESC-50, 5 Canonical 40/10 Splits, n=50 Classes)",
        fontsize=12.8, fontweight="bold", y=0.98,
    )
    out_path = OUT_DIR / "fig_layer_curve.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] Saved {out_path}", flush=True)


def make_fig_zero_example_qwen(res):
    p2 = res["phase2_cpu_29layers"]["reps"]["prompt_ctx"]
    p4_shared = res["phase4_qwen_unseen"]["shared"]
    p4_enc = res["phase4_qwen_unseen"]["encoders"]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.8), dpi=220, sharey=False)

    enc_specs = [
        ("dasheng", "Dasheng (768-D, Primary) — Seen-Selected $L^*$ = L8", "L8"),
        ("songmae", "SongMAE (1536-D, Replication) — Seen-Selected $L^*$ = L10", "L10"),
    ]

    for ax, (enc_key, title, lstar) in zip(axes, enc_specs):
        arms = p4_enc[enc_key]["arms"]
        shuf = p4_enc[enc_key]["shuffled_controls"]
        cpu_l = p2[enc_key]["layers"]
        paired = p4_enc[enc_key]["paired_tests"]["cal"]

        # Rows from bottom to top
        entries = [
            ("Null / Zero-Audio", p4_shared["null_audio"]["raw"], p4_shared["null_audio"]["cal"], "#9e9e9e", "control"),
            (f"Shuffled Ridge ({lstar}, 5×)", shuf[f"shuffled_ridge_{lstar}"]["raw"], shuf[f"shuffled_ridge_{lstar}"]["cal"], "#757575", "control"),
            ("Shuffled Ridge (Emb, 5×)", shuf["shuffled_ridge_embed"]["raw"], shuf["shuffled_ridge_embed"]["cal"], "#757575", "control"),
            ("(b) Qwen Procrustes → Emb", arms["procrustes_embed"]["raw"], arms["procrustes_embed"]["cal"], "#4db6ac", "qwen"),
            ("(a) Qwen Ridge → Emb", arms["ridge_embed"]["raw"], arms["ridge_embed"]["cal"], "#1976d2", "qwen"),
            (f"(c2) Qwen Procrustes → {lstar}", arms[f"procrustes_{lstar}"]["raw"], arms[f"procrustes_{lstar}"]["cal"], "#00897b", "qwen"),
            (f"(c) Qwen Ridge → {lstar} ($L^*$)", arms[f"ridge_{lstar}"]["raw"], arms[f"ridge_{lstar}"]["cal"], "#d84315", "qwen_hi"),
            ("(c') Qwen Ridge → L14", arms["ridge_L14"]["raw"], arms["ridge_L14"]["cal"], "#ef6c00", "qwen"),
            ("(e) CPU Lookup Ridge → Emb", None, cpu_l["embed_tokens"]["ridge"]["unseen_centered"], "#5c6bc0", "cpu"),
            (f"(e) CPU Lookup Ridge → {lstar}", None, cpu_l[lstar]["ridge"]["unseen_centered"], "#283593", "cpu"),
            (f"Oracle Text Injection ({lstar})", p4_shared["oracle"][lstar]["raw"], p4_shared["oracle"][lstar]["cal"], "#2e7d32", "oracle"),
        ]

        ys = np.arange(len(entries))
        ax.axvline(10.0, color="#616161", ls=":", lw=1.2, zorder=1)

        for yi, (label, raw_d, cal_d, color, kind) in enumerate(entries):
            m_cal = cal_d["mean"] * 100
            lo_cal, hi_cal = cal_d["ci95"][0] * 100, cal_d["ci95"][1] * 100
            err_lo = max(0.0, m_cal - lo_cal)
            err_hi = max(0.0, hi_cal - m_cal)

            if kind in ("cpu", "oracle"):
                bar_h = 0.56
                ax.barh(yi, m_cal, height=bar_h, color=color, alpha=0.82 if kind == "cpu" else 0.72, edgecolor="black", lw=0.6, zorder=3)
                ax.errorbar(m_cal, yi, xerr=[[err_lo], [err_hi]], fmt="none", ecolor="black", elinewidth=1.4, capsize=3.5, zorder=4)
                ax.text(min(hi_cal + 1.2, 102.0), yi, f"{m_cal:.1f}%", va="center", ha="left", fontsize=8.6, fontweight="bold", color=color)
            else:
                # Plot BOTH null-calibrated (solid bar, top offset) and raw uncalibrated (lighter hatched bar, bottom offset)
                m_raw = raw_d["mean"] * 100
                lo_r, hi_r = raw_d["ci95"][0] * 100, raw_d["ci95"][1] * 100
                ax.barh(yi + 0.16, m_cal, height=0.31, color=color, alpha=0.92, edgecolor="black", lw=0.6, zorder=3,
                        label="Null-prior calibrated" if (yi == 6 and enc_key == "dasheng") else None)
                ax.errorbar(m_cal, yi + 0.16, xerr=[[max(0.0, m_cal - lo_cal)], [max(0.0, hi_cal - m_cal)]],
                            fmt="none", ecolor="black", elinewidth=1.3, capsize=2.8, zorder=4)

                ax.barh(yi - 0.16, m_raw, height=0.31, color=color, alpha=0.38, edgecolor=color, lw=0.9, hatch="///", zorder=3,
                        label="Raw uncalibrated" if (yi == 6 and enc_key == "dasheng") else None)
                ax.errorbar(m_raw, yi - 0.16, xerr=[[max(0.0, m_raw - lo_r)], [max(0.0, hi_r - m_raw)]],
                            fmt="none", ecolor="#424242", elinewidth=1.1, capsize=2.3, zorder=4)

                x_txt = max(hi_cal, hi_r) + 1.1
                ax.text(x_txt, yi + 0.15, f"{m_cal:.1f}% cal", va="center", ha="left", fontsize=8.0,
                        fontweight="bold" if kind == "qwen_hi" else "normal", color="#111111")
                ax.text(x_txt, yi - 0.17, f"{m_raw:.1f}% raw", va="center", ha="left", fontsize=7.6, color="#555555")

        # Significance callout box
        p_shuf = paired["ridge_Lstar_vs_shuf5"]["wilcoxon_p"]
        p_emb = paired["ridge_Lstar_vs_ridge_embed"]["wilcoxon_p"]
        d_emb = paired["ridge_Lstar_vs_ridge_embed"]["mean_diff"] * 100
        p_cpu = paired["qwen_ridge_Lstar_vs_cpu_Lstar"]["wilcoxon_p"]
        d_cpu = paired["qwen_ridge_Lstar_vs_cpu_Lstar"]["mean_diff"] * 100
        box_txt = (
            f"Paired n=50 class-level Wilcoxon (cal):\n"
            f"• {lstar} vs Shuffled: p = {p_shuf:.1e}\n"
            f"• {lstar} vs Emb: {d_emb:+.1f} pts (p = {p_emb:.4f})\n"
            f"• Qwen {lstar} vs CPU {lstar}: {d_cpu:+.1f} pts (p = {p_cpu:.2f})"
        )
        ax.text(
            54.0, 2.1, box_txt, fontsize=8.2, va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.4", fc="#fff8e1", ec="#ff8f00", lw=1.0, alpha=0.95),
        )

        ax.set_yticks(ys)
        ax.set_yticklabels([e[0] for e in entries], fontsize=8.8)
        ax.set_xlim(0, 113)
        ax.set_xlabel("10-Way Unseen Top-1 Accuracy (%, n=50 Classes, 95% Bootstrap CI)", fontsize=9.5)
        ax.set_title(title, fontsize=11.0, fontweight="bold", pad=8)
        ax.grid(True, axis="x", alpha=0.25, ls="--")
        # Visual separator lines
        ax.axhline(2.5, color="#bdbdbd", ls="-", lw=0.8)
        ax.axhline(7.5, color="#bdbdbd", ls="-", lw=0.8)
        ax.axhline(9.5, color="#bdbdbd", ls="-", lw=0.8)

    # Custom legend at top
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#d84315", edgecolor="black", alpha=0.92, label="Qwen GPU — Null-Prior Calibrated (solid)"),
        Patch(facecolor="#d84315", edgecolor="#d84315", alpha=0.38, hatch="///", label="Qwen GPU — Raw Uncalibrated (hatched)"),
        Patch(facecolor="#283593", edgecolor="black", alpha=0.82, label="CPU-Only Nearest-Word Lookup"),
        Patch(facecolor="#2e7d32", edgecolor="black", alpha=0.72, label="Oracle Text Injection Upper Bound"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4, fontsize=8.6, frameon=True)
    fig.suptitle(
        "Zero-Example Real-Audio Alignment into Frozen Qwen2.5-7B-Instruct (ESC-50, 5 Splits, 2,000 Clips, n=50 Classes)",
        fontsize=12.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    out_path = OUT_DIR / "fig_zero_example_qwen.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] Saved {out_path}", flush=True)


def main():
    res = json.loads(RES_PATH.read_text())
    make_fig_layer_curve(res)
    make_fig_zero_example_qwen(res)


if __name__ == "__main__":
    main()
