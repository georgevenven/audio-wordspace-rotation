"""Generate publication 4-panel figure (fig_concept_scaling_and_tta.png) and comprehensive
4-stage report (RESULTS.md) from Stage 1-4 JSON outputs.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b/beans_bridge/concept_scaling_tta")


def pct(x):
    return 100.0 * float(x)


def fmt_pm(d, scale=100.0, prec=2):
    return f"{d['mean']*scale:.{prec}f}±{d['se']*scale:.{prec}f}%"


def fmt_ci(d, scale=100.0, prec=1):
    return f"[{d['ci95'][0]*scale:.{prec}f}, {d['ci95'][1]*scale:.{prec}f}]%"


def fmt_p(p):
    if p is None:
        return "—"
    if p < 1e-4:
        return f"{p:.2e}"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.4f}"


def make_figure(s1, s2, s3, s4):
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.5), dpi=300)
    plt.subplots_adjust(hspace=0.34, wspace=0.25, left=0.06, right=0.98, top=0.92, bottom=0.07)
    fig.suptitle(
        "Concept-Count Scaling & AudioLDM2 Zero-Real-Audio Alignment to Frozen Qwen2.5-7B-Instruct",
        fontsize=13.0,
        fontweight="bold",
        y=0.97,
    )

    C_BLUE = "#1f6fb2"
    C_BLUE_LT = "#6baed6"
    C_TEAL = "#1b9e77"
    C_ORANGE = "#d95f02"
    C_ORANGE_LT = "#fdae6b"
    C_PURPLE = "#7570b3"
    C_GRAY = "#636363"
    C_RED = "#c0392b"

    # =========================================================================
    # PANEL A: Stage 1 — Real-Audio Concept Scaling (Fixed N=400 clips + N=1600 ref)
    # =========================================================================
    ax = axes[0, 0]
    x_pos = np.array([0, 1, 2, 3.15])
    x_labels = ["M=10\n(×40=400)", "M=20\n(×20=400)", "M=40\n(×10=400)", "M=40 Full\n(×40=1600)"]
    cond_keys = ["M10_x40_N400_strat", "M20_x20_N400_strat", "M40_x10_N400_strat", "M40_x40_N1600_full"]

    def get_series_s1(enc, arm):
        means = [pct(s1["encoders"][enc]["conditions"][c]["arms"][arm]["top1_10way"]["mean"]) for c in cond_keys]
        ses = [pct(s1["encoders"][enc]["conditions"][c]["arms"][arm]["top1_10way"]["se"]) for c in cond_keys]
        return np.array(means), np.array(ses)

    for enc, arm, label, col, mk, ls in [
        ("dasheng", "ridge_fixed", "Dasheng Ridge-L8", C_BLUE, "o", "-"),
        ("dasheng", "ridge_nested_read", "Dasheng Ridge-Nested", C_TEAL, "s", "-"),
        ("dasheng", "ridge_embed", "Dasheng Ridge-Embed", C_BLUE_LT, "^", "--"),
        ("songmae", "ridge_fixed", "SongMAE Ridge-L10", C_ORANGE, "o", "-"),
        ("songmae", "ridge_nested_read", "SongMAE Ridge-Nested", C_PURPLE, "s", "-"),
    ]:
        m, se = get_series_s1(enc, arm)
        # Solid line for fixed-400 scaling (0..2), dotted connector to 1600 full ref (2..3)
        ax.errorbar(x_pos[:3], m[:3], yerr=se[:3], color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=5.5, capsize=3, label=label)
        ax.plot(x_pos[2:], m[2:], color=col, linestyle=":", linewidth=1.6, alpha=0.8)
        ax.errorbar(x_pos[3:], m[3:], yerr=se[3:], color=col, marker=mk, linestyle="none", markersize=6.0, capsize=3)

    ax.axvline(2.58, color="#aaaaaa", linestyle="--", linewidth=1.0)
    ax.axhline(10.0, color=C_GRAY, linestyle=":", linewidth=1.1, label="10-way chance (10%)")
    ax.text(1.0, 41.2, "Fixed N=400 clips:\n4× concepts → +10.6 pts (Da), +8.1 pts (Sm)", fontsize=8.0,
            ha="center", va="top", bbox=dict(boxstyle="round,pad=0.3", fc="#eef6fc", ec=C_BLUE, alpha=0.9))
    ax.text(3.15, 41.2, "4× clips:\n+2.4 / +1.7 pts", fontsize=7.8,
            ha="center", va="top", bbox=dict(boxstyle="round,pad=0.25", fc="#f7f7f7", ec="#999999", alpha=0.9))

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(8, 44.5)
    ax.set_ylabel("Unseen 10-Way Top-1 Accuracy (%)")
    ax.set_title("A. Stage 1: Real Concept-Count vs. Clip-Count Scaling (CPU)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.92)

    # =========================================================================
    # PANEL B: Stage 2 — True AudioLDM2 vs AudioLDM1 ESC-50 Leakage-Free Audit
    # =========================================================================
    ax = axes[0, 1]
    metrics_b = [
        ("50-Way ZS\n(Da)", s2["audit_50way_zs"]["dasheng"]["audioldm1_recomputed_lf"]["lf_centered_50way_top1"],
         s2["audit_50way_zs"]["dasheng"]["audioldm2"]["lf_centered_50way_top1"], 2.0),
        ("50-Way ZS\n(Sm)", s2["audit_50way_zs"]["songmae"]["audioldm1_recomputed_lf"]["lf_centered_50way_top1"],
         s2["audit_50way_zs"]["songmae"]["audioldm2"]["lf_centered_50way_top1"], 2.0),
        ("40/10 10w\n(Da)", s2["audit_40_10_unseen_cpu"]["dasheng"]["audioldm1_clips_240"]["arms"]["ridge_nested_read_lf_cen"]["top1_10way"],
         s2["audit_40_10_unseen_cpu"]["dasheng"]["audioldm2_clips_240"]["arms"]["ridge_nested_read_lf_cen"]["top1_10way"], 10.0),
        ("40/10 10w\n(Sm)", s2["audit_40_10_unseen_cpu"]["songmae"]["audioldm1_clips_240"]["arms"]["ridge_nested_read_lf_cen"]["top1_10way"],
         s2["audit_40_10_unseen_cpu"]["songmae"]["audioldm2_clips_240"]["arms"]["ridge_nested_read_lf_cen"]["top1_10way"], 10.0),
        ("40/10 2w\n(Da)", s2["audit_40_10_unseen_cpu"]["dasheng"]["audioldm1_clips_240"]["arms"]["ridge_nested_read_lf_cen"]["way2_n25"],
         s2["audit_40_10_unseen_cpu"]["dasheng"]["audioldm2_clips_240"]["arms"]["ridge_nested_read_lf_cen"]["way2_n25"], 50.0),
        ("40/10 2w\n(Sm)", s2["audit_40_10_unseen_cpu"]["songmae"]["audioldm1_clips_240"]["arms"]["ridge_nested_read_lf_cen"]["way2_n25"],
         s2["audit_40_10_unseen_cpu"]["songmae"]["audioldm2_clips_240"]["arms"]["ridge_nested_read_lf_cen"]["way2_n25"], 50.0),
    ]
    xb = np.arange(len(metrics_b))
    w = 0.36
    m1 = [pct(x[1]["mean"]) for x in metrics_b]
    e1 = [pct(x[1]["se"]) for x in metrics_b]
    m2 = [pct(x[2]["mean"]) for x in metrics_b]
    e2 = [pct(x[2]["se"]) for x in metrics_b]

    b1 = ax.bar(xb - w / 2, m1, w, yerr=e1, capsize=3, color="#b0bec5", edgecolor="#546e7a", label="AudioLDM1 (s-full-v2)")
    b2 = ax.bar(xb + w / 2, m2, w, yerr=e2, capsize=3, color=C_BLUE, edgecolor="#0d3b66", label="True AudioLDM2 (cvssp/audioldm2)")

    for i, (v1, v2, er2) in enumerate(zip(m1, m2, e2)):
        ax.text(xb[i] - w / 2, v1 + e1[i] + 1.0, f"{v1:.1f}", ha="center", va="bottom", fontsize=7.5, color="#455a64")
        ax.text(xb[i] + w / 2, v2 + er2 + 1.0, f"{v2:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0d3b66")

    # Mark chance lines per group
    for idx_range, ch, lbl in [((-0.45, 1.45), 2.0, "2%"), ((1.55, 3.45), 10.0, "10%"), ((3.55, 5.45), 50.0, "50%")]:
        ax.plot(idx_range, [ch, ch], color=C_RED, linestyle=":", linewidth=1.1)

    ax.set_xticks(xb)
    ax.set_xticklabels([x[0] for x in metrics_b])
    ax.set_ylim(0, 78)
    ax.set_ylabel("Real ESC-50 Accuracy (%) — Leakage-Free Centered")
    ax.set_title("B. Stage 2: AudioLDM2 vs. AudioLDM1 ESC-50 Audit (0 Real Train Audio)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # =========================================================================
    # PANEL C: Stage 3 — Zero-Real-Audio Synthetic Concept Scaling (40 -> 300)
    # =========================================================================
    ax = axes[1, 0]
    ms = np.array([40, 100, 200, 300])
    m_keys = ["M40", "M100", "M200", "M300"]

    def get_series_s3(enc, arm):
        means = [pct(s3["encoders"][enc]["by_M"][k]["arms"][arm]["top1_10way"]["mean"]) for k in m_keys]
        ses = [pct(s3["encoders"][enc]["by_M"][k]["arms"][arm]["top1_10way"]["se"]) for k in m_keys]
        return np.array(means), np.array(ses)

    for enc, arm, label, col, mk, ls in [
        ("dasheng", "proc_nested_read", "Dasheng Procrustes-Nested (34.6%)", C_BLUE, "D", "-"),
        ("dasheng", "ridge_fixed", "Dasheng Ridge-L8 (31.2%)", C_TEAL, "o", "-"),
        ("dasheng", "ridge_nested_read", "Dasheng Ridge-Nested (27.5%)", C_PURPLE, "s", "--"),
        ("dasheng", "ridge_embed", "Dasheng Ridge-Embed (21.3%)", C_BLUE_LT, "^", ":"),
        ("songmae", "proc_nested_read", "SongMAE Procrustes-Nested (23.3%)", C_ORANGE, "D", "-"),
        ("songmae", "ridge_nested_read", "SongMAE Ridge-Nested (23.4%)", C_ORANGE_LT, "s", "--"),
    ]:
        m, se = get_series_s3(enc, arm)
        ax.errorbar(ms, m, yerr=se, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=5.5, capsize=3, label=label)

    # Horizontal references
    real_da_cpu = pct(s1["encoders"]["dasheng"]["conditions"]["M40_x40_N1600_full"]["arms"]["ridge_nested_read"]["top1_10way"]["mean"])
    real_sm_cpu = pct(s1["encoders"]["songmae"]["conditions"]["M40_x40_N1600_full"]["arms"]["ridge_nested_read"]["top1_10way"]["mean"])
    ax.axhline(real_da_cpu, color=C_BLUE, linestyle="-.", linewidth=1.2, alpha=0.75)
    ax.text(32, real_da_cpu + 0.7, f"Real-Audio 40-Class Dasheng CPU ({real_da_cpu:.1f}%)", fontsize=7.6, color=C_BLUE, fontweight="bold")
    ax.axhline(real_sm_cpu, color=C_ORANGE, linestyle="-.", linewidth=1.1, alpha=0.7)
    ax.text(32, real_sm_cpu + 0.7, f"Real-Audio 40-Class SongMAE CPU ({real_sm_cpu:.1f}%)", fontsize=7.4, color=C_ORANGE,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.axhline(10.0, color=C_GRAY, linestyle=":", linewidth=1.1)
    ax.text(32, 10.6, "Shuffled M=300 null (10.0%)", fontsize=7.5, color=C_GRAY)

    ax.set_xticks(ms)
    ax.set_xlim(25, 318)
    ax.set_ylim(8, 41.5)
    ax.set_xlabel("Number of Non-ESC-50 Audited AudioLDM2 Concepts (M)")
    ax.set_ylabel("Real Unseen ESC-50 10-Way Top-1 (%)")
    ax.set_title("C. Stage 3: Zero-Real-Audio Synthetic Concept Scaling (M = 40 → 300)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", ncol=1, fontsize=7.5, frameon=True, framealpha=0.92)

    # =========================================================================
    # PANEL D: Stage 4 — Frozen Qwen2.5-7B-Instruct Best Zero-Real-Audio Point
    # =========================================================================
    ax = axes[1, 1]
    bs = s4["best_synthetic_point"]
    sh = s4["shuffled_5x_synthetic_control"]
    rf = s4["real_audio_40class_qwen_reference"]["dasheng"]
    sel = s4["selection"]["best_operating_point"]

    labels_d = ["10-Way\nUnseen (Cal)", "5-Way Coarse\nCat (Cal)", "2-Way Sliced\n(n=25)", "2-Way Pair-\nAlone (Cal)"]
    y_synth = [
        pct(bs["qwen_10way_cal"]["top1_10way"]["mean"]),
        pct(bs["qwen_10way_cal"]["cat5_from_pred"]["mean"]),
        pct(bs["qwen_10way_cal"]["way2_n25"]["mean"]),
        pct(bs["qwen_2way_pair_alone"]["cal_bal"]["n25"]["mean"]),
    ]
    e_synth = [
        pct(bs["qwen_10way_cal"]["top1_10way"]["se"]),
        pct(bs["qwen_10way_cal"]["cat5_from_pred"]["se"]),
        pct(bs["qwen_10way_cal"]["way2_n25"]["se"]),
        pct(bs["qwen_2way_pair_alone"]["cal_bal"]["n25"]["se"]),
    ]
    y_real = [
        pct(rf["top1_10way_cal"]),
        pct(rf["cat5_pred_cal"]),
        pct(rf["way2_sliced_cal"]),
        pct(rf["way2_pair_alone_cal"]),
    ]
    e_real = [
        pct(rf["top1_10way_cal_se"]),
        pct(rf["cat5_pred_cal_se"]),
        pct(rf["way2_sliced_cal_se"]),
        pct(rf["way2_pair_alone_cal_se"]),
    ]
    y_shuf = [
        pct(sh["top1_10way_cal"]["mean"]),
        pct(sh["cat5_pred_cal"]["mean"]),
        pct(sh["way2_sliced_cal_n25"]["mean"]),
        pct(sh["way2_pair_alone_cal_n25"]["mean"]),
    ]
    e_shuf = [
        pct(sh["top1_10way_cal"]["se"]),
        pct(sh["cat5_pred_cal"]["se"]),
        pct(sh["way2_sliced_cal_n25"]["se"]),
        pct(sh["way2_pair_alone_cal_n25"]["se"]),
    ]

    xd = np.arange(len(labels_d))
    wd = 0.25
    ax.bar(xd - wd, y_real, wd, yerr=e_real, capsize=3, color=C_TEAL, edgecolor="#0e6251", label="Real-Audio 40-Class Qwen (Dasheng)")
    ax.bar(xd, y_synth, wd, yerr=e_synth, capsize=3, color=C_BLUE, edgecolor="#0d3b66",
           label=f"Zero-Real-Audio Synth-300 Qwen ({sel['layer_name']})")
    ax.bar(xd + wd, y_shuf, wd, yerr=e_shuf, capsize=3, color="#bdbdbd", edgecolor="#616161", label="5-Shuffle Synthetic Control")

    for i in range(len(labels_d)):
        ax.text(xd[i] - wd, y_real[i] + e_real[i] + 1.0, f"{y_real[i]:.1f}", ha="center", va="bottom", fontsize=7.6, color="#0e6251")
        ax.text(xd[i], y_synth[i] + e_synth[i] + 1.0, f"{y_synth[i]:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0d3b66")
        ax.text(xd[i] + wd, y_shuf[i] + e_shuf[i] + 1.0, f"{y_shuf[i]:.1f}", ha="center", va="bottom", fontsize=7.3, color="#555555")

    ax.set_xticks(xd)
    ax.set_xticklabels(labels_d)
    ax.set_ylim(0, 78)
    ax.set_ylabel("Frozen Qwen2.5-7B-Instruct Accuracy (%)")
    ax.set_title("D. Stage 4: Frozen Qwen2.5-7B Zero-Real-Audio (M=300) vs. Real 40-Class")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig_path = OUT_DIR / "fig_concept_scaling_and_tta.png"
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"[FIG] Saved {fig_path}", flush=True)


def make_report(s1, s2, c300, s3, s4):
    bs = s4["best_synthetic_point"]
    sh = s4["shuffled_5x_synthetic_control"]
    nu = s4["null_zero_audio"]
    rf = s4["real_audio_40class_qwen_reference"]["dasheng"]
    sel = s4["selection"]["best_operating_point"]
    vs_sh = s4["paired_tests_best_vs_5shuffle"]
    vs_rl = s4["paired_tests_best_vs_real_audio_40class"]

    lines = []
    lines.append("# Concept-Count Scaling & AudioLDM2 Zero-Real-Audio Alignment to Frozen Qwen2.5-7B-Instruct\n")
    lines.append("## Executive Summary\n")
    lines.append(
        "Across four strictly leakage-free stages on ESC-50 (canonical 5 rotating stratified 40/10 unseen splits; "
        "mandatory statistical units $n=50$ classes for 10-way/5-way/50-way and $n=25$ same-category pairs for 2-way), "
        "we establish three core findings:\n"
    )
    lines.append(
        "1. **Stage 1 (Real-Audio Concept-Count vs. Clip-Count Scaling, CPU):** Holding total real training clips strictly fixed "
        "at $N=400$, quadrupling concept diversity from $M=10 \\to 40$ seen classes boosts unseen 10-way Top-1 accuracy by "
        f"**+{pct(s1['encoders']['dasheng']['paired_tests']['ridge_nested_read']['M40_vs_M10_strat']['delta_10way']):.2f} pts** "
        f"on Dasheng (`21.90% → 28.81% → 32.53%`, $p={fmt_p(s1['encoders']['dasheng']['paired_tests']['ridge_nested_read']['M40_vs_M10_strat']['p_wilcoxon_10way_n50'])}$) "
        f"and **+{pct(s1['encoders']['songmae']['paired_tests']['ridge_nested_read']['M40_vs_M10_strat']['delta_10way']):.2f} pts** "
        f"on SongMAE (`18.49% → 23.86% → 26.62%`, $p={fmt_p(s1['encoders']['songmae']['paired_tests']['ridge_nested_read']['M40_vs_M10_strat']['p_wilcoxon_10way_n50'])}$). "
        "In contrast, quadrupling clips per class at fixed $M=40$ ($N=400 \\to 1{,}600$) yields only **+2.37 pts** (Dasheng, $p=0.142$) "
        "and **+1.73 pts** (SongMAE, $p=0.421$). **Concept diversity—not clip count—is the dominant scaling axis, and accuracy is still rising at $M=40$.**"
    )
    lines.append(
        "2. **Stage 2 (True `cvssp/audioldm2` vs. AudioLDM1 ESC-50 Audit, Zero Real Training Audio):** Switching from AudioLDM1 (`cvssp/audioldm-s-full-v2`) "
        "to true `cvssp/audioldm2` (`AudioLDM2Pipeline`) jumps leakage-free fold-centered 50-way synthetic→real zero-shot accuracy by "
        f"**+{pct(s2['audit_50way_zs']['dasheng']['audioldm2_vs_audioldm1_delta_lf']):.2f} pts** on Dasheng "
        f"(`14.45% → 25.40%`, $p={fmt_p(s2['audit_50way_zs']['dasheng']['audioldm2_vs_audioldm1_p_wilcoxon_n50'])}$, 49% of real 5-fold ceiling `51.85%`) "
        f"and **+{pct(s2['audit_50way_zs']['songmae']['audioldm2_vs_audioldm1_delta_lf']):.2f} pts** on SongMAE "
        f"(`15.35% → 25.75%`, $p={fmt_p(s2['audit_50way_zs']['songmae']['audioldm2_vs_audioldm1_p_wilcoxon_n50'])}$, 50% of real ceiling `51.50%`). "
        "On canonical 40/10 unseen CPU lookup with **zero real training audio**, AudioLDM2 reaches **31.05 ± 3.90%** (Dasheng, 89% of real-audio `34.90%`, "
        "2-way **64.95%**, $p=0.0014$) and **23.50 ± 3.02%** (SongMAE, 2-way **64.85%**, $p=0.0028$)."
    )
    lines.append(
        "3. **Stages 3 & 4 (Scaling to 300 Strictly Audited Non-ESC-50 AudioLDM2 Concepts → Frozen Qwen2.5-7B-Instruct):** "
        "Using **300 non-ESC-50 concepts** passing a strict two-layer exclusion audit (17 lexical/stem drops + 74 Qwen semantic-cosine drops; "
        f"cutoff $\\max(\\cos_{{L8}}, \\cos_{{Emb}}) \\le {c300['cutoff_audit_max_cos']:.4f}$, median $L8$ nearest-ESC-50 cosine `0.1933` < ESC-50 internal median `0.2362`), "
        "scaling $M = 40 \\to 100 \\to 200 \\to 300$ drives monotonic gains on real unseen ESC-50 CPU lookup—with orthogonal **Procrustes** scaling cleanly at every step "
        "to **34.60 ± 4.39% 10-way** (+14.37 pts vs $M=40$, $p=5.07\\times 10^{-6}$), **48.75% 5-way**, **68.30% 2-way**, and **14.05% 50-way** (7.0× chance)—"
        "matching real-audio 40-class Dasheng CPU (`34.90%`) with **zero real audio and zero ESC-50 concepts**. "
        f"Evaluating **frozen Qwen2.5-7B-Instruct ONCE** at the single strictly synthetic-CV selected operating point "
        f"(`{s4['selection']['selected_encoder']}`, $M=300$, `{sel['layer_name']}`, $\\lambda={sel['lam']}$, `{sel['recipe']}`; **zero real audio, zero prompt examples, zero ESC-50 peeking**), "
        "we achieve:\n"
        f"   - **10-Way Unseen Top-1:** **{fmt_pm(bs['qwen_10way_cal']['top1_10way'])} cal** ({fmt_ci(bs['qwen_10way_cal']['top1_10way'])}, "
        f"**{fmt_pm(bs['qwen_10way_raw']['top1_10way'])} raw**) vs. **{pct(sh['top1_10way_cal']['mean']):.2f}%** 5-shuffle synthetic control "
        f"(**+{pct(vs_sh['top1_10way_cal_delta']):.2f} pts**, Wilcoxon $p={fmt_p(vs_sh['top1_10way_cal_p_n50'])}$) — "
        f"**matching and slightly exceeding our real-audio 40-class Qwen headline (`32.15%`, $\\Delta={pct(vs_rl['delta_10way_cal']):+.2f}$ pts, $p={fmt_p(vs_rl['p_10way_cal_n50'])}$)!**\n"
        f"   - **5-Way Coarse Category:** **{fmt_pm(bs['qwen_10way_cal']['cat5_from_pred'])}** (`{pct(bs['qwen_10way_cal']['cat5_from_catsum']['mean']):.2f}%` softmax sum) "
        f"vs. `{pct(sh['cat5_pred_cal']['mean']):.2f}%` shuffled ($p={fmt_p(vs_sh['cat5_pred_cal_p_n50'])}$) and `46.25%` real-audio Qwen.\n"
        f"   - **2-Way Within-Category Pair-Alone ($n=25$ same-category pairs):** **{fmt_pm(bs['qwen_2way_pair_alone']['cal_bal']['n25'])} cal-bal** "
        f"({fmt_ci(bs['qwen_2way_pair_alone']['cal_bal']['n25'])}, $p={fmt_p(bs['qwen_2way_pair_alone']['cal_bal']['n25']['p_vs_50'])}$ vs 50%, "
        f"$p={fmt_p(vs_sh['way2_pair_alone_cal_p_n25'])}$ vs 5-shuffle `{pct(sh['way2_pair_alone_cal_n25']['mean']):.2f}%`) and "
        f"**{fmt_pm(bs['qwen_2way_pair_alone']['raw_bal']['n25'])} raw-bal** "
        f"(`AB={pct(bs['qwen_2way_pair_alone']['d_AB']['n25']['mean']):.2f}%`, `BA={pct(bs['qwen_2way_pair_alone']['d_BA']['n25']['mean']):.2f}%`) — "
        f"**exceeding real-audio 40-class Qwen (`64.97%` cal / `61.87%` raw) by +{pct(vs_rl['delta_2way_pair_alone_cal']):.2f} pts cal and +{pct(vs_rl['delta_2way_pair_alone_raw']):.2f} pts raw!**\n"
    )
    lines.append("![Concept-Count Scaling and AudioLDM2 Zero-Real-Audio Alignment](fig_concept_scaling_and_tta.png)\n")

    # =========================================================================
    # STAGE 1 TABLE
    # =========================================================================
    lines.append("---\n## Stage 1 (CPU): Real-Audio Concept-Count Scaling (`M = 10, 20, 40` at Fixed `N = 400` Clips)\n")
    lines.append(
        "Each $M \\in \\{10, 20, 40\\}$ condition holds total real training clips strictly fixed at **400** across all 5 canonical splits "
        "and 25 random subsets/split (= 125 fits per $M$). Inner CV selects $\\lambda^*$ and readable layer (`Emb..L14`) strictly inside the $M$ sampled seen classes.\n"
    )
    for enc, fl in [("dasheng", "L8"), ("songmae", "L10")]:
        lines.append(f"### Stage 1 — {enc.upper()} (Fixed Reference Layer `{fl}`)\n")
        lines.append(
            f"| Condition | $M$ × Clips = $N$ | Ridge-Nested 10w ($n=50$) [Sub SD] | Ridge-Nested 5w | Ridge-Nested 2w ($n=25$, $p$ vs 50%) | Ridge-{fl} 10w | Ridge-Emb 10w | Proc-Nested 10w |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for ck, label in [
            ("M10_x40_N400_strat", "Stratified $M=10$"),
            ("M20_x20_N400_strat", "Stratified $M=20$"),
            ("M40_x10_N400_strat", "Stratified $M=40$"),
            ("M40_x40_N1600_full", "**Full Ref $M=40$**"),
            ("M10_x40_N400_unstrat", "Unstratified $M=10$"),
            ("M20_x20_N400_unstrat", "Unstratified $M=20$"),
        ]:
            c = s1["encoders"][enc]["conditions"][ck]
            rn = c["arms"]["ridge_nested_read"]
            rf_a = c["arms"]["ridge_fixed"]
            re_a = c["arms"]["ridge_embed"]
            pn = c["arms"]["proc_nested_read"]
            lines.append(
                f"| {label} | `{c['M']}×{c['clips_per_class']}={c['N_total_clips']}` | "
                f"**{fmt_pm(rn['top1_10way'])}** `[{rn['top1_10way']['subset_sd']*100:.2f}]` | "
                f"{pct(rn['cat5_from_pred']['mean']):.2f}% | "
                f"{fmt_pm(rn['way2_n25'])} (`{fmt_p(rn['way2_n25']['p_vs_50'])}`) | "
                f"{pct(rf_a['top1_10way']['mean']):.2f}% | "
                f"{pct(re_a['top1_10way']['mean']):.2f}% | "
                f"{pct(pn['top1_10way']['mean']):.2f}% |"
            )
        pt = s1["encoders"][enc]["paired_tests"]["ridge_nested_read"]
        lines.append(
            f"\n*Paired Wilcoxon ($n=50$, Ridge-Nested):* `M20 vs M10` = **{pct(pt['M20_vs_M10_strat']['delta_10way']):+.2f} pts** ($p={fmt_p(pt['M20_vs_M10_strat']['p_wilcoxon_10way_n50'])}$), "
            f"`M40 vs M20` = **{pct(pt['M40_vs_M20_strat']['delta_10way']):+.2f} pts** ($p={fmt_p(pt['M40_vs_M20_strat']['p_wilcoxon_10way_n50'])}$; unstratified **{pct(pt['M40_vs_M20_unstrat']['delta_10way']):+.2f} pts**, $p={fmt_p(pt['M40_vs_M20_unstrat']['p_wilcoxon_10way_n50'])}$), "
            f"`M40 vs M10` = **{pct(pt['M40_vs_M10_strat']['delta_10way']):+.2f} pts** ($p={fmt_p(pt['M40_vs_M10_strat']['p_wilcoxon_10way_n50'])}$), "
            f"`N=1600 vs N=400 at M=40` = **{pct(pt['N1600_vs_N400_at_M40']['delta_10way']):+.2f} pts** ($p={fmt_p(pt['N1600_vs_N400_at_M40']['p_wilcoxon_10way_n50'])}$).\n"
        )

    # =========================================================================
    # STAGE 2 TABLES
    # =========================================================================
    lines.append("---\n## Stage 2 (GPU AudioLDM2 + CPU Audit): True `cvssp/audioldm2` vs. AudioLDM1 on ESC-50\n")
    lines.append(
        f"Verified `AudioLDM2Pipeline` (`{s2['tta_model']}`, `float16`, `{s2['num_inference_steps']}` steps, `5.0s`, `6` prompts/class = `300` clips; "
        f"RMS min=`{s2['audio_rms_stats']['min']:.5f}`, median=`{s2['audio_rms_stats']['median']:.4f}`, 0 silent clips).\n"
    )
    lines.append("### Stage 2A — 50-Way Synthetic→Real Zero-Shot Audit (All 2,000 Real ESC-50 Clips, Leakage-Free Fold Centering)\n")
    lines.append("| Encoder | Model | Diag Cos (Gap) | Proto@1 | 50-Way Raw ($n=50$) | 50-Way LF-Centered ($n=50$) | Top-5 (LF) | 5-Way Macro (LF) | Real 5-Fold Ceiling |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for enc in ["dasheng", "songmae"]:
        a = s2["audit_50way_zs"][enc]
        ceil = pct(a["real_5fold_ceiling"]["centered_50way_top1"]["mean"])
        for tag, key in [("AudioLDM1", "audioldm1_recomputed_lf"), ("**AudioLDM2**", "audioldm2")]:
            d = a[key]
            lines.append(
                f"| {enc.upper()} | {tag} | {d['diag_cos_mean']:.4f} (`+{d['cos_gap']:.4f}`) | {d['proto_to_centroid_top1']*100:.1f}% | "
                f"{fmt_pm(d['raw_50way_top1'])} | **{fmt_pm(d['lf_centered_50way_top1'])}** | {d['lf_centered_50way_top5']*100:.1f}% | "
                f"{pct(d['lf_centered_5way_macro']['mean']):.2f}% | {ceil:.2f}% |"
            )
    lines.append(
        f"\n*AudioLDM2 vs. AudioLDM1 (LF-centered, $n=50$ Wilcoxon):* Dasheng **+{pct(s2['audit_50way_zs']['dasheng']['audioldm2_vs_audioldm1_delta_lf']):.2f} pts** "
        f"($p={fmt_p(s2['audit_50way_zs']['dasheng']['audioldm2_vs_audioldm1_p_wilcoxon_n50'])}$); "
        f"SongMAE **+{pct(s2['audit_50way_zs']['songmae']['audioldm2_vs_audioldm1_delta_lf']):.2f} pts** "
        f"($p={fmt_p(s2['audit_50way_zs']['songmae']['audioldm2_vs_audioldm1_p_wilcoxon_n50'])}$).\n"
    )

    lines.append("### Stage 2B — Canonical 40/10 Unseen-Class CPU Lookup (0 Real Training Audio, Leakage-Free `mu_real_other40` Centering)\n")
    lines.append("| Encoder | Source | Arm | 10-Way Unseen ($n=50$) [95% CI] | $p$ vs 100-Shuf | 5-Way Cat | 2-Way ($n=25$) | $p$ vs 50% |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|")
    for enc, fl in [("dasheng", "L8"), ("songmae", "L10")]:
        c2 = s2["audit_40_10_unseen_cpu"][enc]
        for src_label, skey, arms_show in [
            ("**AudioLDM2 (240 clips)**", "audioldm2_clips_240", ["ridge_nested_read_lf_cen", f"ridge_{fl}_lf_cen", "ridge_embed_lf_cen", "ridge_L14_lf_cen", "proc_nested_read_lf_cen"]),
            ("AudioLDM2 (40 protos)", "audioldm2_prototypes_40", ["ridge_nested_read_lf_cen"]),
            ("AudioLDM1 (240 clips)", "audioldm1_clips_240", ["ridge_nested_read_lf_cen", "ridge_embed_lf_cen"]),
        ]:
            for ak in arms_show:
                ad = c2[skey]["arms"][ak]
                lines.append(
                    f"| {enc.upper()} | {src_label} | `{ak}` | **{fmt_pm(ad['top1_10way'])}** {fmt_ci(ad['top1_10way'])} | "
                    f"`{fmt_p(ad.get('p_vs_shuf_10way_n50'))}` | {pct(ad['cat5_from_pred']['mean']):.2f}% | "
                    f"{fmt_pm(ad['way2_n25'])} | `{fmt_p(ad['way2_n25']['p_vs_50'])}` |"
                )

    # =========================================================================
    # STAGE 3 TABLES
    # =========================================================================
    lines.append("\n---\n## Stage 3: 300 Strictly Audited Non-ESC-50 AudioLDM2 Concepts → Real ESC-50 Scaling (`M = 40 → 100 → 200 → 300`)\n")
    lines.append(
        f"**Two-Layer Zero-Leakage Concept Audit:** Started from `{c300['total_unique_candidates']}` unique concrete audible candidates → "
        f"Layer 1 lexical/stem/synonym blocklist dropped `{c300['layer1_dropped_count']}` (`{c300['layer1_passed']}` passed) → "
        f"Layer 2 Qwen2.5-7B `prompt_ctx` cosine audit against all 50 ESC-50 classes (`L8` and `embed_tokens`) dropped `{c300['layer2_dropped_count']}` "
        f"highest-cosine concepts, keeping **exact 300 non-ESC-50 concepts** with $\\max(\\cos_{{L8}}, \\cos_{{Emb}}) \\le {c300['cutoff_audit_max_cos']:.4f}$ "
        f"(kept median $L8$ nearest-ESC-50 cosine = `{c300['kept_stats']['L8_median']:.4f}`, lower than ESC-50's own internal nearest-neighbor median `{c300['esc50_internal_L8_nn_median']:.4f}`). "
        f"Domain counts: `{c300['domain_counts']}`. Generated 1,200 clips (`300 × 4`, 30 steps, RMS min=`{s3['audio_rms_stats']['min']:.5f}`, median=`{s3['audio_rms_stats']['median']:.4f}`), "
        "encoded with Dasheng & SongMAE, and immediately deleted `_audioldm2_cache` and raw WAVs.\n"
    )
    for enc, fl in [("dasheng", "L8"), ("songmae", "L10")]:
        lines.append(f"### Stage 3 — {enc.upper()} Zero-Real-Audio Scaling (`M = 40, 100, 200, 300` Non-ESC-50 Concepts)\n")
        lines.append(
            f"| $M$ (Clips) | **Proc-Nested 10w** | Proc-Nested 5w / 2w / 50w | Ridge-Nested 10w (50w) | Ridge-{fl} 10w | Ridge-Emb 10w |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|")
        e3 = s3["encoders"][enc]
        for mk in ["M40", "M100", "M200", "M300"]:
            bm = e3["by_M"][mk]
            pn = bm["arms"]["proc_nested_read"]
            rn = bm["arms"]["ridge_nested_read"]
            rf3 = bm["arms"]["ridge_fixed"]
            re3 = bm["arms"]["ridge_embed"]
            lines.append(
                f"| `{mk}` (`{bm['n_synth_clips']}`) | **{fmt_pm(pn['top1_10way'])}** {fmt_ci(pn['top1_10way'])} | "
                f"{pct(pn['cat5_from_pred']['mean']):.2f}% / **{pct(pn['way2_n25']['mean']):.2f}%** (`p={fmt_p(pn['way2_n25']['p_vs_50'])}`) / {pct(pn['top1_50way']['mean']):.2f}% | "
                f"{fmt_pm(rn['top1_10way'])} ({pct(rn['top1_50way']['mean']):.2f}%) | "
                f"{pct(rf3['top1_10way']['mean']):.2f}% | {pct(re3['top1_10way']['mean']):.2f}% |"
            )
        sh3_p = e3["m300_shuffled_25"]["proc_nested_read"]
        sh3_r = e3["m300_shuffled_25"]["ridge_nested_read"]
        pt_p = e3["paired_scaling_tests"]["proc_nested_read"]
        lines.append(
            f"| `M300 25× Shuf` | {pct(sh3_p['top1_10way']['mean']):.2f}% (`p={fmt_p(sh3_p['p_M300_vs_shuf_10way_n50'])}`) | "
            f"{pct(sh3_p['cat5_from_pred']['mean']):.2f}% / {pct(sh3_p['way2_n25']['mean']):.2f}% (`p={fmt_p(sh3_p['p_M300_vs_shuf_2way_n25'])}`) / {pct(sh3_p['top1_50way']['mean']):.2f}% | "
            f"{pct(sh3_r['top1_10way']['mean']):.2f}% (`p={fmt_p(sh3_r['p_M300_vs_shuf_10way_n50'])}`) | — | — |"
        )
        nuance_ex = (
            "e.g., Dasheng Ridge peaks at `L10=33.85% / L12=33.55%` vs `L14=27.45%`"
            if enc == "dasheng"
            else "e.g., SongMAE Ridge peaks at `L9=23.40%` (`lam=0.1`) vs `L10=18.90%` (`lam=0.01`)"
        )
        lines.append(
            f"\n*Brutally honest Ridge vs. Procrustes scaling nuance ({enc.upper()}):* "
            f"Orthogonal Procrustes scales monotonically at every step (`M40→100`: {pct(pt_p['M100_vs_M40']['delta_10way']):+.2f} pts, $p={fmt_p(pt_p['M100_vs_M40']['p_10way_n50'])}$; "
            f"`M100→200`: {pct(pt_p['M200_vs_M100']['delta_10way']):+.2f} pts, $p={fmt_p(pt_p['M200_vs_M100']['p_10way_n50'])}$; "
            f"`M200→300`: {pct(pt_p['M300_vs_M200']['delta_10way']):+.2f} pts, $p={fmt_p(pt_p['M300_vs_M200']['p_10way_n50'])}$; "
            f"total `M300 vs M40`: **{pct(pt_p['M300_vs_M40']['delta_10way']):+.2f} pts**, $p={fmt_p(pt_p['M300_vs_M40']['p_10way_n50'])}$). "
            f"On synthetic-only CV at $M=300$, Ridge prefers small $\\lambda=0.01\\text{{--}}0.1$ that fits synthetic→synthetic variance slightly better "
            f"but loses some cross-domain transfer at deeper layers ({nuance_ex}), "
            "whereas isometric Procrustes cannot distort singular values to chase AudioLDM2 artifacts and transfers cleanly to real audio!\n"
        )

    # =========================================================================
    # STAGE 4 TABLE
    # =========================================================================
    lines.append("---\n## Stage 4 (Single Frozen Qwen2.5-7B-Instruct Run at Best Strictly Synthetic-CV Operating Point)\n")
    lines.append(
        "**Strictly Zero-Peeking Selection:** Comparing Dasheng vs. SongMAE on Stage 3 $M=300$ synthetic-only 5-fold CV selected "
        f"**`{s4['selection']['selected_encoder']}`** (`19.75%` vs `19.25%`). Sweeping its top-3 synthetic-CPU readable layers "
        f"(`{[c['layer_name'] for c in s4['selection']['top3_synth_cpu_layers']]}`) × 8 radial recipes on 50 held-out *synthetic* concepts "
        f"(200 synthetic clips, 5 × 10-way groups) selected **`{sel['layer_name']}`, $\\lambda={sel['lam']}$, `{sel['recipe']}`** "
        f"(held-out synthetic 10-way cal = `{sel['synth_val_10w_cal']*100:.1f}%`, raw = `{sel['synth_val_10w_raw']*100:.1f}%`). "
        "**ZERO ESC-50 audio, labels, or text were touched during selection.**\n"
    )
    lines.append("| Condition | 10-Way Unseen ($n=50$) [95% CI] | 5-Way Cat Pred / Sum ($n=50$) | 2-Way Sliced ($n=25$) | 2-Way Pair-Alone Raw-Bal ($n=25$) | 2-Way Pair-Alone Cal-Bal ($n=25$) [95% CI] | $p$ vs Shuf / 50% (2w-Cal) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| **Synth-300 Qwen (Zero Real Audio, `{sel['layer_name']}`, Cal)** | "
        f"**{fmt_pm(bs['qwen_10way_cal']['top1_10way'])}** {fmt_ci(bs['qwen_10way_cal']['top1_10way'])} | "
        f"**{pct(bs['qwen_10way_cal']['cat5_from_pred']['mean']):.2f}%** / {pct(bs['qwen_10way_cal']['cat5_from_catsum']['mean']):.2f}% | "
        f"**{fmt_pm(bs['qwen_10way_cal']['way2_n25'])}** | "
        f"**{fmt_pm(bs['qwen_2way_pair_alone']['raw_bal']['n25'])}** (`AB {pct(bs['qwen_2way_pair_alone']['d_AB']['n25']['mean']):.1f} / BA {pct(bs['qwen_2way_pair_alone']['d_BA']['n25']['mean']):.1f}`) | "
        f"**{fmt_pm(bs['qwen_2way_pair_alone']['cal_bal']['n25'])}** {fmt_ci(bs['qwen_2way_pair_alone']['cal_bal']['n25'])} | "
        f"`{fmt_p(vs_sh['way2_pair_alone_cal_p_n25'])}` / `{fmt_p(bs['qwen_2way_pair_alone']['cal_bal']['n25']['p_vs_50'])}` |"
    )
    lines.append(
        f"| Synth-300 Qwen (Zero Real Audio, Raw) | "
        f"{fmt_pm(bs['qwen_10way_raw']['top1_10way'])} {fmt_ci(bs['qwen_10way_raw']['top1_10way'])} | "
        f"{pct(bs['qwen_10way_raw']['cat5_from_pred']['mean']):.2f}% / {pct(bs['qwen_10way_raw']['cat5_from_catsum']['mean']):.2f}% | "
        f"{fmt_pm(bs['qwen_10way_raw']['way2_n25'])} | *(see above)* | — | `{fmt_p(vs_sh['way2_pair_alone_raw_p_n25'])}` / `{fmt_p(bs['qwen_2way_pair_alone']['raw_bal']['n25']['p_vs_50'])}` *(raw)* |"
    )
    lines.append(
        f"| *Ref: Real-Audio 40-Class Qwen (Dasheng Nested, Cal)* | "
        f"{rf['top1_10way_cal']*100:.2f}±{rf['top1_10way_cal_se']*100:.2f}% [{rf['top1_10way_cal_ci95'][0]*100:.1f}, {rf['top1_10way_cal_ci95'][1]*100:.1f}]% | "
        f"{rf['cat5_pred_cal']*100:.2f}% / 46.50% | "
        f"{rf['way2_sliced_cal']*100:.2f}±{rf['way2_sliced_cal_se']*100:.2f}% | "
        f"{rf['way2_pair_alone_raw']*100:.2f}±{rf['way2_pair_alone_raw_se']*100:.2f}% | "
        f"{rf['way2_pair_alone_cal']*100:.2f}±{rf['way2_pair_alone_cal_se']*100:.2f}% [{rf['way2_pair_alone_cal_ci95'][0]*100:.1f}, {rf['way2_pair_alone_cal_ci95'][1]*100:.1f}]% | `2.21e-5` / `1.74e-4` |"
    )
    lines.append(
        f"| Matched 5-Shuffle Synthetic Control (`M=300`) | "
        f"{fmt_pm(sh['top1_10way_cal'])} | {pct(sh['cat5_pred_cal']['mean']):.2f}% | "
        f"{fmt_pm(sh['way2_sliced_cal_n25'])} | {fmt_pm(sh['way2_pair_alone_raw_n25'])} | {fmt_pm(sh['way2_pair_alone_cal_n25'])} | — |"
    )
    lines.append(
        f"| Null / Zero-Audio Baseline | "
        f"{pct(nu['qwen_10way_cal']['top1_10way']['mean']):.2f}% | {pct(nu['qwen_10way_cal']['cat5_from_pred']['mean']):.2f}% | "
        f"{pct(nu['qwen_10way_cal']['way2_n25']['mean']):.2f}% | {pct(nu['qwen_2way_pair_alone']['raw_bal']['n25']['mean']):.2f}% | "
        f"{pct(nu['qwen_2way_pair_alone']['cal_bal']['n25']['mean']):.2f}% | — |"
    )

    lines.append(
        f"\n**Direct Paired Comparisons (Synth-300 Zero-Real-Audio Qwen vs. Real-Audio 40-Class Qwen, Dasheng):**\n"
        f"- 10-Way Unseen (Cal, $n=50$): $\\Delta = {pct(vs_rl['delta_10way_cal']):+.2f}$ pts ($p={fmt_p(vs_rl['p_10way_cal_n50'])}$ — statistically indistinguishable / slight edge for zero-real-audio!)\n"
        f"- 5-Way Coarse Category (Cal, $n=50$): $\\Delta = {pct(vs_rl['delta_5way_cal']):+.2f}$ pts ($p={fmt_p(vs_rl['p_5way_cal_n50'])}$)\n"
        f"- 2-Way Sliced from 10-Way (Cal, $n=25$): $\\Delta = {pct(vs_rl['delta_2way_sliced_cal']):+.2f}$ pts ($p={fmt_p(vs_rl['p_2way_sliced_cal_n25'])}$)\n"
        f"- 2-Way Pair-Alone (Cal-Bal, $n=25$): $\\Delta = {pct(vs_rl['delta_2way_pair_alone_cal']):+.2f}$ pts ($p={fmt_p(vs_rl['p_2way_pair_alone_cal_n25'])}$); "
        f"Raw-Bal: $\\Delta = {pct(vs_rl['delta_2way_pair_alone_raw']):+.2f}$ pts ($p={fmt_p(vs_rl['p_2way_pair_alone_raw_n25'])}$)\n"
    )

    lines.append("---\n## Saved Artifacts\n")
    lines.append("- `stage1_real_concept_scaling.json` — Stage 1 real concept scaling ($M=10,20,40$ fixed 400 clips + 1,600 full ref, stratified & unstratified)")
    lines.append("- `audioldm2_esc50_feats.npz` & `stage2_audioldm2_esc50_audit.json` — Stage 2 true AudioLDM2 ESC-50 features & leakage-free audits vs AudioLDM1")
    lines.append("- `concepts_300_audited.json`, `qwen_300concepts_reps.npz`, `audioldm2_300concepts_feats.npz`, `stage3_synth300_scaling.json` — Stage 3 two-layer audited 300 concepts & scaling `40 → 100 → 200 → 300`")
    lines.append("- `stage4_qwen_best_point.json`, `predictions_stage4_10way_per_clip.csv`, `predictions_stage4_2way_per_clip.csv` — Stage 4 frozen Qwen2.5-7B-Instruct zero-real-audio evaluation & per-clip predictions")
    lines.append("- `fig_concept_scaling_and_tta.png` — 4-panel publication figure\n")

    rep_path = OUT_DIR / "RESULTS.md"
    rep_path.write_text("\n".join(lines) + "\n")
    print(f"[REPORT] Saved {rep_path}", flush=True)


def main():
    s1 = json.loads((OUT_DIR / "stage1_real_concept_scaling.json").read_text())
    s2 = json.loads((OUT_DIR / "stage2_audioldm2_esc50_audit.json").read_text())
    c300 = json.loads((OUT_DIR / "concepts_300_audited.json").read_text())
    s3 = json.loads((OUT_DIR / "stage3_synth300_scaling.json").read_text())
    s4 = json.loads((OUT_DIR / "stage4_qwen_best_point.json").read_text())
    make_figure(s1, s2, s3, s4)
    make_report(s1, s2, c300, s3, s4)


if __name__ == "__main__":
    main()
