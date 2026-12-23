"""Generate statistical summaries and publication 3-panel figure icl_unseen_alignment.png."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

OUT_DIR = Path(__file__).resolve().parent
RANDOM_SPLITS = [f"split_{i}" for i in range(5)]
N_LIST = [0, 40, 200, 400]


def mean_se_ci(vals):
    arr = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    se = sd / np.sqrt(len(arr)) if len(arr) > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=len(arr) - 1)) if len(arr) > 1 else 0.0
    return dict(mean=m, sd=sd, se=se, ci95=t_crit * se, vals=[float(x) for x in arr])


def paired_test(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    if np.allclose(diff, 0.0):
        return dict(diff_mean=0.0, t=0.0, p=1.0)
    t_stat, p_val = stats.ttest_rel(a, b)
    return dict(diff_mean=float(np.mean(diff)), t=float(t_stat), p=float(p_val))


def binom_vs_chance(mean_acc, n_total=2000, p0=0.10):
    k = int(round(mean_acc * n_total))
    res = stats.binomtest(k, n_total, p0, alternative="two-sided")
    return dict(k=k, n=n_total, p=float(res.pvalue))


def extract_metric(entry, head):
    if head == "mcq":
        return entry["mcq"]["top1"]
    if head == "mcq_cal":
        return entry["mcq"]["cal_top1"]
    if head == "direct_listed":
        return entry["direct_listed"]["len_norm"]["top1"]
    if head == "direct_listed_cal":
        return entry["direct_listed"]["len_norm"]["cal_top1"]
    if head == "direct_open":
        return entry["direct_open"]["len_norm"]["top1"]
    if head == "direct_open_cal":
        return entry["direct_open"]["len_norm"]["cal_top1"]
    if head == "direct_open_sum":
        return entry["direct_open"]["raw_sum"]["top1"]
    raise ValueError(head)


def main():
    scores = json.loads((OUT_DIR / "scores.json").read_text())
    fitted = json.loads((OUT_DIR / "fitted_maps.json").read_text())
    hidden = json.loads((OUT_DIR / "hidden_trajectory.json").read_text())

    summary = dict(random_5split={}, semantic_bridge={}, tests={}, fitted_5split={}, fitted_bridge={}, ext_map_5split={})

    # 1. Aggregate 5-split random CV unseen curves
    conds = [
        "fixed_vocab_rot__real",
        "fixed_vocab_rot__shuffled",
        "fixed_random_rot__real",
        "fixed_random_rot__shuffled",
    ]
    heads = ["mcq", "mcq_cal", "direct_listed", "direct_listed_cal", "direct_open", "direct_open_cal", "direct_open_sum"]

    print("=== 5 RANDOM SPLITS (2,000 UNSEEN CLIPS TOTAL; CHANCE = 10.0%) ===")
    for head in heads:
        summary["random_5split"][head] = {}
        summary["semantic_bridge"][head] = {}
        print(f"\n--- Head: {head} ---")
        for cond in conds:
            summary["random_5split"][head][cond] = {}
            summary["semantic_bridge"][head][cond] = {}
            row_str = f"  {cond:28s}:"
            for N in N_LIST:
                vals = [extract_metric(scores["unseen"][s]["conditions"][cond][str(N)], head) for s in RANDOM_SPLITS]
                st = mean_se_ci(vals)
                st["binom_vs_10"] = binom_vs_chance(st["mean"], 2000, 0.10)
                summary["random_5split"][head][cond][str(N)] = st
                sb_val = extract_metric(scores["unseen"]["semantic_bridge"]["conditions"][cond][str(N)], head)
                summary["semantic_bridge"][head][cond][str(N)] = sb_val
                row_str += f" N={N:3d}: {st['mean']*100:5.2f}±{st['se']*100:4.2f}% (SB:{sb_val*100:4.1f}%) |"
            print(row_str)

        # Paired tests at N=40, 200, 400: vocab_real vs vocab_shuffled, vocab_real vs rand_real
        summary["tests"][head] = {}
        for N in [40, 200, 400]:
            vr = summary["random_5split"][head]["fixed_vocab_rot__real"][str(N)]["vals"]
            vs = summary["random_5split"][head]["fixed_vocab_rot__shuffled"][str(N)]["vals"]
            rr = summary["random_5split"][head]["fixed_random_rot__real"][str(N)]["vals"]
            summary["tests"][head][str(N)] = dict(
                vocab_real_vs_shuffled=paired_test(vr, vs),
                vocab_real_vs_random_real=paired_test(vr, rr),
            )
            t1 = summary["tests"][head][str(N)]["vocab_real_vs_shuffled"]
            print(f"    N={N:3d} paired real-shuf: diff={t1['diff_mean']*100:+.2f}pp (t={t1['t']:+.2f}, p={t1['p']:.4f})")

    # 2. Fitted baselines
    print("\n=== FITTED LINEAR BASELINES (5 RANDOM SPLITS vs SEMANTIC BRIDGE) ===")
    for sp_space in ["embed_tokens", "hidden_l14", "hidden_l27"]:
        summary["fitted_5split"][sp_space] = {}
        summary["fitted_bridge"][sp_space] = {}
        for method in ["fitted_procrustes", "fitted_ridge"]:
            summary["fitted_5split"][sp_space][method] = {}
            summary["fitted_bridge"][sp_space][method] = {}
            line = f"  {sp_space:13s} {method:18s}:"
            for N in [40, 200, 400]:
                vals = [fitted[s][sp_space][str(N)][method]["top1"] for s in RANDOM_SPLITS]
                raw_vals = [fitted[s][sp_space][str(N)][method]["raw_top1"] for s in RANDOM_SPLITS]
                top3_vals = [fitted[s][sp_space][str(N)][method]["top3"] for s in RANDOM_SPLITS]
                rank_vals = [fitted[s][sp_space][str(N)][method]["mean_rank"] for s in RANDOM_SPLITS]
                st = mean_se_ci(vals)
                st["raw_mean"] = float(np.mean(raw_vals))
                st["top3_mean"] = float(np.mean(top3_vals))
                st["rank_mean"] = float(np.mean(rank_vals))
                summary["fitted_5split"][sp_space][method][str(N)] = st
                sb = fitted["semantic_bridge"][sp_space][str(N)][method]
                summary["fitted_bridge"][sp_space][method][str(N)] = sb
                line += f" N={N:3d}: {st['mean']*100:5.1f}±{st['se']*100:3.1f}% (raw:{st['raw_mean']*100:4.1f}%, SB:{sb['top1']*100:4.1f}%) |"
            print(line)

    # 3. External-map N=0 direct injection
    print("\n=== EXTERNAL-MAP N=0 DIRECT INJECTION (embed_tokens -> Qwen2.5) ===")
    for map_name in ["procrustes", "ridge"]:
        summary["ext_map_5split"][map_name] = {}
        for head in ["mcq", "direct_listed", "direct_open"]:
            summary["ext_map_5split"][map_name][head] = {}
            line = f"  ext_{map_name:10s} {head:14s}:"
            for N in [40, 200, 400]:
                vals = [extract_metric(scores["external_map_n0"][s][str(N)][map_name], head) for s in RANDOM_SPLITS]
                st = mean_se_ci(vals)
                summary["ext_map_5split"][map_name][head][str(N)] = st
                sb = extract_metric(scores["external_map_n0"]["semantic_bridge"][str(N)][map_name], head)
                line += f" fit@{N:3d}: {st['mean']*100:5.1f}±{st['se']*100:3.1f}% (SB:{sb*100:4.1f}%) |"
            print(line)

    # 4. Hidden-state trajectory summary across Splits 0, 1, 2
    h_splits = ["split_0", "split_1", "split_2"]
    layers = hidden["layers"]
    print("\n=== HIDDEN-STATE REORGANIZATION (MEAN OVER SPLITS 0-2, n=600 UNSEEN QUERIES) ===")
    h_agg = {}
    for pos in ["query_audio_pos", "readout_pos"]:
        h_agg[pos] = {}
        for cond in ["fixed_vocab_rot__real", "fixed_vocab_rot__shuffled", "fixed_random_rot__real"]:
            h_agg[pos][cond] = {}
            for N in N_LIST:
                h_agg[pos][cond][str(N)] = {}
                for l in layers:
                    ls = str(l)
                    raw_m = [hidden["splits"][s][cond][str(N)][pos][ls]["raw_cos_margin"] for s in h_splits]
                    cen_m = [hidden["splits"][s][cond][str(N)][pos][ls]["centered_cos_margin"] for s in h_splits]
                    raw_nn = [hidden["splits"][s][cond][str(N)][pos][ls]["raw_nn_top1"] for s in h_splits]
                    cen_nn = [hidden["splits"][s][cond][str(N)][pos][ls]["centered_nn_top1"] for s in h_splits]
                    agap = [hidden["splits"][s][cond][str(N)][pos][ls]["audio_same_diff_gap"] for s in h_splits]
                    h_agg[pos][cond][str(N)][ls] = dict(
                        raw_cos_margin=float(np.mean(raw_m)),
                        raw_cos_margin_se=float(np.std(raw_m, ddof=1) / np.sqrt(len(raw_m))),
                        centered_cos_margin=float(np.mean(cen_m)),
                        centered_cos_margin_se=float(np.std(cen_m, ddof=1) / np.sqrt(len(cen_m))),
                        raw_nn_top1=float(np.mean(raw_nn)),
                        centered_nn_top1=float(np.mean(cen_nn)),
                        audio_same_diff_gap=float(np.mean(agap)),
                    )
    for pos in ["query_audio_pos", "readout_pos"]:
        print(f"  [{pos}] L12 / L20 / L27 centered_cos_margin (centered_nn_top1):")
        for cond in ["fixed_vocab_rot__real", "fixed_vocab_rot__shuffled", "fixed_random_rot__real"]:
            for N in [0, 400]:
                d12 = h_agg[pos][cond][str(N)]["12"]
                d20 = h_agg[pos][cond][str(N)]["20"]
                d27 = h_agg[pos][cond][str(N)]["27"]
                print(
                    f"    {cond:26s} N={N:3d} | "
                    f"L12={d12['centered_cos_margin']:+.4f} ({d12['centered_nn_top1']*100:4.1f}%) | "
                    f"L20={d20['centered_cos_margin']:+.4f} ({d20['centered_nn_top1']*100:4.1f}%) | "
                    f"L27={d27['centered_cos_margin']:+.4f} ({d27['centered_nn_top1']*100:4.1f}%) | "
                    f"audio_gap@L27={d27['audio_same_diff_gap']:+.3f}"
                )

    summary["hidden_agg_splits012"] = h_agg
    (OUT_DIR / "summary_stats.json").write_text(json.dumps(summary, indent=2) + "\n")

    # ======================================================================
    # PUBLICATION 3-PANEL FIGURE: icl_unseen_alignment.png
    # ======================================================================
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)

    # --- Pick best LLM scoring head for Panel A primary curve, and also show MCQ & Direct ---
    # We show BOTH MCQ (A-J) and Direct Open (or Direct Listed) clearly!
    ax = axes[0]
    x_pos = np.array([0, 1, 2, 3], dtype=float)
    x_lbls = ["0", "40\n(1/cls)", "200\n(5/cls)", "400\n(10/cls)"]

    # Fitted baselines (N = 40, 200, 400 -> x_pos[1:])
    def _plot_curve(ax_, xs, ys, ses, label, color, ls="-", marker="o", lw=2.2, alpha_fill=0.14):
        ys = np.asarray(ys) * 100.0
        ses = np.asarray(ses) * 100.0
        ax_.plot(xs, ys, label=label, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=6)
        ax_.fill_between(xs, ys - ses, ys + ses, color=color, alpha=alpha_fill, linewidth=0)

    ridge_l14 = [summary["fitted_5split"]["hidden_l14"]["fitted_ridge"][str(n)] for n in [40, 200, 400]]
    proc_l14 = [summary["fitted_5split"]["hidden_l14"]["fitted_procrustes"][str(n)] for n in [40, 200, 400]]
    ridge_emb = [summary["fitted_5split"]["embed_tokens"]["fitted_ridge"][str(n)] for n in [40, 200, 400]]

    _plot_curve(ax, x_pos[1:], [d["mean"] for d in ridge_l14], [d["se"] for d in ridge_l14],
                "Fitted Ridge (Qwen L14)", "#1b7837", ls="-", marker="s", lw=2.4)
    _plot_curve(ax, x_pos[1:], [d["mean"] for d in proc_l14], [d["se"] for d in proc_l14],
                "Fitted Procrustes (Qwen L14)", "#5aae61", ls="--", marker="^", lw=2.0)
    _plot_curve(ax, x_pos[1:], [d["mean"] for d in ridge_emb], [d["se"] for d in ridge_emb],
                "Fitted Ridge (embed_tokens)", "#762a83", ls="-.", marker="D", lw=1.9)

    # Frozen LLM curves (show both Direct Open and MCQ for vocab_rot real, plus shuffled & random_rot)
    llm_vr_do = [summary["random_5split"]["direct_open"]["fixed_vocab_rot__real"][str(n)] for n in N_LIST]
    llm_vs_do = [summary["random_5split"]["direct_open"]["fixed_vocab_rot__shuffled"][str(n)] for n in N_LIST]
    llm_vr_mcq = [summary["random_5split"]["mcq"]["fixed_vocab_rot__real"][str(n)] for n in N_LIST]
    llm_rr_do = [summary["random_5split"]["direct_open"]["fixed_random_rot__real"][str(n)] for n in N_LIST]

    _plot_curve(ax, x_pos, [d["mean"] for d in llm_vr_do], [d["se"] for d in llm_vr_do],
                "LLM Vocab-Rot Real (Direct)", "#2166ac", ls="-", marker="o", lw=2.4)
    _plot_curve(ax, x_pos, [d["mean"] for d in llm_vr_mcq], [d["se"] for d in llm_vr_mcq],
                "LLM Vocab-Rot Real (MCQ A–J)", "#4393c3", ls="-", marker="v", lw=1.9)
    _plot_curve(ax, x_pos, [d["mean"] for d in llm_vs_do], [d["se"] for d in llm_vs_do],
                "LLM Vocab-Rot Shuffled (Ctrl)", "#d6604d", ls="--", marker="x", lw=2.0)
    _plot_curve(ax, x_pos, [d["mean"] for d in llm_rr_do], [d["se"] for d in llm_rr_do],
                "LLM Random-Rot Real (Ctrl)", "#7f7f7f", ls=":", marker="P", lw=1.9)

    ax.axhline(10.0, color="#333333", linestyle="--", linewidth=1.1, alpha=0.75, label="Chance (10.0%)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_lbls)
    ax.set_xlabel("In-Context Seen-Class Demonstrations (N)")
    ax.set_ylabel("Unseen 10-Way Top-1 Accuracy (%)")
    ax.set_title("A. Unseen-Class Zero-Shot Naming (5 Splits, n=2,000)")
    ax.set_ylim(0, max(50, max(d["mean"] for d in ridge_l14) * 100 + 8))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=1)

    # --- Panel B: Seen-Class Matching vs Unseen-Class Naming (Split 0) ---
    ax = axes[1]
    seen_s0 = scores["seen_matching_split0"]
    unseen_s0 = scores["unseen"]["split_0"]["conditions"]
    ns_b = ["40", "200", "400"]
    xb = np.arange(len(ns_b))
    w = 0.16

    s_vr_10 = [seen_s0["fixed_vocab_rot_1x"]["real"][n]["direct_open_10way_top1"] * 100 for n in ns_b]
    s_vs_10 = [seen_s0["fixed_vocab_rot_1x"]["shuffled"][n]["direct_open_10way_top1"] * 100 for n in ns_b]
    s_rr_10 = [seen_s0["fixed_random_rot_1x"]["real"][n]["direct_open_10way_top1"] * 100 for n in ns_b]
    u_vr_10 = [unseen_s0["fixed_vocab_rot__real"][n]["direct_open"]["len_norm"]["top1"] * 100 for n in ns_b]
    u_vs_10 = [unseen_s0["fixed_vocab_rot__shuffled"][n]["direct_open"]["len_norm"]["top1"] * 100 for n in ns_b]

    bars = [
        (xb - 2 * w, s_vr_10, "Seen 10-way: Vocab-Rot Real", "#1f78b4"),
        (xb - 1 * w, s_vs_10, "Seen 10-way: Vocab-Rot Shuf", "#a6cee3"),
        (xb + 0 * w, s_rr_10, "Seen 10-way: Rand-Rot Real", "#999999"),
        (xb + 1 * w, u_vr_10, "Unseen 10-way: Vocab-Rot Real", "#e66101"),
        (xb + 2 * w, u_vs_10, "Unseen 10-way: Vocab-Rot Shuf", "#fdb863"),
    ]
    for pos_b, vals_b, lbl_b, col_b in bars:
        b = ax.bar(pos_b, vals_b, width=w, label=lbl_b, color=col_b, edgecolor="white", linewidth=0.6)
        for rect, val in zip(b, vals_b):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                val + 1.2,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#222222",
            )

    ax.axhline(10.0, color="#333333", linestyle="--", linewidth=1.1, alpha=0.75)
    ax.set_xticks(xb)
    ax.set_xticklabels(["N = 40\n(1/cls)", "N = 200\n(5/cls)", "N = 400\n(10/cls)"])
    ax.set_xlabel("Context Length (Seen-Class Demonstrations)")
    ax.set_ylabel("10-Way Direct Top-1 Accuracy (%)")
    ax.set_title("B. Seen Matching vs Unseen Naming (Split 0)")
    ymax_b = max(max(s_vr_10), max(s_vs_10), max(u_vr_10), 40) + 14
    ax.set_ylim(0, min(105, ymax_b))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # --- Panel C: Internal Hidden-State Reorganization Across Layers & N ---
    ax = axes[2]
    l_arr = np.array(layers, dtype=float)
    pos_key = "query_audio_pos"

    n_colors = {0: "#bdd7e7", 40: "#6baed6", 200: "#3182bd", 400: "#08519c"}
    for N in N_LIST:
        ys = [h_agg[pos_key]["fixed_vocab_rot__real"][str(N)][str(l)]["centered_cos_margin"] for l in layers]
        ses = [h_agg[pos_key]["fixed_vocab_rot__real"][str(N)][str(l)]["centered_cos_margin_se"] for l in layers]
        ax.plot(l_arr, ys, label=f"Real Names N={N}", color=n_colors[N], marker="o", linewidth=2.0, markersize=4.8)
        ax.fill_between(l_arr, np.array(ys) - np.array(ses), np.array(ys) + np.array(ses), color=n_colors[N], alpha=0.12, lw=0)

    ys_shuf = [h_agg[pos_key]["fixed_vocab_rot__shuffled"]["400"][str(l)]["centered_cos_margin"] for l in layers]
    ax.plot(l_arr, ys_shuf, label="Shuffled Names N=400", color="#d6604d", linestyle="--", marker="x", linewidth=2.0, markersize=5.2)

    ys_ro = [h_agg["readout_pos"]["fixed_vocab_rot__real"]["400"][str(l)]["centered_cos_margin"] for l in layers]
    ax.plot(l_arr, ys_ro, label="Readout ('=') Real N=400", color="#1b7837", linestyle="-.", marker="^", linewidth=1.8, markersize=4.8)

    ax.axhline(0.0, color="#333333", linestyle=":", linewidth=1.1, alpha=0.8)
    ax.set_xticks(l_arr)
    ax.set_xlabel("Qwen2.5-7B Transformer Layer")
    ax.set_ylabel("Centered Cosine Margin to True Unseen Concept")
    ax.set_title("C. Internal Hidden-State Alignment (Splits 0–2, n=600)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="best", frameon=True, framealpha=0.92)

    fig.tight_layout(pad=1.4)
    out_png = OUT_DIR / "icl_unseen_alignment.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[figure] Saved {out_png}")


if __name__ == "__main__":
    main()
