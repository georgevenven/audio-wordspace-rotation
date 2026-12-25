import csv, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = {(r["model"], r["dataset"], r["arm"], r["question"], r["rule"]): r for r in csv.DictReader(open("results.csv")) if r["classes"] == "all"}
INK, MUT, GRID, S = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"; COL = {"more": "#2a78d6", "less": "#eb6834"}
M = [("gemma2_9b", "Gemma-2-9B", "intact"), ("llama31_8b", "Llama-3.1-8B", "intact"), ("mistral_7b", "Mistral-7B", "intact_answer"), ("qwen25_7b", "Qwen2.5-7B", "intact")]
DS = [("fsd50k", "Sounds (FSD50K)"), ("birdsong", "Birdsong"), ("images", "Images (CIFAR-100)")]
RU = [("both_orders", "Both orders combined"), ("asked_once", "Asked once"), ("asked_once_corrected", "Asked once, option bias removed")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": MUT, "xtick.color": MUT, "ytick.color": INK})
fig, ax = plt.subplots(3, 3, figsize=(10, 7.4), dpi=170, sharex=True, sharey=True, facecolor=S)
for i, (ds, dn) in enumerate(DS):
    for j, (ru, rn) in enumerate(RU):
        a = ax[i, j]; a.set_facecolor(S); a.axvline(50, color=MUT, lw=1, zorder=1); a.grid(axis="x", color=GRID, lw=.7); a.set_axisbelow(True)
        for k, (mk, _, arm) in enumerate(M):
            for q, dy in (("more", -.14), ("less", .14)):
                r = R[mk, ds, arm, q, ru]; m, lo, hi = (float(r[x]) for x in ("match_pct", "ci_lo", "ci_hi"))
                a.plot([lo, hi], [k + dy] * 2, color=COL[q], lw=2, solid_capstyle="round", zorder=3)
                a.plot(m, k + dy, "o", ms=5.5, mfc=COL[q], mec=S, mew=.8, zorder=4)
                a.text(104 if q == "more" else 1, k, f"{m:.0f}", ha="right" if q == "more" else "left", va="center", color=MUT, fontsize=8)
        a.set_yticks(range(4), [m[1] for m in M]); a.set_ylim(3.6, -.6); a.set_xlim(0, 105); a.set_xticks([20, 40, 60, 80]); a.tick_params(length=0)
        for s in a.spines.values(): s.set_visible(False)
        if i == 0: a.set_title(rn, fontsize=10, color=INK, pad=8)
        if i == 2: a.set_xlabel("chose the match (%)")
    ax[i, 0].text(-.42, 1.04, dn, transform=ax[i, 0].transAxes, fontsize=10, fontweight="bold")
h = [plt.Line2D([], [], color=COL[q], marker="o", ms=7, lw=2, label=f"“{q} similar”") for q in ("more", "less")]
fig.legend(handles=h, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(.985, .985))
fig.text(.02, .962, "Changing one word, “more” to “less”, on identical vectors", fontsize=12, fontweight="bold")
fig.text(.02, .012, "Bars: 95% class-level CI. Numbers: left = “less”, right = “more”. Vertical line: chance. Mistral read at the position where it answers.", fontsize=8, color=MUT)
fig.subplots_adjust(left=.135, right=.985, top=.885, bottom=.085, hspace=.3, wspace=.07); fig.savefig("fig_v5_minimal_pair.png", facecolor=S)
