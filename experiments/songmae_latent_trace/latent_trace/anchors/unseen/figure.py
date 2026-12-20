"""Export a static counterpart to the interactive comparison."""
import json
from pathlib import Path
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D))
from summarize import load
from score import canonical

s = load("summary.json")
raw = load("details.json")
transfer = load("timing/details.json")
graph = load("neighbors/details.json")
ink, quiet = "#16293b", "#506373"
blue, green, amber, gray = "#2366a2", "#058779", "#ac6e29", "#8393a5"
shade = "#e7edf2"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
    }
)
fig = plt.figure(figsize=(13.2, 9.5), facecolor="white")


def text(x, y, label, size=10, color=ink, bold=False, align="left"):
    fig.text(
        x,
        y,
        label,
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        ha=align,
        va="center",
    )


def heading(x, y, label):
    text(x, y, label, 12, ink, True)


def divider(y):
    fig.add_artist(
        Line2D([0.035, 0.965], [y, y], transform=fig.transFigure, color="#d7e1e6", linewidth=0.9)
    )


text(0.035, 0.953, "How much does SongMAE self-similarity help Astra?", 21, ink, True)
text(
    0.035,
    0.913,
    "12 five-second songs   ·   11 birds   ·   401 human syllables   ·   GPT-6.3 Astra Low, text only   ·   One prediction per prompt",
    11,
    quiet,
)
divider(0.885)
heading(0.035, 0.851, "A    Annotation from acoustic spans")
heading(0.53, 0.851, "B    Labeling fixed, automatically detected notes")
text(0.035, 0.82, "Mean joint F1 across the same 12 recordings", 9.6, quiet)
text(0.53, 0.82, "Mean joint F1 with the same timing for all four methods", 9.6, quiet)


def bars(left, entries):
    x = left + 0.147
    width = 0.219
    for j, (title, key, color) in enumerate(entries):
        y = 0.775 - 0.039 * j
        v = s["all"][key]["joint_f1"]
        text(left, y, title, 10)
        for part, c in [(1, shade), (v, color)]:
            fig.add_artist(
                Rectangle(
                    (x, y - 0.0075), width * part, 0.015, transform=fig.transFigure, color=c, lw=0
                )
            )
        text(x + width + 0.011, y, f"{v:.3f}", 10, ink, True)


bars(
    0.035,
    [
        ("Codes and features", "codes", gray),
        ("Full matrix", "full", blue),
        ("8 anchors + links", "anchors", green),
        ("Shuffled matrix", "shuffle", amber),
    ],
)
bars(
    0.53,
    [
        ("4 neighbors · Astra", "neighbors", green),
        ("Ward clustering", "ward", gray),
        ("Links ≥ 0.40", "calibrated", blue),
        ("Links ≥ 0.50", "threshold", amber),
    ],
)
text(0.035, 0.610, "Full vs. codes     9 wins, 1 tie, 2 losses", 10, blue, True)
text(0.53, 0.610, "Astra vs. Ward     6 wins, 4 ties, 2 losses", 10, green, True)
divider(0.58)
heading(0.035, 0.547, "C    What the span representation missed")
text(
    0.035,
    0.515,
    "Canary C2   ·   First 2.5 seconds shown   ·   All 48 annotated notes fall in this interval   ·   Scores cover the full five seconds",
    9.6,
    quiet,
)
clip = "C2"
spectrum = np.load(D / "cache" / (clip + ".npy"))
left = 0.184
width = 0.697
ax = fig.add_axes([left, 0.321, width, 0.172])
ax.imshow(
    spectrum[:, :500],
    origin="lower",
    cmap="magma",
    extent=[0, 2500, 0, 128],
    vmin=-85,
    vmax=-18,
    aspect="auto",
)
ax.set_yticks([0, 64, 128])
ax.set_xticks([])
ax.set_ylabel("Mel bin", fontsize=9, color=quiet)
ax.tick_params(axis="y", length=0, colors=quiet, labelsize=9)
for z in ax.spines.values():
    z.set_visible(False)
txt = raw[clip]
truth = txt["ref"]


def color_track(item):
    return [(a, b, item["color"][label].upper()) for a, b, label in item["units"]]


traces = [("Human", [(a, b, k) for (a, b, _), k in zip(truth, canonical(truth).upper())], None)]
for label, r in [
    ("Full matrix", txt["predictions"]["full"]),
    ("Full + 5 ms timing", transfer[clip]["full"]),
    ("4 neighbors", graph[clip]["neighbors"]),
]:
    traces.append((label, color_track(r), r["metrics"]["joint_f1"]))
colors = {"A": green, "B": "#8958bd", "C": "#d38e35"}
ax2 = fig.add_axes([left, 0.142, width, 0.169], xlim=(0, 2500), ylim=(0, 4))
text(0.936, 0.334, "Joint F1", 9.5, quiet, True, "center")
for i, (name, seq, score) in enumerate(traces):
    y = 3.5 - i
    text(left - 0.016, 0.142 + y * 0.169 / 4, name, 9.8, ink, True, "right")
    text(
        0.936,
        0.142 + y * 0.169 / 4,
        "Ref." if score is None else f"{score:.3f}",
        10,
        ink,
        True,
        "center",
    )
    ax2.add_patch(Rectangle((0, y - 0.37), 2500, 0.74, fc=shade, lw=0))
    for a, b, l in seq:
        ax2.add_patch(
            Rectangle((a, y - 0.37), b - a, 0.74, fc=colors.get(l, gray), ec="white", lw=0.5)
        )
ax2.set_yticks([])
ax2.set_xticks(np.arange(0, 2501, 500), [f"{v/1000:g} s" for v in range(0, 2501, 500)])
ax2.tick_params(axis="x", colors=quiet, length=0, labelsize=9)
for z in ax2.spines.values():
    z.set_visible(False)
text(
    0.035,
    0.092,
    "Colors align types to the human annotation by time overlap. Gray marks unmatched types. The spectrogram is shown for inspection only.",
    9,
    quiet,
)
text(
    0.035,
    0.062,
    "Joint F1 requires time overlap above 0.5 IoU and a matching type after one-to-one relabeling. The 0.40 cutoff was selected on 300 separate clips.",
    9,
    quiet,
)
text(
    0.035,
    0.032,
    "The four-neighbor experiment used only note order and SongMAE similarity links. It was designed after inspecting the span results.",
    9,
    quiet,
)
fig.savefig(D / "songmae_astra.png", dpi=180)
fig.savefig(
    D / "songmae_astra.pdf",
    metadata={
        "Title": "SongMAE and Astra · Paired ablation",
        "CreationDate": None,
        "ModDate": None,
    },
)
