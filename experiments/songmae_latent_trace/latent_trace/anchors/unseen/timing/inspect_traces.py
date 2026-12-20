from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parents[1]
data = json.loads((D / "details.json").read_text())
windows = [
    ("C1", 0, 2200),
    ("C1", 2500, 5000),
    ("C2", 0, 2500),
    ("Z1", 0, 2500),
    ("Z2", 0, 2500),
    ("B1", 1000, 3500),
    ("B2", 1000, 3500),
]
fig, axes = plt.subplots(len(windows), 1, figsize=(16, 13), layout="constrained")
for ax, (clip, start, end) in zip(axes, windows):
    s = np.load(D / "cache" / (clip + ".npy"))
    for a, b, t in data[clip]["ref"]:
        ax.axvspan(a, b, color="gray", alpha=0.3)
    for j, z in enumerate(
        [
            s[15:].max(0),
            10 * np.log10(np.sum(10 ** (s[15:] / 10), axis=0)),
            s[15:].mean(0),
            np.sqrt(
                np.mean((s[15:] - np.quantile(s[15:], 0.15, axis=1)[:, None]).clip(min=0) ** 2, 0)
            ),
        ]
    ):
        lo, hi = np.quantile(z, [0.03, 0.97])
        ax.plot(np.arange(len(z)) * 5, (z - lo) / (hi - lo), lw=1, alpha=0.9)
    ax.set_xlim(start, end)
    ax.set_ylim(-0.15, 1.22)
    ax.set_ylabel(clip)
    ax.set_xticks(np.arange(start, end, 100))
    ax.tick_params(axis="x", labelsize=7)
fig.savefig(D / "timing" / "diagnostic.png", dpi=90)
