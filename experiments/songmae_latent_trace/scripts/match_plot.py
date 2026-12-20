"""Gallery of matched syllable types: one column per type, example instances from different songs down the column."""
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vocab import CORPUS, RAW1, MS, parse_units, unit_frames

BIRD = sys.argv[1] if len(sys.argv) > 1 else "bf/bird10"
ROWS, WMAX, MEL = 14, 56, 64          # instances per column, frames shown per instance, mel rows after 2x pooling

if BIRD == "bf/bird10":
    items = [(d.name, d / "arrays.npz", RAW1 / f"{d.name}.txt") for d in sorted(CORPUS.iterdir(), key=lambda d: int(d.name.split("_")[0])) if d.is_dir()]
else:
    items = [(d.parent.name, d.parent / "arrays.npz", d.parent / "raw.txt") for d in sorted((HERE / "multi" / BIRD).glob("*/spans.json"))]
data = []
for name, ap, rp in items:
    u = parse_units(rp)
    if not u:
        continue
    arr = np.load(ap)
    if (arr["annot"] >= 0).sum() < 20:
        continue
    spec = arr["spec"].astype(np.float32)
    data.append(dict(name=name, units=u, feat=arr["feat6"].astype(np.float32), annot=arr["annot"],
                     img=np.clip((spec - np.percentile(spec, 10)) / (np.percentile(spec, 99.8) - np.percentile(spec, 10)), 0, 1)))
mu = np.concatenate([d["feat"] for d in data]).mean(0)

# nodes = (song, letter); vector = mean over the letter's units
nodes = []
for i, d in enumerate(data):
    fn = unit_frames(d["feat"], mu)
    U = np.stack([fn[a:b].mean(0) for a, b, _ in d["units"]])
    for lab in sorted({l for _, _, l in d["units"]}):
        idx = [k for k, u in enumerate(d["units"]) if u[2] == lab]
        v = U[idx].mean(0)
        hum = np.concatenate([d["annot"][d["units"][k][0]:d["units"][k][1]] for k in idx]); hum = hum[hum >= 0]
        nodes.append(dict(song=i, letter=lab, v=v, typical=d["units"][idx[int(np.argmax(U[idx] @ v))]], hum=hum))
V = np.stack([n["v"] for n in nodes]); song = np.array([n["song"] for n in nodes]); S = V @ V.T

edges = []
for i in range(len(data)):
    for j in range(i + 1, len(data)):
        a, b = np.flatnonzero(song == i), np.flatnonzero(song == j)
        sub = S[np.ix_(a, b)]
        for r, c in enumerate(sub.argmax(1)):
            if sub[:, c].argmax() == r:
                edges.append((sub[r, c], a[r], b[c]))
comp = list(range(len(nodes))); members = [{int(s)} for s in song]
def find(x):
    while comp[x] != x:
        comp[x] = comp[comp[x]]; x = comp[x]
    return x
for s, x, y in sorted(edges, reverse=True):
    rx, ry = find(x), find(y)
    if rx != ry and not (members[rx] & members[ry]):
        comp[ry] = rx; members[rx] |= members[ry]
roots = np.array([find(x) for x in range(len(nodes))])

types = []
for r in np.unique(roots):
    idx = np.flatnonzero(roots == r)
    if len(idx) < 2:
        continue
    hum = np.concatenate([nodes[k]["hum"] for k in idx])
    h, c = Counter(hum.tolist()).most_common(1)[0] if len(hum) else (-1, 0)
    types.append(dict(idx=idx, human=int(h), purity=c / max(len(hum), 1)))
types.sort(key=lambda t: (t["human"], -len(t["idx"])))
n_drop = int((np.bincount(roots, minlength=len(nodes))[roots] == 1).sum())

GAP = 6
canvas = np.full((ROWS * (MEL + GAP), len(types) * (WMAX + GAP)), np.nan, dtype=np.float32)
marks = []
for c, t in enumerate(types):
    idx = t["idx"][np.argsort(song[t["idx"]])]
    pick = idx[np.unique(np.linspace(0, len(idx) - 1, min(ROWS, len(idx))).round().astype(int))]
    for r, k in enumerate(pick):
        n = nodes[k]; a, b, _ = n["typical"]; d = data[n["song"]]
        w = min(b - a, WMAX)
        tile = d["img"][:, a:a + w].reshape(MEL, 128 // MEL, w).mean(1)[::-1]
        y0, x0 = r * (MEL + GAP), c * (WMAX + GAP)
        canvas[y0:y0 + MEL, x0:x0 + w] = tile
        seg = d["annot"][a:b]; seg = seg[seg >= 0]
        h = Counter(seg.tolist()).most_common(1)[0][0] if len(seg) else None
        marks.append((x0 + WMAX - 1, y0 + 1, h, t["human"]))

hcols = {h: plt.cm.tab20(i % 20) for i, h in enumerate(sorted({t["human"] for t in types}))}
fig_w = max(13, 0.92 * len(types) + 1.2)
fig, ax = plt.subplots(figsize=(fig_w, 0.62 * ROWS + 1.9))
cmap = plt.cm.magma.copy(); cmap.set_bad("white")
ax.imshow(canvas, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
for x, y, h, maj in marks:
    ax.text(x, y, "-" if h is None else str(h), ha="right", va="top", fontsize=6.5, fontweight="bold",
            color="white" if h == maj else "#ff5a4d", bbox=dict(boxstyle="round,pad=0.12", fc="black", ec="none", alpha=0.55))
ax.set_xticks([c * (WMAX + GAP) + WMAX / 2 for c in range(len(types))])
ax.set_xticklabels([f"T{c + 1}\n{len(t['idx'])} songs\nhuman {t['human']}\n{t['purity']:.0%} pure" for c, t in enumerate(types)], fontsize=8)
ax.xaxis.tick_top(); ax.tick_params(axis="x", length=0, pad=10)
for c, t in enumerate(types):                      # colour band: columns with the same human type share a colour
    ax.add_patch(plt.Rectangle((c * (WMAX + GAP), -GAP * 1.6), WMAX, GAP, color=hcols[t["human"]], clip_on=False))
ax.set_yticks([]); ax.set_ylabel("instances, one per song (most typical unit of that song's letter)")
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xlabel(f"matched syllable type.  Each tile is {WMAX * MS:.0f} ms wide, full mel range; corner number = human type of that instance\n"
              f"(red if it differs from the column's majority).  Colour band groups columns by majority human type.", fontsize=8.5)
fig.suptitle(f"{BIRD}: {len(types)} syllable types matched across {len(data)} independently labelled songs "
             f"({sum(len(t['idx']) for t in types)} song-letters matched, {n_drop} unmatched)", fontsize=11, y=0.995)
fig.tight_layout()
out = HERE / "out" / f"matched_types_{BIRD.replace('/', '_')}.png"
fig.savefig(out, dpi=130); plt.close(fig)
print("types", len(types), "| human majority per column", [t["human"] for t in types], "| unmatched", n_drop, "|", out)
