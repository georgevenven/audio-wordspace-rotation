"""Pooled (cross-song) agreement with human syllable types: shared-vocabulary annotation vs baselines."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import normalized_mutual_info_score as nmi

from vocab import BASE, MS, RAW1, T, labelled_songs, load, parse_units, unit_frames

OUT = BASE.parent / "out"
seeds = json.loads((BASE / "seeds.json").read_text())["seeds"]
voc = np.load(BASE / "vocabulary.npz")
vlabels, protos, mu = [str(x) for x in voc["labels"]], voc["protos"], voc["mu"]

songs = [s for s in labelled_songs() if parse_units(BASE / "raw" / f"{s}.txt")]
print("songs with both stages", len(songs), "| seeds", len(seeds), "| held-out", len([s for s in songs if s not in seeds]))

annot, old, new, feats = {}, {}, {}, {}
for s in songs:
    feat, _, a = load(s)
    annot[s], feats[s] = a, feat
    old[s], new[s] = parse_units(RAW1 / f"{s}.txt"), parse_units(BASE / "raw" / f"{s}.txt")


def frames(units_by_song, relabel):
    out = {}
    for s, units in units_by_song.items():
        lab = np.full(T, "", dtype=object)
        for i, (a, b, l) in enumerate(units):
            lab[a:b] = relabel(s, i, a, b, l)
        out[s] = lab
    return out


# 1 naive: local letters pooled as if they were global
m_local = frames(old, lambda s, i, a, b, l: l)
# 2 ceiling for stage-1 atoms: every song-letter -> its majority human type
maj = {}
for s in songs:
    by = {}
    for a, b, l in old[s]:
        by.setdefault(l, []).extend(annot[s][a:b][annot[s][a:b] >= 0].tolist())
    for l, v in by.items():
        maj[s, l] = f"h{Counter(v).most_common(1)[0][0]}" if v else f"{s}:{l}"
m_oracle = frames(old, lambda s, i, a, b, l: maj[s, l])
# 3 clustering: mean encoder embedding per song-letter -> PCA32 -> Ward, K = number of human types
keys, X = [], []
for s in songs:
    by = {}
    for a, b, l in old[s]:
        by.setdefault(l, []).append(feats[s][a:b])
    for l, v in by.items():
        keys.append((s, l)); X.append(np.concatenate(v).mean(0))
k_human = len({int(x) for s in songs for x in annot[s] if x >= 0})
cl = AgglomerativeClustering(n_clusters=k_human, linkage="ward").fit_predict(PCA(32, random_state=0).fit_transform(np.stack(X)))
ward = {k: f"w{c}" for k, c in zip(keys, cl)}
m_ward = frames(old, lambda s, i, a, b, l: ward[s, l])
# 4 no second LLM call: every stage-1 unit -> nearest vocabulary prototype
fn = {s: unit_frames(feats[s], mu) for s in songs}
m_near = frames(old, lambda s, i, a, b, l: vlabels[int(np.argmax(fn[s][a:b].mean(0) @ protos.T))])
# 5 shared-vocabulary annotation (new-syllable labels X* stay song-local)
m_vocab = frames(new, lambda s, i, a, b, l: l if l in vlabels else f"{s}:{l}")

METHODS = {
    "stage-1 letters pooled as-is": m_local,
    "Ward clustering of letter embeddings (K given)": m_ward,
    "stage-1 units -> nearest prototype (no 2nd LLM call)": m_near,
    "shared-vocabulary annotation (LLM + 2nd matrix)": m_vocab,
    "oracle relabel of whole stage-1 letters (needs human labels)": m_oracle,
}


def pooled(method, subset):
    p = np.concatenate([method[s] for s in subset]); h = np.concatenate([annot[s] for s in subset])
    both = (p != "") & (h >= 0)
    either = (p != "") | (h >= 0)
    return dict(nmi=float(nmi(h[both], p[both].astype(str))), ari=float(ari(h[both], p[both].astype(str))),
                voiced_iou=float(both.sum() / either.sum()), n_labels=int(len(set(p[both].tolist()))), frames=int(both.sum()))


def per_song(method, subset):
    out = []
    for s in subset:
        both = (method[s] != "") & (annot[s] >= 0)
        out.append((nmi(annot[s][both], method[s][both].astype(str)), ari(annot[s][both], method[s][both].astype(str))))
    return np.median(np.array(out), axis=0)


held = [s for s in songs if s not in seeds]
res = {}
print(f"\n{'pooled over songs':60s} {'all songs':>24s}   {'held-out songs':>24s}")
print(f"{'':60s} {'NMI':>6s} {'ARI':>6s} {'IoU':>5s} {'K':>4s}   {'NMI':>6s} {'ARI':>6s} {'IoU':>5s} {'K':>4s}")
for name, m in METHODS.items():
    a, h = pooled(m, songs), pooled(m, held)
    res[name] = dict(all=a, held_out=h)
    print(f"{name:60s} {a['nmi']:6.3f} {a['ari']:6.3f} {a['voiced_iou']:5.2f} {a['n_labels']:4d}   "
          f"{h['nmi']:6.3f} {h['ari']:6.3f} {h['voiced_iou']:5.2f} {h['n_labels']:4d}")
ps_old, ps_new = per_song(m_local, held), per_song(m_vocab, held)
xfrac = np.mean([sum(b - a for a, b, l in new[s] if l not in vlabels) / max(sum(b - a for a, b, l in new[s]), 1) for s in songs])
print(f"\nper-song median (held-out), labels scored within each song: stage 1 NMI {ps_old[0]:.3f} ARI {ps_old[1]:.3f} | "
      f"vocabulary NMI {ps_new[0]:.3f} ARI {ps_new[1]:.3f}")
print(f"vocabulary size {len(vlabels)} | human types {k_human} | frames given a new-syllable label: {xfrac:.1%}")
res["per_song_median_held_out"] = dict(stage1=dict(nmi=float(ps_old[0]), ari=float(ps_old[1])),
                                       vocabulary=dict(nmi=float(ps_new[0]), ari=float(ps_new[1])))
res["meta"] = dict(n_songs=len(songs), n_seed=len(seeds), n_held_out=len(held), vocabulary=vlabels, k_human=k_human, new_label_frame_frac=float(xfrac))
(OUT / "vocab_eval.json").write_text(json.dumps(res, indent=1))

# ---------------------------------------------------------------- figures
htypes = sorted({int(x) for s in songs for x in annot[s] if x >= 0})
p = np.concatenate([m_vocab[s] for s in songs]); h = np.concatenate([annot[s] for s in songs])
both = (p != "") & (h >= 0)
plabs = vlabels + (["new (X)"] if any(":" in x for x in p[both]) else [])
C = np.zeros((len(plabs), len(htypes)))
for pl, hl in zip(p[both], h[both]):
    C[plabs.index(pl) if pl in vlabels else len(vlabels), htypes.index(int(hl))] += 1
r, c = linear_sum_assignment(-C[: len(vlabels)])
order = [r[np.where(c == j)[0][0]] for j in range(len(htypes)) if j in c]
order += [i for i in range(len(plabs)) if i not in order]
Cn = C[order] / np.maximum(C[order].sum(1, keepdims=True), 1)
fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(plabs) + 2))
im = ax.imshow(Cn, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(htypes))); ax.set_xticklabels(htypes)
ax.set_yticks(range(len(plabs))); ax.set_yticklabels([plabs[i] for i in order])
ax.set_xlabel("human syllable type"); ax.set_ylabel("shared-vocabulary label")
for i in range(Cn.shape[0]):
    for j in range(Cn.shape[1]):
        if Cn[i, j] >= 0.08:
            ax.text(j, i, f"{Cn[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if Cn[i, j] > 0.55 else "black")
ax.set_title(f"Where each vocabulary label's frames fall, pooled over {len(songs)} songs (rows sum to 1)", fontsize=10)
fig.colorbar(im, ax=ax, label="fraction of the label's frames")
fig.tight_layout(); fig.savefig(OUT / "vocab_confusion.png", dpi=130); plt.close(fig)

# strips: human vs vocabulary vs stage-1 local letters, colors of vocabulary labels tied to their best human type
hcol = {t: plt.cm.tab20(i % 20) for i, t in enumerate(htypes)}
vcol = {plabs[i]: hcol[htypes[j]] for i, j in zip(r, c)}
show = held[:14]
fig, axs = plt.subplots(len(show), 1, figsize=(17, 1.25 * len(show)), sharex=True)
for ax, s in zip(axs, show):
    def bar(y, a, b, color, text):
        ax.add_patch(plt.Rectangle((a * MS / 1000, y), (b - a) * MS / 1000, 0.9, facecolor=color, edgecolor="white", lw=0.4))
        if b - a >= 8:
            ax.text((a + b) / 2 * MS / 1000, y + 0.45, text, ha="center", va="center", fontsize=6.5)
    a0 = annot[s]; edges = np.flatnonzero(np.diff(np.r_[-2, a0, -2]))
    for a, b in zip(edges[:-1], edges[1:]):
        if a0[a] >= 0:
            bar(2, a, b, hcol[int(a0[a])], str(int(a0[a])))
    for a, b, l in new[s]:
        bar(1, a, b, vcol.get(l, "0.75"), l)
    for a, b, l in old[s]:
        bar(0, a, b, "0.88", l)
    ax.set_xlim(0, 5); ax.set_ylim(0, 3); ax.set_yticks([0.45, 1.45, 2.45])
    ax.set_yticklabels(["stage 1", "vocab", "human"], fontsize=7); ax.set_ylabel(s.split("_")[0], rotation=0, labelpad=14, fontsize=8)
    for sp in ax.spines.values():
        sp.set_visible(False)
axs[-1].set_xlabel("time (s)")
fig.suptitle("Held-out songs: human types, shared-vocabulary labels (colored by the human type each label best matches), "
             "and the original song-local letters", fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "vocab_strips.png", dpi=120); plt.close(fig)
print("saved vocab_eval.json, vocab_confusion.png, vocab_strips.png in", OUT)
