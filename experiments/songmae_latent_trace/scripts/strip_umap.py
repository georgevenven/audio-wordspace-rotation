"""DeepSeek-labelled syllable strips -> PCA-32 -> UMAP.

For every labelled song: cut the spectrogram to the DeepSeek units, concatenate all
units that share a (song-local) letter, zero-pad every strip to one common length,
flatten, PCA to 32, UMAP.  One point = one (song, local letter).

Variants (same points, different features) so the padding/concat choice can be judged:
  concat_pad   literal recipe: concatenated strip, zero-padded to the global max length
  concat_warp  concatenated strip time-warped to a fixed width (previous thread's version)
  mean_syll    mean of the individual syllables, each zero-padded to the global max
               single-syllable length (independent of how often the type repeats)
  encoder_mean reference, not a spectrogram feature: mean in-context SongMAE layer-6
               frame embedding over the strip's frames
"""
import json
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import umap
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

HUNDRED = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-using-the-audio-encoders-we-24938ad1/hundred")
CORPUS, RAW = HUNDRED / "corpus", HUNDRED / "raw"
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
T, MS = 1000, 5.0
DB_RANGE = 50.0  # dB above the per-song noise floor mapped to 1.0
WARP_W = 128


def parse(path):
    try:
        m = re.search(r"\{.*\}", path.read_text(), re.S)
        d = json.loads(m.group(0)) if m else None
        return d if d and isinstance(d.get("units"), list) and d["units"] else None
    except Exception:
        return None


def pad_to(x, width):
    return np.pad(x, ((0, 0), (0, width - x.shape[1])))


def warp(x, width):
    t = torch.from_numpy(x)[None, None]
    return F.interpolate(t, size=(x.shape[0], width), mode="bilinear", align_corners=False)[0, 0].numpy()


songs = sorted(d.name for d in CORPUS.iterdir() if d.is_dir())
rows, strips, sylls, encs, per_song = [], [], [], [], {}
n_units_total = 0
for s in songs:
    d = parse(RAW / f"{s}.txt")
    if d is None:
        continue
    arr = np.load(CORPUS / s / "arrays.npz")
    spec, annot, feat6 = arr["spec"], arr["annot"], arr["feat6"]
    # silence -> 0 so that zero padding is "more silence", not an arbitrary dB value
    floor = np.percentile(spec, 10)
    norm = np.clip((spec - floor) / DB_RANGE, 0.0, None).astype(np.float32)
    by_label = {}
    for u in d["units"]:
        a = max(0, min(T, int(round(float(u["start_s"]) * 1000 / MS))))
        b = max(0, min(T, int(round(float(u["end_s"]) * 1000 / MS))))
        if b - a >= 2:
            by_label.setdefault(str(u["label"]), []).append((a, b))
    # per-song agreement of DeepSeek's own segmentation/labels with the human annotation
    pred = np.full(T, -1)
    for i, spans in enumerate(by_label.values()):
        for a, b in spans:
            pred[a:b] = i
    both = (pred >= 0) & (annot >= 0)
    per_song[s] = dict(
        n_letters=len(by_label), n_human_types=int(len(set(annot[annot >= 0].tolist()))),
        voiced_iou=float(both.sum() / max(((pred >= 0) | (annot >= 0)).sum(), 1)),
        nmi=float(normalized_mutual_info_score(annot[both], pred[both])) if both.any() else float("nan"),
        ari=float(adjusted_rand_score(annot[both], pred[both])) if both.any() else float("nan"))
    for lab, spans in sorted(by_label.items()):
        spans = sorted(spans)
        n_units_total += len(spans)
        human = np.concatenate([annot[a:b] for a, b in spans])
        human = human[human >= 0]
        if len(human):
            h, n = Counter(human.tolist()).most_common(1)[0]
            purity = n / len(human)
        else:
            h, purity = -1, 0.0
        cover = len(human) / sum(b - a for a, b in spans)
        rows.append(dict(song=s, label=lab, n_units=len(spans), frames=int(sum(b - a for a, b in spans)),
                         human=int(h), human_purity=float(purity), human_cover=float(cover)))
        strips.append(np.concatenate([norm[:, a:b] for a, b in spans], axis=1))
        sylls.append([norm[:, a:b] for a, b in spans])
        encs.append(np.concatenate([feat6[a:b] for a, b in spans]).mean(0))

n_songs = len({r["song"] for r in rows})
N = len(rows)
Lcat = max(x.shape[1] for x in strips)
Lsyl = max(x.shape[1] for ss in sylls for x in ss)
print(f"songs {n_songs}/{len(songs)}  strips {N}  units {n_units_total}  max concat {Lcat} fr  max syllable {Lsyl} fr", flush=True)

feats = {
    "concat_pad": np.stack([pad_to(x, Lcat).ravel() for x in strips]),
    "concat_warp": np.stack([warp(x, WARP_W).ravel() for x in strips]),
    "mean_syll": np.stack([np.mean([pad_to(x, Lsyl) for x in ss], axis=0).ravel() for ss in sylls]),
    "encoder_mean": np.stack(encs),
}
TITLES = {
    "concat_pad": f"concatenated + zero-padded to {Lcat} frames (as asked)",
    "concat_warp": f"concatenated + time-warped to {WARP_W} frames",
    "mean_syll": f"mean syllable, each zero-padded to {Lsyl} frames",
    "encoder_mean": "reference: mean SongMAE layer-6 embedding",
}

hum = np.array([r["human"] for r in rows])
let = np.array([r["label"] for r in rows])
song = np.array([r["song"] for r in rows])
ok = hum >= 0
k_human = len(set(hum[ok].tolist()))


def cross_song_1nn(Z):
    """For each strip: does its nearest strip from a *different* song share its human type?"""
    D = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    D[song[:, None] == song[None, :]] = np.inf
    nn = D.argmin(1)
    return float((hum[nn][ok] == hum[ok]).mean())


results, embs, clusters = {}, {}, {}
for name, X in feats.items():
    pca = PCA(32, random_state=0).fit(X)
    Z = pca.transform(X)
    emb = umap.UMAP(n_neighbors=15, min_dist=0.15, random_state=0).fit_transform(Z)
    cl = AgglomerativeClustering(n_clusters=k_human, linkage="ward").fit_predict(Z)
    results[name] = dict(
        dims=int(X.shape[1]),
        pca_var=float(pca.explained_variance_ratio_.sum()),
        silhouette_human=float(silhouette_score(Z[ok], hum[ok])),
        silhouette_letter=float(silhouette_score(Z, let)),
        cross_song_1nn=cross_song_1nn(Z),
        ward_nmi=float(normalized_mutual_info_score(hum[ok], cl[ok])),
        ward_ari=float(adjusted_rand_score(hum[ok], cl[ok])),
    )
    embs[name], clusters[name] = emb, cl
    print(name, json.dumps(results[name]), flush=True)

# chance level for the 1-NN number: a random other-song strip sharing the human type
p = np.array(list(Counter(hum[ok].tolist()).values())) / ok.sum()
chance = float((p ** 2).sum())
summary = dict(n_songs=n_songs, n_songs_total=len(songs), n_strips=N, n_units=n_units_total, k_human=k_human,
               n_strips_scored=int(ok.sum()), chance_1nn=chance, max_concat_frames=int(Lcat),
               max_syllable_frames=int(Lsyl), letters_per_song=float(N / n_songs),
               mean_human_purity=float(np.mean([r["human_purity"] for r in rows if r["human"] >= 0])),
               per_song_median={k: float(np.nanmedian([v[k] for v in per_song.values()]))
                                for k in ("n_letters", "n_human_types", "voiced_iou", "nmi", "ari")},
               variants=results)
(OUT / "strip_umap_summary.json").write_text(json.dumps(summary, indent=1))
(OUT / "strip_metadata.json").write_text(json.dumps(rows, indent=1))
(OUT / "per_song_scores.json").write_text(json.dumps(per_song, indent=1))
print("per-song medians", json.dumps(summary["per_song_median"]), flush=True)
np.savez(OUT / "strip_umap_embeddings.npz", song=song, label=let, human=hum,
         **{f"umap_{k}": v for k, v in embs.items()}, **{f"ward_{k}": v for k, v in clusters.items()})

# ---------------- figures ----------------
htypes = sorted(set(hum[ok].tolist()))
letters = sorted(set(let.tolist()), key=lambda c: (len(c), c))
hcol = {h: plt.cm.tab20(i % 20) for i, h in enumerate(htypes)}
lcol = {c: plt.cm.tab20(i % 20) for i, c in enumerate(letters)}


def scatter(ax, emb, keys, colors, order):
    for key in order:
        m = keys == key
        ax.scatter(emb[m, 0], emb[m, 1], s=22, alpha=0.85, color=colors[key], edgecolor="none", label=str(key))
    ax.set_xticks([]); ax.set_yticks([])


fig, axs = plt.subplots(2, len(feats), figsize=(6.6 * len(feats), 12))
for j, name in enumerate(feats):
    emb, r = embs[name], results[name]
    ax = axs[0, j]
    if (~ok).any():
        ax.scatter(emb[~ok, 0], emb[~ok, 1], s=16, color="0.8", edgecolor="none", label="no human label")
    scatter(ax, emb, np.where(ok, hum, -99), hcol, htypes)
    ax.set_title(f"{TITLES[name]}\nhuman type: cross-song 1-NN {r['cross_song_1nn']:.2f}, "
                 f"Ward NMI {r['ward_nmi']:.2f}, silhouette {r['silhouette_human']:.2f}", fontsize=10)
    ax = axs[1, j]
    scatter(ax, emb, let, lcol, letters)
    ax.set_title(f"same points, DeepSeek song-local letter (silhouette {r['silhouette_letter']:.2f})", fontsize=10)
axs[0, -1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8, frameon=False, title="human type")
axs[1, -1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8, frameon=False, title="local letter", ncol=2)
fig.suptitle(f"Bengalese finch bird10: {N} song x letter strips from {n_songs} songs ({n_units_total} DeepSeek units), "
             f"features -> PCA-32 -> UMAP", fontsize=13)
fig.tight_layout()
fig.savefig(OUT / "strip_umap.png", dpi=120, bbox_inches="tight")
plt.close(fig)

# example strips: three songs, literal recipe
ex = list(dict.fromkeys(song.tolist()))[:3]
fig, axs = plt.subplots(len(ex), 1, figsize=(16, 3.4 * len(ex)))
for ax, s in zip(np.atleast_1d(axs), ex):
    idx = [i for i in range(N) if song[i] == s]
    width = max(strips[i].shape[1] for i in idx)
    tiles = []
    for i in idx:
        tile = pad_to(strips[i], width).copy()
        tile[:, strips[i].shape[1]:] = np.nan
        tiles.append(tile)
    cmap = plt.cm.magma.copy(); cmap.set_bad("0.2")
    ax.imshow(np.concatenate(tiles[::-1], axis=0), origin="lower", aspect="auto", cmap=cmap,
              extent=[0, width * MS / 1000, 0, len(idx)], vmin=0, vmax=1)
    ax.set_yticks(np.arange(len(idx)) + 0.5)
    ax.set_yticklabels([f"{let[i]}  (human {hum[i] if hum[i] >= 0 else '-'}, x{rows[i]['n_units']})" for i in idx][::-1], fontsize=8)
    ax.set_xlabel("time in concatenated strip (s); grey = zero padding")
    ax.set_title(f"{s}: one row per DeepSeek letter", fontsize=10, loc="left")
fig.tight_layout()
fig.savefig(OUT / "strip_examples.png", dpi=110, bbox_inches="tight")
plt.close(fig)
print("chance 1-NN", round(chance, 3), "| saved to", OUT, flush=True)
