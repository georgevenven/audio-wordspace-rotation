"""Stronger no-LLM baseline within one recording: the classic pipeline of amplitude segmentation followed
by clustering of segment embeddings, against DeepSeek on the same windows.

Segmentation: per-frame loudness (mean of the z-scored log-mel), smoothed over 25 ms, thresholded with Otsu's
method (no labels used); segments shorter than 20 ms dropped, gaps shorter than 10 ms closed.
Clustering: Ward on the mean SongMAE layer-6 feature of each segment, K = true number of types, or K chosen by
silhouette. Scores are frame NMI / ARI against human types on frames that are human-labelled and labelled
by both methods, plus each method's overlap (IoU) with the human-labelled frames.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi, silhouette_score
from skimage.filters import threshold_otsu
from vocab import CORPUS, RAW1, T, parse_units

HERE = Path(__file__).resolve().parent
BASE = HERE / "multi"


def segments(spec):
    z = (spec - spec.mean()) / spec.std()
    lev = np.convolve(z.mean(0), np.ones(5) / 5, mode="same")
    on = lev > threshold_otsu(lev)
    runs, i = [], 0
    while i < T:
        j = i
        while j < T and on[j] == on[i]:
            j += 1
        runs.append([i, j, bool(on[i])])
        i = j
    for r in runs[1:-1]:                      # close gaps shorter than 10 ms
        if not r[2] and r[1] - r[0] < 2:
            r[2] = True
    out = []
    for a, b, v in runs:
        if v and out and out[-1][1] == a:
            out[-1][1] = b
        elif v:
            out.append([a, b])
    return [(a, b) for a, b in out if b - a >= 4]


def cluster(x, k):
    return AgglomerativeClustering(n_clusters=max(1, min(k, len(x))), linkage="ward").fit_predict(x)


wins = [("bf", d / "arrays.npz", RAW1 / f"{d.name}.txt") for d in sorted(CORPUS.iterdir()) if d.is_dir()]
wins += [(d.parent.parent.parent.name, d.parent / "arrays.npz", d.parent / "raw.txt") for d in sorted(BASE.glob("*/*/*/spans.json"))]
rows = {}
for sp, ap, rp in wins:
    units = parse_units(rp)
    if not units:
        continue
    arr = np.load(ap)
    annot, feat = arr["annot"], arr["feat6"].astype(np.float32)
    if feat.shape[0] < T or (annot >= 0).sum() < 50 or len(set(annot[annot >= 0].tolist())) < 2:
        continue
    llm = np.full(T, -1)
    labs = sorted({l for _, _, l in units})
    for a, b, l in units:
        llm[a:b] = labs.index(l)
    segs = segments(arr["spec"].astype(np.float32))
    if len(segs) < 3:
        continue
    x = np.stack([feat[a:b].mean(0) for a, b in segs])
    x = x - x.mean(0)
    voiced = annot >= 0
    k_true = len(set(annot[voiced].tolist()))
    cands = {k: cluster(x, k) for k in range(2, min(13, len(segs)))}
    k_sil = max(cands, key=lambda k: silhouette_score(x, cands[k], metric="cosine")) if cands else 1
    base = {}
    for name, lab in (("true", cluster(x, k_true)), ("sil", cands.get(k_sil, np.zeros(len(segs), int)))):
        g = np.full(T, -1)
        for (a, b), l in zip(segs, lab):
            g[a:b] = l
        base[name] = g
    seg_mask = base["true"] >= 0
    both = voiced & (llm >= 0) & seg_mask
    if both.sum() < 30:
        continue
    h = annot[both]
    iou = lambda m: (voiced & m).sum() / (voiced | m).sum()
    rows.setdefault(sp, []).append([
        nmi(h, llm[both]), ari(h, llm[both]),
        nmi(h, base["true"][both]), ari(h, base["true"][both]),
        nmi(h, base["sil"][both]), ari(h, base["sil"][both]),
        iou(llm >= 0), iou(seg_mask), len(units), len(segs), len(labs), k_true, k_sil,
        nmi(annot[voiced], llm[voiced]), nmi(annot[voiced], base["true"][voiced]), nmi(annot[voiced], base["sil"][voiced])])

out = {}
print(f"{'':7s} {'n':>4s} | {'DeepSeek':>11s} | {'segments+Ward, true K':>21s} | {'segments+Ward, silhouette K':>27s} | IoU LLM / segments | units LLM / segments | types LLM / true / silhouette")
for sp, r in rows.items():
    r = np.array(r)
    m = r.mean(0)
    print(f"{sp:7s} {len(r):4d} | {m[0]:.3f}/{m[1]:.3f} | {m[2]:.3f}/{m[3]:.3f}{'':10s} | {m[4]:.3f}/{m[5]:.3f}{'':16s} | {m[6]:.2f} / {m[7]:.2f}{'':7s} | {m[8]:.1f} / {m[9]:.1f}{'':8s} | {m[10]:.1f} / {m[11]:.1f} / {m[12]:.1f}")
    print(f"{'':7s} NMI over all human-labelled frames (unlabelled = one extra class): DeepSeek {m[13]:.3f} | segments true K {m[14]:.3f} | segments silhouette K {m[15]:.3f}")
    print(f"{'':7s} DeepSeek NMI higher than segments+Ward(true K) in {(r[:, 0] > r[:, 2]).mean():.2f} of windows; than silhouette K in {(r[:, 0] > r[:, 4]).mean():.2f}")
    out[sp] = dict(n=len(r), deepseek=[m[0], m[1]], seg_true=[m[2], m[3]], seg_sil=[m[4], m[5]], iou_llm=m[6], iou_seg=m[7],
                   nmi_all=[m[13], m[14], m[15]], win_true=float((r[:, 0] > r[:, 2]).mean()), win_sil=float((r[:, 0] > r[:, 4]).mean()))
(HERE / "out" / "single_song_baselines2.json").write_text(json.dumps(out, indent=1))
