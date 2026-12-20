"""Hybrid: classic loudness segmentation, then the LLM instead of a clustering algorithm.

The LLM gets the segments (found by an Otsu threshold on loudness, no labels) and the segment-by-segment
encoder similarity matrix, and only has to say which segments are the same type. This isolates the question
"is the LLM a better clusterer of a similarity matrix than Ward, when nobody gives the number of types?".

  build          every third labelled birdsong window (all species) -> seg_llm/<window>/spans.json + prompt
  label [n]      LLM calls
  eval           LLM vs Ward (silhouette K, true K) on the same segments and frames
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tasks_common import RAW, TAIL, label_dirs, parse_units_s, write_window
from multi import SPECIES

MULTI, BASE = HERE / "multi", HERE / "seg_llm"
T, MS = 1000, 5.0

PROMPT = """You are annotating {name} song. The 5-second recording has already been cut into {n} sound segments by a loudness threshold. Decide which segments are the same syllable type.

One input is attached: spans.json. There is NO audio or image input. "code_spans" lists the segments in time order with start_s/end_s (seconds), "code" (just the segment number), mean_level (z-scored loudness) and peak_mel_bin (0-127, higher = higher pitch). "span_similarity" is a {n}x{n} matrix: row i / column j = mean cosine similarity between segment i and segment j in the feature space of a frozen bird-song audio encoder (same order as code_spans). Repeats of the same syllable type have high similarity, close to the values on the diagonal; different types are near zero or negative.

Task:
- Give every segment a single-letter type label (A, B, C, ...): the same letter for segments that are the same syllable type, different letters for different types. Use as few distinct letters as the evidence supports. {prior}
- Use the similarity matrix first, then duration and pitch, then the order of segments (the song repeats a stereotyped sequence).
- If two neighbouring segments are clearly pieces of one syllable split by a short dip, you may output them as one unit. Segments that look like noise rather than song may be left out. Otherwise output one unit per segment, with the segment's own start_s and end_s.
""" + TAIL


def segments(spec):
    from skimage.filters import threshold_otsu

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
    for r in runs[1:-1]:
        if not r[2] and r[1] - r[0] < 2:
            r[2] = True
    out = []
    for a, b, v in runs:
        if v and out and out[-1][1] == a:
            out[-1][1] = b
        elif v:
            out.append([a, b])
    return [(a, b) for a, b in out if b - a >= 4]


def cmd_build():
    from songmae_lab.ssm import similarity_matrix

    all_w = sorted(d.parent for d in MULTI.glob("*/*/*/spans.json"))
    n = 0
    for d in all_w[::3]:
        arr = np.load(d / "arrays.npz")
        feat, spec, annot = arr["feat6"].astype(np.float32), arr["spec"].astype(np.float32), arr["annot"]
        if feat.shape[0] < T or (annot >= 0).sum() < 50 or len(set(annot[annot >= 0].tolist())) < 2:
            continue
        segs = segments(spec)
        if len(segs) < 4:
            continue
        s6 = similarity_matrix(feat)
        z = (spec - spec.mean()) / spec.std()
        rows = [{"start_s": round(a * MS / 1000, 3), "end_s": round(b * MS / 1000, 3), "code": f"s{i}",
                 "mean_level": round(float(z[:, a:b].mean()), 2), "peak_mel_bin": int(z[:, a:b].mean(1).argmax())} for i, (a, b) in enumerate(segs)]
        mat = np.array([[s6[a:b, a2:b2].mean() for a2, b2 in segs] for a, b in segs])
        sp = d.relative_to(MULTI).parts[0]
        cfg = SPECIES[sp]
        payload = {"song": f"{cfg['name']}, 5.0 s window, segments from a loudness threshold", "code_spans": rows,
                   "span_similarity": np.round(mat.astype(float), 2).tolist()}
        write_window(BASE / "__".join(d.relative_to(MULTI).parts), payload,
                     PROMPT.replace("{name}", cfg["name"]).replace("{n}", str(len(segs))).replace("{prior}", cfg["prior"]),
                     segs=np.array(segs), annot=annot, seg_feat=np.stack([feat[a:b].mean(0) for a, b in segs]).astype(np.float32))
        n += 1
    print("BUILD_DONE", n, "windows")


def dirs():
    return sorted(p.parent for p in BASE.glob("*/spans.json"))


def cmd_eval():
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi, silhouette_score
    from vocab import parse_units

    rows = {}
    for d in dirs():
        units = parse_units_s(d / RAW)
        if not units:
            continue
        arr = np.load(d / "arrays.npz")
        segs, annot, x = arr["segs"], arr["annot"], arr["seg_feat"]
        x = x - x.mean(0)
        llm = np.full(T, -1)
        names = sorted({l for _, _, l in units})
        for a, b, l in units:
            llm[max(0, int(round(a * 1000 / MS))):min(T, int(round(b * 1000 / MS)))] = names.index(l)
        voiced = annot >= 0
        k_true = len(set(annot[voiced].tolist()))
        ward = lambda k: AgglomerativeClustering(n_clusters=max(1, min(k, len(x))), linkage="ward").fit_predict(x)
        cands = {k: ward(k) for k in range(2, min(13, len(segs)))}
        k_sil = max(cands, key=lambda k: silhouette_score(x, cands[k], metric="cosine"))
        grid = {}
        for key, lab in (("true", ward(k_true)), ("sil", cands[k_sil])):
            g = np.full(T, -1)
            for (a, b), l in zip(segs, lab):
                g[a:b] = l
            grid[key] = g
        both = voiced & (llm >= 0) & (grid["true"] >= 0)
        if both.sum() < 30:
            continue
        h = annot[both]
        row = [nmi(h, llm[both]), ari(h, llm[both]), nmi(h, grid["sil"][both]), ari(h, grid["sil"][both]),
               nmi(h, grid["true"][both]), ari(h, grid["true"][both]), len(names), k_sil, k_true, len(segs), len(units)]
        # the earlier stage-1 answer for the same window (LLM did its own segmentation from k-means codes)
        u1 = parse_units(MULTI.joinpath(*d.name.split("__")) / "raw.txt")
        if u1:
            s1 = np.full(T, -1)
            n1 = sorted({l for _, _, l in u1})
            for a, b, l in u1:
                s1[a:b] = n1.index(l)
            b1 = voiced & (s1 >= 0)
            row += [nmi(annot[b1], s1[b1]), ari(annot[b1], s1[b1])]
        else:
            row += [np.nan, np.nan]
        rows.setdefault(d.name.split("__")[0], []).append(row)
    out = {}
    print(f"answers: {RAW}")
    print(f"{'':7s} {'n':>3s} | {'LLM on segments':>15s} | {'Ward silhouette K':>17s} | {'Ward true K':>11s} | types LLM / silhouette / true | LLM > Ward sil (NMI, ARI) | stage-1 LLM (own segmentation)")
    for sp, r in list(rows.items()) + [("all", [x for v in rows.values() for x in v])]:
        r = np.array(r)
        m = np.nanmean(r, 0)
        print(f"{sp:7s} {len(r):3d} | {m[0]:.3f}/{m[1]:.3f}{'':4s} | {m[2]:.3f}/{m[3]:.3f}{'':6s} | {m[4]:.3f}/{m[5]:.3f} | {m[6]:.1f} / {m[7]:.1f} / {m[8]:.1f}{'':14s} | "
              f"{(r[:, 0] > r[:, 2]).mean():.2f}, {(r[:, 1] > r[:, 3]).mean():.2f}{'':15s} | {m[11]:.3f}/{m[12]:.3f}")
        out[sp] = dict(n=len(r), llm=[m[0], m[1]], ward_sil=[m[2], m[3]], ward_true=[m[4], m[5]], types=[m[6], m[7], m[8]],
                       llm_beats_sil_nmi=float((r[:, 0] > r[:, 2]).mean()), llm_beats_sil_ari=float((r[:, 1] > r[:, 3]).mean()), stage1=[m[11], m[12]])
    (HERE / "out" / f"seg_llm_{RAW[:-4]}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        cmd_build()
    elif sys.argv[1] == "label":
        label_dirs(dirs(), int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    else:
        cmd_eval()
