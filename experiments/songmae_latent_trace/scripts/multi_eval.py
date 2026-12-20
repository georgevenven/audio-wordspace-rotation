"""Per-bird evaluation: stage-1 letters, clustering, and one-song vocabulary + nearest prototype."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import normalized_mutual_info_score as nmi

from vocab import CORPUS, RAW1, T, parse_units, unit_frames

BASE, OUT = HERE / "multi", HERE / "out"


def birds():
    """species -> bird -> list of (name, arrays path, raw path)."""
    out = {"bf": {}, "canary": {}}
    out["bf"]["bird10"] = [(d.name, d / "arrays.npz", RAW1 / f"{d.name}.txt") for d in sorted(CORPUS.iterdir()) if d.is_dir()]
    for d in sorted(BASE.glob("*/*/*/spans.json")):
        w = d.parent
        out.setdefault(w.parent.parent.name, {}).setdefault(w.parent.name, []).append((w.name, w / "arrays.npz", w / "raw.txt"))
    return out


def score(h, p):
    m = (p != "") & (h >= 0)
    return float(nmi(h[m], p[m].astype(str))), float(ari(h[m], p[m].astype(str)))


def frames(units, name_fn):
    lab = np.full(T, "", dtype=object)
    for a, b, l in units:
        lab[a:b] = name_fn(a, b, l)
    return lab


def eval_bird(items):
    data = []
    for name, arr_path, raw_path in items:
        units = parse_units(raw_path)
        if not units:
            continue
        arr = np.load(arr_path)
        annot = arr["annot"]
        if (annot >= 0).sum() < 20:
            continue
        data.append(dict(name=name, units=units, feat=arr["feat6"].astype(np.float32), annot=annot))
    if len(data) < 4:
        return None
    # vocabulary song: the most finely segmented one (no human labels involved)
    seed = max(data, key=lambda d: (len({u[2] for u in d["units"]}), len(d["units"])))
    held = [d for d in data if d is not seed]
    mu = seed["feat"].mean(0)
    fs = unit_frames(seed["feat"], mu)
    by = {}
    for a, b, l in seed["units"]:
        by.setdefault(l, []).append(fs[a:b])
    vl = sorted(by)
    protos = np.stack([np.concatenate(by[l]).mean(0) for l in vl])

    H = np.concatenate([d["annot"] for d in held])
    k_h = len(set(H[H >= 0].tolist()))
    # stage-1 letters as-is, pooled
    local = np.concatenate([frames(d["units"], lambda a, b, l: l) for d in held])
    # Ward on per-letter mean embeddings, K = number of human types
    keys, X = [], []
    for i, d in enumerate(held):
        g = {}
        for a, b, l in d["units"]:
            g.setdefault(l, []).append(d["feat"][a:b])
        for l, v in g.items():
            keys.append((i, l)); X.append(np.concatenate(v).mean(0))
    X = np.stack(X)
    k = min(k_h, len(X) - 1)
    cl = AgglomerativeClustering(n_clusters=max(k, 2), linkage="ward").fit_predict(
        PCA(min(32, X.shape[0] - 1), random_state=0).fit_transform(X))
    wmap = {key: f"w{c}" for key, c in zip(keys, cl)}
    ward = np.concatenate([frames(d["units"], lambda a, b, l, i=i: wmap[i, l]) for i, d in enumerate(held)])
    # every stage-1 unit named by its nearest vocabulary prototype
    near_per, local_per = [], []
    near = []
    for d in held:
        fn = unit_frames(d["feat"], mu)
        n = frames(d["units"], lambda a, b, l: vl[int(np.argmax(fn[a:b].mean(0) @ protos.T))])
        near.append(n)
        near_per.append(score(d["annot"], n))
        local_per.append(score(d["annot"], frames(d["units"], lambda a, b, l: l)))
    near = np.concatenate(near)
    seed_types = {int(t) for t, c in Counter(seed["annot"][seed["annot"] >= 0].tolist()).items() if c >= 4}
    covered = float(np.isin(H[H >= 0], list(seed_types)).mean())
    pred_any = local != ""
    iou = float(((pred_any) & (H >= 0)).sum() / ((pred_any) | (H >= 0)).sum())
    return dict(
        n_windows=len(data), seed=seed["name"], vocab_size=len(vl), human_types=k_h, vocab_coverage=covered, voiced_iou=iou,
        pooled=dict(local=score(H, local), ward=score(H, ward), nearest=score(H, near)),
        per_song_median=dict(stage1=np.nanmedian(np.array(local_per), axis=0).tolist(),
                             nearest=np.nanmedian(np.array(near_per), axis=0).tolist()),
    )


res = {}
print(f"{'':20s} {'win':>3s} {'types':>5s} {'vocab':>5s} {'cover':>5s} {'IoU':>5s} | {'pooled NMI':^23s} | {'pooled ARI':^23s} | {'per-song NMI':^13s}")
print(f"{'':20s} {'':>3s} {'':>5s} {'':>5s} {'':>5s} {'':>5s} | {'as-is':>7s} {'Ward':>7s} {'vocab':>7s} | {'as-is':>7s} {'Ward':>7s} {'vocab':>7s} | {'stg1':>6s} {'vocab':>6s}")
for species, bb in birds().items():
    rows = []
    for bird, items in sorted(bb.items(), key=lambda kv: (len(kv[0]), kv[0])):
        r = eval_bird(items)
        if r is None:
            continue
        res.setdefault(species, {})[bird] = r
        p, ps = r["pooled"], r["per_song_median"]
        rows.append([p["local"][0], p["ward"][0], p["nearest"][0], p["local"][1], p["ward"][1], p["nearest"][1],
                     ps["stage1"][0], ps["nearest"][0], r["vocab_coverage"], r["voiced_iou"]])
        print(f"{species + ' ' + bird:20s} {r['n_windows']:3d} {r['human_types']:5d} {r['vocab_size']:5d} {r['vocab_coverage']:5.2f} {r['voiced_iou']:5.2f} | "
              f"{p['local'][0]:7.2f} {p['ward'][0]:7.2f} {p['nearest'][0]:7.2f} | {p['local'][1]:7.2f} {p['ward'][1]:7.2f} {p['nearest'][1]:7.2f} | "
              f"{ps['stage1'][0]:6.2f} {ps['nearest'][0]:6.2f}")
    if rows:
        m = np.mean(rows, axis=0)
        res[species]["_mean"] = dict(zip(["nmi_local", "nmi_ward", "nmi_nearest", "ari_local", "ari_ward", "ari_nearest",
                                          "per_song_nmi_stage1", "per_song_nmi_nearest", "vocab_coverage", "voiced_iou"], m.tolist()))
        print(f"{species + ' MEAN over birds':20s} {'':3s} {'':5s} {'':5s} {m[8]:5.2f} {m[9]:5.2f} | {m[0]:7.2f} {m[1]:7.2f} {m[2]:7.2f} | "
              f"{m[3]:7.2f} {m[4]:7.2f} {m[5]:7.2f} | {m[6]:6.2f} {m[7]:6.2f}\n")
(OUT / "multi_eval.json").write_text(json.dumps(res, indent=1))

# figure: pooled NMI per bird, three methods
labels, vals, cov = [], [], []
for species in res:
    for bird, r in res[species].items():
        if bird == "_mean":
            continue
        labels.append(f"{species}\n{bird.replace('_annot', '')}")
        vals.append([r["pooled"]["local"][0], r["pooled"]["ward"][0], r["pooled"]["nearest"][0]])
        cov.append(r["vocab_coverage"])
if labels:
    vals = np.array(vals); x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(9, 0.95 * len(labels)), 4.6))
    for j, (name, color) in enumerate([("stage-1 letters as-is", "0.72"), ("Ward clustering (K given)", "#7fa8d1"),
                                       ("one-song vocabulary + nearest prototype", "#1f4e8c")]):
        ax.bar(x + (j - 1) * 0.27, vals[:, j], 0.27, label=name, color=color)
    ax.plot(x, cov, "k_", ms=14, mew=1.5, label="share of frames whose type is in the vocabulary song")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8); ax.set_ylim(0, 1); ax.set_ylabel("pooled frame NMI vs human types")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    fig.tight_layout(); fig.savefig(OUT / "multi_eval.png", dpi=130); plt.close(fig)
print("saved multi_eval.json, multi_eval.png")
