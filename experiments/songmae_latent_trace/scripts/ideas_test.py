"""Free (no LLM call) tests of label-scheme ideas on songs already annotated by stage 1."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi
from vocab import CORPUS, RAW1, T, parse_units, unit_frames
BASE = Path(__file__).resolve().parent / "multi"

def load_birds():
    out = {"bf/bird10": [(d / "arrays.npz", RAW1 / f"{d.name}.txt") for d in sorted(CORPUS.iterdir()) if d.is_dir()]}
    for d in sorted(BASE.glob("*/*/*/spans.json")):
        w = d.parent; out.setdefault(f"{w.parent.parent.name}/{w.parent.name}", []).append((w / "arrays.npz", w / "raw.txt"))
    res = {}
    for b, items in out.items():
        data = []
        for ap, rp in items:
            u = parse_units(rp)
            if not u: continue
            arr = np.load(ap)
            if (arr["annot"] >= 0).sum() < 20: continue
            data.append(dict(units=u, feat=arr["feat6"].astype(np.float32), annot=arr["annot"]))
        if len(data) >= 8: res[b] = data
    return res

def prep(data):
    mu = np.concatenate([d["feat"] for d in data]).mean(0)   # label-free global centring
    for d in data:
        fn = unit_frames(d["feat"], mu)
        d["U"] = np.stack([fn[a:b].mean(0) for a, b, _ in d["units"]])      # one vector per unit
        d["L"] = [l for _, _, l in d["units"]]

def protos_from(d):
    labs = sorted(set(d["L"]))
    return np.stack([d["U"][[i for i, l in enumerate(d["L"]) if l == lab]].mean(0) for lab in labs])

def assign(data, P):
    return [np.argmax(d["U"] @ P.T, axis=1) for d in data]

def refine(data, P, iters=3):
    for _ in range(iters):
        A = assign(data, P); U = np.concatenate([d["U"] for d in data]); a = np.concatenate(A)
        P = np.stack([U[a == k].mean(0) for k in range(len(P)) if (a == k).any()])
    return P

def pooled(data, A, skip=()):
    H, Pd = [], []
    for i, (d, a) in enumerate(zip(data, A)):
        if i in skip: continue
        lab = np.full(T, -1)
        for (x, y, _), k in zip(d["units"], a): lab[x:y] = k
        H.append(d["annot"]); Pd.append(lab)
    H, Pd = np.concatenate(H), np.concatenate(Pd); m = (H >= 0) & (Pd >= 0)
    return nmi(H[m], Pd[m]), ari(H[m], Pd[m]), len(set(Pd[m].tolist()))

rows = []
for bird, data in load_birds().items():
    prep(data)
    fine = max(range(len(data)), key=lambda i: (len(set(data[i]["L"])), len(data[i]["L"])))
    # medoid: the song whose letters best explain every other song's units
    expl = [np.mean([ (d["U"] @ protos_from(data[i]).T).max(1).mean() for j, d in enumerate(data) if j != i]) for i in range(len(data))]
    med = int(np.argmax(expl))
    every = [pooled(data, assign(data, protos_from(data[i])), skip={i})[:2] for i in range(len(data))]
    e = np.array(every)
    r = dict(bird=bird, n=len(data),
             finest=pooled(data, assign(data, protos_from(data[fine])), skip={fine}),
             finest_ref=pooled(data, assign(data, refine(data, protos_from(data[fine]))), skip={fine}),
             medoid=pooled(data, assign(data, protos_from(data[med])), skip={med}),
             medoid_ref=pooled(data, assign(data, refine(data, protos_from(data[med]))), skip={med}),
             seed_nmi=(e[:, 0].min(), np.median(e[:, 0]), e[:, 0].max()), seed_ari=(e[:, 1].min(), np.median(e[:, 1]), e[:, 1].max()))
    rows.append(r)
    f = lambda t: f"{t[0]:.2f}/{t[1]:.2f} K{t[2]:<2d}"
    print(f"{bird:16s} n={r['n']:2d} | finest {f(r['finest'])} | +refine {f(r['finest_ref'])} | medoid {f(r['medoid'])} | +refine {f(r['medoid_ref'])} | "
          f"any seed NMI min/med/max {r['seed_nmi'][0]:.2f}/{r['seed_nmi'][1]:.2f}/{r['seed_nmi'][2]:.2f}  ARI {r['seed_ari'][0]:.2f}/{r['seed_ari'][1]:.2f}/{r['seed_ari'][2]:.2f}")
for k in ("finest", "finest_ref", "medoid", "medoid_ref"):
    print(f"mean over birds {k:11s} NMI {np.mean([r[k][0] for r in rows]):.3f} ARI {np.mean([r[k][1] for r in rows]):.3f}")
