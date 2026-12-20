"""Ideas from Touati, Rapin & Ollivier (2023), 'Does zero-shot RL exist?', applied to cross-song label matching.

Mapping used here:
  state s            one 5 ms frame of song
  B(s)               frame features with E[B B^T] = I  (whitened encoder features; FB's orthonormalised backward map)
  task / reward r    one song-letter: r(s) = 1 on that letter's frames, 0 elsewhere
  task embedding     z_r = E[r(s) B(s)]  (FB)  ==  Cov^-1 E[phi r]  (successor-feature regression)
  transfer           z_a . z_b = how strongly letter a's readout fires on letter b's frames
  Lap features       slowest directions of the frame features (their Laplacian-eigenfunction baseline, linear version)
  successor features psi(s_t) = (1-g) sum_k g^k B(s_t+k): what follows / precedes a unit, g = 0.98 as in the paper
All fits are per bird on unlabeled frames. The matching rule itself is unchanged.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi
from vocab import CORPUS, RAW1, T, parse_units
BASE = Path(__file__).resolve().parent / "multi"
G = 0.98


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


def whiten(X, d):
    mu = X.mean(0); Xc = X - mu
    C = (Xc.T @ Xc) / len(Xc)
    w, V = np.linalg.eigh(C); idx = np.argsort(w)[::-1][:d]
    return mu, V[:, idx] / np.sqrt(w[idx] + 1e-8)


def successor(B, g):
    f = np.zeros_like(B); b = np.zeros_like(B)
    for t in range(len(B) - 2, -1, -1): f[t] = g * (B[t + 1] + f[t + 1])
    for t in range(1, len(B)): b[t] = g * (B[t - 1] + b[t - 1])
    return (1 - g) * f, (1 - g) * b


def unit_vectors(data, variant):
    X = np.concatenate([d["feat"] for d in data])
    if variant == "baseline":                       # centred, L2-normalised frames (what the matching used so far)
        mu = X.mean(0)
        for d in data:
            f = d["feat"] - mu; f /= np.linalg.norm(f, axis=1, keepdims=True)
            d["U"] = np.stack([f[a:b].mean(0) for a, b, _ in d["units"]])
        return
    kind, dim = variant.split(":")[0], int(variant.split(":")[1])
    if kind in ("fb", "sf"):
        mu, W = whiten(X, dim)
    elif kind == "lap":                             # slow features: whiten to 128, keep the dim slowest directions
        mu, W0 = whiten(X, 128)
        D = np.concatenate([np.diff((d["feat"] - mu) @ W0, axis=0) for d in data])
        w, V = np.linalg.eigh(D.T @ D / len(D))
        W = W0 @ V[:, np.argsort(w)[:dim]]
    for d in data:
        B = (d["feat"] - mu) @ W
        U = np.stack([B[a:b].mean(0) for a, b, _ in d["units"]])      # z = E[r B] for the unit's indicator
        if kind == "sf":                                              # add what follows the unit and what precedes it
            f, bk = successor(B, G)
            n = lambda M: M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-8)
            U = np.concatenate([n(U), n(np.stack([f[min(b, T) - 1] for a, b, _ in d["units"]])),
                                n(np.stack([bk[a] for a, b, _ in d["units"]]))], axis=1)
        d["U"] = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-8)


def consensus(data):
    nodes, V = [], []
    for i, d in enumerate(data):
        L = [l for _, _, l in d["units"]]
        for lab in sorted(set(L)):
            v = d["U"][[k for k, l in enumerate(L) if l == lab]].mean(0)
            nodes.append(i); V.append(v / (np.linalg.norm(v) + 1e-8))
    nodes, V = np.array(nodes), np.stack(V); S = V @ V.T
    edges = []
    for i in range(len(data)):
        for j in range(i + 1, len(data)):
            a, b = np.flatnonzero(nodes == i), np.flatnonzero(nodes == j)
            sub = S[np.ix_(a, b)]
            for r, c in enumerate(sub.argmax(1)):
                if sub[:, c].argmax() == r: edges.append((sub[r, c], a[r], b[c]))
    comp = list(range(len(nodes))); songs = [{int(s)} for s in nodes]
    def find(x):
        while comp[x] != x: comp[x] = comp[comp[x]]; x = comp[x]
        return x
    for s, x, y in sorted(edges, reverse=True):
        rx, ry = find(x), find(y)
        if rx != ry and not (songs[rx] & songs[ry]): comp[ry] = rx; songs[rx] |= songs[ry]
    roots = np.array([find(x) for x in range(len(nodes))])
    keep = [r for r in np.unique(roots) if len(songs[r]) >= 2]
    P = np.stack([V[roots == r].mean(0) for r in keep])
    return P / np.linalg.norm(P, axis=1, keepdims=True)


def refine(data, P, iters=3):
    U = np.concatenate([d["U"] for d in data])
    for _ in range(iters):
        a = np.argmax(U @ P.T, axis=1)
        P = np.stack([U[a == k].mean(0) for k in range(len(P)) if (a == k).any()])
        P /= np.linalg.norm(P, axis=1, keepdims=True)
    return P


def pooled(data, P):
    H, Pd = [], []
    for d in data:
        lab = np.full(T, -1)
        for (x, y, _), k in zip(d["units"], np.argmax(d["U"] @ P.T, axis=1)): lab[x:y] = k
        H.append(d["annot"]); Pd.append(lab)
    H, Pd = np.concatenate(H), np.concatenate(Pd); m = (H >= 0) & (Pd >= 0)
    return nmi(H[m], Pd[m]), ari(H[m], Pd[m]), len(set(Pd[m].tolist()))


VARIANTS = ["baseline", "fb:16", "fb:50", "fb:128", "lap:16", "lap:50", "sf:50"]
birds = load_birds()
table = {}
for bird, data in birds.items():
    for v in VARIANTS:
        unit_vectors(data, v)
        P = consensus(data)
        table[bird, v] = (pooled(data, P), pooled(data, refine(data, P)))
print(f"{'':18s}" + "".join(f"{v:>22s}" for v in VARIANTS))
for bird in birds:
    print(f"{bird:18s}" + "".join(f"   {table[bird, v][0][0]:.2f}/{table[bird, v][0][1]:.2f} K{table[bird, v][0][2]:<3d}    " for v in VARIANTS))
for sp in ("bf", "zf", "canary"):
    bs = [b for b in birds if b.startswith(sp + "/")]
    print(f"\n{sp} mean over {len(bs)} birds   NMI/ARI matched | matched + refine")
    for v in VARIANTS:
        m = np.mean([table[b, v][0][:2] for b in bs], axis=0); r = np.mean([table[b, v][1][:2] for b in bs], axis=0)
        k = np.mean([table[b, v][0][2] for b in bs])
        print(f"  {v:10s} {m[0]:.3f}/{m[1]:.3f} | {r[0]:.3f}/{r[1]:.3f} | mean types {k:.1f}")
