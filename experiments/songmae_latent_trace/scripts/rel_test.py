"""Relative representations (Moschella et al., ICLR 2023) applied to cross-song label matching.

A relative representation describes an item by its cosine similarity to a set of anchors instead of by its
absolute embedding.  Variants tested, all inside the unchanged matching rule:
  baseline       absolute encoder embedding (centred, normalised)
  rel-units      anchors = 300 random syllable units from the bird's own songs
  rel-letters    anchors = every song-letter of the bird (each anchor is one LLM-defined type instance)
  rel-own-song   each song is its own space: a letter is described by its similarity to the *same song's*
                 letters that belong to each already-matched type (anchors in correspondence across songs);
                 two letters are compared on the anchor types present in both of their songs
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi
from vocab import CORPUS, RAW1, T, parse_units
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


def norm(M):
    return M / (np.linalg.norm(M, axis=-1, keepdims=True) + 1e-8)


def absolute(data):
    mu = np.concatenate([d["feat"] for d in data]).mean(0)
    for d in data:
        f = norm(d["feat"] - mu)
        d["A"] = norm(np.stack([f[a:b].mean(0) for a, b, _ in d["units"]]))     # absolute unit vectors
        d["L"] = [l for _, _, l in d["units"]]


def letters(data, key):
    song, vec, mem = [], [], []
    for i, d in enumerate(data):
        for lab in sorted(set(d["L"])):
            idx = [k for k, l in enumerate(d["L"]) if l == lab]
            song.append(i); vec.append(d[key][idx].mean(0)); mem.append(idx)
    return np.array(song), norm(np.stack(vec)), mem


def match(song, S):
    """Mutual best matches between every pair of songs, strongest first, never joining two letters of a song."""
    edges = []
    for i in np.unique(song):
        for j in np.unique(song):
            if j <= i: continue
            a, b = np.flatnonzero(song == i), np.flatnonzero(song == j)
            sub = S[np.ix_(a, b)]
            for r, c in enumerate(sub.argmax(1)):
                if sub[:, c].argmax() == r and np.isfinite(sub[r, c]): edges.append((sub[r, c], a[r], b[c]))
    comp = list(range(len(song))); songs = [{int(s)} for s in song]
    def find(x):
        while comp[x] != x: comp[x] = comp[comp[x]]; x = comp[x]
        return x
    for s, x, y in sorted(edges, reverse=True):
        rx, ry = find(x), find(y)
        if rx != ry and not (songs[rx] & songs[ry]): comp[ry] = rx; songs[rx] |= songs[ry]
    roots = np.array([find(x) for x in range(len(song))])
    keep = [r for r in np.unique(roots) if (roots == r).sum() >= 2]
    return roots, keep


def score(data, key, song, vec, roots, keep, refine_iters=0):
    P = norm(np.stack([vec[roots == r].mean(0) for r in keep]))
    U = np.concatenate([d[key] for d in data])
    for _ in range(refine_iters):
        a = np.argmax(U @ P.T, axis=1)
        P = norm(np.stack([U[a == k].mean(0) for k in range(len(P)) if (a == k).any()]))
    H, Pd = [], []
    for d in data:
        lab = np.full(T, -1)
        for (x, y, _), k in zip(d["units"], np.argmax(d[key] @ P.T, axis=1)): lab[x:y] = k
        H.append(d["annot"]); Pd.append(lab)
    H, Pd = np.concatenate(H), np.concatenate(Pd); m = (H >= 0) & (Pd >= 0)
    return nmi(H[m], Pd[m]), ari(H[m], Pd[m]), len(set(Pd[m].tolist()))


def run(data):
    out = {}
    absolute(data)
    song, V, mem = letters(data, "A")
    roots0, keep0 = match(song, V @ V.T)
    out["baseline"] = (score(data, "A", song, V, roots0, keep0), score(data, "A", song, V, roots0, keep0, 3))
    # shared anchors: random units, or all song-letters
    allU = np.concatenate([d["A"] for d in data])
    rng = np.random.default_rng(0)
    for name, anchors in (("rel-units", allU[rng.choice(len(allU), min(300, len(allU)), replace=False)]), ("rel-letters", V)):
        for d in data: d["R"] = norm(d["A"] @ anchors.T)
        s2, V2, _ = letters(data, "R")
        r2, k2 = match(s2, V2 @ V2.T)
        out[name] = (score(data, "R", s2, V2, r2, k2), score(data, "R", s2, V2, r2, k2, 3))
    # per-song spaces: anchors = this song's own letters of each matched type
    n, K = len(song), len(keep0)
    R = np.full((n, K), np.nan)
    own = np.full(n, -1)
    for k, r in enumerate(keep0):
        own[roots0 == r] = k
    for i in np.unique(song):
        idx = np.flatnonzero(song == i)
        for a in idx:
            for b in idx:
                if own[b] >= 0 and b != a: R[a, own[b]] = V[a] @ V[b]
    S = np.full((n, n), -np.inf)
    for a in range(n):
        for b in range(n):
            if song[a] == song[b]: continue
            ok = np.isfinite(R[a]) & np.isfinite(R[b])
            if ok.sum() >= 3:
                x, y = R[a, ok] - R[a, ok].mean(), R[b, ok] - R[b, ok].mean()
                S[a, b] = x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-8)
    r3, k3 = match(song, S)
    out["rel-own-song"] = (score(data, "A", song, V, r3, k3), score(data, "A", song, V, r3, k3, 3))
    # both: absolute similarity and in-song relative agreement must agree (average of the two)
    S2 = np.where(np.isfinite(S), 0.5 * (V @ V.T) + 0.5 * S, V @ V.T)
    r4, k4 = match(song, S2)
    out["abs+own-song"] = (score(data, "A", song, V, r4, k4), score(data, "A", song, V, r4, k4, 3))
    return out


NAMES = ["baseline", "rel-units", "rel-letters", "rel-own-song", "abs+own-song"]
birds = load_birds(); table = {b: run(d) for b, d in birds.items()}
print(f"{'':18s}" + "".join(f"{v:>20s}" for v in NAMES))
for b in birds:
    print(f"{b:18s}" + "".join(f"  {table[b][v][0][0]:.2f}/{table[b][v][0][1]:.2f} K{table[b][v][0][2]:<3d}    " for v in NAMES))
for sp in ("bf", "zf", "canary"):
    bs = [b for b in birds if b.startswith(sp + "/")]
    print(f"\n{sp} mean over {len(bs)} birds   NMI/ARI matched | matched + refine | mean types")
    for v in NAMES:
        m = np.mean([table[b][v][0][:2] for b in bs], axis=0); r = np.mean([table[b][v][1][:2] for b in bs], axis=0)
        print(f"  {v:13s} {m[0]:.3f}/{m[1]:.3f} | {r[0]:.3f}/{r[1]:.3f} | {np.mean([table[b][v][0][2] for b in bs]):.1f}")
