"""Reconcile song-local label schemes by matching, not clustering.
Nodes = (song, letter). Candidate links = mutual best matches between the letters of two songs.
Links are accepted strongest first, but never if they would put two letters of one song in the same type."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ideas_test import load_birds, prep, protos_from, assign, refine, pooled

def consensus(data, min_songs=2):
    nodes, V = [], []
    for i, d in enumerate(data):
        for lab in sorted(set(d["L"])):
            nodes.append(i); V.append(d["U"][[k for k, l in enumerate(d["L"]) if l == lab]].mean(0))
    nodes, V = np.array(nodes), np.stack(V)
    S = V @ V.T
    edges = []
    for i in range(len(data)):
        for j in range(i + 1, len(data)):
            a, b = np.flatnonzero(nodes == i), np.flatnonzero(nodes == j)
            sub = S[np.ix_(a, b)]
            for r, c in enumerate(sub.argmax(1)):
                if sub[:, c].argmax() == r:            # mutual best match
                    edges.append((sub[r, c], a[r], b[c]))
    comp = list(range(len(nodes))); songs = [{int(s)} for s in nodes]
    def find(x):
        while comp[x] != x:
            comp[x] = comp[comp[x]]; x = comp[x]
        return x
    for s, x, y in sorted(edges, reverse=True):
        rx, ry = find(x), find(y)
        if rx != ry and not (songs[rx] & songs[ry]):     # distinct letters of one song stay distinct
            comp[ry] = rx; songs[rx] |= songs[ry]
    roots = np.array([find(x) for x in range(len(nodes))])
    keep = [r for r in np.unique(roots) if len(songs[r]) >= min_songs]
    P = np.stack([V[roots == r].mean(0) for r in keep])
    sizes = sorted((len(songs[r]) for r in keep), reverse=True)
    return P, sizes, len(np.unique(roots))

rows = []
for bird, data in load_birds().items():
    prep(data)
    fine = max(range(len(data)), key=lambda i: (len(set(data[i]["L"])), len(data[i]["L"])))
    one = pooled(data, assign(data, protos_from(data[fine])), skip={fine})
    P, sizes, total = consensus(data)
    con = pooled(data, assign(data, P)); conr = pooled(data, assign(data, refine(data, P)))
    kh = len({int(x) for d in data for x in d["annot"] if x >= 0})
    rows.append((one, con, conr))
    print(f"{bird:16s} n={len(data):2d} human types {kh:2d} | one-song vocab {one[0]:.2f}/{one[1]:.2f} K{one[2]:<2d} | matched vocab {con[0]:.2f}/{con[1]:.2f} K{con[2]:<2d} "
          f"| +refine {conr[0]:.2f}/{conr[1]:.2f} K{conr[2]:<2d} | types found {len(sizes)} (songs per type {sizes}), {total - len(sizes)} unmatched letters dropped")
for name, k in (("one-song vocabulary", 0), ("matched vocabulary", 1), ("matched + refine", 2)):
    print(f"mean over birds  {name:20s} NMI {np.mean([r[k][0] for r in rows]):.3f} ARI {np.mean([r[k][1] for r in rows]):.3f}")
