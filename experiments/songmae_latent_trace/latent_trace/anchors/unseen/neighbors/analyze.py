"""Read only the four matches supplied to Astra for the fixed graph baseline."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.sparse.csgraph import connected_components

D = Path(__file__).resolve().parent
sys.path[:0] = [str(D.parent), str(D)]
from score import score, verify, read_trial, write_csv


def parse_list(raw, n):
    entries = [row.split() for row in raw.splitlines()]
    assert [int(i) for i, l in entries] == list(range(1, n + 1))
    assert all(len(l) == 1 and l.isupper() for i, l in entries)
    return [l for i, l in entries]


def threshold(text, n):
    rows = [r.split() for r in text.splitlines() if r[0].isdigit()]
    assert len(rows) == n
    adjacency = np.zeros((n, n), bool)
    for i, row in enumerate(rows):
        assert int(row[0]) == i + 1 and len(row) == 5
        for pair in row[1:]:
            j, sim = map(int, pair.split("="))
            if sim >= 50:
                adjacency[i, j - 1] = True
    return [str(t) for t in connected_components(adjacency, directed=False)[1]]


def main():
    verify(D)
    source = json.loads((D.parent / "details.json").read_text())
    other = json.loads((D.parent / "timing" / "details.json").read_text())
    rows = []
    out = {}
    for c, meta in json.loads((D / "manifest.json").read_text()).items():
        f = D / "inputs" / (meta["trial"] + ".txt")
        bounds = np.load(D.parent / "timing/acoustic" / (c + ".npz"))["bounds"].tolist()
        n = len(bounds)
        assert meta["count"] == n
        predictions = {
            "neighbors": parse_list(read_trial(meta, D), n),
            "threshold": threshold(f.read_text(), n),
            "single": ["A"] * n,
            "ward": [t for a, b, t in other[c]["ward"]["units"]],
        }
        out[c] = {}
        for arm, labels in predictions.items():
            units = [(a, b, label) for (a, b), label in zip(bounds, labels, strict=True)]
            sc, extra = score(units, source[c]["ref"], np.arange(0, 5001, 5))
            row = dict(clip=c, arm=arm, tokens=meta["tokens"] if arm == "neighbors" else 0, **sc)
            rows.append(row)
            out[c][arm] = dict(units=units, metrics=row, **extra)
        for key in ["f1_20", "event_f1", "voiced_iou", "n_units"]:
            assert len({d["metrics"][key] for d in out[c].values()}) == 1
        print(c, *[f"{a} {v['metrics']['joint_f1']:.3f}" for a, v in out[c].items()])
    write_csv(D / "metrics.csv", rows)
    (D / "details.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for arm in predictions:
        print(
            arm,
            {
                m: round(float(np.mean([r[m] for r in rows if r["arm"] == arm])), 4)
                for m in ("f1_20", "joint_f1", "ari", "nmi", "event_f1")
            },
        )


if __name__ == "__main__":
    main()
