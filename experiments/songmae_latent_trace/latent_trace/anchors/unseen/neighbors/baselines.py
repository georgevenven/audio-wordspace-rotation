"""Local sensitivity analysis. All 300 calibration recordings are separate from Astra's 12."""
import json
from pathlib import Path
import sys

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from songmae_lab.annotations import gt_units, recording_stem, load_annotations
from songmae_lab.model import SongMAEBackend
from songmae_lab.spectra import load_spec
from songmae_lab import presets

D = Path(__file__).resolve().parent
sys.path[:0] = [str(D), str(D.parent), str(D.parent / "timing")]
from score import f1, verify, write_csv, score
from prepare import SNAPSHOT
from note_events import detect
from make import graph

CUTS = np.arange(0, 101, 5)


def neighbors(x):
    # For at most four detected notes, every other note is a neighbor.
    if len(x) < 5:
        z = x.astype(float) - x.astype(float).mean(0)
        z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        w = np.rint(100 * (z @ z.T)).astype(int)
        np.fill_diagonal(w, -101)
        return w
    ids, values = graph(x)
    w = np.full((len(x), len(x)), -101, dtype=int)
    w[np.arange(len(x))[:, None], ids] = values
    return np.maximum(w, w.T)


def curve(bounds, ref, w):
    # At IoU > 0.5, non-overlapping interval lists have unambiguous matches.
    x = np.asarray(bounds)
    y = np.asarray([r[:2] for r in ref])
    overlap = np.minimum(x[:, 1, None], y[None, :, 1]) - np.maximum(x[:, 0, None], y[None, :, 0])
    length = x[:, 1, None] - x[:, 0, None] + (y[None, :, 1] - y[None, :, 0])
    i, j = np.where(3 * overlap > length)
    assert len(set(i)) == len(set(j)) == len(i)
    _, truth = np.unique([r[2] for r in ref], return_inverse=True)
    result = []
    for cut in CUTS:
        n, types = connected_components(w >= cut, directed=False)
        contingency = np.zeros((n, max(truth) + 1), int)
        np.add.at(contingency, (types[i], truth[j]), 1)
        picked = linear_sum_assignment(contingency, maximize=True)
        result.append(f1(contingency[picked].sum(), len(x), len(y)))
    return result


def calibrate():
    model_path = (
        Path.home()
        / ".cache/huggingface/hub/models--georgeven--songmae-base-32x1/snapshots"
        / SNAPSHOT
    )
    backend = SongMAEBackend(model_source=str(model_path), layers=(5,))
    dataset = json.loads((D.parent / "timing" / "sample.json").read_text())
    seen = {
        r["record"]["name"] for r in json.loads((D.parent / "details.json").read_text()).values()
    }
    rows = []
    for k, items in dataset.items():
        cfg = presets.SPECIES[k]
        ann = {
            recording_stem(r): r
            for r in load_annotations(presets.DEFAULT_ANNOTATIONS_DIR / cfg.annotations)[
                "recordings"
            ]
        }
        for item in items:
            name = item["name"]
            assert name not in seen
            spec = load_spec(presets.DEFAULT_SPEC_ROOT / cfg.spec_dir / (name + ".npy"))[:, :1000]
            events = detect(spec)
            ref = sorted((a * 1000, b * 1000, t) for a, b, t in gt_units(ann[name]) if b > a)
            if not events:
                perf = [0.0] * len(CUTS)
            else:
                feat = backend.embed_spectrogram(spec, layers=(5,))[0]
                x = np.stack([feat[a // 5 : b // 5].mean(0) for a, b in events])
                w = neighbors(x) if len(x) > 1 else np.array([[-101]])
                perf = curve(events, ref, w)
            rows.append(
                dict(species=k, name=name, bird=item["bird"], **dict(zip(map(str, CUTS), perf)))
            )
        print("Calibrated", k, len(rows), flush=True)
    write_csv(D / "calibration.csv", rows)


def compare():
    import csv

    rows = list(csv.DictReader((D / "calibration.csv").open()))
    assert len(rows) == 300 and len(set(r["name"] for r in rows)) == 300
    means = np.mean([[float(r[str(c)]) for c in CUTS] for r in rows], 0)
    cutoff = int(CUTS[means.argmax()])
    print("Global cutoff", cutoff, "on disjoint calibration data, F1", np.max(means))
    data = json.loads((D.parent / "details.json").read_text())
    other = json.loads((D / "details.json").read_text())
    stats = []
    for c, d in data.items():
        z = np.load(D.parent / "timing" / "acoustic" / (c + ".npz"))
        w = neighbors(z["means"])
        b = z["bounds"].tolist()
        vals = curve(b, d["ref"], w)
        assert abs(vals[10] - other[c]["threshold"]["metrics"]["joint_f1"]) < 1e-10
        net = nx.from_numpy_array(np.maximum(0, w))
        methods = {"calibrated": connected_components(w >= cutoff, directed=False)[1].tolist()}
        for method, parts in (
            ("greedy", nx.community.greedy_modularity_communities(net, weight="weight")),
            ("louvain", nx.community.louvain_communities(net, weight="weight", seed=0)),
        ):
            partition = {idx: t for t, part in enumerate(parts) for idx in part}
            methods[method] = [partition[i] for i in range(len(b))]
        for method, labels in methods.items():
            pred = [(a, e, str(t)) for (a, e), t in zip(b, labels, strict=True)]
            sc = score(pred, d["ref"], np.arange(0, 5001, 5))[0]
            stats.append(
                dict(clip=c, arm=method, cutoff=cutoff if method == "calibrated" else "", **sc)
            )
    write_csv(D / "sensitivity.csv", stats)
    for m in methods:
        print(
            m,
            [
                (k, round(float(np.mean([r[k] for r in stats if r["arm"] == m])), 4))
                for k in ("joint_f1", "ari")
            ],
        )


if __name__ == "__main__":
    verify(D)
    if "--calibrate" in sys.argv:
        calibrate()
    compare()
