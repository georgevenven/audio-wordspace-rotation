"""Two label-free, within-question representations of frozen SongMAE blocks."""
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.cluster.hierarchy import linkage, cut_tree

ROOT = Path(__file__).resolve().parent
TIER = ROOT.parent / "beans_tier4"
CROW = ROOT.parent / "beans_crow"
DETECT = {"gibbon": 3, "dcase": 4}


class Clip(NamedTuple):
    frames: np.ndarray
    time: np.ndarray
    length: int


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def clip(path):
    with np.load(path) as z:
        level = z["level"]
        cutoff = max(level.max() - 18, (np.percentile(level, 20) + level.max()) / 2)
        idx = np.flatnonzero(level >= cutoff)
        return Clip(unit(z["blocks"][idx]), idx, len(level))


def episodes():
    trials = json.loads((TIER / "trials.json").read_text())
    trials["crow"] = json.loads((CROW / "trials.json").read_text())
    for task, rows in trials.items():
        folder = ROOT / "crow_features" if task == "crow" else TIER / "features"
        features = {p: clip(folder / (Path(p).stem + ".npz"))
                    for p in sorted({p for paths in rows.values() for p in paths})}
        for key, paths in rows.items():
            yield task, key, [features[p] for p in paths]


def alphabet(task, clips, size):
    # Derive a single, local codebook from the supports and optional background.
    x = np.concatenate([r.frames for r in clips[:-1]])
    k = min(len(x), size)
    if k < len(x):
        groups = cut_tree(linkage(x, method="average", metric="cosine"), n_clusters=k).ravel()
        centers = unit(np.stack([x[groups == i].mean(0) for i in range(k)]))
    else:
        centers = x
    names = list("ABCD"[:DETECT.get(task, 4)])
    if len(clips) == len(names) + 2:
        names.append("X")
    names.append("Q")
    codes = np.array(list("abcdefghijklmnopqrstuvwxyz012345"))
    assert k <= len(codes)
    lines = []
    for label, c in zip(names, clips, strict=True):
        row = np.full(c.length, ".")
        row[c.time] = codes[(c.frames @ centers.T).argmax(1)]
        lines.append(label + " " + "".join(row))
    return "\n".join(lines)


def local(r, q):
    sim = r.frames @ q.frames.T
    return float((sim.max(0).mean() + sim.max(1).mean()) / 2)


def distances(task, clips):
    q = clips[-1]
    refs = clips[:DETECT.get(task, 4)]
    output = []
    for i, r in enumerate(refs):
        # Match the original decision threshold exactly for each detection bit.
        offset = 0.
        if task in DETECT:
            offset = max(local(r, s) for j, s in enumerate(clips[:-1]) if i != j)
        matrix = r.frames @ q.frames.T
        forward = matrix.max(0).astype(float) - offset
        reverse = float(matrix.max(1).mean()) - offset
        output.append((r.length, reverse, forward, r.time[matrix.argmax(0)]))
    return output


def digits(data):
    return "".join(str(int(x)) for x in np.rint(data).clip(0, 9))


def timeline(q, rows, slots):
    # Use equal-count groups of active blocks. A shared time row marks gaps.
    n = len(q.time)
    groups = np.array_split(np.arange(n), min(n, slots))
    pos = digits(np.array([q.time[g].mean() for g in groups]) * 9 / max(1, q.length-1))
    scores = np.array([[signal[g].mean() for g in groups] for _, _, signal, _ in rows])
    lo = int(np.floor(1000 * scores.min()))
    hi = max(lo + 1, int(np.ceil(1000 * scores.max())))
    lines = [f"Q {q.length} {n} {pos} | {lo} {hi}"]
    for i, (length, reverse, signal, t) in enumerate(rows):
        trace = digits((1000 * scores[i] - lo) * 9 / (hi-lo))
        # Save the reference position of the strongest match in each group.
        times = np.array([t[g[signal[g].argmax()]] for g in groups])
        matched = digits(times * 9 / max(1, length-1))
        lines.append(f"{'ABCD'[i]} {length} {round(reverse*1000)} {trace} {matched}")
    return "\n".join(lines)


if __name__ == "__main__":
    with (ROOT / "payloads.jsonl").open("w") as out:
        for task, key, clips in episodes():
            pairs = distances(task, clips)
            record = dict(task=task, id=key, alphabet=alphabet(task, clips, 16))
            for size in (4, 12, 32):
                record[f"trace{size}"] = timeline(clips[-1], pairs, size)
            out.write(json.dumps(record) + "\n")
    print("Wrote text-only inputs.")
