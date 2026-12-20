"""Build every local prediction and the paired, label-blind model sample."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DETECT = {"gibbon": 3, "dcase": 4}
LETTERS = "ABCD"


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def read_clip(path):
    with np.load(ROOT / "features" / (Path(path).stem + ".npz")) as z:
        level = z["level"]
        low = np.percentile(level, 20)
        loud = level >= max(level.max() - 18, (low + level.max()) / 2)
        blocks, bands = z["blocks"], z["bands"]
        foreground = blocks[loud]
        residual = foreground - blocks[level <= low].mean(0)
        return (unit(z["whole"]), unit(foreground.mean(0)), unit(foreground),
                unit(residual), unit(bands[loud]), float(z["duration"]))


def symmetric(a, b):
    scores = a @ b.T
    return (scores.max(0).mean() + scores.max(1).mean()) / 2


def pair(a, b):
    return np.array([a[0] @ b[0], a[1] @ b[1], symmetric(a[2], b[2]),
                     symmetric(a[3], b[3]), symmetric(a[4], b[4])])


def labels(mask):
    return "".join(LETTERS[i] for i in np.flatnonzero(mask)) or "-"


def predict(task, clips):
    n = DETECT.get(task, 4)
    q, refs = clips[-1], clips[:n]
    similarity = np.array([pair(r, q) for r in refs])
    names = ("whole", "loud", "local", "contrast", "mel")
    if task in DETECT:
        # Other supports are counterexamples, as is the optional background.
        # Decide independently per sound so none or multiple are possible.
        negatives = [[pair(r, s) for j, s in enumerate(clips[:-1]) if i != j]
                     for i, r in enumerate(refs)]
        margins = similarity - np.max(negatives, axis=1)
        pred = {key: labels(v > 0) for key, v in zip(names, margins.T)}
        pred["forced"] = LETTERS[similarity[:, 2].argmax()]
        pred["all"] = LETTERS[:n]
        no_bg = similarity - np.max(np.array(negatives)[:, :n-1], axis=1)
        pred["without_bg"] = labels(no_bg[:, 2] > 0)
        shown = np.rint(margins[:, 1:4] * 1000).astype(int)
        votes = (shown > 0).sum(1)
        pred["rounded"] = labels(shown[:, 1] > 0)
        pred["vote"] = labels(votes >= 2)
        contested = np.any((votes > 0) & (votes < 3))
    else:
        pred = {key: LETTERS[v.argmax()] for key, v in zip(names, similarity.T)}
        pred["duration"] = LETTERS[np.argmin([abs(np.log(r[5]/q[5])) for r in refs])]
        shown = np.rint(similarity[:, :3] * 1000).astype(int)
        votes = (shown == shown.max(0)).sum(1)
        pred["rounded"] = LETTERS[shown[:, 2].argmax()]
        pred["vote"] = LETTERS[np.where(votes == votes.max(), shown.sum(1), -np.inf).argmax()]
        pred["mean"] = LETTERS[shown.sum(1).argmax()]
        contested = (votes > 0).sum() > 1
    assert np.isfinite(similarity).all()
    return dict(pred=pred, shown=shown.tolist(), contested=bool(contested),
                similarity=similarity.tolist())


def main():
    trials = json.loads((ROOT / "trials.json").read_text())
    records = {}
    for task, rows in trials.items():
        clips = {p: read_clip(p) for p in sorted({p for paths in rows.values() for p in paths})}
        records[task] = {i: predict(task, [clips[p] for p in paths]) for i, paths in rows.items()}
        print(task, len(rows), "contested", sum(r["contested"] for r in records[task].values()))
    (ROOT / "blind.json").write_text(json.dumps(records, separators=(",", ":")))


if __name__ == "__main__":
    main()
