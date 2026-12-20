"""Score the saved Sol and Astra responses and local controls. No model calls."""
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent
LABELS = np.array(list("ABCD"))


def read_numbered(name):
    lines = (ROOT / f"{name}.txt").read_text().splitlines()
    assert len(lines) == 8
    letters = []
    for i, line in enumerate(lines):
        span, *parts = line.split()
        assert span == f"{10*i+1:02d}-{10*i+10}"
        block = "".join(parts)
        assert len(block) == 10 and set(block) <= set(LABELS)
        letters.extend(block)
    return letters


def paired(first, second, truth):
    a, b = first == truth, second == truth
    wins, losses = int((a & ~b).sum()), int((~a & b).sum())
    return dict(changed=int((first != second).sum()), wins=wins, losses=losses,
                exact_p=binomtest(wins, wins + losses).pvalue if wins + losses else None)


def main():
    z = np.load(ROOT / "blind.npz")
    ids, scores, x, route = (z[k] for k in ("ids", "scores", "shown", "route"))
    # Keep complete blocks in prompt order. The pilot stopped after two.
    answer = ["".join(line.split()) for line in (ROOT / "sol.txt").read_text().splitlines()]
    assert answer and all(len(line) == 10 for line in answer)
    chosen = list("".join(answer))
    assert len(chosen) <= route.sum() and set(chosen) <= set(LABELS)
    answered = np.flatnonzero(route)[:len(chosen)]
    predictions = dict(zip(("whole", "loud", "local"), LABELS[scores.argmax(1)].T))
    # Same three rounded columns the models receive. For voting, each tied
    # maximum gets one vote. Break vote ties by total, then A-D order.
    total = x.sum(2)
    votes = (x == x.max(axis=1, keepdims=True)).sum(2)
    predictions["average"] = LABELS[total.argmax(1)]
    predictions["vote"] = LABELS[np.where(votes == votes.max(1, keepdims=True), total, -np.inf).argmax(1)]
    hybrid = predictions["average"].copy()
    hybrid[answered] = chosen
    predictions["sol6_fallback"] = hybrid
    counts = {"sol6": len(chosen)}
    for name in ("sol62", "astra63"):
        pred = predictions["whole"].copy()
        letters = read_numbered(name)
        counts[name] = len(letters)
        pred[route] = letters
        predictions[name] = pred
    predictions["local_rounded"] = LABELS[x[:, :, 2].argmax(1)]
    assert all(np.array_equal(v[~route], hybrid[~route]) for v in predictions.values())

    table = pq.ParquetFile(ROOT / "cache/metadata.parquet").read(columns=["task","id","messages"])
    key = {r["id"]: r["messages"][-1]["content"] for r in table.to_pylist() if r["task"] == "crow-4way"}
    assert len(key) == len(ids) == 200 and set(key) == set(ids)
    truth = np.array([key[i] for i in ids])
    assert set(truth) == set(LABELS)
    with (ROOT / "predictions.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "routed_row", "sol6_answer", "target", *predictions])
        for j, i in enumerate(ids):
            number = int(route[:j+1].sum()) if route[j] else ""
            writer.writerow([i, number, hybrid[j] if j in answered else "", truth[j],
                             *[v[j] for v in predictions.values()]])

    hit = hybrid == truth
    report = {"n": len(ids), "routed": int(route.sum()), "answered": counts,
              "unanimous_correct": int(hit[~route].sum()), "calls": len(counts)}
    for name, pred in predictions.items():
        ok = pred == truth
        report[name] = dict(correct=int(ok.sum()), on_80=int(ok[route].sum()),
                            on_first_20=int(ok[answered].sum()))
    report["comparisons"] = {f"{a}_vs_{b}": paired(predictions[a], predictions[b], truth)
                             for a, b in [("astra63", "local"), ("astra63", "local_rounded"),
                                          ("astra63", "sol62"), ("sol62", "local"),
                                          ("local", "whole")]}
    out = json.dumps(report, indent=2)
    print(out)
    (ROOT / "results.json").write_text(out + "\n")


if __name__ == "__main__":
    main()
