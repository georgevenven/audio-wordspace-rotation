"""Rescore both saved Astra batches. No network or model inference."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PILOT = ROOT / "pilot"
TASKS = {"C": "crow", "O": "otter", "U": "unseen"}
METHODS = ("local", "lcs", "equal_z", "scores", "strings")


def verify():
    for name, folder in [("inputs", ROOT), ("responses", HERE)]:
        for line in (HERE / f"{name}.sha256").read_text().splitlines():
            digest, path = line.split()
            assert sha256((folder / path).read_bytes()).hexdigest() == digest, path


def read_arm(name, mapping):
    lines = (HERE / f"{name}.txt").read_text().splitlines()
    pairs = [s.split() for s in lines]
    assert [tag for tag, _ in pairs] == list(mapping)
    assert all(choice in set("ABCD") for _, choice in pairs)
    return dict(pairs)


def compare(rows, first, second):
    changed = [r for r in rows if r[first] != r[second]]
    wins = sum(r[first] == r["gold"] for r in changed)
    losses = sum(r[second] == r["gold"] for r in changed)
    p = binomtest(wins, wins + losses).pvalue if wins + losses else None
    return dict(changed=len(changed), wins=wins, losses=losses,
                both_wrong=len(changed) - wins - losses, exact_p=p)


def main():
    verify()
    mapping = json.loads((PILOT / "mapping.json").read_text())
    assert len(mapping) == len(set(mapping.values())) == 72
    answers = {k: read_arm(k, mapping) for k in ("scores", "strings")}
    data = {r["id"]: r for r in csv.DictReader((ROOT / "decisions.csv").open())
            if r["task"] in TASKS.values()}
    assert len(data) == 600
    # Audit every correct option directly against the pinned benchmark release.
    table = pq.ParquetFile(ROOT.parent / "beans_crow/cache/metadata.parquet")
    key = {r["id"]: r["messages"][-1]["content"]
           for r in table.read(columns=["id", "messages"]).to_pylist() if r["id"] in data}
    assert all(key[i] == r["gold"] for i, r in data.items())
    assert set(mapping.values()) == {i for i, r in data.items() if r["local"] != r["lcs"]}
    a, b = [(PILOT / f"{k}.txt").read_text().split("\n\n")[1].splitlines()
            for k in ("scores", "strings")]
    paired = []
    for (tag, i), numbers, symbols in zip(mapping.items(), a, b, strict=True):
        r = data[i]
        assert r["task"] == TASKS[tag[0]]
        prefix, raw = numbers.split(" ", 1)
        symbol_prefix, full = symbols.split(" Q ")[0].split(" ", 1)
        assert prefix == symbol_prefix == tag
        assert raw == " | ".join(" ".join(s.split()[:2]) for s in full.split(" | "))
        x = np.array([list(map(int, s.split())) for s in raw.split(" | ")])
        assert x.shape == (4, 2)
        z = (x-x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-12)
        row = dict(tag=tag, id=i, task=r["task"], gold=r["gold"],
                   local=r["local"], lcs=r["lcs"], equal_z="ABCD"[z.sum(1).argmax()],
                   scores=answers["scores"][tag], strings=answers["strings"][tag])
        if row["scores"] == row["strings"]:
            change = "same"
        elif row["strings"] == row["gold"]:
            change = "fixed"
        elif row["scores"] == row["gold"]:
            change = "lost"
        else:
            change = "both_wrong"
        row["change"] = change
        paired.append(row)
    with (HERE / "predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    baseline = json.loads((ROOT / "pilot_baselines.json").read_text())
    report = {}
    for task in [*TASKS.values(), "total"]:
        rows = [r for r in paired if task == "total" or task == r["task"]]
        shared = [r for r in data.values() if r["lcs"] == r["local"]
                  and (task == "total" or task == r["task"])]
        fixed = sum(r["gold"] == r["local"] for r in shared)
        hits = {m: sum(r["gold"] == r[m] for r in rows) for m in METHODS}
        assert all(hits[m] == baseline[task][m] for m in ("local","lcs","equal_z"))
        full = {m: hits[m] + fixed for m in METHODS}
        report[task] = dict(n=len(rows), hits=hits, shared_n=len(shared), shared_correct=fixed,
                            full_n=len(shared)+len(rows), full_hits=full,
                            strings_vs_scores=compare(rows, "strings", "scores"),
                            scores_vs_baseline=compare(rows, "scores", "equal_z"),
                            strings_vs_baseline=compare(rows, "strings", "equal_z"))
        print(task, len(rows), hits, full)
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
