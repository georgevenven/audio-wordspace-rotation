"""Support-only anchors across four references and a query, no LLM calls."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from probe import ROOT, ENC, pivots, pack, unpack
from format import CROW, TIER, clip, unit


def match(gram, lengths):
    end = np.cumsum(lengths)
    scores = []
    for block in np.split(gram[:end[-2], end[-2]:], end[:-2]):
        scores.append((block.max(0).mean() + block.max(1).mean())/2)
    return "ABCD"[np.argmax(scores)]


def main():
    inputs = json.loads((TIER / "trials.json").read_text())
    inputs["crow"] = json.loads((CROW / "trials.json").read_text())
    results = {}
    rows = []
    for task in ("crow", "otter", "unseen"):
        folder = ROOT / "crow_features" if task=="crow" else TIER / "features"
        questions = inputs[task]
        features = {p:clip(folder/(Path(p).stem+".npz")).frames
                    for p in {p for paths in questions.values() for p in paths}}
        for key, paths in questions.items():
            parts = [features[p] for p in paths]
            lengths = [len(f) for f in parts]
            z = np.concatenate(parts).astype(float)
            gram = z @ z.T
            cut = len(z) - lengths[-1]
            ids = pivots(gram[:cut,:cut], min(16,cut))
            row = dict(task=task, id=key, full=match(gram, lengths))
            for k in (8,16):
                selected = ids[:k]
                text = pack(gram[:, selected], selected)
                approx = unpack(text)
                row[f"projection{k}"] = match(approx, lengths)
                # The simplest relative representation compares the profiles directly.
                values = unit(np.array([line.split() for line in text.splitlines()[1:]],float))
                row[f"profile{k}"] = match(values @ values.T, lengths)
                row[f"tokens{k}"] = len(ENC.encode_ordinary(text))
                row[f"anchors{k}"] = len(selected)
            rows.append(row)
    decisions = {r["id"]:r for r in csv.DictReader((ROOT/"decisions.csv").open())}
    for row in rows:
        gold = decisions[row["id"]]
        assert row["full"] == gold["local"]
        row["target"] = gold["gold"]
    for task in ("crow","otter","unseen","total"):
        subset = [r for r in rows if r["task"]==task or task=="total"]
        results[task] = dict(n=len(subset), correct={}, agree={})
        for key in ("full", "projection8", "projection16", "profile8", "profile16"):
            results[task]["correct"][key] = sum(r[key]==r["target"] for r in subset)
            results[task]["agree"][key] = sum(r[key]==r["full"] for r in subset)
        for k in (8,16):
            results[task][f"median_tokens{k}"] = float(np.median([r[f"tokens{k}"] for r in subset]))
            results[task][f"fewer_than_{k}"] = sum(r[f"anchors{k}"]<k for r in subset)
        print(task,results[task])
    (HERE/"shared.json").write_text(json.dumps(results,indent=2)+"\n")
    with (HERE/"shared.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
