"""Reconstruct paired answers and score against the official BEANS-Next key."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "official")]
from beans_next.metrics.classification import accuracy
from beans_next.post_process.answers import parse_choice_set
from beans_next.runner._utils import compute_dataset_level_metrics
from download import META, TASKS, source
from predict import DETECT, LETTERS

MODELS = ["sol62", "astra63"]


def verify(name):
    for line in (ROOT / name).read_text().splitlines():
        digest, path = line.split()
        assert sha256((ROOT / path).read_bytes()).hexdigest() == digest, path


def apply_answers(blind):
    blocks = json.loads((ROOT / "mapping.json").read_text())
    tasks = {name[0].upper(): name for name in blind}
    for model in MODELS:
        for rows in blind.values():
            for row in rows.values():
                row["pred"][model] = row["pred"]["rounded"]
        lines = (ROOT / f"{model}.txt").read_text().replace("\u200b", "").splitlines()
        assert [line.split()[0] for line in lines] == list(blocks)
        for line in lines:
            tag, *parts = line.split()
            letters = "".join(parts)
            name = tasks[tag[0]]
            assert set(letters) <= set("YN" if name in DETECT else LETTERS)
            for (key, j), choice in zip(blocks[tag], letters, strict=True):
                row = blind[name][key]
                assert row["contested"]
                if j is None:
                    row["pred"][model] = choice
                else:
                    options = set(row["pred"][model]) - {"-"}
                    options.discard(LETTERS[j])
                    if choice == "Y":
                        options.add(LETTERS[j])
                    row["pred"][model] = "".join(sorted(options)) or "-"


def read_gold(trials):
    assert sha256(META.read_bytes()).hexdigest() == source.META
    cols = ["id", "tier", "task", "audio_paths", "messages"]
    released = pq.ParquetFile(META).read(columns=cols).to_pylist()
    index = {r["id"]: r for r in released if r["tier"] == 4}
    assert len(index) == 1040
    gold = {}
    for name, task in trials.items():
        for key, paths in task.items():
            row = index[key]
            assert row["task"] == TASKS[name] and paths == row["audio_paths"]
            assert row["messages"][0]["content"].count("<AudioHere>") == len(paths)
            ans = row["messages"][-1]["content"]
            selected = parse_choice_set(ans, multiple=name in DETECT)
            assert selected is not None
            selected = {letter.upper() for letter in selected}
            assert selected <= set(LETTERS[:DETECT.get(name, 4)])
            assert name in DETECT or len(selected) == 1
            gold[key] = "".join(sorted(selected)) or "-"
    return gold


def official(task, pred, target):
    if task not in DETECT:
        return accuracy([LETTERS.index(x) for x in pred], [LETTERS.index(x) for x in target])
    def stringify(x):
        return "None" if x == "-" else ", ".join(x)
    pairs = [(stringify(a), stringify(b)) for a, b in zip(pred, target, strict=True)]
    return compute_dataset_level_metrics(pairs, "multilabel_detection")["macro_f1"]


def summarize(name, rows):
    target = [r["target"] for r in rows]
    report = {"n": len(rows), "metric": "macro_f1" if name in DETECT else "accuracy",
              "routed_questions": sum(r["contested"] for r in rows)}
    methods = {}
    for method in rows[0]["pred"]:
        pred = [r["pred"][method] for r in rows]
        score = official(name, pred, target)
        summary = {"score": score, "exact": sum(a == b for a, b in zip(pred, target))}
        if name in DETECT:
            by_label = {}
            for label in LETTERS[:DETECT[name]]:
                a, b = (np.array([label in x for x in values]) for values in (pred, target))
                tp, fp, fn = int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum())
                by_label[label] = dict(tp=tp, fp=fp, fn=fn, f1=2*tp/(2*tp+fp+fn))
            assert abs(score - np.mean([s["f1"] for s in by_label.values()])) < 1e-12
            summary["labels"] = by_label
            summary["empty"] = pred.count("-")
        else:
            assert abs(score - summary["exact"]/len(rows)) < 1e-12
            summary["routed_correct"] = sum(a == b and r["contested"]
                                             for a, b, r in zip(pred, target, rows))
        methods[method] = summary
    report["methods"] = methods
    return report


def main():
    verify("inputs.sha256")
    verify("responses.sha256")
    trials = json.loads((ROOT / "trials.json").read_text())
    blind = json.loads((ROOT / "blind.json").read_text())
    apply_answers(blind)
    gold = read_gold(trials)
    output, table = {}, []
    for name, task in blind.items():
        assert list(task) == list(trials[name])
        for key, row in task.items():
            paths = trials[name][key]
            row["duplicate"] = paths[-1] in paths[:-1]
            row["target"] = gold[key]
            table.append(dict(task=name, id=key, query=Path(paths[-1]).stem,
                              routed=row["contested"], duplicate=row["duplicate"],
                              target=gold[key], **row["pred"]))
        output[name] = summarize(name, list(task.values()))
        if name == "unseen":
            output["unseen_no_duplicates"] = summarize(name, [r for r in task.values() if not r["duplicate"]])
    assert len(table) == len(gold) == 840
    with (ROOT / "predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in table for k in r)))
        writer.writeheader()
        writer.writerows(table)
    (ROOT / "results.json").write_text(json.dumps(output, indent=2) + "\n")
    for name, r in output.items():
        print(name, r["n"], r["metric"], " ".join(f"{k}={v['score']:.4f}" for k, v in r["methods"].items()))


if __name__ == "__main__":
    main()
