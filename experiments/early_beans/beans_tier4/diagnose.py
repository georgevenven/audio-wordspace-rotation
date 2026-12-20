"""Post-score detection diagnostics. Kept separate from the locked pilot."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from predict import DETECT, LETTERS, read_clip, symmetric
from score import official


def counts(task, pred, gold):
    pairs = list(zip(pred, gold, strict=True))
    fp = sum(len(set(p) - set(t) - {"-"}) for p, t in pairs)
    fn = sum(len(set(t) - set(p) - {"-"}) for p, t in pairs)
    tp = sum(len(set(p) & set(t) - {"-"}) for p, t in pairs)
    return dict(macro_f1=official(task, pred, gold), tp=tp, fp=fp, fn=fn,
                empty_correct=sum(p == t == "-" for p, t in pairs),
                missed_all=sum(p == "-" and t != "-" for p, t in pairs),
                exact=sum(p == t for p, t in pairs))


def main():
    trials = json.loads((ROOT / "trials.json").read_text())
    pred = list(csv.DictReader((ROOT / "predictions.csv").open()))
    report, extra = {}, []
    for name, n in DETECT.items():
        rows = [r for r in pred if r["task"] == name]
        clips = {p: read_clip(p)[2] for paths in trials[name].values() for p in paths}
        for row in rows:
            *options, q = trials[name][row["id"]]
            # Let the supplied background compete directly for the top slot.
            # Separately test requiring a reciprocal nearest neighbour.
            winner = np.argmax([symmetric(clips[q], clips[p]) for p in options])
            row["bg_as_option"] = "-" if winner == n else LETTERS[winner]
            best = row["forced"]
            row["mutual"] = best if best in row["local"] else "-"
            assert row["bg_as_option"] in ("-", best)
            extra.append({k: row[k] for k in ["task", "id", "bg_as_option", "mutual"]})
        methods = ["local", "rounded", "vote", "forced", "sol62", "astra63", "bg_as_option", "mutual"]
        gold = [r["target"] for r in rows]
        report[name] = {m: counts(name, [r[m] for r in rows], gold) for m in methods}
        for m, stats in report[name].items():
            print(name, m, round(stats["macro_f1"], 4), stats["tp"], stats["fp"],
                  stats["fn"], stats["empty_correct"])
    (ROOT / "detection.json").write_text(json.dumps(report, indent=2) + "\n")
    with (ROOT / "exploratory.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(extra[0]))
        writer.writeheader()
        writer.writerows(extra)


if __name__ == "__main__":
    main()
