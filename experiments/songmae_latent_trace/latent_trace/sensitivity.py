"""Check how much the result depends on the choice of alphabet size."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from format import DETECT, alphabet, episodes
from readout import alphabet_scores, decide
from evaluate import score


def main():
    rows = {p["id"]: p for p in csv.DictReader((ROOT / "decisions.csv").open())}
    for task, key, clips in episodes():
        for size in (8, 16, 32):
            s = alphabet_scores(alphabet(task, clips, size), task in DETECT)
            rows[key][size] = decide(s["lcs"], task in DETECT)
        assert rows[key][16] == rows[key]["lcs"]
    report = {}
    for task in dict.fromkeys(r["task"] for r in rows.values()):
        sample = [r for r in rows.values() if r["task"] == task]
        gold = [r["gold"] for r in sample]
        report[task] = {size: score([r[size] for r in sample], gold, task) for size in (8, 16, 32)}
        print(task, np.round(list(report[task].values()),4))
    (ROOT / "sensitivity.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
