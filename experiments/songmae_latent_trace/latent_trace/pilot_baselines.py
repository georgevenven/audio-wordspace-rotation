"""Compare blind prompt choices to simple rules using the same displayed numbers."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
rows = {r["id"]: r for r in csv.DictReader((ROOT / "decisions.csv").open())}
mapping = json.loads((ROOT / "pilot/mapping.json").read_text())
lines = (ROOT / "pilot/scores.txt").read_text().split("\n\n")[1].splitlines()
report = {}
for task in ("crow", "otter", "unseen"):
    counts = dict(n=0, local=0, lcs=0, rounded_local=0, rounded_lcs=0, equal_z=0, either=0)
    for line in lines:
        tag, data = line.split(" ", 1)
        r = rows[mapping[tag]]
        if r["task"] != task:
            continue
        x = np.array([list(map(int, s.split())) for s in data.split(" | ")])
        z = (x - x.mean(0)) / np.maximum(x.std(0), 1e-12)
        correct = "ABCD".index(r["gold"])
        counts["n"] += 1
        counts["local"] += int(r["local"] == r["gold"])
        counts["lcs"] += int(r["lcs"] == r["gold"])
        counts["rounded_local"] += int(x[:, 0].argmax() == correct)
        counts["rounded_lcs"] += int(x[:, 1].argmax() == correct)
        counts["equal_z"] += int(z.sum(1).argmax() == correct)
        counts["either"] += int(r["gold"] in (r["local"], r["lcs"]))
    report[task] = counts
report["total"] = {k: sum(v[k] for v in report.values()) for k in counts}
(ROOT / "pilot_baselines.json").write_text(json.dumps(report, indent=2) + "\n")
print(report)
