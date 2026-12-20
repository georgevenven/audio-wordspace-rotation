"""Local, post-hoc representation probes. No LLM inference or fitting."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "vendor")]
os.environ["TIKTOKEN_CACHE_DIR"] = str(ROOT / "vendor/cache")
import tiktoken
from format import CROW, TIER, DETECT
from readout import alphabet_scores, trace_scores, decide

ENC = tiktoken.get_encoding("o200k_base")
FORMATS = ("alphabet", "trace4", "trace12", "trace32")


def score(pred, gold, name):
    if name not in DETECT:
        return float(np.mean(np.array(pred) == gold))
    f1 = []
    for c in "ABCD"[:DETECT[name]]:
        a, b = (np.array([c in text for text in v]) for v in (pred, gold))
        f1.append(2 * np.sum(a & b) / (a.sum() + b.sum()))
    return float(np.mean(f1))


def main():
    original = {r["id"]: r for folder in [TIER, CROW]
                for r in csv.DictReader((folder / "predictions.csv").open())}
    shown = {k: r["shown"] for rows in json.loads((TIER / "blind.json").read_text()).values()
             for k, r in rows.items()}
    with np.load(CROW / "blind.npz") as z:
        shown.update(dict(zip(z["ids"], z["shown"].tolist())))
    output = []
    for line in (ROOT / "payloads.jsonl").read_text().splitlines():
        item = json.loads(line)
        name, key = item["task"], item["id"]
        detect = name in DETECT
        r = original[key]
        row = dict(task=name, id=key, gold=r["target"], local=r["local"])
        old = " | ".join(" ".join(map(str, v)) for v in shown[key])
        for fmt in ("old", *FORMATS):
            text = old if fmt == "old" else item[fmt]
            row[fmt + "_tokens"] = len(ENC.encode_ordinary(text))
        alphabet = alphabet_scores(item["alphabet"], detect)
        for method in ("cosine", "lcs"):
            row[method] = decide(alphabet[method], detect)
        if not detect:
            right = "ABCD".index(r["target"])
            row["alphabet_order"] = float(alphabet["direction"][right])
        for fmt in FORMATS[1:]:
            scores, order = trace_scores(item[fmt])
            row[fmt] = decide(scores, detect)
            if detect:
                continue
            row[fmt + "_order"] = float(order[right])
            top = np.flatnonzero(order == order.max())
            row[fmt + "_time_only"] = float(right in top) / len(top)
            if r["local"] != r["target"]:
                row[fmt + "_rescue"] = float(np.sign(order[right] - order["ABCD".index(r["local"])]))
        output.append(row)
    assert {r["id"] for r in output} == set(original) and len(output) == 1040
    with (ROOT / "decisions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in output for k in r)))
        writer.writeheader()
        writer.writerows(output)
    report = {}
    for name in dict.fromkeys(r["task"] for r in output):
        rows = [r for r in output if r["task"] == name]
        gold = [r["gold"] for r in rows]
        scores = {k: score([r[k] for r in rows], gold, name)
                  for k in ["local", "cosine", "lcs", *FORMATS[1:]]}
        agreement = {k: float(np.mean([r[k] == r["local"] for r in rows]))
                     for k in scores if k != "local"}
        budgets = {fmt: np.percentile([r[fmt+"_tokens"] for r in rows], [50,90]).tolist()
                   for fmt in ("old", *FORMATS)}
        result = dict(n=len(rows), metrics=scores, agreement=agreement, tokens_p50_p90=budgets)
        if name not in DETECT:
            result["order"] = {}
            for fmt in FORMATS:
                d = np.array([r[fmt+"_order"] for r in rows])
                result["order"][fmt] = dict(forward=int(sum(d>0)), reversed=int(sum(d<0)),
                                             tied=int(sum(d==0)), accuracy=float(.5+.5*np.sign(d).mean()))
            for fmt in FORMATS[1:]:
                result["order"][fmt]["time_only"] = float(np.mean([r[fmt+"_time_only"] for r in rows]))
                result["order"][fmt]["correct_beats_mistake"] = float(.5+.5*np.mean(
                    [r[fmt+"_rescue"] for r in rows if r["local"] != r["gold"]]))
        report[name] = result
        print(name, "scores", np.round(list(scores.values()), 3),
              "agreement", np.round(list(agreement.values()), 3),
              "median tokens", [x[0] for x in budgets.values()])
        if "order" in result:
            print("  trace12 direction", result["order"]["trace12"])
    (ROOT / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
