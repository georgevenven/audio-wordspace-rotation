"""Audit the released keys, displayed scores and per-query model effects."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from predict import DETECT, LETTERS
from score import META, MODELS, verify


def check_keys(by_id):
    cols = ["id", "tier", "metadata", "audio_paths"]
    rows = pq.ParquetFile(META).read(columns=cols).to_pylist()
    checked = 0
    for r in rows:
        if r["id"] not in by_id:
            continue
        p = by_id[r["id"]]
        m = json.loads(r["metadata"])
        name = p["task"]
        if name in DETECT:
            n = DETECT[name]
            assert len(r["audio_paths"]) == n + 1 + int(m["has_background"])
            if name == "dcase":
                target = "".join(c for c in LETTERS if m["option_types"][c] in m["present_types"])
            else:
                target = m["answer"]
                target = "" if target == "None" else target
        else:
            target = m["correct"]
            if name == "unseen":
                assert m["option_species"][target] == m["correct_species"]
            else:
                assert m["option_types"][target] == m["correct_type"]
            if name == "zebra":
                assert m["species"] == "Equus quagga"
        assert (target or "-") == p["target"], r["id"]
        checked += 1
    assert checked == len(by_id) == 840


def check_routes(by_id):
    mapping = json.loads((ROOT / "mapping.json").read_text())
    blind = json.loads((ROOT / "blind.json").read_text())
    numbers = (ROOT / "prompt.txt").read_text().splitlines()
    lines = [s for s in numbers if s and s[0].isdigit()]
    answers = {}
    for model in MODELS:
        blocks = (ROOT / f"{model}.txt").read_text().replace("\u200b", "").splitlines()
        answers[model] = {k: "".join(parts) for k, *parts in (s.split() for s in blocks)}
    seen = set()
    for tag, batch in mapping.items():
        for i, (key, bit) in enumerate(batch):
            assert (key, bit) not in seen
            seen.add((key, bit))
            p = by_id[key]
            assert p["routed"] == "True" and tag[0] == p["task"][0].upper()
            x = np.array(blind[p["task"]][key]["shown"])
            no, *values = map(int, lines.pop(0).replace("|", " ").split())
            assert no == i + 1
            assert values == (x.ravel() if bit is None else x[bit]).tolist()
            for model in MODELS:
                output = answers[model][tag][i]
                if bit is None:
                    assert p[model] == output
                else:
                    assert (LETTERS[bit] in p[model]) == (output == "Y")
    assert len(seen) == 499 and not lines
    for key, p in by_id.items():
        item = blind[p["task"]][key]
        x = np.array(item["shown"])
        if p["task"] in DETECT:
            for i, scores in enumerate(x):
                disputed = scores.min() <= 0 < scores.max()
                assert disputed == ((key, i) in seen)
                if not disputed:
                    for m in MODELS:
                        assert (LETTERS[i] in p[m]) == (scores.min() > 0)
        else:
            winners = np.flatnonzero((x == x.max(0)).any(1))
            assert (len(winners) > 1) == ((key, None) in seen)
            if len(winners) == 1:
                assert all(p[m] == LETTERS[winners[0]] for m in MODELS)


def effects(task, rows, saved):
    # Resample query recordings rather than assuming repeated queries are novel.
    # The same bootstrap draws are used for each method. Reference reuse remains.
    _, group = np.unique([r["query"] for r in rows], return_inverse=True)
    n = int(group.max() + 1)
    rng = np.random.default_rng(20261218)
    weights = rng.multinomial(n, np.full(n, 1/n), size=10000)[:, group].astype(float)
    weights[0] = 1
    gold = [r["target"] for r in rows]
    keys = ["local", "rounded", "vote", *MODELS]
    if task in DETECT:
        keys.append("forced")
    scores = {}
    for key in keys:
        pred = [r[key] for r in rows]
        if task in DETECT:
            f1 = []
            for c in LETTERS[:DETECT[task]]:
                x, y = (np.array([c in s for s in arr], dtype=float) for arr in (gold, pred))
                f1.append(2 * (weights @ (x*y)) / np.maximum(1, weights @ (x+y)))
            scores[key] = np.mean(f1, axis=0)
        else:
            scores[key] = (weights @ (np.array(pred) == gold)) / weights.sum(1)
        assert abs(scores[key][0] - saved["methods"][key]["score"]) < 1e-12
    report = dict(unique_queries=n, n=len(rows), comparisons={})
    for a in keys[1:]:
        diff = scores[a] - scores["local"]
        report["comparisons"][a] = dict(
            delta=diff[0], ci95=np.percentile(diff[1:], [2.5, 97.5]).tolist(),
            changed=sum(r[a] != r["local"] for r in rows))
    if task not in DETECT:
        counts = Counter(r["query"] for r in rows)
        report["per_query_accuracy"] = {key: sum((r[key] == r["target"]) / counts[r["query"]]
                                               for r in rows) / n for key in keys}
    return report


def main():
    verify("inputs.sha256")
    verify("responses.sha256")
    rows = list(csv.DictReader((ROOT / "predictions.csv").open()))
    by_id = {r["id"]: r for r in rows}
    check_routes(by_id)
    check_keys(by_id)
    scores = json.loads((ROOT / "results.json").read_text())
    report = {}
    for task in dict.fromkeys(r["task"] for r in rows):
        report[task] = effects(task, [r for r in rows if r["task"] == task], scores[task])
        print(task, report[task]["unique_queries"], "unique queries")
        for model in MODELS:
            r = report[task]["comparisons"][model]
            print(model, "delta, CI", np.round([r["delta"], *r["ci95"]], 4))
    (ROOT / "effects.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Checked 840 keys and 499 blind decisions per model.")


if __name__ == "__main__":
    main()
