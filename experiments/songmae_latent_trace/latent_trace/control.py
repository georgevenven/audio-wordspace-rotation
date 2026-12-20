"""Hold the codebook and symbol counts fixed while testing ordering and cost."""
from collections import Counter
import csv
import json
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from evaluate import ENC, score
from format import DETECT
from readout import lcs, decide

N = 256


def overlap(x, y):
    common = (Counter(x) & Counter(y)).total()
    return 2 * common / (len(x)+len(y))


def compact(text, gaps):
    # Renaming symbols preserves all equalities. Digits are cheap to tokenize.
    refs = [s.split()[1] for s in text.splitlines()[:-1]]
    freq = Counter("".join(refs).replace(".", ""))
    order = sorted(freq, key=lambda c: (-freq[c], c))
    table = str.maketrans(dict(zip(order, "0123456789abcdef")))
    out = []
    for line in text.splitlines():
        label, row = line.split()
        if gaps:
            row = ".".join(run for run in row.split(".") if run)
        else:
            row = row.replace(".", "")
        out.append(f"{label} {row.translate(table)}")
    return "\n".join(out)


def main():
    decisions = {r["id"]: r for r in csv.DictReader((ROOT / "decisions.csv").open())}
    payloads = [json.loads(s) for s in (ROOT / "payloads.jsonl").read_text().splitlines()]
    rng = random.Random(9061)
    rename = random.Random(9407)
    report = {}
    records = []
    for task in dict.fromkeys(p["task"] for p in payloads):
        detect = task in DETECT
        n = DETECT.get(task, 4)
        orders = [[] for _ in range(N)]
        unshared = [[] for _ in range(N)]
        gold, exact, counted, reversed_q = [], [], [], []
        lengths = []
        for item in [p for p in payloads if p["task"] == task]:
            key = item["id"]
            row = decisions[key]
            text = item["alphabet"]
            dense = compact(text, False)
            with_gaps = compact(text, True)
            lengths.append([len(ENC.encode_ordinary(s)) for s in (text, with_gaps, dense)])
            *refs, query = [line.split()[1] for line in dense.splitlines()]
            offsets = {fn: np.array([
                max(fn(s, r) for j, r in enumerate(refs) if j != i) if detect else 0
                for i, s in enumerate(refs[:n])]) for fn in (lcs, overlap)}

            def read(q, fn):
                return decide(np.array([fn(r, q) for r in refs[:n]])-offsets[fn], detect)

            ordered = read(query, lcs)
            assert ordered == row["lcs"]
            counts = read(query, overlap)
            exact.append(ordered)
            counted.append(counts)
            reversed_q.append(read(query[::-1], lcs))
            gold.append(row["gold"])
            mixed = list(query)
            symbols = sorted(set("".join(refs) + query))
            permuted = list(symbols)
            for i in range(N):
                rng.shuffle(mixed)
                orders[i].append(read("".join(mixed), lcs))
                rename.shuffle(permuted)
                code = str.maketrans(dict(zip(symbols, permuted)))
                unshared[i].append(read(query.translate(code), lcs))
            records.append(dict(id=key, task=task, compact=dense, gaps=with_gaps,
                                bag=counts, reverse=reversed_q[-1],
                                shuffled_hits=sum(order[-1] == gold[-1] for order in orders)))
        shuffled = np.array([score(y, gold, task) for y in orders])
        broken = np.array([score(y, gold, task) for y in unshared])
        summary = dict(original=score(exact, gold, task), bag=score(counted, gold, task),
                       reversed_query=score(reversed_q, gold, task), shuffle_mean=float(shuffled.mean()),
                       shuffle_p025_p975=np.percentile(shuffled, [2.5,97.5]).tolist(),
                       unshared_mean=float(broken.mean()),
                       unshared_p025_p975=np.percentile(broken, [2.5,97.5]).tolist(),
                       tokens_p50=np.median(lengths, axis=0).tolist())
        report[task] = summary
        print(task, "original, bag, reverse, shuffled", np.round(list(summary.values())[:4], 4),
              "median letters, gap, dense", summary["tokens_p50"], flush=True)
    (ROOT / "controls.json").write_text(json.dumps(report, indent=2) + "\n")
    (ROOT / "compact.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))


if __name__ == "__main__":
    main()
