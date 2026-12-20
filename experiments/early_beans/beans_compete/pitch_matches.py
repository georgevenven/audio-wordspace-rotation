"""Exploratory frequency-matched triplets built without reading model decisions."""
from collections import deque
import csv
import json
from math import log2
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def match_triplets(hz, gold):
    # Ascending median peak. The original hash order resolves ties.
    queues = [deque(sorted((hz[i], i) for i, c in enumerate(gold) if c == g))
              for g in '123']
    groups = []
    while all(queues):
        first = [q[0][0] for q in queues]
        if 12 * log2(max(first) / min(first)) <= 1.0:
            groups.append([q.popleft()[1] for q in queues])
        else:
            # Even the lowest available frequencies in the other classes are too high.
            queues[first.index(min(first))].popleft()
    return groups


def main():
    data = json.loads((ROOT/'evidence.json').read_text())
    with (ROOT/'scored.csv').open() as handle:
        labels = [(r['path'], r['gold'], r['species']) for r in csv.DictReader(handle)]
    assert [r['path'] for r in data] == [r[0] for r in labels]
    peak = [r['direct'][1] for r in data]
    y = [r[1] for r in labels]
    groups = match_triplets(peak, y)
    ids = [i for g in groups for i in g]
    assert len(ids) == len(set(ids)) and ids
    table = [{'rows_one_based': [i+1 for i in g], 'median_hz': [peak[i] for i in g]} for g in groups]
    with (ROOT/'blind.csv').open() as handle:
        preds = list(csv.DictReader(handle))
    assert [r['path'] for r in preds] == [r[0] for r in labels]
    out = dict(n=len(ids), species=len({labels[i][2] for i in ids}), triplets=table, methods={})
    print('Exploratory check:', len(groups), 'triplets in a one-semitone range,', out['species'], 'species')
    for key in preds[0]:
        if key == 'path':
            continue
        counts = [sum(preds[g[j]][key][0] == y[g[j]] for g in groups) for j in range(3)]
        out['methods'][key] = dict(counts=counts, correct=sum(counts), accuracy=sum(counts)/len(ids))
        print(key, sum(counts), counts, f'{sum(counts)/len(ids):.1%}')
    (ROOT/'pitch_matches.json').write_text(json.dumps(out, indent=1)+'\n')


if __name__ == '__main__':
    main()
