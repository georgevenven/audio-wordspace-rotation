"""Rebuild the mechanistic comparisons from pooled features and raw interventions.

Offline. Only needs Python 3.11, NumPy and the files in the local research record.
This checks the interpretation of the records. It cannot validate a GPU execution.
"""
import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((BASE / path).read_text())


def rows(path):
    data = {}
    with (BASE / path).open() as f:
        for line in f:
            d = json.loads(line)
            k = tuple(d['key'])
            assert k not in data
            data[k] = d
    return data


def pick(values):
    return max(range(4), key=values.__getitem__)


def select_from_text():
    with np.load(BASE / 'heads/selected.npz', allow_pickle=False) as f:
        a = f['attention'][..., 4:].astype('d')
        target = f['gold']
    assert a.shape == (256, 52, 32, 4)
    hits = np.array([v[:, :, int(t)] for v, t in zip(a, target, strict=True)])
    score = ((4 * hits - a.sum(axis=-1)) / 3).mean(axis=0)
    order = sorted(np.ndindex(score.shape), key=score.__getitem__, reverse=True)
    selected = []
    for i, j in order:
        if sum(h[0] == i for h in selected) < 4:
            selected.append([i, j])
            if len(selected) == 16:
                break
    assigned = read('heads/selection.json')['heads']
    assert assigned['selected'] == selected
    assert assigned['four'] == selected[:4]
    s = {tuple(x) for x in selected}
    for k in ['matched', 'random']:
        assert not s.intersection(tuple(x) for x in assigned[k])
        assert sorted((i,j//16) for i,j in selected) == sorted((i,j//16) for i,j in assigned[k])
    print('Recovered all 16 sites from token attention only.')


def signal(base, patch, near):
    other = (near + 1) % 4
    displacement = np.subtract(patch, base)
    return float(displacement[other] - displacement[near])


def verify(basic):
    select_from_text()
    with np.load(BASE / 'induction/codes.npz', allow_pickle=False) as data:
        lookup = dict(zip(data['sources'], data['codes'].astype('d'), strict=True))
    lab = rows('heads/outputs.jsonl')
    assert len(lab) == 896
    if not basic:
        rot = rows('rotor/outputs.jsonl')
        choices = rows('free/out.jsonl')
        letter_ids = read('proof/format.json')['answer_tokens']
        assert len(rot) == 640 and len(choices) == 4480
    bound = defaultdict(list)
    turn = defaultdict(list)
    free = defaultdict(lambda: defaultdict(int))
    identifiers = set()
    queries = set()
    matches = set()
    with (BASE / 'proof/questions.csv').open() as f:
        for row in csv.DictReader(f):
            k = row['group'], row['item']
            assert k not in identifiers
            identifiers.add(k)
            r = lab[k]
            x = np.array([lookup[row[t]] for t in 'ABCDQ'])
            x -= x[:4].mean(axis=0)
            unit = x / np.linalg.norm(x, axis=1)[:, None]
            c = np.dot(unit[:4], unit[4])
            n = pick(c)
            t = 'ABCD'.index(row['truth'])
            assert np.allclose(r['scores']['full'], r['scores']['donor'], rtol=0, atol=.001)
            if k[0] == 'zebra':
                continue
            queries.add(row['Q'])
            matches.add(k)
            scores = r['scores']
            origin = scores['original']
            for a in ['selected', 'mass', 'matched', 'random', 'four', 'donor']:
                bound[a + '_contrast'].append(signal(origin, scores[a], n))
                if a != 'donor':
                    candidate = pick(r['mass']['original'][a][-4:])
                    bound['original_' + a + '_letters_nearest'].append(int(candidate == n))
                    bound['original_' + a + '_letters_truth'].append(int(candidate == t))
            pairs = {tuple(p['pair']):p for p in r['swaps']}
            assert set(pairs) == set(combinations(range(4), 2))
            for (i, j), p in pairs.items():
                key = 'near' if n in (i, j) else 'other'
                for a in ['selected', 'mass', 'matched']:
                    v = np.subtract(p[a], origin)
                    val = (v[j] - v[i]) * (1 if c[i] >= c[j] else -1)
                    bound[a + '_swap_' + key].append(float(val))
                    bound[a + '_oriented_' + key].append(1. if val > 0 else 0. if val < 0 else .5)
            if basic:
                continue
            for a in ['span', 'centered', 'rigid', 'subspace', 'translated', 'broken', 'broken_t']:
                output = choices[k + (a,)]
                ids = output['top']
                raw = letter_ids.index(ids) if ids in letter_ids else -1
                assert raw == output['strict']
                if raw != -1:
                    assert pick(output['logits']) == raw and output['rank'] == 1
                free[a]['valid'] += int(raw >= 0)
                free[a]['strict'] += int(raw == t)
                free[a]['forced'] += int(pick(output['logits']) == t)
            assert choices[k + ('span',)]['input'] == r['primary_sha']
            item = rot[k]
            stages = item['scores']
            for a in ['random', 'rigid', 'subspace']:
                entry = choices[k + ('span' if a == 'random' else a,)]
                assert item['hashes'][a] == entry['input']
                assert abs(entry['mass'] - stages[a]['prob']) < .001
                np.testing.assert_allclose(entry['logits'], stages[a]['logits'], atol=.01, rtol=0)
            for g in ['selected', 'matched', 'mass']:
                label = 'rigid_into_random_' + g
                z = stages[label]['logits']
                shifted = stages[label + '_shift']['logits']
                turn['change_' + g].append(signal(z, shifted, n) - signal(origin, scores[g], n))
                turn['transfer_' + g + '_nearest'].append(int(pick(z) == n) - int(pick(origin) == n))
    assert (len(identifiers), len(matches), len(queries)) == (640, 600, 543)
    assert len(bound['selected_swap_near']) == len(bound['selected_swap_other']) == 1800
    checked = 0
    for path, table, column in [('heads', bound, 'readouts'), ('rotor', turn, 'metrics')]:
        if not table:
            continue
        ref = read(path + '/scores.json')['groups']['paper'][column]
        for k, values in table.items():
            assert abs(mean(values) - ref[k]['mean']) < 1e-9, (path, k, mean(values), ref[k]['mean'])
            checked += 1
    if not basic:
        z = read('free/scores.json')['combined']
        for a, rec in free.items():
            assert rec['valid'] == z['strict']['valid'][a]['right']
            for k in ['forced', 'strict']:
                assert rec[k] == z[k]['accuracy'][a]['right']
            checked += 3
    print('Verified', checked, 'aggregate values on 600 trials, 543 queries and 3,600 pair swaps.')


if __name__ == '__main__':
    verify('--basic' in sys.argv)
