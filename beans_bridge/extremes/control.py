"""Direct pitch rules from the six printed frequency landmarks, without a text prior."""
import csv
import math
import re
from statistics import median

import numpy as np

from common import ROOT, S, T3, check, freeze, jread, save

HERE = ROOT / 'extremes'
TASKS = {'high': T3[2], 'low': T3[4]}
RULES = ('median', 'peak', 'band_edge', 'mean_log', 'median_log', 'reliable')
MODELS = ('glimmer', 'anonymous', 'confidence', 'text', 'rotated_bands', 'rotated_names')
BAND = re.compile(r'strong band (\d+)–(\d+) Hz, peak (\d+) Hz, median (\d+) Hz, extent (\d+)–(\d+) Hz')


def decide(row):
    high = row['task'] == 'high'
    sign = 1 if high else -1
    candidates = []
    for index, name in enumerate(row['names']):
        support, band = row['measured'][name]
        if not band:
            assert support == 'no recognizer entry'
            continue
        weight = max(int(support.split(' ')[1]), 1)
        hz = list(map(int, BAND.fullmatch(band).groups()))
        logs = [math.log(max(1, f)) for f in hz]
        center = sum(logs) / len(logs)
        values = [sign * m for m in (logs[3], logs[2], logs[high], center, median(logs))]
        values.append(sign * center + math.log(weight) / 8)
        candidates.append((values, weight, -index))
    if not candidates:
        return {rule: 'A' for rule in RULES}
    def choose(i):
        winner = max((values[i], w, neg) for values, w, neg in candidates)
        return 'ABCD'[-winner[-1]]
    return {rule: choose(i) for i, rule in enumerate(RULES)}


def make_predictions():
    check(HERE / 'predictions.sha256')
    design = jread(HERE / 'design.json')
    predictions = {k: decide(v) for k, v in design['rows'].items()}
    save(HERE / 'control.json', predictions, True)
    freeze(HERE / 'control.sha256', [HERE / 'control.json', HERE / 'design.json', ROOT / 'docs/pitch-control.md',
                                    HERE / 'predictions.sha256', HERE / 'control.py'])


def summarize(keys, golden, pred, rows):
    methods = RULES + MODELS
    assert len(keys) == len(set(rows[ids[0]]['clip'] for ids in keys))
    correct = {}
    for model in methods:
        correct[model] = np.array([all(pred[i][model] == golden[i] for i in ids) for ids in keys], int)
    rng = np.random.default_rng(170608)
    stats = {k: int(sum(v)) for k, v in correct.items()}
    diff = correct['glimmer'] - correct['reliable']
    boots = []
    for offset in range(0, 9999, 200):
        indices = rng.integers(len(keys), size=(min(200, 9999 - offset), len(keys)))
        boots.extend(diff[indices].mean(1))
    result = dict(n=len(keys), right=stats, glimmer_minus_reliable=dict(
        difference=float(diff.mean()), interval=np.quantile(boots, [.025, .975]).tolist(),
        wins=int(sum(diff > 0)), losses=int(sum(diff < 0))))
    if len(keys[0]) == 2:
        def species(k, letter):
            return rows[k]['names']['ABCD'.index(letter)]
        def same(model):
            def get(k):
                return species(k, golden[k] if model is None else pred[k][model])
            return np.array([get(i) == get(j) for i, j in keys])
        reference_same = same(None)
        result['same_species'] = dict(n=int(sum(reference_same)), predicted={m: int(sum(same(m))) for m in methods},
                                      right={m: int(sum(correct[m][reference_same])) for m in methods})
        result['different_species'] = dict(n=int(sum(~reference_same)),
                                           right={m: int(sum(correct[m][~reference_same])) for m in methods})
        result['reordered'] = sum(rows[i]['names'] != rows[j]['names'] for i, j in keys)
    return result


def score():
    check(HERE / 'control.sha256')
    check(HERE / 'scores.sha256')
    original = jread(HERE / 'scores.json')
    design = jread(HERE / 'design.json')
    rows = design['rows']
    simple = jread(HERE / 'control.json')
    glm = jread(HERE / 'predictions.json')
    assert rows.keys() == simple.keys() == glm.keys()
    pred = {k: dict(glm[k], **simple[k]) for k in rows}
    gold = {}
    tests = {}
    for task, name in TASKS.items():
        with (S / 'reports' / (name + '.csv')).open() as stream:
            for item in csv.DictReader(stream):
                uid = item['id']
                assert uid not in gold and rows[uid]['clip'] == item['audio']
                assert rows[uid]['task'] == task
                gold[uid] = item['gold']
        tests[task] = [(uid,) for uid in rows if rows[uid]['task'] == task]
    assert rows.keys() == gold.keys()
    tests['both'] = [(v['high'], v['low']) for v in design['both']]
    for h, l in tests['both']:
        assert rows[h]['clip'] == rows[l]['clip'] and rows[h]['measured'] == rows[l]['measured']
    metrics = {k: summarize(v, gold, pred, rows) for k, v in tests.items()}
    for k, result in metrics.items():
        for m in MODELS:
            assert result['right'][m] == original[k][m]['right']
        print(k, result)
    save(HERE / 'rule-check.json', metrics)
    freeze(HERE / 'rule-check.sha256', [HERE / 'control.sha256', HERE / 'scores.sha256',
                                         HERE / 'rule-check.json'])


if __name__ == '__main__':
    make_predictions()
    score()
