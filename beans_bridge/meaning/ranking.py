"""Analyze ranking quality after scoring frozen call detections."""
from pathlib import Path
import csv
import json
import numpy as np
from scipy.stats import rankdata

from common import ROOT, check, freeze, jread, save

M = ROOT / 'meaning'
ARMS = ('full', 'acoustic', 'names')
TASKS = ('alarm-call-presence', 'flight-call-presence', 'begging-call-presence', 'call-type-fixed-vocab')
TAGS = ('alarm call', 'flight call', 'begging call', 'song', 'call')


def measure(target, values, coverage):
    positives = values[target]
    negatives = values[~target]
    pairs = positives[:, None] - negatives
    auc = float(np.mean((pairs > 0) + .5 * (pairs == 0)))
    rank_sum = np.sum(rankdata(values)[target])
    n = len(positives)
    assert abs((rank_sum - n * (n + 1) / 2) / len(negatives) / n - auc) < 1.e-10
    return dict(roc_auc=auc, n=len(values), positives=n,
                median_present=float(np.median(positives)), median_absent=float(np.median(negatives)),
                mean_unassigned=float(np.mean(1 - coverage)), assigned_yes=int(np.sum(values >= 0)))


def f1(pred, gold):
    hits = np.sum(pred & gold, axis=0)
    return float(np.mean(2. * hits / np.maximum(1, pred.sum(axis=0) + gold.sum(axis=0))))


def run():
    check(M / 'call_predictions.sha256')
    files = [Path(__file__), ROOT / 'docs/call-ranking.md', M / 'call_predictions.sha256']
    result = {}
    for arm in ARMS:
        folder = M / 'calls' / arm
        check(folder / 'answers.sha256')
        with (folder / 'answers.jsonl').open() as f:
            stored = {r['key']: r for r in map(json.loads, f)}
        assert len(stored) == 8560
        result[arm] = {}
        for name in TASKS:
            path = M / 'reports' / name
            files.extend([path.with_suffix('.csv'), path.with_suffix('.json')])
            with path.with_suffix('.csv').open() as f:
                rows = list(csv.DictReader(f))
            scores = jread(path.with_suffix('.json'))['scores']
            multi = name == TASKS[-1]
            labels = TAGS if multi else ('Yes',)
            stats = {}
            evidence, answers = [], []
            for j, tag in enumerate(labels):
                cells = [stored.pop(r['id'] + ('|' + str(j) if multi else '')) for r in rows]
                assert all(r['symbols'] == ['Yes', 'No'] for r in cells)
                margin = np.array([r['logits'][0] - r['logits'][1] for r in cells])
                coverage = np.exp([r['logmass'] for r in cells])
                get = (lambda s: tag in s.lower().split(', ')) if multi else (lambda s: s.strip().lower() == 'yes')
                truth = np.array([get(r['gold']) for r in rows])
                np.testing.assert_array_equal(margin >= 0., [get(r[arm]) for r in rows])
                stats[tag] = measure(truth, margin, coverage)
                evidence.append(margin)
                answers.append(truth)
            y = np.stack(answers, axis=1)
            z = np.stack(evidence, axis=1)
            if multi:
                order = np.argsort(np.argsort(-z, axis=1, kind='stable'), axis=1)
                decisions = dict(zero=z >= 0, one=order == 0, two=order <= 1, all=order >= 0)
                rates = {k: f1(v, y) for k, v in decisions.items()}
                assert abs(rates['zero'] - scores[arm]['score']) < 1.e-10
                assert abs(rates['all'] - scores['always_all']['score']) < 1.e-10
                stats['macro_f1'] = rates
            else:
                assert abs(float(np.mean((z >= 0) == y)) - scores[arm]['score']) < 1.e-10
            result[arm][name] = stats
            print(arm, name, [round(v['roc_auc'], 3) for k,v in stats.items() if k != 'macro_f1'],
                  {k: round(v, 4) for k,v in stats.get('macro_f1', {}).items()})
        assert not stored
    save(M / 'rankings.json', result)
    freeze(M / 'rankings.sha256', files + [M / 'rankings.json'])


if __name__ == '__main__':
    run()
