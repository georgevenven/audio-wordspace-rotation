"""Reconstruct phrase repeats from the frozen free outputs without new model calls."""
from collections import defaultdict
from itertools import combinations
import sys

import numpy as np

from common import ROOT, check, freeze, jread, save
from metrics import csvout
sys.path.insert(0, str(ROOT / 'new_songs'))
from decisions import F as NEW, dataset
from parse_states import ward
from scores import temporal, judge
from summaries import compare, pair

F = ROOT / 'song_motifs'
THIRDS = ROOT / 'song_thirds'
INTERNAL = ROOT / 'song_internal'
VIEWS = ('primary', 'alternative', 'repeat', 'honest', 'ordered')
COMPARE = ('primary', 'printed', 'control', 'honest', 'ordered', 'ward', 'trajectory',
           'consensus', 'row_order', 'medoid', 'bare', 'full', 'permuted', 'other')
PHRASES = {'three': (3, False), 'two': (2, False), 'four': (4, False), 'trill': (3, True)}
TIMING_FREE = ('bare', 'full', 'permuted', 'other')


def one_hot(types):
    index = {}
    codes = [index.setdefault(t if t is not None else ('absent', i), len(index))
             for i, t in enumerate(types)]
    return np.eye(len(index))[codes]


def combine(views):
    observed = np.array([[s is not None for s in v] for v in views])
    eligible = observed.any(axis=0)
    features = [one_hot(row) for row in views]
    merged = np.concatenate(features, axis=1)
    tags = [None] * len(eligible)
    if eligible.any():
        labels = ward(merged[eligible])
        for i, name in zip(np.flatnonzero(eligible), labels, strict=True):
            tags[i] = name
    relations = np.stack([(v @ v.T).astype(bool) for v in features])
    distances = (relations[:, None] != relations[None]).sum(axis=(1, 2, 3)) // 2
    return tags, int(distances.argmin()), distances.tolist()


def fill(times, labels):
    assert len(times) == len(labels)
    return [[a, b, s] for (a, b), s in zip(times, labels, strict=True)]


def predict():
    deps = [F/'plan.sha256', NEW/'calls.sha256', INTERNAL/'units.sha256', THIRDS/'decisions.sha256']
    for path in deps:
        check(path)
    assert not (NEW/'reference.json').exists()
    base = jread(NEW/'calls.json')
    internal = jread(INTERNAL/'units.json')
    three = jread(THIRDS/'decisions.json')
    order = jread(NEW/'prompts.json')
    triple_order = jread(THIRDS/'plan.json')
    data = {}
    for clip, saved in base.items():
        times = [e[:2] for e in saved['ward']['units']]
        assert times == triple_order[clip]['times']
        outputs = dict(saved, ordered=three[clip]['ordered'])
        actual, printed = [], []
        for key in VIEWS:
            lab = outputs[key]['labels']
            act = fill(times, lab)
            assert [r for r in act if r[2] is not None] == outputs[key]['units']
            indices = (triple_order[clip] if key == 'ordered' else order[clip][key])['order']
            assert sorted(indices) == list(range(len(times)))
            actual.append(lab)
            printed.append([lab[i] for i in indices])
        assert printed[0] == outputs['printed']['labels']
        assert printed[-1] == three[clip]['printed']['labels']
        combined, choice, losses = combine(actual)
        wrong = combine(printed)[0]
        records = {k: outputs[k]['units'] for k in TIMING_FREE + ('ward',)}
        for key in ('primary', 'printed', 'control', 'honest', 'ordered'):
            records[key] = fill(times, outputs[key]['labels'])
        records.update(trajectory=internal[clip]['input/ward_three'],
                       consensus=fill(times, combined), medoid=fill(times, actual[choice]),
                       row_order=fill(times, wrong))
        assert sorted(records) == sorted(COMPARE)
        for k, row in records.items():
            if k not in TIMING_FREE:
                assert [unit[:2] for unit in row] == times
        data[clip] = dict(predicted=records, chosen=VIEWS[choice], losses=losses)
    assert len(data) == 90
    p = F/'declared.json'
    save(p, data, True)
    freeze(F/'declared.sha256', [*deps, p])
    print('Sealed', len(data), 'recordings and', len(COMPARE), 'methods')


def signature(phrase):
    table = {}
    return tuple(table.setdefault(t, len(table)) for t in phrase)


def repeats(events, length, trill=False):
    groups = defaultdict(list)
    for j in range(len(events) - length + 1):
        run = tuple(e[2] for e in events[j:j+length])
        if None in run or (len(set(run)) == 1) != trill:
            continue
        groups[run].append(j)
    return {(a, b, signature(run)) for run, starts in groups.items()
            for a, b in combinations(starts, 2) if a + length <= b}


def matched_pairs(p, r, mapping, length, trill=False):
    truth = repeats(r, length, trill)
    proposed = repeats(p, length, trill)
    def start(i):
        j = mapping.get(i)
        if j is None or any(mapping.get(i+t) != j+t for t in range(1, length)):
            return None
        return j
    hits = {(start(i), start(j), tags) for i, j, tags in proposed} & truth
    n, m, h = len(truth), len(proposed), len(hits)
    return dict(true=n, predicted=m, hit=h, f1=2*h/(n+m) if n else None)


def tests():
    rows = {}
    for s in ['ABABAB', 'XYXXYX', 'ABXABX', 'XYXXYY', 'AAAAAA', 'ABAABA', 'ABCABC', 'ABABA']:
        rows[s] = [[i*10, i*10+9, v] for i, v in enumerate(s)]
    same = dict(enumerate(range(6)))
    base = rows['ABAABA']
    f = lambda v: matched_pairs(rows[v], base, same, 3)['hit']
    assert f('XYXXYX') == 1 and f('ABCABC') == 0 and f('XYXXYY') == 0
    assert matched_pairs(rows['ABXABX'], rows['ABCABC'], same, 3)['hit'] == 1
    assert not repeats(rows['ABABA'], 3)
    assert not repeats(rows['AAAAAA'], 3) and len(repeats(rows['AAAAAA'], 3, True)) == 1
    assert matched_pairs(base, base, {**same, 2: 3}, 3)['hit'] == 0
    damaged = [r[:] for r in base]
    damaged[2][2] = None
    assert not repeats(damaged, 3)
    assert len(repeats(rows['ABABAB'], 2)) == 4
    assert matched_pairs([], [], {}, 3)['f1'] is None
    a, b = list('ABABAB'), list('XYXYXY')
    labels, chosen, loss = combine([a, b, list('AAABBB')])
    assert signature(labels) == signature(a) and chosen == 0 and loss[0] == loss[1]
    assert combine([[None] * 5] * 5)[0] == [None] * 5
    assert combine([a + [None], b + [None]])[0][-1] is None
    print('Synthetic repeat, order, omission, type equivalence and medoid tests passed.')


def plan():
    deps = [NEW/'grade-plan.sha256', THIRDS/'plan.sha256', INTERNAL/'validation.sha256',
            F/'read.py', ROOT/'docs/song-motifs.md', ROOT/'song_states/parse_states.py']
    for p in deps[:3]:
        check(p)
    assert not (NEW/'reference.json').exists()
    freeze(F/'plan.sha256', deps)


def by_method(rows, key):
    groups = defaultdict(dict)
    for row in rows:
        groups[row['method']][row['clip']] = row[key]
    return groups


def summary(rows, key, baseline, controls, metadata):
    data = by_method(rows, key)
    result = {}
    for m, values in data.items():
        points = compare(values, metadata)
        kept = [n for n in rows if n['method'] == m]
        if key == 'f1':
            n, k, h = [sum(v[w] for v in kept) for w in ('true', 'predicted', 'hit')]
            result[m] = dict(true=n, claimed=k, hit=h, pooled=2*h/(n+k) if n+k else None,
                             precision=h/k if k else None, recall=h/n if n else None,
                             negatives=sum(v['true'] == 0 for v in kept),
                             false_positives=sum(v['true'] == 0 and v['predicted'] > 0 for v in kept))
        else:
            result[m] = dict(missing=sum(v['proposals']-v['n_units'] for v in kept))
        result[m].update({k: points[k] for k in ('n','birds','clip_mean','bird_mean','by_species','ci95') if k in points})
    differences = {m: compare(pair(data[baseline], data[m]), metadata) for m in controls}
    return dict(methods=result, baseline=baseline, differences=differences)


def report():
    deps = [F/'declared.sha256', NEW/'grade-audit.sha256']
    for path in deps:
        check(path)
    refs = jread(NEW/'reference.json')['clips']
    meta = dataset()
    forecasts = jread(F/'declared.json')
    grades = {(row['clip'], row['method']): row['joint_f1'] for row in jread(NEW/'grades.json')}
    joint = []
    phrases = defaultdict(list)
    for c, bundle in forecasts.items():
        gold = refs[c]['ref']
        for method, events in bundle['predicted'].items():
            i = dict(clip=c, method=method, bird=meta[c]['bird'], species=meta[c]['dataset'])
            mapping = temporal(events, gold)[0]
            decoded = dict(units=[e for e in events if e[2] is not None],
                           proposals=len(events), bad=[], ended=True)
            scores = judge(method, decoded, refs[c])
            joint.append(dict(**i, **scores))
            if method in ('primary','printed','ward','honest','control','full','bare'):
                assert scores['joint_f1'] == grades[c, method]
            for name, config in PHRASES.items():
                value = matched_pairs(events, gold, mapping, *config)
                phrases[name].append(dict(**i, **value))
    a = summary(joint, 'joint_f1', 'consensus',
                ['primary', 'medoid', 'row_order', 'ward', 'trajectory'], meta)
    b = {k: summary(rows, 'f1', 'primary', ['printed', 'control', 'consensus', 'trajectory'], meta)
         for k, rows in phrases.items()}
    paths = [F/'summary.json', F/'assignments.csv', F/'repeats.csv']
    save(paths[0], dict(joint=a, phrases=b))
    # Report assignment coverage. Grammar validation belongs to the original evaluations.
    csvout(paths[1], [{k: row[k] for k in ('clip','method','bird','species','joint_f1','n_units',
                                           'proposals','n_ref','typed','timed','types')} for row in joint])
    csvout(paths[2], [dict(length=k, **r) for k, rows in phrases.items() for r in rows])
    freeze(F/'results.sha256', paths+deps)
    for method in COMPARE:
        r = b['three']['methods'][method]
        print(method, round(a['methods'][method]['clip_mean'], 4), r['hit'], r['claimed'], r['true'],
              r.get('clip_mean'), r.get('bird_mean'))


if __name__ == '__main__':
    tests()
    if sys.argv[1] != 'test':
        {'plan': plan, 'predict': predict, 'report': report}[sys.argv[1]]()
