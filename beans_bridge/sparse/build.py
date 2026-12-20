"""Reveal Glimmer labels on a subset of channels. Use Perch geometry for the rest."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import re
import time

import numpy as np
from scipy.special import softmax

from common import ROOT, P, D, LABELS, Path, check, freeze, hashfile, jread, save

HERE = ROOT / 'sparse'
CAT = ROOT / 'catalog'
TOTAL = 14795
BUDGETS = [32, 128, 512, 1024, 4096, TOTAL]
SEEDS = range(19470, 19480)
PRIOR = np.array([1367553, 55051, 15389, 63366]) / 1542778
SPEEDS = ('t2', 't2down', 't2up')
HEAD = ROOT / 'cache/perch_head.npz'
OTHER = 4


def unit(data):
    d = np.linalg.norm(data, axis=1, keepdims=True)
    if not ((d > 0).all() and np.isfinite(d).all()):
        raise ValueError('Invalid prototype direction')
    return data / d


def plan():
    inputs = [ROOT / 'docs/sparse-names.md', HERE / 'build.py', HERE / 'grade.py', HERE / 'test.py',
              CAT / 'dictionary/answers.sha256', CAT / 'dictionary/inputs.sha256', CAT / 'probabilities.json',
              ROOT / 'bridge/perch.py', P / 'locked.sha256', CAT / 'taxonomy-locked.sha256']
    freeze(HERE / 'plan.sha256', inputs + [D / (k + '.json') for k in LABELS])


def vectors():
    with np.load(HEAD, allow_pickle=False) as f:
        w, a = f['w'], f['a']
    assert w.shape == (TOTAL, 4, 1536) and a.shape == w.shape[:2] and a.min() >= 0
    values = np.einsum('nkd,nk->nd', w, a)
    return unit(values - values.mean(axis=0))


def language():
    check(CAT / 'dictionary/answers.sha256')
    check(CAT / 'dictionary/inputs.sha256')
    data = np.full((TOTAL, 5), np.nan)
    with (CAT / 'dictionary/answers.jsonl').open() as stream:
        for record in map(json.loads, stream):
            pos = int(record['key'])
            assert 0 <= pos < TOTAL and np.isnan(data[pos]).all()
            assert record['symbols'] == list('ABCDE')
            assert record['top'] == 'ABCDE'[np.argmax(record['logits'])]
            data[pos] = record['logits']
    assert np.isfinite(data).all()
    return data


def winners(labels):
    if labels.shape[1] == 0:
        return np.full(len(labels), OTHER)
    votes = np.stack([(labels == k).sum(axis=1) for k in range(4)], axis=1)
    sizes = np.take_along_axis(votes, labels, axis=1)
    return labels[np.arange(len(labels)), sizes.argmax(axis=1)]


def propagate(bank, indices, revealed, seed):
    """This routine has no access to any hidden names or labels."""
    valid = revealed < OTHER
    anchor = indices[valid]
    y = revealed[valid]
    if not len(anchor):
        raise ValueError('No usable anchors')
    visible = np.full(len(bank), OTHER, dtype=int)
    visible[anchor] = y
    shuffled = np.random.default_rng(seed + 8000).permutation(y)
    means = np.stack([bank[anchor[y == k]].mean(0) if k in y else np.zeros(bank.shape[1])
                      for k in range(4)]).astype(np.float32)
    active = np.unique(y)
    centers = unit(means[active])
    by_group = active[np.argmax(bank @ centers.T, axis=1)]
    by_group[anchor] = y
    # Self matches are explicitly removed before the leave-one-out vote.
    neighbors = np.empty((len(bank), min(len(anchor), 5)), dtype=int)
    lookup = np.full(len(bank), -1)
    lookup[anchor] = np.arange(len(anchor))
    source = bank[anchor].T.copy()
    for first in range(0, len(bank), 384):
        last = min(first + 384, len(bank))
        scores = bank[first:last] @ source
        here = lookup[first:last]
        is_anchor = np.flatnonzero(here >= 0)
        scores[is_anchor, here[is_anchor]] = -np.inf
        k = neighbors.shape[1]
        near = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        values = np.take_along_axis(scores, near, axis=1)
        order = np.lexsort((near, -values), axis=1)
        neighbors[first:last] = np.take_along_axis(near, order, axis=1)
    loo = winners(y[neighbors])
    if len(y) <= 5:
        loo[anchor] = winners(y[neighbors[anchor, :-1]])
    primary = loo.copy()
    primary[anchor] = y
    single = y[neighbors[:, 0]]
    single[anchor] = y
    broken = winners(shuffled[neighbors])
    broken[anchor] = shuffled
    return dict(vote=primary, direct=visible, single=single, omit_self=loo,
                shuffled=broken, centroid=by_group)


def full_names(logits):
    names = jread(CAT / 'names.json')
    genus = defaultdict(list)
    closed = np.full(TOTAL, OTHER, dtype=int)
    pooled = closed.copy()
    for i, name in enumerate(names):
        if re.fullmatch('[A-Z][a-z]+ [a-z]+', name):
            closed[i] = logits[i, :4].argmax()
            genus[name.split()[0]].append(i)
    for members in genus.values():
        pooled[members] = logits[members, :4].mean(0).argmax()
    return dict(closed=closed, genus=pooled)


def mapping():
    bank = vectors()
    logits = language()
    keys, outputs = [], []
    start = time.monotonic()
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(TOTAL)
        for n in BUDGETS:
            if n == TOTAL and seed != SEEDS.start:
                continue
            indices = order[:n]
            revealed = logits[indices].argmax(1)
            methods = propagate(bank, indices, revealed, seed)
            for label, values in methods.items():
                keys.append(dict(method=label, n=n, seed=seed))
                outputs.append(values.astype(np.uint8))
        print('Dictionary draw', seed, round(time.monotonic() - start, 2), flush=True)
    # Separate text control, only once all sparse lookups are complete.
    for label, values in full_names(logits).items():
        keys.append(dict(method=label, n=TOTAL, seed=SEEDS.start))
        outputs.append(values.astype(np.uint8))
    return keys, np.stack(outputs)


def pooled(stem):
    answer = np.zeros(TOTAL)
    silent = False
    for view, weight in zip(SPEEDS, (.5, .25, .25), strict=True):
        with np.load(ROOT / 'cache' / view / (stem + '.npz'), allow_pickle=False) as f:
            logits = f['l'].astype(float)
            if view == SPEEDS[0]:
                silent = not np.any(f['peak'] > 1e-9)
        assert logits.shape[1] == TOTAL
        answer += weight * softmax(logits, axis=1).mean(axis=0)
    assert abs(answer.sum() - 1.) < 1e-7
    if silent:
        answer.fill(0)
    return answer


def build():
    plan()
    check(HERE / 'plan.sha256')
    keys, maps = mapping()
    assert maps.shape == (308, TOTAL) and maps.max() <= OTHER
    previous = jread(CAT / 'probabilities.json')
    stems = sorted(previous)
    assert len(stems) == 3733
    with ThreadPoolExecutor(max_workers=3) as executor:
        probs = np.stack(list(executor.map(pooled, stems)))
    full = keys.index(dict(method='direct', seed=SEEDS.start, n=TOTAL))
    reference = np.array([previous[s]['hard'] for s in stems])
    masses = np.stack([probs @ (maps == j).astype(float).T for j in range(4)], axis=2)
    error = float(np.max(np.abs(masses[:, full] - reference)))
    assert error < 1e-10
    np.testing.assert_array_equal(masses[:, full] > PRIOR, reference > PRIOR)
    print('Full hard lookup, largest probability error', error)
    top = probs.argmax(axis=1)
    top[probs.max(axis=1) == 0] = -1
    save(HERE / 'design.json', dict(specs=keys, stems=stems, head_sha256=hashfile(HEAD),
                                    error=error, max_channel=top.tolist()), True)
    np.savez_compressed(HERE / 'predictions.npz', assignments=maps, yes=masses > PRIOR,
                        flat=masses > .25)
    freeze(HERE / 'predictions.sha256', [HERE / 'predictions.npz', HERE / 'design.json', HERE / 'plan.sha256'])


if __name__ == '__main__':
    build()
