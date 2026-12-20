"""Interchange last-token activations across geometrically identical audio frames."""
import json
import sys

import numpy as np
from scipy.special import logsumexp

from common import ROOT, H, check, freeze

sys.path[:0] = [str(ROOT / sub) for sub in ('heads', 'orient')]
import arrange
from experiment import additional_group, read_existing, parity
from probe import Monitor, trial_readings

HERE = ROOT / 'rotor'
CONTROLS = ('selected', 'matched', 'mass')
FRAMES = ('random', 'rigid', 'subspace')


def plan():
    locks = [ROOT / rel for rel in ('heads/inputs.sha256', 'orient/beans.sha256', 'span/beans.sha256')]
    for path in locks:
        check(path)
    freeze(HERE / 'inputs.sha256', [*locks, HERE / 'run_study.py', HERE / 'measure.py',
                                   ROOT / 'docs/rotation-patch.md'])


def inputs():
    anchors = arrange.vocab()
    prior = {(g, i, 'random'): x for (g, i), x in trial_readings().items()}
    for r in map(json.loads, (ROOT / 'orient/beans.jsonl').open()):
        if r['key'][2] in FRAMES[1:]:
            prior[tuple(r['key'])] = r
    assert len(prior) == 640 * len(FRAMES)
    for g, i, v, frame in arrange.experiments('beans', anchors):
        placed = dict(arrange.package(v, frame, anchors, 'beans'))
        placed['random'] = arrange.mix(v, 1000) * (5 * arrange.NATIVE)
        rows = {a: prior.pop((g, i, a)) for a in FRAMES}
        for a in FRAMES[1:]:
            assert H(placed[a].tobytes()) == rows[a]['slot_sha']
        yield (g, i), placed, rows
    assert not prior


def validate():
    plan()
    assert sum(1 for _ in inputs()) == 640
    print('All orientations rebuilt for 640 episodes.')


def record(g, x, results, tag, source=None, mask=None):
    run = g.run(x, source, mask)
    total = float(logsumexp(g.out.astype(float)))
    prob = float(np.exp(logsumexp(run.logits.astype(float)) - total))
    assert 0 <= prob <= 1.00001 and np.isfinite(total)
    results[tag] = dict(logits=run.logits.astype(float).tolist(), prob=prob, top=int(np.argmax(g.out)))
    return run


def exchange(g, key, placed, prior, groups, archived):
    scores, checks, frames, activations = {}, {}, {}, {}
    for a in FRAMES:
        x = g.base.copy()
        x[g.where] = placed[a]
        frames[a] = x
        base = record(g, x, scores, a)
        checks[a] = parity(g, x, base, prior[a])
        changed = g.rotate(x)
        assert np.array_equal(changed[g.where], x[g.where])
        assert np.array_equal(np.flatnonzero(np.any(changed != x, axis=1)), g.symbols)
        alternative = record(g, changed, scores, a + '_shift')
        activations[a] = base.heads, alternative.heads
    assert H(frames['random'].tobytes()) == archived['primary_sha']
    assert H(g.rotate(frames['random']).tobytes()) == archived['donor_sha']
    for name, old in [('random', 'original'), ('random_shift', 'donor')]:
        np.testing.assert_allclose(scores[name]['logits'], archived['scores'][old], rtol=0, atol=.01)
    # A transfer from an identical run should leave the ordinary logits unchanged.
    h = record(g, frames['random'], scores, 'self', activations['random'][0], groups['selected'])
    self_gap = float(np.max(abs(h.logits - scores['random']['logits'])))
    assert self_gap < .015
    # Keep the random receiver identical for both successors of each intervention.
    for donor, receiver, masks in [('rigid', 'random', CONTROLS),
                                    ('subspace', 'random', ('selected',)),
                                    ('random', 'rigid', ('selected',))]:
        for suffix, values in zip(('', '_shift'), activations[donor], strict=True):
            for group in masks:
                tag = donor + '_into_' + receiver + '_' + group + suffix
                record(g, frames[receiver], scores, tag, values, groups[group])
    return dict(key=key, scores=scores, checks=checks, self_gap=self_gap,
                hashes={a: H(x.tobytes()) for a, x in frames.items()})


def main():
    check(HERE / 'inputs.sha256')
    check(ROOT / 'heads/locked.sha256')
    archived = read_existing(ROOT / 'heads/outputs.jsonl')
    groups = additional_group()
    path = HERE / 'outputs.jsonl'
    existing = read_existing(path)
    order = []
    with Monitor() as g, path.open('a', buffering=1) as out:
        for i, (key, placed, prior) in enumerate(inputs(), 1):
            order.append(key)
            if key in existing:
                d = existing.pop(key)
                assert all(d['hashes'][a] == prior[a]['vector_sha'] for a in FRAMES)
                continue
            result = exchange(g, key, placed, prior, groups, archived[key])
            print(json.dumps(result, separators=(',', ':'), allow_nan=False), file=out)
            if i == 1 or i % 40 == 0:
                print(i, '/', 640, g.report(), flush=True)
    assert not existing and list(read_existing(path)) == order and len(order) == 640
    freeze(HERE / 'locked.sha256', [path, HERE / 'inputs.sha256', ROOT / 'heads/locked.sha256'])


if __name__ == '__main__':
    if 'plan' in sys.argv:
        validate()
    else:
        main()
