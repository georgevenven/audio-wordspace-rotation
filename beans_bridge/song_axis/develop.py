"""Explore reading a common background state from the raw attention of the bare input."""
from collections import defaultdict
import sys

import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import uniform_filter1d
from common import ROOT, freeze, check, save, jread
sys.path.insert(0, str(ROOT/'song_internal'))
from events import (profile, bounds, unit, corrected, interaction, csvout, file_for,
                    FRAME, PILOT, COMPLETE, evaluate)

F = ROOT / 'song_axis'


def kernels(z, w):
    raw = z.astype('f')
    raw = raw - raw.mean(0)
    norm = unit(raw)
    yield 'raw', raw @ raw.T
    yield 'cos', norm @ norm.T
    yield 'lag', corrected(w)
    yield 'center', interaction(w)


def axis(k, normalize):
    """Dominant direction of rows. No signal other than the input kernel is used."""
    m = k - k.mean(0)
    if normalize:
        m = unit(m)
        m = m - m.mean(0)
    values, vectors = eigh(m @ m.T, subset_by_index=(len(k)-1, len(k)-1))
    p = vectors[:, 0] * np.sqrt(values[0])
    return p, m


def contrast(p, m, sign):
    """Ambient spread vs. local drift vs. angular agreement as candidate rules for sign."""
    u = unit(m)
    middle = np.mean(np.percentile(p, [5,95]))
    active = p > middle
    def test(t):
        if sign == 'magnitude':
            return np.mean(np.linalg.norm(m[t], axis=1))
        if sign == 'diversity':
            return np.mean(np.var(m[t], axis=0))
        if sign == 'direction':
            return np.mean(np.var(u[t], axis=0))
        if sign == 'drift':
            good = t[:-1] & t[1:]
            return np.median(np.linalg.norm(np.diff(m, axis=0)[good], axis=1)) if good.any() else 0.
        raise KeyError(sign)
    return p if test(active) > test(~active) else -p


def radius(k):
    """Dispersion around the densest group using no eigensystem."""
    x = k - k.mean(0)
    r = (x*x).sum(1)
    d = r + r[:, None] - 2*x@x.T
    nn = np.partition(d, 99, axis=1)[:, :100]
    typical = np.argsort(nn.mean(axis=1))[:100]
    return np.linalg.norm(x-x[typical].mean(0), axis=1)


def trials(k):
    yield 'radius', radius(k)
    for normalization in [False, True]:
        p, m = axis(k, normalization)
        name = 'normal' if normalization else 'natural'
        for method in ['direction','diversity','drift','magnitude']:
            yield name + '/' + method, contrast(p, m, method)
        # Both orientations are recorded solely to diagnose sign ambiguity in development.
        yield name + '/plus', p
        yield name + '/minus', -p


def timing(p, method):
    if method == 'box':
        return bounds(uniform_filter1d(p, 3, mode='nearest'))
    if method == 'cut':
        return bounds(p)
    raise KeyError(method)


def pilot():
    check(PILOT/'scores.sha256')
    check(ROOT/'song_attention/observed.sha256')
    data = jread(PILOT/'details.json')
    times, rows = {}, []
    scores = defaultdict(list)
    for c in COMPLETE:
        z = np.load(FRAME)[c]
        w = np.load(file_for(c,'bare'))['weights'][0]
        times[c] = {}
        for source, matrix in kernels(z, w):
            for key, p in trials(matrix):
                for rule in ('box', 'cut'):
                    t = timing(p, rule)
                    name = '/'.join([source,key,rule])
                    times[c][name] = t
                    r = evaluate([[s,e,0] for s,e in t], data[c]['ref'])[0]
                    results = {k:r[k] for k in ('event_f1','f1_20','voiced_iou','silent_iou')}
                    scores[name].append(list(results.values()))
                    rows.append(dict(clip=c,method=name,proposals=len(t),**results))
        print(c, len(rows))
    csvout(F/'pilot.csv', rows)
    save(F/'proposals.json',times, True)
    freeze(F/'exploration.sha256', [PILOT/'scores.sha256', ROOT/'song_internal/events.sha256',
        ROOT/'song_attention/observed.sha256', F/'develop.py', F/'pilot.csv', F/'proposals.json'])
    for v in ['raw','cos','lag','center']:
        group = [(np.mean(x,axis=0),name) for name,x in scores.items() if name.startswith(v)]
        for numbers, name in sorted(group,key=lambda item:-item[0][0])[:5]:
            print(name, numbers.round(3))


if __name__ == '__main__':
    pilot()
