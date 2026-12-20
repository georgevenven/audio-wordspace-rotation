"""Can slower recording-level changes explain poor recovery from the main direction?"""
from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import eigh

from song_axis.develop import (ROOT, F, PILOT, FRAME, COMPLETE, check, jread, freeze, file_for,
                     csvout, bounds, profile, unit, interaction, corrected, evaluate)


def features(x, w):
    y = x - x.mean(0)
    yield 'input', y
    yield 'cosine', unit(y)
    for key, a in zip(('selected','matched','random','mass'), w):
        yield key, interaction(a)
    yield 'joined', np.concatenate([interaction(a) for a in w], axis=1)


def measure(gram):
    # The leading principal component is a direction in feature space.
    v, u = eigh(gram, subset_by_index=[len(gram)-1]*2)
    return u[:,0]*np.sqrt(v[-1])


def trace(source, scheme):
    z = source.astype('f') - source.mean(0)
    if scheme == 'unfiltered':
        y = z
    elif scheme == 'short':
        y = z - gaussian_filter1d(z, 20, axis=0)
    elif scheme == 'band':
        y = gaussian_filter1d(z, 2, axis=0) - gaussian_filter1d(z, 10, axis=0)
    else:
        raise ValueError(scheme)
    return measure(y @ y.T), y


def orient(p, z):
    active = p > np.mean(np.percentile(p,[5,95]))
    if active.all() or not active.any():
        return p
    contrast = np.mean(np.var(z[active], axis=0)) - np.mean(np.var(z[~active], axis=0))
    return p if contrast >= 0 else -p


def traces(source):
    x = source.astype('f') - source.mean(0)
    for scheme in ('unfiltered', 'short', 'band'):
        p, y = trace(x, scheme)
        p = orient(p, x)
        yield scheme, p
        if scheme != 'unfiltered':
            yield scheme+'/original', orient(x @ (y.T @ p), x)


def pilot():
    check(F/'exploration.sha256')
    data = jread(PILOT/'details.json')
    results = []
    scores = defaultdict(list)
    for c in COMPLETE:
        z = np.load(FRAME)[c]
        w = np.load(file_for(c,'bare'))['weights']
        for source, x in features(z, w):
            for task, signal in traces(x):
                for rule, p in [('none',signal),('gauss',gaussian_filter1d(signal,1))]:
                    events = bounds(p)
                    name = '/'.join([source,task,rule])
                    r = evaluate([[a,b,0] for a,b in events], data[c]['ref'])[0]
                    metrics = {k:r[k] for k in ('event_f1','f1_20','voiced_iou','silent_iou')}
                    scores[name].append(list(metrics.values()))
                    results.append(dict(clip=c, method=name, n=len(events), **metrics))
        print(c, len(results))
    csvout(F/'pulse-pilot.csv',results)
    freeze(F/'pilot.sha256', [F/'exploration.sha256',F/'pulses.py',F/'pulse-pilot.csv'])
    for source in ('input','cosine','selected','matched','random','mass','joined'):
        values = [(n,np.mean(rows,axis=0)) for n,rows in scores.items() if n.startswith(source+'/')]
        for name, numbers in sorted(values,key=lambda t:-t[1][0])[:2]:
            print(name, numbers.round(3))


if __name__ == '__main__':
    pilot()
