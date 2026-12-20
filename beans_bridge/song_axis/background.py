"""Test the sign of activity without an amplitude trace or human examples."""
import csv
import sys
from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d

from pulses import (ROOT, F, FRAME, PILOT, COMPLETE, interaction, file_for, evaluate,
                    trace, orient, bounds, profile, csvout, check, freeze, jread)
from common import save
from validation import (NEW, F as INTERNAL, GROUPS, load, dataset, matrices, judge, summarize)

PRIMARY = 'full/selected'
PEERS = ['permuted/selected','random/selected','full/matched','full/random','full/mass',
         'full/joined','full/hybrid','input','input/smooth','old','energy','clock']


def signal(source, band=False):
    x = source.astype('f') - source.mean(0)
    p, y = trace(x, 'band' if band else 'unfiltered')
    p = orient(p, x)
    return orient(x @ (y.T @ p), x) if band else p


def regions(p):
    return bounds(gaussian_filter1d(p, 1))


def predict_clip(x, available):
    p = signal(x)
    out = {'input': profile(x, bounds(p), 3), 'input/smooth': profile(x, regions(p), 3)}
    for arm, w in available:
        joined = []
        for head, a in zip(GROUPS, w, strict=True):
            if arm != 'full' and head != 'selected':
                continue
            residual = interaction(a)
            stamps = regions(signal(residual))
            out[arm+'/'+head] = profile(residual, stamps, 3)
            if arm == 'full':
                joined.append(residual)
                if head == 'selected':
                    out['full/hybrid'] = profile(x, stamps, 3)
        if joined:
            features = np.concatenate(joined, axis=1)
            stamps = regions(signal(features, band=True))
            out['full/joined'] = profile(features, stamps, 3)
    return out


def plan():
    deps = [F/'pilot.sha256', INTERNAL/'validation.sha256', NEW/'grade-plan.sha256',
            ROOT/'docs/song-axis.md', F/'background.py']
    for p in deps[:3]:
        check(p)
    assert not (NEW/'reference.json').exists()
    ref = jread(PILOT/'details.json')
    target = {(r['clip'],r['method']):float(r['event_f1']) for r in csv.DictReader((F/'pulse-pilot.csv').open())}
    table = []
    metrics = defaultdict(list)
    for c in COMPLETE:
        x = np.load(FRAME)[c]
        w = np.load(file_for(c, 'bare'))['weights']
        predictions = predict_clip(x, [('full',w)])
        for name, events in predictions.items():
            report = evaluate(events, ref[c]['ref'])[0]
            kind = name.split('/')[-1] if name.startswith('full/') else 'input'
            key = kind + ('/band/original' if kind == 'joined' else '/unfiltered')
            key += '/none' if name == 'input' else '/gauss'
            if kind != 'hybrid':
                assert abs(target[c, key]-report['event_f1']) < 1.e-8, (name,c,report['event_f1'])
            metrics[name].append([report[k] for k in ('event_f1','joint_f1')])
            table.append(dict(clip=c,method=name,**report))
    csvout(F/'derived-pilot.csv',table)
    for m,y in metrics.items():
        print(m, np.mean(y, axis=0).round(4))
    freeze(F/'plan.sha256', deps+[F/'derived-pilot.csv'])


def predict():
    deps = [F/'plan.sha256', NEW/'attention.sha256']
    for p in deps:
        check(p)
    assert not (NEW/'reference.json').exists()
    captures = jread(NEW/'attention.json')
    path = F/'estimates.json'
    data = jread(path) if path.exists() else {}
    for c in dataset():
        if c in data:
            continue
        assert not (NEW/'reference.json').exists()
        data[c] = predict_clip(load(c), matrices(c, captures))
        save(path, data, True)
        print(c,len(data),len(data[c]))
    assert len(data) == 90
    freeze(F/'estimates.sha256', [*deps,path])


def report():
    deps = [F/'estimates.sha256', INTERNAL/'units.sha256', NEW/'grade-audit.sha256']
    for p in deps:
        check(p)
    refs = jread(NEW/'reference.json')['clips']
    internal = jread(INTERNAL/'units.json')
    calls = jread(NEW/'calls.json')
    rows = []
    metadata = dataset()
    metrics = ('event_f1', 'joint_f1', 'f1_20', 'voiced_iou', 'silent_iou')
    tables = {m:[] for m in metrics}
    for c, methods in jread(F/'estimates.json').items():
        methods.update(old=internal[c]['full/selected/own_three'],
                       energy=internal[c]['input/ward_three'],clock=calls[c]['full']['units'])
        assert set(methods) == set([PRIMARY, *PEERS])
        result = {}
        for k, events in methods.items():
            raw = dict(units=events, proposals=len(events), bad=[], ended=True)
            row = judge(k, raw, refs[c])
            result[k] = {m:row[m] for m in metrics}
            rows.append(dict(clip=c, method=k, proposals=len(events), **result[k]))
        for m in metrics:
            tables[m].append(dict(clip=c, **{k:r[m] for k,r in result.items()}))
    summary = {}
    for m, records in tables.items():
        a = summarize(records,metadata,[PRIMARY,*PEERS],PRIMARY,PEERS)
        summary[m] = a
        print(m,{k:round(z['clips'],4) for k,z in a['means'].items()})
    save(F/'summary.json',summary)
    csvout(F/'recordings.csv',rows)
    freeze(F/'outcomes.sha256', [F/'summary.json',F/'recordings.csv',*deps])


if __name__ == '__main__':
    {'plan':plan, 'predict':predict, 'report':report}[sys.argv[1]]()
