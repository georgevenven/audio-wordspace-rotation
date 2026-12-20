"""Assign labels to synthetic dictionary items and ask for the matching natural sound."""
import sys
import json
from collections import Counter

import numpy as np

from affine import project, unit, NoDirection, check_order
from common import ROOT, H, check, freeze, save, jread

sys.path[:0] = [str(ROOT / 'speak'), str(ROOT / 'sketch')]
from experiment import existing, OpenReader, write
from prompt import arrange, MIX
from listen import episodes

P = ROOT / 'prototypes'
ARMS = ('rigid','remap','random','broken','centered','mel')


def rows():
    rng = np.random.default_rng(56808)
    goal = {'crow':200,'other':289,'zebra':40}
    orders = {k:list(rng.permutation(np.arange(n) % 4)) for k,n in goal.items()}
    for a,b in zip(episodes('song'), episodes('mel'), strict=True):
        assert a[:2] == b[:2]
        group, key, sound, _ = a
        n = orders[group].pop()
        yield (group,key), MIX[n], MIX[(n+1)%4], sound, b[2]
    assert not any(orders.values())


def place(x, anchors, mode='rigid'):
    y = unit(x.astype(float))
    if mode == 'centered':
        y = unit(y-y[:4].mean(0))
    z = project(y).astype('f')
    if mode == 'random':
        return arrange.mix(z, 1000) * (5*arrange.NATIVE)
    f = arrange.Carrier(z[:4], anchors[:4])
    return f.place(z, broken=mode=='broken').astype('f') * (5*arrange.NATIVE)


def views(sound, mel, anchors):
    return {name: place(mel if name=='mel' else sound, anchors, name)
            for name in ARMS if name != 'remap'}


def validate():
    for f in ('sketch/scores.sha256','sketch/readout.sha256','sketch/dictionary.sha256',
              'sketch/natural.sha256','speak/plan.sha256','orient/audit.sha256'):
        check(ROOT / f)
    anchors = arrange.vocab()
    diagnostics = []
    for key,order,changed,x,m in rows():
        entry = dict(key=key, order=order, changed=changed)
        try:
            data = views(x, m, anchors)
            entry['hashes'] = {tag:H(v.tobytes()) for tag,v in data.items()}
            for tag in ('rigid','random','mel','centered'):
                source = m if tag=='mel' else x
                if tag == 'centered':
                    source = unit(source.astype(float))
                    source = source - source[:4].mean(0)
                report = check_order(source, data[tag])
                assert report['error'] < 1e-5
                entry[tag] = report
            assert np.array_equal(data['rigid'][:4], data['broken'][:4])
        except NoDirection as reason:
            entry['exclusion'] = str(reason)
        diagnostics.append(entry)
    assert len(diagnostics)==529
    print('degenerate',sum('exclusion' in e for e in diagnostics))
    for tag in ('rigid','random','mel','centered'):
        retained = [e[tag] for e in diagnostics if 'exclusion' not in e]
        print(tag, 'top matches',sum(r['before']==r['after'] for r in retained), 'full ranks',
              sum(r['ordered'] for r in retained), 'max error',max(r['error'] for r in retained))
    return diagnostics


def plan():
    rows = validate()
    if (P/'checks.json').exists():
        assert jread(P/'checks.json')==rows
    else:
        save(P/'checks.json',rows)
    deps = ['sketch/scores.sha256','sketch/readout.sha256','sketch/dictionary.sha256',
            'sketch/natural.sha256','speak/plan.sha256','orient/audit.sha256','docs/prototypes.md']
    freeze(P/'plan.sha256',[P/'checks.json',P/'listening.py',P/'measure.py',P/'affine.py',*[ROOT/k for k in deps]])


def run():
    check(P/'plan.sha256')
    check(ROOT/'speak/selection.sha256')
    freeze(P/'inputs.sha256',[P/'plan.sha256',ROOT/'speak/selection.sha256'])
    style = jread(ROOT/'speak/selection.json')['primary']
    audit = jread(P/'checks.json')
    refs = arrange.vocab()
    path = P/'outputs.jsonl'
    stored = existing(path)
    keys = []
    with OpenReader() as g,path.open('a') as out:
        for i, ((key, order, shift, x, m), a) in enumerate(zip(rows(), audit, strict=True),1):
            assert list(key)==a['key'] and a['order']==order and a['changed']==shift
            data = views(x, m, refs) if 'exclusion' not in a else {}
            for name in ARMS:
                source = 'rigid' if name=='remap' else name
                binding = shift if name=='remap' else order
                k = (*key,name)
                keys.append(k)
                if k in stored:
                    item = stored.pop(k)
                    assert item['order']==binding
                    if data:
                        assert item['slot_sha']==H(data[source].tobytes())==a['hashes'][source]
                    continue
                row = dict(key=k, order=binding, prediction=-1, forced=-1)
                if data:
                    assert a['hashes'][source]==H(data[source].tobytes())
                    row.update(g.run(style,binding,data[source],False))
                write(out,row)
            if i==1 or i%50==0:
                print(i,'/',529,g.report())
    assert not stored and list(existing(path))==keys
    freeze(P/'locked.sha256',[P/'inputs.sha256',path])


if __name__=='__main__':
    if 'validate' in sys.argv:
        validate()
    elif 'plan' in sys.argv:
        plan()
    else:
        run()
