"""Greedy, unmasked two-token trials on the fixed ordinary question."""
import sys
import numpy as np

from common import ROOT, H, check, freeze, save, jread
from coordinates import F, METHODS, unit, text
sys.path.insert(0,str(ROOT/'speak'))
from experiment import OpenReader, existing, write
from prompt import MIX, SEED, arrange
from rotate import random_rotation, token

FULL = ('rigid','translated','remap','random','spun','broken')
SMALL = ('rigid','translated')
N = 640*(len(FULL)+(len(METHODS)-1)*len(SMALL))


def assemble(x,output,base,full):
    origin = base.mean(axis=0)
    radius = np.linalg.norm(base-origin,axis=1).mean()
    z = x@output
    gain = 5*arrange.NATIVE
    cases = dict(rigid=z.astype('f')*gain,translated=(origin+radius*z).astype('f'))
    if full:
        cases['remap'] = cases['rigid']
        cases['random'] = arrange.mix(x,1000)*gain
        ordered = np.stack(sorted(x[:4],key=token))
        cases['spun'] = (x@random_rotation(token(ordered))@output).astype('f')*gain
        broken = x.copy()
        broken[-1] = broken[-1]@random_rotation(token(x[-1]))
        cases['broken'] = (broken@output).astype('f')*gain
        np.testing.assert_array_equal(cases['rigid'][:4],cases['broken'][:4])
    return cases


def inputs():
    _,output = text()
    anchors = arrange.vocab()[:4].astype(float)
    rng = np.random.default_rng(SEED+31)
    counts = dict(crow=200,otter=200,unseen=200,zebra=40)
    orders = {k:list(rng.permutation(np.arange(n)%4)) for k,n in counts.items()}
    previous = jread(ROOT/'question/slots.json')
    origin = anchors.mean(0)
    with np.load(F/'codes.npz') as file:
        for g,k,vectors in zip(file['domain'],file['item'],file['vectors'],strict=True):
            g,k = str(g),str(k)
            i = orders[g].pop()
            for m,x in zip(METHODS,vectors,strict=True):
                cases = assemble(x,output,anchors,m=='mixed')
                for tag in (FULL if m=='mixed' else SMALL):
                    z = cases[tag]
                    order = MIX[(i+int(tag=='remap'))%4]
                    assert previous['/'.join((g,k,'pooled','remap' if tag=='remap' else 'rigid'))][0]==order
                    y = z.astype(float)
                    if tag=='translated':
                        y -= origin
                    y = unit(y)
                    nearest = int(np.argmax(x[:4]@x[-1]))
                    assert np.isfinite(z).all() and z.dtype==np.float32 and z.shape==(5,6656)
                    err = float(np.max(np.abs(y@y.T - x@x.T))) if tag!='broken' else 0.
                    if tag!='broken':
                        assert err<1.e-6 and nearest==int(np.argmax(y[:4]@y[-1]))
                    yield (g,k,m,tag),z,dict(order=order,nearest=nearest,sha=H(z.tobytes()),err=err)
    assert not any(orders.values())


def plan():
    deps = [F/'geometry.sha256',ROOT/'question/inputs.sha256',ROOT/'speak/plan.sha256',
            ROOT/'orient/audit.sha256']
    for path in deps:
        check(path)
    table = {'/'.join(key):meta for key,x,meta in inputs()}
    assert len(table)==N
    print(N,'turns. Maximum error',max(a['err'] for a in table.values()))
    dest = F/'inputs.json'
    if dest.exists():
        assert table==jread(dest)
    else:
        save(dest,table,True)
    freeze(F/'inputs.sha256',[*deps,dest,F/'turns.py',F/'measure.py',ROOT/'metrics.py'])


def run():
    check(F/'inputs.sha256')
    plan = jread(F/'inputs.json')
    path = F/'outputs.jsonl'
    completed = existing(path)
    seen = []
    with OpenReader() as g, path.open('a') as f:
        for i,(key,x,meta) in enumerate(inputs(),1):
            seen.append(key)
            assert plan.pop('/'.join(key))==meta
            if key in completed:
                record = completed.pop(key)
                assert record['slot_sha']==meta['sha'] and record['order']==meta['order']
                continue
            row = g.run('knn',meta['order'],x,True)
            assert row['slot_sha']==meta['sha']
            write(f,dict(key=key,**row))
            if i==1 or i%160==0:
                print(i,'/',N,g.report())
    assert len(seen)==N and seen==list(existing(path)) and not completed and not plan
    freeze(F/'outputs.sha256',[F/'inputs.sha256',path])


if __name__=='__main__':
    plan() if 'plan' in sys.argv else run()
