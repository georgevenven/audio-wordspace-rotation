"""Test a reversible rotation with the same ordinary user turn as the rank-three bridge."""
import sys
from functools import lru_cache

import numpy as np

from common import ROOT, H, check, freeze, jread, save
from linear import FullMap, unit

sys.path.insert(0,str(ROOT/'speak'))
from experiment import OpenReader, write, existing
from prompt import MIX, arrange
from run import dataset, subset

F = ROOT/'isometry'
ARMS = ['raw', 'raw_words', 'center', 'center_words', 'projected']
N = 640*2 + 1639
GAIN = 5*arrange.NATIVE


def speech_orders():
    return np.random.default_rng(999145).permutation(np.arange(1639)%4)


def recordings():
    lookup = jread(ROOT/'question/slots.json')
    for g,k,i,x in dataset():
        order = lookup['/'.join([g,k,'pooled','rigid'])][0]
        for name in ('pooled','song'):
            yield (name,g,k),order,subset(x,name)
    with np.load(ROOT / 'compass/vectors.npz') as f:
        data = f['dictionary']
        for k,v,i in zip(f['keys'],f['samples'],speech_orders(),strict=True):
            yield ('hubert','speech',str(k)),MIX[i],np.vstack([data,v])


@lru_cache(maxsize=8)
def maps(buffer):
    r = np.frombuffer(buffer,dtype=np.float32).reshape(4,-1)
    w = arrange.vocab()[:4]
    return (FullMap(r,w,center=False,gain=GAIN),FullMap(r,w,center=True,gain=GAIN))


def send(h):
    assert h.shape[0]==5 and h.dtype==np.float32
    raw,center = maps(h[:4].tobytes())
    v = {}
    for name,m in [('raw',raw),('center',center)]:
        for aligned in (False,True):
            tag = name+('_words' if aligned else '')
            v[tag] = m(h,oriented=aligned).astype('f')
    # Control only. Keep the full-length references, remove the orthogonal
    # component of the query, then restore its original centered length.
    q = h[-1].astype(float)-center.origin
    coordinates = q @ center.acoustic_axes.T
    scaled = (coordinates/np.linalg.norm(coordinates))*np.linalg.norm(q)
    u = scaled @ center.native_axes
    v['projected'] = v['center_words'].copy()
    v['projected'][-1] = (u*GAIN).astype('f')
    assert list(v)==ARMS
    return v


def audit(h,views):
    raw,center = maps(h[:4].tobytes())
    recover,angular,length = 0.,0.,0.
    q = h[-1].astype(float)-center.origin
    retained = np.linalg.norm(q @ center.acoustic_axes.T)/np.linalg.norm(q)
    corners = np.triu_indices(5,1)
    truth = np.linalg.norm(h[corners[0]].astype(float)-h[corners[1]],axis=1)
    choices = {}
    for t,m in [('raw',raw),('center',center)]:
        original = unit(h - m.origin)
        gram = original @ original.T
        choices[t] = int(np.argmax(gram[-1,:4]))
        for aligned in (False, True):
            key = t+('_words' if aligned else '')
            v = views[key]
            back = m.inverse(v,oriented=aligned)
            recover = max(recover,float(np.max(np.abs(back-h))))
            x = v.astype(float)/m.gain
            pair = np.linalg.norm(x[corners[0]]-x[corners[1]],axis=1)
            length = max(length,float(np.max(np.abs(pair-truth))))
            x = unit(x)
            angular = max(angular,float(np.max(np.abs(x@x.T-gram))))
            assert choices[t]==int(np.argmax(x[:4]@x[-1]))
    v = unit(views['projected'])
    assert choices['center']==int(np.argmax(v[:4]@v[-1]))
    assert np.array_equal(views['projected'][:4],views['center_words'][:4])
    assert abs(np.linalg.norm(views['projected'][-1].astype(float))/GAIN-np.linalg.norm(q))<1e-6
    assert max(length,recover,angular)<1e-6
    return dict(recover=recover,cosine=angular,distance=length,retained=float(retained),nearest=choices)


def registration(order,h,views):
    a,b = maps(h[:4].tobytes())
    return dict(source=H(h.tobytes()),raw_id=a.state_id(),center_id=b.state_id(),order=order,
                slots={k:H(x.tobytes()) for k,x in views.items()})


def plan():
    seals = [ROOT/t for t in ['question/inputs.sha256','induction/codes.sha256','compass/vectors.sha256',
                              'speak/selection.sha256','orient/beans.sha256']]
    for source in seals:
        check(source)
    speech = set()
    checks = {}
    for i,(key,order,h) in enumerate(recordings(),1):
        views = send(h)
        record = registration(order,h,views)
        if key[0]=='hubert':
            speech.add((record['raw_id'],record['center_id'],*[H(x[:4].tobytes()) for x in views.values()]))
        token = '/'.join(key)
        assert token not in checks
        checks[token] = dict(inputs=record,diagnostic=audit(h,views))
        if i%500==0:
            print('Tested inverse on float32 slots',i,'/',N)
    assert len(speech)==1 and len(checks)==N
    print('Fixed map pairs for speech',len(speech))
    for label in ('recover','cosine','distance'):
        print(label,max(r['diagnostic'][label] for r in checks.values()))
    f = F/'inputs.json'
    if f.exists():
        assert checks==jread(f)
    else:
        save(f,checks,True)
    freeze(F/'plan.sha256',[*seals,f,F/'linear.py',F/'test_linear.py',F/'play_full.py',F/'measure.py',
           ROOT/'docs/isometry.md',ROOT/'speak/experiment.py', ROOT/'metrics.py'])


def run():
    check(F/'plan.sha256')
    expected = jread(F/'inputs.json')
    path = F/'answers.jsonl'
    prior = existing(path)
    seen = []
    with OpenReader() as g,path.open('a') as out:
        for i,(key,order,h) in enumerate(recordings(),1):
            expected_item = expected.pop('/'.join(key))['inputs']
            views = send(h)
            assert registration(order,h,views)==expected_item
            seen.append(key)
            if key in prior:
                row = prior.pop(key)
                assert set(row['arms'])==set(ARMS)
                for tag,r in row['arms'].items():
                    assert r['slot_sha']==expected_item['slots'][tag] and r['order']==order
                continue
            readings = {t:g.run('knn',order,x,True) for t,x in views.items()}
            write(out,dict(key=key,arms=readings))
            if i==1 or i%64==0 or i==N:
                print(i,'/',N,g.report())
    assert not expected and not prior and len(seen)==N and list(existing(path))==seen
    freeze(F/'answers.sha256',[F/'plan.sha256',path])


if __name__=='__main__':
    if 'plan' in sys.argv:
        plan()
    else:
        run()
