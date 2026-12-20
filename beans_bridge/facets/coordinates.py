"""Align each reference subspace before combining independent acoustic features."""
from collections import Counter
import sys

import numpy as np

from common import ROOT, H, check, freeze, jread, save
sys.path.insert(0,str(ROOT/'timbre'))
from frame import examples, MODELS, WEIGHTS
F = ROOT/'facets'
METHODS = ('mixed','raw','centered','noperch','means','joined')


def unit(x):
    lengths = np.linalg.norm(x,axis=1,keepdims=True)
    return np.divide(x,lengths,out=np.zeros_like(x),where=lengths>1.e-10)


def subspace(x):
    """Unit rows on the sphere in the difference space with no score readout."""
    x = unit(x)
    if min(np.linalg.norm(x[:4],axis=1)) < .99:
        return
    _,s,v = np.linalg.svd(x[1:4]-x[0],full_matrices=False)
    if s[2] <= 1.e-7*s[0]:
        return
    compact = x@v.T
    lengths = np.linalg.norm(compact,axis=1)
    if min(lengths[:4])<1.e-7:
        return
    return unit(compact), lengths


def angular_error(x,projection):
    """Separate verification of equality up to positive scale and common offset."""
    small,lengths = projection
    x = unit(x)
    assert np.ptp(lengths[:4])<1.e-7
    difference = x[:4]@x[-1]
    affine = (small[:4]@small[4])*(lengths[4]*lengths[0])
    err = float(np.ptp(difference-affine))
    assert err < 1.e-7
    if len(set(difference))==4 and np.diff(np.sort(difference)).min()>1.e-7:
        assert np.array_equal(np.argsort(affine),np.argsort(difference))
    return err


def rotate(sounds,words):
    """Align normalized reference directions, moving the held-out point along."""
    a,b,c = np.linalg.svd(sounds[:4].T@words)
    assert b[-1]>1.e-8*b[0]
    return sounds@(a@c)


def channels(clip,words,order,stats):
    perm = list(order)+[4]
    for name in MODELS:
        array = clip[name].astype(float)[perm]
        for layer in range(array.shape[1]):
            for feature,w in enumerate(WEIGHTS):
                x = unit(array[:,layer,feature])
                centered = x-x[:4].mean(axis=0)
                first,second = subspace(x),subspace(centered)
                field = f'{name}/{feature}'
                stats['trials'][field]+=1
                if first is None or second is None:
                    stats['dropped'][field]+=1
                    continue
                data = []
                for source,p in ((x,first),(centered,second)):
                    stats['error'] = max(stats['error'],angular_error(source,p))
                    if p[1][-1]<1.e-10:
                        stats['missing'][field]+=1
                    data.append(rotate(p[0],words))
                yield name,feature,w,np.stack(data)


def weights(rows):
    layers = Counter((e,m) for e,m,_,y in rows)
    scale = Counter()
    for e,m,w,y in rows:
        scale[e]+=w/layers[e,m]
    return np.array([w/layers[e,m]/scale[e]/len(scale) for e,m,w,y in rows])


def combine(rows,method,words,stats):
    if method=='noperch':
        rows = [item for item in rows if item[0]!='perch']
    elif method=='means':
        rows = [item for item in rows if item[1]==0]
    w = weights(rows)
    assert abs(w.sum()-1.)<1.e-9
    y = np.stack([item[3] for item in rows])
    if method=='joined':
        z = (y*np.sqrt(w/2)[:,None,None,None]).transpose(2,0,1,3).reshape(5,-1)
        p = subspace(z)
        assert p is not None
        stats['error']=max(stats['error'],angular_error(z,p))
        return rotate(p[0],words)
    if method in ('raw','centered'):
        a = y[:,int(method=='centered')]
    else:
        a = y.mean(axis=1)
    return unit(np.sum(a*w[:,None,None],axis=0))


def start():
    return dict(trials=Counter(),dropped=Counter(),missing=Counter(),error=0.)


def represent(clip,word_xy,order,stats):
    channels_here = list(channels(clip,word_xy,order,stats))
    x = np.stack([combine(channels_here,method,word_xy,stats) for method in METHODS])
    assert np.allclose(np.linalg.norm(x,axis=2),1.,rtol=0.,atol=1.e-9)
    return x[:,np.argsort(order+[4])]


def text():
    words = np.load(ROOT/'orient/keys.npy')[:4].astype(float)
    words-=words.mean(axis=0)
    _,s,v = np.linalg.svd(words,full_matrices=False)
    assert s[-1]<1.e-10*s[0] and s[-2]>.2*s[0]
    return words@v[:3].T,v[:3]


def audit(samples,x,word_xy,order,rng):
    perm = list(rng.permutation(4))+[4]
    changed = {k:a[perm].copy() for k,a in samples.items()}
    indices = sorted(range(4),key=lambda i:H(changed['song'][i].tobytes()))
    assert [perm[j] for j in indices]==order
    for name in MODELS:
        changed[name][-1] = rng.normal(size=changed[name][-1].shape)
    y = represent(changed,word_xy,indices,start())
    np.testing.assert_allclose(y[:,:4],x[:,perm[:4]],atol=3.e-11,rtol=0.)


def main():
    deps = [ROOT/'timbre/views.sha256',ROOT/'orient/audit.sha256',ROOT/'timbre/geometry.sha256']
    for p in deps:
        check(p)
    word_xy,_ = text()
    records = []
    stats = start()
    rng = np.random.default_rng(427230)
    for i,(g,k,c,order) in enumerate(examples(),1):
        x = represent(c,word_xy,order,stats)
        audit(c,x,word_xy,order,rng)
        records.append((g,k,x))
        if i%80==0:
            print('Verified geometry and query independence',i)
    assert len(records)==640
    f = F/'codes.npz'
    values = dict(zip(('domain','item','vectors'),zip(*records,strict=True),strict=True))
    if f.exists():
        with np.load(f) as data:
            for t,v in values.items():
                np.testing.assert_array_equal(data[t],v)
    else:
        np.savez(f,**values)
    print(stats)
    save(F/'checks.json',stats)
    freeze(F/'geometry.sha256',[*deps,F/'coordinates.py',f,F/'checks.json',ROOT/'docs/facets.md',
                       ROOT/'timbre/frame.py',ROOT/'timbre/summarize.py'])


if __name__=='__main__':
    main()
