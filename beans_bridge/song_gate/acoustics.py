"""Unlabelled stillness and activity estimates in a single recording."""
import sys

import numpy as np
from scipy.ndimage import uniform_filter1d

from common import ROOT,check,H,jread,freeze,save
sys.path[:0]=[str(ROOT/p) for p in ('song_states','syllables')]
from extract import F as PILOT,FRAME,SOURCE,COMPLETE,backend
from parse_states import bounds,ward,unit,segment,center,traces,detect

F=ROOT/'song_gate'
CACHE=ROOT/'cache/song_gate'


def still(x):
    d=np.linalg.norm(np.diff(x,axis=0),axis=1)
    change=.5*(np.r_[d[0],d]+np.r_[d,d[-1]])
    spread=uniform_filter1d(change,11,mode='nearest')
    return x[np.argsort(spread,kind='stable')[:len(x)//5]].mean(0)


def contrast(x,quiet):
    gap=np.linalg.norm(x-quiet,axis=1)
    active=x[np.argsort(gap,kind='stable')[-len(x)//5:]].mean(0)
    return (active+quiet)*.5,unit(active-quiet)


def anchors(x):
    """Three analytic ways to select two poles from frame vectors alone, no fitted threshold."""
    quiet=still(x)
    yield 'steady',contrast(x,quiet)
    avg=x.mean(0)
    radius=np.linalg.norm(x-avg,axis=1)
    common=unit(x-avg).mean(0)
    typical=unit(x-avg)@common
    index=np.argsort(typical,kind='stable')[-len(x)//5:]
    yield 'frequent',contrast(x,x[index].mean(0))
    score=traces(x-avg)['component']
    order=np.argsort(score,kind='stable')
    n=len(x)//5
    low=x[order[:n]].mean(0)
    high=x[order[-n:]].mean(0)
    yield 'principal',((high+low)*.5,unit(high-low))


def synthetic(m,spec):
    """Fixed per-frequency background intervention, for a separate signal-assisted check."""
    low=np.quantile(spec,.1,axis=1,keepdims=True).astype(spec.dtype)
    base=np.ascontiguousarray(np.repeat(low,spec.shape[1],axis=1))
    return m.embed_spectrogram(base,layers=(5,))[0].astype(float)


def all_poles(x,blank):
    yield from anchors(x)
    # Use the fifth closest to the synthetic blank to estimate the quiet mean on observed frames.
    for name,z in [('null',blank),('self',x*0+blank.mean(0))]:
        score=np.linalg.norm(x-z,axis=1)
        quiet=x[np.argsort(score,kind='stable')[:len(x)//5]].mean(0)
        yield name,contrast(x,quiet)


def raw(x,blank):
    for name,(origin,direction) in all_poles(x,blank):
        yield name,(x-origin)@direction
        yield name+'_cos',unit(x-origin)@direction
    for name,y in traces(x-x.mean(0)).items():
        yield name,y
    yield 'distance_null',np.linalg.norm(x-blank,axis=1)


def make():
    check(PILOT/'source.sha256')
    CACHE.mkdir(exist_ok=True)
    m=backend()
    records={}
    predictions={}
    for c in COMPLETE:
        spec=np.load(SOURCE/'cache'/(c+'.npy'))
        z=np.load(FRAME)[c].astype(float)
        blank=synthetic(m,spec)
        records[c]=H(blank.tobytes())
        np.save(CACHE/(c+'-blank.npy'),blank)
        events={'energy':detect(spec),**{key:bounds(y) for key,y in raw(z,blank)}}
        predictions[c]={k:segment(center(z,False),v,False)['ward'] for k,v in events.items()}
        print(c,len(events))
    save(F/'nulls.json',records)
    save(F/'timings.json',predictions,True)
    freeze(F/'timings.sha256',[PILOT/'source.sha256',F/'acoustics.py',F/'nulls.json',F/'timings.json',
                              ROOT/'song_states/inputs.sha256'])


def score():
    from assess import assess
    from report import summary
    from metrics import csvout
    check(F/'timings.sha256')
    original=jread(PILOT/'details.json')
    records=jread(PILOT/'source.json')['clips']
    rows,methods=assess(jread(F/'timings.json'),{c:r['ref'] for c,r in original.items()},
                      {c:r['bird'] for c,r in records.items()})
    scores=summary(rows,methods)
    csvout(F/'initial.csv',rows)
    save(F/'initial.json',scores)
    freeze(F/'initial.sha256',[F/'initial.csv',F/'initial.json',F/'timings.sha256',PILOT/'scores.sha256'])
    for name in methods:
        a=scores['all'][name]
        print(name,a['total']['n_units'],*[round(a['mean'][k],3) for k in
                        ['joint_f1','event_f1','f1_20','voiced_iou','silent_iou']])


if __name__=='__main__':
    make()
    score()
