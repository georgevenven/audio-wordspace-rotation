"""Evaluate on calibration fixtures and a small unlabelled pilot only."""
import sys,time
from concurrent.futures import ProcessPoolExecutor
from common import *
from fixtures import fixture,LEVELS
from track import *
from overlap.corpus import batches,queries

AR=ROOT/'arcs'


def simulated(pair):
    x,kind,snr=fixture(*pair)
    return kind,snr,measure(x)


def read(name):
    from scipy.signal import resample_poly
    import soundfile as sf
    x,sr=sf.read(locate(name),dtype='float32')
    assert sr==32000 and x.shape==(128000,)
    return resample_poly(x,3,10)


def fixtures(block):
    with ProcessPoolExecutor(4) as pool:
        return list(pool.map(simulated,[(k,block) for k in range(1024)],chunksize=16))


def basic():
    start=time.monotonic()
    dev=fixtures(0)
    for group in ['empty','flat','accent','down','single','multiple','duet']:
        a=[v for k,s,v in dev if k==group]
        print(group,'p10, p50, p98',np.round(np.quantile([[peak(d,j) for j in ('rise','fast','down','flat')] for d in a],[.1,.5,.98],axis=0),2).tolist())
    for s in LEVELS:
        yes=[v for k,snr,v in dev if k in ('single','multiple','duet') and snr==s]
        a=np.array([[peak(d,j) for j in ('rise','fast','down','flat')] for d in yes])
        print(s,'positive',np.round(np.median(a,axis=0),2))
    print('elapsed',time.monotonic()-start)
    save(ROOT/'cache/arc-pilot.json',dev,True)
    probes={}
    t4=jread(D/(T4['gibbon']+'.json'))
    for j in range(3):
        for name in sorted({r['paths'][j] for r in t4}):
            key='ABC'[j]+'-'+Path(name).stem[:6]
            p=measure(read(name));probes[key]=p
            print(key,*[p[k][:2] for k in ('rise','flat','down','fast')])
    save(ROOT/'cache/arc-supports.json',probes)
    # The same 64 anonymous windows as in field/neural.py.
    keys,x=next(batches('gibbon',1))
    with ProcessPoolExecutor(4) as pool:
        unlabeled=list(pool.map(measure,x[:64]))
    save(ROOT/'cache/arc-test.json',unlabeled,True)
    print('unlabelled quantiles',np.round(np.quantile([[peak(d,j) for j in ('rise','fast','down','flat')]
              for d in unlabeled],[.1,.5,.80,.90,.99],axis=0),2))


if __name__=='__main__':
    basic()
