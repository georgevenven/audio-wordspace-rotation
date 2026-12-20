from probe import AR,read,fixture,LEVELS,queries,batches
from common import *
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from pattern import run,basics
import time


def example(pair):
    y,k,snr=fixture(*pair)
    return k,snr,run(y)


def all_synthetic(block):
    with ProcessPoolExecutor(4) as pool:
        return list(pool.map(example,[(j,block) for j in range(1024)],chunksize=16))


def show(items):
    for group in ['empty','flat','accent','down','single','multiple','duet']:
        m=np.array([basics(v) for k,s,v in items if k==group])
        print(group,'p50, p98',np.quantile(m,[.50,.98],axis=0).round(2).tolist())


def development():
    start=time.monotonic()
    dev=all_synthetic(0)
    show(dev)
    print('elapsed',time.monotonic()-start)
    save(ROOT/'cache/shape-dev.json',dev,True)
    probes={}
    rows=jread(D/(T4['gibbon']+'.json'))
    for j in range(3):
        for name in sorted({r['paths'][j] for r in rows}):
            key='ABC'[j]+'-'+Path(name).stem[:6]
            p=run(read(name));probes[key]=p
            print(key,basics(p),p['rise'][:1],p['steep'][:1])
    save(ROOT/'cache/shape-references.json',probes)
    keys,x=next(batches('gibbon',1))
    with ProcessPoolExecutor(4) as pool:
        anonymous=list(pool.map(run,x[:64]))
    save(ROOT/'cache/shape-anonymous.json',anonymous,True)
    print('unlabelled quantiles',np.round(np.quantile([basics(d) for d in anonymous],[.1,.5,.80,.90,.99],axis=0),2))


if __name__=='__main__':
    development()
