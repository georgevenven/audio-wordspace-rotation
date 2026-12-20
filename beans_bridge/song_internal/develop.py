"""Compare activity signals made only from internal attention on the twelve development recordings."""
from collections import defaultdict
import sys

import numpy as np
from scipy.ndimage import uniform_filter1d

from common import ROOT,jread,check,freeze,save
from metrics import csvout
sys.path[:0]=[str(ROOT/p) for p in ['song_states','syllables','song_attention']]
from parse_states import bounds,detect,segment,unit
from extract import FRAME,COMPLETE,SOURCE,F as PILOT
from evaluation import evaluate
from observe import GROUPS,file_for

F=ROOT/'song_internal'
N=1000
I=np.arange(N)
LAG=np.abs(I[None,:]-I[:,None])
LOWER=np.tril_indices(N)
bins=N-np.arange(N)


def acoustic(y):
    a=unit(y.astype('f')-np.mean(y,axis=0))
    return a@a.T


def corrected(v,attention=True):
    if attention:
        log=np.log(np.maximum(v,1e-24))
        z=np.where(I[None,:]<=I[:,None],log,log.T)
    else:
        z=v.copy()
    avg=np.bincount(LAG[LOWER],weights=z[LOWER],minlength=N)/bins
    z-=avg[np.minimum(LAG,N-20)].astype('f')
    a=z.mean(0)
    z-=a[None,:]
    z-=a[:,None]
    return z


def signals(z,attention=True):
    c=corrected(z,attention)
    mean=c.mean(0)
    rows=c-mean
    r=np.linalg.norm(rows,axis=1)
    y=unit(rows)
    avg=y.mean(0)
    common=y@avg
    quiet=np.argsort(common)[-200:]
    tmpl=rows[quiet].mean(0)
    dist=np.linalg.norm(rows-tmpl,axis=1)
    loud=rows[np.argsort(dist)[-200:]].mean(0)
    v=rows@unit(loud-tmpl)
    yield 'frequent',v
    yield 'norm',r
    yield 'common',-common
    yield 'distance',dist
    yield 'projection',-c[:,quiet].mean(1)
    yield 'density',-np.mean(unit(rows)@unit(rows[quiet]).T,axis=1)
    yield 'local',-np.mean([np.r_[np.zeros(i),c.diagonal(-i)] for i in [1,2,3,4]],axis=0)
    yield 'contrast',-np.mean([np.r_[np.zeros(i),c.diagonal(-i)] for i in range(5,13)],axis=0)
    yield 'self',c.diagonal().copy()
    yield 'out',np.mean(abs(c),axis=1)
    if attention:
        yield 'mass',z.sum(1)
        yield 'self_raw',np.log(z.diagonal()+1.e-9)
        yield 'tail',np.log(np.tril(z,k=-20).sum(1)+1.e-9)
        yield 'incoming',np.log(1e-9+z.sum(0))
        yield 'local_raw',-np.mean([np.r_[np.zeros(i),np.log(z.diagonal(-i)+1.e-9)] for i in range(1,5)],axis=0)
        weight=z/np.maximum(z.sum(1,keepdims=True),1.e-8)
        yield 'entropy',-np.sum(weight*np.log(np.maximum(weight,1.e-12)),axis=1)
        yield 'dispersion',-np.log((weight*weight).sum(1)+1.e-8)


def stats(trace,ref):
    times=bounds(trace)
    p=[[a,b,0] for a,b in times]
    report=evaluate(p,ref)[0]
    return dict(n=len(times),event=report['event_f1'],close=report['f1_20'],
                voice=report['voiced_iou'],quiet=report['silent_iou'])


def develop():
    check(PILOT/'scores.sha256')
    check(ROOT/'song_attention/observed.sha256')
    data=jread(PILOT/'details.json')
    table=[]
    means=defaultdict(list)
    for c in COMPLETE:
        frames=np.load(FRAME)[c]
        w=np.load(file_for(c,'bare'))['weights']
        ref=data[c]['ref']
        for lab,z in zip([*GROUPS,'average','cosine'],[*w,w.mean(0),acoustic(frames)],strict=True):
            for key,y in signals(z,lab!='cosine'):
                for sign in [1,-1]:
                    row=stats(y*sign,ref)
                    name=key+('+' if sign==1 else '-')
                    table.append(dict(clip=c,method=lab,score=name,**row))
                    means[lab,name].append(list(row.values()))
        print(c,len(table))
    csvout(F/'development.csv',table)
    for method in [*GROUPS,'average','cosine']:
        scores={k:np.mean(v,axis=0) for (m,k),v in means.items() if m==method}
        print(method,*[(k,v.round(3).tolist()) for k,v in sorted(scores.items(),key=lambda it:-it[1][1])[:6]])
    freeze(F/'development.sha256',[F/'develop.py',F/'development.csv',PILOT/'scores.sha256',
                                   ROOT/'song_attention/observed.sha256'])


if __name__=='__main__':
    develop()
