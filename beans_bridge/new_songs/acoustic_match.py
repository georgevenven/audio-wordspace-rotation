"""Use predeclared relative-time and acoustic-angle comparisons on the sealed attention."""
import sys

import numpy as np
from common import ROOT,check,jread,save,freeze,hashfile
from metrics import csvout
from attend import F,LOWER,LOCATION,MODES,placement
sys.path[:0]=[str(ROOT/d) for d in ('song_attention','song_residual')]
from measure import local,compare_lag,auc
from observe import GROUPS
from angles import history,together
from rotation import unit


def frames(ref):
    t=(np.arange(1000)+.5)*5
    event=np.full(1000,-1)
    kinds=event.copy()
    known={}
    for i,(a,b,k) in enumerate(ref):
        ix=(t>=a)&(t<b)
        overlap=ix&(event!=-1)
        event[ix]=i
        kinds[ix]=known.setdefault(k,len(known))
        event[overlap]=kinds[overlap]=-2
    return event,kinds


def closer(matrix,x,event,kind):
    all_scores=np.concatenate([matrix,np.stack(history(x))])
    scores=[]
    close=[]
    n=0
    for lag in range(40,701):
        i=np.arange(39+lag,1000)
        j=i-lag
        mask=(event[i]>=0)&(event[j]>=0)&(event[i]!=event[j])
        i,j=i[mask],j[mask]
        y=kind[i]==kind[j]
        if min(y.sum(),(~y).sum())<5:
            continue
        v=all_scores[:,i,j]
        scores.append(auc(v,y))
        left,right=together(y,v[4].astype(float),.01)
        if len(left)<5:
            continue
        a,b=v[:,left],v[:,right]
        n+=len(left)
        close.append(np.mean((a>b)+.5*(a==b),axis=1))
    def means(rows):
        return np.mean(rows,axis=0).tolist() if rows else [None]*len(all_scores)
    return means(scores),means(close),len(close),n


def value(z):
    return float(z) if z is not None and np.isfinite(z) else None


def assess(c,m,info,source,ref):
    key=c+'-'+m
    path=LOCATION/(key+'.npy')
    assert hashfile(path)==info[key]['sha']
    x=placement(c,source,m)
    f=unit(x.astype(float)).astype('f')
    mat=np.zeros((5,1000,1000),dtype='f')
    mat[:4,LOWER[0],LOWER[1]]=np.load(path)
    mat[4]=f@f.T
    events,kinds=frames(ref)
    direct,follower,counts,_=compare_lag(mat,events,kinds)
    one,four,boundaries=local(mat,events)
    subset,close,usable,n=closer(mat,x,events,kinds)
    rows=[]
    for j,t in enumerate((*GROUPS,'cosine','past50','past200')):
        primary=j<5
        rows.append(dict(channel=t,**counts,**boundaries,
             auc=value(direct[j]) if primary and direct is not None else None,
             follower=value(follower[j]) if primary and follower is not None else None,
             boundary=value(one[j]) if primary else None,boundary4=value(four[j]) if primary else None,
             context_auc=subset[j],angle_auc=close[j],eligible_lags=usable,comparisons=n))
    return rows


def main():
    check(F/'reference.sha256')
    check(F/'attention.sha256')
    source=jread(F/'representations.json')
    info=jread(F/'attention.json')
    answers=jread(F/'reference.json')['clips']
    rows=[]
    for c,r in answers.items():
        for m in MODES:
            for stats in assess(c,m,info,source,r['ref']):
                rows.append(dict(clip=c,bird=r['bird'],species=r['dataset'],arm=m,**stats))
        print(c,len(rows))
    assert len(rows)==1890
    p=F/'angles.json'
    save(p,rows,True)
    csvout(F/'angles.csv',rows)
    freeze(F/'angles.sha256',[F/'reference.sha256',F/'attention.sha256',p,F/'angles.csv'])


if __name__=='__main__':
    main()
