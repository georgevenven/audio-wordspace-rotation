"""Remove marginal query, key and lag preferences from a causal attention array."""
from collections import defaultdict

import numpy as np

from develop import (F,ROOT,COMPLETE,N,I,bins,LAG,LOWER,GROUPS,PILOT,FRAME,unit,
                     file_for,stats,csvout,jread,check,freeze,acoustic,bounds,segment,evaluate)


def interaction(x,attention=True):
    """Fit nuisance means using only observed lower-triangular entries."""
    value=np.log(np.maximum(x,1.e-24)) if attention else x.copy()
    count=np.arange(1,len(x)+1).astype('f')
    counts=np.r_[np.zeros(25,dtype='f'),np.arange(1,N-24,dtype='f')]
    tri=I[:,None]-I[None,:]
    value[tri<0]=0
    for _ in range(3):
        means=np.bincount(LAG[LOWER],weights=value[LOWER],minlength=N)/bins
        value[LOWER]-=means[LAG[LOWER]]
        query=value.sum(1)/(count+5.)
        value-=query[:,None]*(tri>=0)
        key=value.sum(0)/(count[::-1]+5.)
        value-=key[None,:]*(tri>=0)
    return np.where(tri>=0,value,value.T)


def poles(c):
    v=unit(c-c.mean(0))
    common=v@v.mean(0)
    quiet=np.argsort(common)[-200:]
    near=c[quiet].mean(0)
    d=np.linalg.norm(c-near,axis=1)
    far=c[np.argsort(d)[-200:]].mean(0)
    return dict(common=-common,diff=c@unit(far-near),distance=d)


def known(c):
    z=np.load(FRAME)[c].astype(float)
    x=z.reshape(N,4,-1)
    return dict(mean=z.mean(1),norm=np.linalg.norm(z,axis=1),
                top_mean=x[:,1:].mean((1,2)),top_norm=np.linalg.norm(x[:,1:].reshape(N,-1),axis=1),
                local_mean=x.mean(2).max(1),local_norm=np.linalg.norm(x,axis=2).max(1))


def main():
    check(F/'development.sha256')
    records=jread(PILOT/'details.json')
    table=[]
    averages=defaultdict(list)
    for c in COMPLETE:
        z=np.load(FRAME)[c]
        w=np.load(file_for(c,'bare'))['weights']
        ref=records[c]['ref']
        for name,matrix in zip([*GROUPS,'cosine','input'],[*w,acoustic(z),None],strict=True):
            if name=='input':
                tests=known(c)
                reps=z
            else:
                reps=interaction(matrix,name!='cosine')
                tests=poles(reps)
            for k,val in tests.items():
                s=stats(val,ref)
                p=bounds(val)
                read=evaluate(segment(reps,p,False)['ward'],ref)[0]
                a=evaluate(segment(z,p,False)['ward'],ref)[0]
                scores=dict(**s,joint=read['joint_f1'],raw_joint=a['joint_f1'])
                table.append(dict(clip=c,name=name,key=k,**scores))
                averages[name+'/'+k].append(list(scores.values()))
        print(c,len(table))
    for k,v in averages.items():
        print(k,np.mean(v,axis=0).round(3))
    csvout(F/'factors.csv',table)
    freeze(F/'factors.sha256',[F/'factors.py',F/'development.sha256',F/'factors.csv'])


if __name__=='__main__':
    main()
