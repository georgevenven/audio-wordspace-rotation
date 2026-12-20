"""Ask whether the same temporal lag AND the same raw angle explain repeated-sound scores."""
from itertools import product
import sys

import numpy as np

from common import ROOT,check,freeze,jread,save
from metrics import csvout
sys.path.insert(0,str(ROOT/'song_attention'))
from measure import F as OBS,SONG,COMPLETE,GROUPS,score_matrix,moments,at,bases,auc
from rotation import unit

F=ROOT/'song_residual'
NAMES=(*GROUPS,*('pre_'+g for g in GROUPS),'cosine','mean10','mean40','aligned10')
ARMS=('bare','full','random','permuted')
WIDTHS=(.01,.0025,.025)


def together(y,angles,limit):
    """Find all suitable negative pairs in each positive pair's exact angle interval."""
    pos=np.flatnonzero(y)
    neg=np.flatnonzero(~y)
    order=neg[np.argsort(angles[neg],kind='stable')]
    key=angles[order]
    lo,hi=[np.searchsorted(key,angles[pos]+sgn*limit,side=side)
           for sgn,side in ((-1,'left'),(1,'right'))]
    size=hi-lo
    z=np.repeat(pos,size)
    index=np.arange(len(z))+np.repeat(lo+size-np.cumsum(size),size)
    return z,order[index]


def history(x):
    sums=np.cumsum(x,axis=0,dtype=float)
    out=[]
    for n in (10,40):
        acc=sums.copy()
        acc[n:]-=sums[:-n]
        u=unit(acc).astype('f')
        out.append(u@u.T)
    return out


def record(input_scores,signal,event,kind):
    mat=np.concatenate([input_scores,np.stack(history(signal))])
    totals={q:[] for q in (*WIDTHS,None)}
    for lag in range(40,701):
        i=np.arange(39+lag,1000)
        j=i-lag
        good=(event[i]>=0)&(event[j]>=0)&(event[i]!=event[j])
        i,j=i[good],j[good]
        y=kind[i]==kind[j]
        if min(y.sum(),(~y).sum())<5:
            continue
        values=mat[:,i,j]
        cosine=values[8].astype(float)
        avg=np.mean([mat[8,i-offset,j-offset] for offset in range(10)],axis=0)
        v=np.vstack([values,avg])
        totals[None].append((auc(v,y),int(y.sum()*(~y).sum()),int(y.sum())))
        for q in WIDTHS:
            p,n=together(y,cosine,q)
            if len(p)<5:
                continue
            assert np.all(abs(cosine[p]-cosine[n])<=q+1e-8)
            left,right=v[:,p],v[:,n]
            z=np.mean((left>right)+.5*(left==right),axis=1)
            totals[q].append((z,len(p),len(np.unique(p))))
    result={}
    for q,data in totals.items():
        means=np.mean([s[0] for s in data],axis=0).tolist() if data else [None]*len(NAMES)
        result[str(q) if q is not None else 'any']=dict(lags=len(data),comparisons=sum(s[1] for s in data),
                   positives=sum(s[2] for s in data),**dict(zip(NAMES,means,strict=True)))
    return result


def test():
    rng=np.random.default_rng(6541)
    for length in [2,17,240]:
        y=rng.integers(0,2,length).astype(bool)
        a=rng.normal(0,.35,length)
        for q in WIDTHS:
            i,j=together(y,a,q)
            b,c=np.where((np.abs(a[:,None]-a[None,:])<=q)&y[:,None]&(~y[None,:]))
            assert sorted(zip(i,j))==sorted(zip(b,c))


def main():
    test()
    check(F/'plan.sha256')
    check(OBS/'observed.sha256')
    check(SONG/'scores.sha256')
    proof=jread(OBS/'observations.json')
    source=jread(SONG/'source.json')['clips']
    labels=jread(SONG/'details.json')
    rows=[]
    for c in COMPLETE:
        event,kind=moments(labels[c]['ref'])
        for a in ARMS:
            m=score_matrix(proof,c,a)
            result=record(m,at(bases(c),a,c),event,kind)
            for threshold,x in result.items():
                rows.append(dict(clip=c,bird=source[c]['bird'],arm=a,tolerance=threshold,**x))
        print(c)
    total={}
    for method in ARMS:
        total[method]={}
        for q in [*map(str,WIDTHS),'any']:
            m=[r for r in rows if r['arm']==method and r['tolerance']==q and r['lags']]
            means={k:float(np.mean([r[k] for r in m])) for k in NAMES}
            keys=sorted({r['bird'] for r in m})
            pairs={}
            for k in NAMES[1:]:
                delta=np.array([t['selected']-t[k] for t in m])
                grouped=[sum(v for t,v in zip(m,delta) if t['bird']==b) for b in keys]
                signs=np.array(list(product((-1,1),repeat=len(keys))))
                pairs[k]=dict(mean=float(delta.mean()),wins=int(sum(delta>0)),
                          p_flip=float(np.mean(np.abs(signs@grouped)>=abs(sum(delta))-1e-10)))
            totals={k:sum(t[k] for t in m) for k in ('lags','positives','comparisons')}
            total[method][q]=dict(n=len(m),mean=means,pairs=pairs,**totals)
            if q in ('any','0.01') or method=='bare':
                print(method,q,len(m),{k:round(v,4) for k,v in means.items() if not k.startswith('pre_')})
    csvout(F/'paired.csv',rows)
    save(F/'scores.json',total)
    freeze(F/'scores.sha256',[F/'paired.csv',F/'scores.json',F/'plan.sha256',OBS/'observed.sha256',SONG/'scores.sha256'])


if __name__=='__main__':
    if 'plan' in sys.argv:
        test()
        freeze(F/'plan.sha256',[F/'angles.py',ROOT/'docs/song-residual.md',OBS/'plan.sha256'])
    else:
        main()
