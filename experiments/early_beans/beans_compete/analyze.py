"""A stratified, species-paired analysis with fixed reference rules and overlap checks."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
import csv
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from predict import read,check
from batches import STANDARD,ARMS

MODELS=[a[0] for a in ARMS.values()]
PRIMARY=['chance','perch_pair','mel_full','direct']
OTHER=['perch_repeat','perch_timing','perch_bands','song_full','freq_rule','band_rule']
STRATA=['all','absent_608','shared_608']

def limits(x,alpha=.05):
    return np.percentile(x,[50*alpha,100-50*alpha]).tolist()

def rank_measures(y,rank,mask):
    pairs={}
    valid=np.array([sorted(v)==list('123') for v in rank])
    for a,b in combinations([1,2,3],2):
        eligible=mask&valid&((y==a)|(y==b))
        win=[s.index(str(k))<s.index(str(a+b-k)) for s,k,u in zip(rank,y,eligible) if u]
        pairs[f'{a}{b}']=dict(n=len(win),wins=int(sum(win)),accuracy=float(np.mean(win)))
    return dict(pairwise=pairs,complete=int((valid&mask).sum()))

def summary(y,pred,points,sp,mask):
    ys=y[mask]
    pred=pred[mask]
    points=points[mask]
    sp=sp[mask]
    cm=np.zeros((3,3))
    avg=[]
    for i in range(3):
        sub=ys==i+1
        cm[i]=pred[sub].sum(0)
        avg.append(float(np.mean([points[sp==k].mean() for k in np.unique(sp[sub])])))
    recall=cm.diagonal()/np.bincount(ys,minlength=4)[1:]
    return dict(n=len(ys),correct=float(points.sum()),accuracy=float(points.mean()),confusion=cm.tolist(),
                recall=recall.tolist(),votes=cm.sum(0).tolist(),species_macro=float(np.mean(avg)),recall_per_species=avg)

def bootstrap(y,sp,novel,names,hits):
    rng=np.random.default_rng(618011)
    means={}
    for k in (0,1):
        perclass=[]
        for c in range(1,4):
            mask=(y==c)&(novel==k)
            keys=np.unique(sp[mask])
            matrix=np.array([np.r_[np.sum(sp==key),hits[sp==key].sum(0)] for key in keys])
            assert matrix[:,0].sum()==mask.sum()
            w=rng.multinomial(len(keys),[1/len(keys)]*len(keys),size=20000)
            out=w@matrix
            perclass.append(out[:,1:]/out[:,:1])
        means[k]=np.mean(perclass,axis=0)
    return dict(all=(means[0]*4+means[1]*5)/9,absent_608=means[1],shared_608=means[0])

def match(key,y,hits,names):
    grouped=defaultdict(list)
    for i,k in enumerate(key):
        grouped[str(k)].append(i)
    w=np.zeros(len(key))
    sizes={}
    for k,ids in sorted(grouped.items()):
        n=np.bincount(y[ids],minlength=4)[1:]
        if n.min():
            w[ids]=n.min()/n[y[ids]-1]
        sizes[k]=n.tolist()
    if not np.any(w):
        return dict(counts=sizes,files=0)
    masses=np.bincount(y,weights=w,minlength=4)[1:]
    assert np.allclose(masses,masses[0])
    for ids in grouped.values():
        v=np.bincount(y[ids],weights=w[ids],minlength=4)[1:]
        assert np.allclose(v,v[0])
    means=w@hits/w.sum()
    return dict(counts=sizes,files=int((w>0).sum()),mass_per_class=int(round(masses[0])),
                kish_n=float(w.sum()**2/(w@w)),accuracy=dict(zip(names,means.tolist())))

def main():
    for file in ('locked.sha256','replies.sha256','blind.sha256'):
        check(file)
    with (ROOT/'scored.csv').open() as f:
        rows=list(csv.DictReader(f))
    data=read('evidence.json')
    assert len(data)==len(rows)==270 and all(u['path']==v['path'] for u,v in zip(rows,data))
    y=np.array([int(r['gold']) for r in rows])
    novel=np.array([int(r['absent_from_608']) for r in rows])
    oldpanel=np.array([int(r['in_earlier_panels']) for r in rows])
    sp=np.array([r['species'] for r in rows])
    assert len(set(sp))==228 and sorted(Counter(y).values())==[90]*3
    assert all(len(set(y[sp==x]))==len(set(novel[sp==x]))==1 for x in set(sp))
    subsets=dict(all=np.ones(len(y),bool),absent_608=novel==1,shared_608=novel==0,
                 outside_earlier=oldpanel==0,inside_earlier=oldpanel==1)
    result={'classes':STANDARD,'methods':{},'primary':PRIMARY,'contrasts':{},'strata':{},'matched':{},'binary_bound':{}}
    rank={k:[r[k] for r in rows] for k in MODELS}
    probs={}
    for m,raw in rank.items():
        pred=np.array([int(w[0]) if w and w[0] in '123' else 0 for w in raw])
        probs[m]=(pred[:,None]==np.arange(1,4)).astype(float)
    # Rules use only labels implicit in the protocol, with no fitting or tuning.
    peaks=np.array([v['direct'][1] for v in data])
    rule=np.where(peaks<1000,3,np.where(peaks<4000,1,2))
    probs['freq_rule']=(rule[:,None]==np.arange(1,4)).astype(float)
    channels=np.array([[int(c) for c in v['perch']] for v in data])
    band=channels[:,[4,6,3]]
    top=(band==band.max(axis=1,keepdims=True)).astype(float)
    probs['band_rule']=top/top.sum(axis=1,keepdims=True)
    probs['chance']=np.full((len(y),3),1/3)
    names=list(probs)
    hits=np.stack([p[np.arange(len(y)),y-1] for p in probs.values()],axis=1)
    draws=bootstrap(y,sp,novel,names,hits)
    bj=channels[:,:2].sum(1)
    for stratum,sub in subsets.items():
        n=np.bincount(y[sub],minlength=4)[1:]
        assert n.min()==n.max()
        result['strata'][stratum]=dict(n=int(n.sum()),per_class=n.tolist(),species=len(set(sp[sub])))
        cells=[np.bincount(y[sub&((bj>=9)==b)],minlength=4)[1:] for b in (False,True)]
        result['binary_bound'][stratum]=dict(counts=np.array(cells).tolist(),
            ceiling=float(sum(c.max() for c in cells)/n.sum()))
        for j,m in enumerate(names):
            u=summary(y,probs[m],hits[:,j],sp,sub)
            if m in rank:
                u.update(rank_measures(y,rank[m],sub))
            if stratum in draws:
                u['ci95']=limits(draws[stratum][:,j])
            result['methods'].setdefault(m,{})[stratum]=u
    result['matched']['perch_sum']=match(bj,y,hits,names)
    result['matched']['perch_two_digits']=match([v['perch'][:2] for v in data],y,hits,names)
    result['matched']['frequency_band']=match(np.searchsorted([1000,2000,4000],peaks,side='right'),y,hits,names)
    for j,m in enumerate(names):
        full=result['methods'][m]['all']
        print(f"{m:15s} {full['correct']:6.2f} {full['accuracy']*100:5.1f}",' '.join(f'{r*100:5.1f}' for r in full['recall']),
              'novel',round(100*result['methods'][m]['absent_608']['accuracy'],1),
              'spp',round(100*full['species_macro'],1),'matched',round(100*result['matched']['perch_sum']['accuracy'][m],1))
    i=names.index('perch_full')
    for m in PRIMARY+OTHER:
        j=names.index(m)
        col={}
        for s,boot in draws.items():
            mask=subsets[s]
            d=hits[mask,i]-hits[mask,j]
            change=boot[:,i]-boot[:,j]
            v=dict(delta=float(d.mean()),ci95=limits(change))
            if m in MODELS:
                v.update(gain=int((d>0).sum()),loss=int((d<0).sum()))
            if m in PRIMARY and s=='all':
                v['ci9875']=limits(change,.05/len(PRIMARY))
            col[s]=v
        result['contrasts'][m]=col
        u=col['all']
        print('perch_full minus',m,np.round(100*np.array([u['delta'],*u['ci95'],*u.get('ci9875',[])]),2).tolist())
    first=np.argmax(probs['perch_full'],axis=1)
    second=np.argmax(probs['perch_repeat'],axis=1)
    observed=float((first==second).mean())
    expected=float((np.bincount(first,minlength=3)@np.bincount(second,minlength=3))/(len(y)**2))
    result['repeat']=dict(agree=int((first==second).sum()),proportion=observed,kappa=(observed-expected)/(1-expected) if expected<1 else None,
                          both_right=int((hits[:,i]*hits[:,names.index('perch_repeat')]).sum()))
    print('repeat',result['repeat'],'best binary-only decoding',result['binary_bound']['all'])
    (ROOT/'summary.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')

if __name__=='__main__':
    main()
