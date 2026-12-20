"""Same-lag pair comparisons. Human annotations are opened after attention capture is sealed."""
from functools import lru_cache
from itertools import product
import sys

import numpy as np
from scipy.stats import rankdata

from common import ROOT,H,check,hashfile,save,freeze,jread
from metrics import csvout
from observe import F,BANK,GROUPS,SONG,file_for,COMPLETE,at,bases
from rotation import LAG


def moments(units):
    grid = (np.arange(1000)+.5)*5
    event = np.full(1000,-1,int)
    kind = event.copy()
    codes = {}
    for i,(a,b,t) in enumerate(units):
        mask = (grid>=a)&(grid<b)
        assert np.all(event[mask]<0)
        event[mask]=i
        kind[mask]=codes.setdefault(t,len(codes))
    assert np.all((event<0)==(kind<0))
    return event,kind


def auc(values,y):
    """One row per score channel. Half credit for ties."""
    assert values.shape[1]==len(y)
    n=int(y.sum())
    m=len(y)-n
    if not n or not m:
        return np.full(len(values),np.nan)
    order=rankdata(values,axis=1)
    return (order[:,y].sum(axis=1)-n*(n+1)*.5)/(n*m)


def local(matrix,events):
    i=np.arange(4,997)
    vocal=events[i]>=0
    i=i[vocal]
    change=events[i]!=events[i-1]
    first=matrix[:,i,i-1]
    window=np.zeros_like(first)
    for a in range(4):
        for b in range(1,5):
            window+=matrix[:,i+a,i-b]/16.
    return auc(-first,change),auc(-window,change),dict(edges=int(change.sum()),inside=int((~change).sum()))


def compare_lag(matrix,events,kinds):
    summary=[]
    blocks=[]
    for lag in range(40,701):
        eligible=(events[lag:]>=0)&(events[:-lag]>=0)&(events[lag:]!=events[:-lag])
        later=np.flatnonzero(eligible)+lag
        earlier=later-lag
        y=kinds[later]==kinds[earlier]
        n=int(y.sum())
        m=len(y)-n
        if min(n,m)<5:
            continue
        values=np.vstack([matrix[:,later,earlier],matrix[:,later,earlier+1]])
        result=auc(values,y)
        summary.append((lag,n,m))
        blocks.append(result)
    info=dict(lags=len(blocks),positive=sum(s[1] for s in summary),negative=sum(s[2] for s in summary))
    if not blocks:
        return None,None,info,[]
    mean=np.mean(blocks,axis=0)
    raw=[dict(lag=l,positive=n,negative=m,auc=v.tolist()) for (l,n,m),v in zip(summary,blocks,strict=True)]
    return *np.split(mean,2),info,raw


def score_matrix(observation,c,a):
    name=c+'/'+a
    p=file_for(c,a)
    assert hashfile(p)==observation[name]['sha']
    with np.load(p) as data:
        prob,dots=data['weights'],data['dots']
        assert prob.shape==dots.shape==(4,1000,1000)
    # Only a comparator at scoring time. This never appears in any model input.
    v=at(bases(c),a,c).astype(np.float32)
    v/=np.linalg.norm(v,axis=1,keepdims=True)
    input_dot=v@v.T
    assert np.all(np.isfinite(input_dot))
    return np.concatenate([prob,dots,input_dot[None]])


def measurements(observation,c,ref):
    event,kind=moments(ref)
    for a in BANK:
        matrix = score_matrix(observation,c,a)
        for clock in (('original','shifted') if a=='delayed' else ('original',)):
            offset = LAG if clock=='shifted' else 0
            e,z=np.roll(event,offset),np.roll(kind,offset)
            one,four,boundaries=local(matrix,e)
            direct,next_,counts,lag_data=compare_lag(matrix,e,z)
            row=dict(clip=c,arm=a if not offset else 'delayed_aligned',**counts,**boundaries)
            results=[]
            channels=[*GROUPS,*['logit_'+g for g in GROUPS],'input_cosine']
            for j,g in enumerate(channels):
                results.append(dict(**row,score=g,auc=float(direct[j]) if direct is not None else None,
                                    follower=float(next_[j]) if next_ is not None else None,
                                    boundary=float(one[j]),boundary4=float(four[j])))
            yield results,lag_data


def summarize(rows):
    results={}
    for name,z in [('all',''),('zebra','Z'),('bengalese','B'),('canary','C')]:
        total={}
        for r in rows:
            if not r['clip'].startswith(z):
                continue
            kind=total.setdefault(r['arm'],{}).setdefault(r['score'],{})
            for k in ('auc','follower','boundary','boundary4'):
                if r[k] is not None:
                    kind.setdefault(k,[]).append(r[k])
        for methods in total.values():
            for metric in methods.values():
                for k,v in metric.items():
                    metric[k]=dict(mean=float(np.mean(v)),n=len(v))
        results[name]=total
    return results


def paired(rows,birds):
    by_id={(r['clip'],r['arm'],r['score']):r for r in rows}
    def sample(codes,measure='auc'):
        result={}
        for c in COMPLETE:
            a=[by_id[(c,*k)][measure] for k in codes]
            if None not in a:
                result[c]=a[0]-a[1]
        return result
    def tests(diff):
        labels=sorted({birds[k] for k in diff})
        d=np.array(list(diff.values()))
        grouped=[sum(v for c,v in diff.items() if birds[c]==bird) for bird in labels]
        flips=np.array(list(product([-1.,1.],repeat=len(labels))))@grouped
        drop=[np.mean([v for c,v in diff.items() if birds[c]!=bird]) for bird in labels]
        return dict(n=len(d),birds=len(labels),mean=float(d.mean()),wins=int(sum(d>0)),losses=int(sum(d<0)),
                  p_flip=float(np.mean(abs(flips)>=abs(d.sum())-1.e-10)),drop=[float(min(drop)),float(max(drop))])
    result={}
    for measure in ('auc','follower','boundary','boundary4'):
        for target in ('matched','random','mass','input_cosine'):
            result['bare_over_'+target+'/'+measure]=tests(sample([('bare','selected'),('bare',target)],measure))
        for arm in ('permuted','random','projected'):
            result['timed_over_'+arm+'/'+measure] = tests(sample([('full','selected'),(arm,'selected')],measure))
    return result


def main():
    check(F/'observed.sha256')
    check(SONG/'scores.sha256')
    proof = jread(F/'observations.json')
    labels=jread(SONG/'details.json')
    birds={c:z['bird'] for c,z in jread(SONG/'source.json')['clips'].items()}
    table=[]
    raw={}
    for c in COMPLETE:
        for rows,curves in measurements(proof,c,labels[c]['ref']):
            raw[c+'/'+rows[0]['arm']]=curves
            table.extend(rows)
        print(c,'processed',len(table),'rows')
    assert len(table)==12*8*9
    groups=summarize(table)
    effects=paired(table,birds)
    report=dict(groups=groups,paired=effects,
        max_relative=max(v['max_relative'] for v in proof.values()),
        max_probability_error=max(v['probability_difference'] for v in proof.values()))
    print('max reconstruction error',report['max_relative'])
    for k,v in groups['all'].items():
        print(k,{t:round(m['auc']['mean'],4) for t,m in v.items()})
    files = [F/'scores.json',F/'paired.csv',F/'by_lag.json']
    save(files[0],report)
    csvout(files[1],table)
    save(files[2],raw,True)
    freeze(F/'scores.sha256',[*files,F/'observed.sha256',SONG/'scores.sha256',ROOT/'metrics.py'])


if __name__=='__main__':
    main()
