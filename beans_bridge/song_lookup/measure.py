"""Grade anonymous pointers, then use only their connected components as type labels."""
from collections import Counter
import sys

import numpy as np
from scipy.sparse.csgraph import connected_components

from common import ROOT,check,freeze,jread,save
from metrics import csvout
from examples import F,GROUPS,PILOT,COMPLETE,METHODS,prepared,order
from point import prior
from evaluation import evaluate,paired
from rotation import unit

READS=('exact','open','restricted')
TARGETS=(*METHODS,'cosine','mean_cosine','limited_cosine','ward','chance')


def group(links,mutual=False):
    graph=np.zeros((len(links),len(links)),bool)
    for i,j in enumerate(links):
        if j>=0 and (not mutual or links[j]==i):
            graph[i,j]=True
    return connected_components(graph,directed=False)[1]


def criterion(times,ref):
    matches=paired([[*t,0] for t in times],ref)[0]
    labels=[ref[matches[j]][2] if j in matches else None for j in range(len(times))]
    counts=Counter(labels)
    valid=np.array([t is not None and counts[t]>=2 for t in labels])
    common=np.array([[t is not None and t==v and i!=j for j,v in enumerate(labels)] for i,t in enumerate(labels)])
    assert np.array_equal(valid,common.any(axis=1))
    return valid,common


def assess_edges(times,links,truth,valid,ref,mode):
    n=len(links)
    use=links>=0
    i=np.arange(n)
    assert not (i==links).any()
    ok=use&truth[i,links]
    hit=int(ok.sum())
    decisions=int(valid.sum())
    out=dict(available=int(sum(use)),total=n,eligible=decisions,hits=hit,
             portion=float(hit/decisions) if decisions else None,coverage=float(use.mean()))
    for option,mutual in [('all',False),('mutual',True)]:
        labels=group(links,mutual)
        rows=[[*t,int(v)] for t,v in zip(times,labels,strict=True)]
        stats=evaluate(rows,ref)[0]
        out[option+'_joint']=stats['joint_f1']
        out[option+'_types']=stats['n_types']
    return out


def cosine(x):
    v=unit(x.astype(float))
    scores=v@v.T
    np.fill_diagonal(scores,-np.inf)
    return scores.argmax(axis=1)


def decode(c,plan,observations):
    vectors,times=prepared(c)
    n=len(times)
    arms={}
    ids={}
    ids['cosine']=cosine(vectors['events'])
    assert np.array_equal(ids['cosine'],cosine(vectors['event_random']))
    ids['mean_cosine']=cosine(vectors['mean'])
    ids['limited_cosine']=cosine(vectors['reduced'])
    for a in METHODS:
        rows=[]
        for i in range(n):
            key=c+'/'+a+'/'+str(i)
            trial=plan.pop(key)
            answer=observations.pop(key)
            assert trial['sha']==answer['sha']
            choices,q=order(c,i,n,a)
            assert trial['rows']==[*choices,q]
            rows.append(dict(i=i,source=q,probability=answer['probability'],
                      **{m:int(choices[answer[m]]) if answer[m]>=0 else -1 for m in READS}))
        arms[a]=rows
    return arms,ids,times


def save_links():
    check(F/'answers.sha256')
    plan=jread(F/'plan.json')['jobs']
    answers=prior(F/'answers.jsonl')
    edges={}
    for c in COMPLETE:
        arms,ids,times=decode(c,plan,answers)
        edges[c]=dict(arms=arms,times=times,cosines={k:v.tolist() for k,v in ids.items()})
    assert not plan and not answers
    save(F/'links.json',edges,True)
    freeze(F/'links.sha256',[F/'answers.sha256',F/'links.json'])


def metrics():
    check(F/'links.sha256')
    check(PILOT/'scores.sha256')
    db=jread(F/'links.json')
    refs=jread(PILOT/'details.json')
    table=[]
    null=[]
    compare=[]
    for c,e in db.items():
        times=e['times']
        r=refs[c]['ref']
        valid,truth=criterion(times,r)
        allowed=int(valid.sum())
        null.append(dict(clip=c,eligible=allowed,
                expected=float(np.mean(truth[valid].sum(1)/(len(times)-1))) if allowed else None))
        for label,v in e['cosines'].items():
            row=assess_edges(times,np.array(v),truth,valid,r,label)
            table.append(dict(clip=c,method=label,matched=None,agreement=None,probability=None,**row))
        for arm,answers in e['arms'].items():
            for name in READS:
                links=np.array([a[name] for a in answers])
                tag=arm+'/'+name
                baseline='mean_cosine' if arm in ('mean','frames') else (
                          'limited_cosine' if arm=='reduced' else 'cosine')
                match=int((links==np.array(e['cosines'][baseline])).sum())
                target=int(sum(a[name]==a['source'] for a in answers))
                prob=float(np.mean([a['probability'] for a in answers]))
                result=assess_edges(times,links,truth,valid,r,tag)
                table.append(dict(clip=c,method=tag,matched=target,agreement=match,probability=prob,**result))
        for name in READS:
            left=e['arms']['events']
            right=e['arms']['again']
            meta=[(a[name],b[name]) for a,b in zip(left,right,strict=True)]
            compare.append(dict(clip=c,channel=name,both=sum(x>=0 and y>=0 for x,y in meta),
                            same=sum(x==y and x>=0 for x,y in meta),total=len(meta)))
    csvout(F/'paired.csv',table)
    summary={}
    for key in dict.fromkeys(r['method'] for r in table):
        stats={}
        for tag,stem in [('all',''),('zebra','Z'),('bengalese','B'),('canary','C')]:
            entries=[r for r in table if r['method']==key and r['clip'].startswith(stem)]
            means={}
            for k in ('portion','all_joint','mutual_joint','all_types','mutual_types','probability'):
                values=[r[k] for r in entries if r[k] is not None]
                means[k]=float(np.mean(values)) if values else None
            sums={k:sum((r[k] or 0) for r in entries) for k in ('total','eligible','hits','available','matched','agreement')}
            stats[tag]=dict(**sums,**means)
        summary[key]=stats
        if key.endswith('/exact') or key.endswith('/restricted') or '/' not in key:
            s=stats['all']
            print(key,s['available'],s['eligible'],s['hits'],round(s['portion'],4),
                           round(s['all_joint'],4),round(s['mutual_joint'],4),s['matched'])
    save(F/'scores.json',dict(methods=summary,random_choice=null,agreement=compare))
    freeze(F/'scores.sha256',[F/'links.sha256',PILOT/'scores.sha256',F/'scores.json',F/'paired.csv'])


if __name__=='__main__':
    save_links()
    metrics()
