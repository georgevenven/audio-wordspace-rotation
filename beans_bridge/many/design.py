"""Construct disjoint support and query pools after the separate open-name experiment is sealed."""
from common import *
from collections import defaultdict
import numpy as np
import csv

F=ROOT/'many'
LENGTHS=(4,8,16)
ARMS=['centered','random','rigid','spun','broken','translated']
WORDS='lake salt rope tank pen wood soap moon road tree drum star foot ring page shop'.split()
ABC='ABCDEFGHIJKLMNOP'


def arrange(labels,pcs,previous):
    assert labels.keys()==pcs.keys()
    grouped=defaultdict(set)
    for k,p in pcs.items():grouped[p].add(k)
    by=defaultdict(list)
    skipped=[];ambiguous=[]
    for pcm,ids in sorted(grouped.items()):
        classes=set().union(*(labels[i] for i in ids))
        if len(classes)!=1:
            ambiguous.extend(ids)
            continue
        group,=classes
        keys=sorted(ids)
        by[group].append(keys[0])
        skipped.extend(keys[1:])
    prototype={};query={}
    for g,records in sorted(by.items()):
        clips=sorted(records,key=lambda k:rank('more-support',k))
        prototype[g]=clips[0]
        for k in clips[1:]:query[k]=g
    assert set(prototype.values()).isdisjoint(query) and len(prototype)>=max(LENGTHS)
    stream={};truth={}
    order=sorted(query,key=lambda v:rank('more-position',v))
    for idx,k in enumerate(order):
        correct=query[k]
        others=sorted((g for g in prototype if g!=correct),
                      key=lambda g:rank('more-challenger',k+prototype[g]))
        shorter=set()
        for n in LENGTHS:
            pos=idx%n
            choices=sorted(others[:n-1],key=lambda g:rank(f'more-order-{n}',k+prototype[g]))
            choices.insert(pos,correct)
            u=[prototype[g] for g in choices]
            assert k not in u and len(set(u))==n and shorter.issubset(u)
            assert len(set(pcs[j] for j in u+[k]))==n+1
            shorter=set(u)
            t=rank(f'more-episode-{n}',k)
            stream[t]=u+[k]
            truth[t]=dict(group=rank('target-species',correct),truth=pos,
                          exposure=any(a in previous for a in stream[t]))
    assert len(truth)==len(query)*len(LENGTHS)
    for n in LENGTHS:
        counts=np.bincount([truth[t]['truth'] for t,v in stream.items() if len(v)==n+1],minlength=n)
        assert counts.max()-counts.min()<=1
    summary=dict(source_unique=len(labels),reference=len(prototype),queries=len(query),unclassified=sorted(ambiguous),
                 redundant=sorted(skipped),target_species=len(set(query.values())),exposed=sum(r['exposure'] for r in truth.values()),
                 episodes=len(stream))
    return {t:stream[t] for t in sorted(stream)},truth,summary


def test():
    labels={H(str(i)):{str(i%50)} for i in range(517)}
    pcs={k:k for k in labels}
    keys=list(pcs)
    pcs[keys[50]]=pcs[keys[0]]
    pcs[keys[1]]=pcs[keys[2]]
    stream,truth,info=arrange(labels,pcs,set())
    assert len(info['redundant'])==1 and len(info['unclassified'])==2 and info['queries']==464
    for key,seq in stream.items():
        hits=[i for i,k in enumerate(seq[:-1]) if labels[k]==labels[seq[-1]]]
        assert hits==[truth[key]['truth']]


def main():
    check(F/'design.sha256')
    check(F/'features.sha256')
    check(ROOT/'survey/scores.sha256')
    q=ROOT/'survey/reports/unseen-species-sci.csv'
    labels=defaultdict(set)
    with q.open() as f:
        for v in csv.DictReader(f):labels[v['signal']].add(v['reference'])
    assert len(labels)==1246
    pcm=jread(F/'overlap.json')
    stream,truth,summary=arrange(labels,pcm['pcm'],pcm['previous'])
    for name,obj in [('input',stream),('sealed',truth),('counts',summary)]:
        p=F/(name+'.json')
        if p.exists():assert jread(p)==obj
        else:save(p,obj,True)
    print(summary)
    freeze(F/'input.sha256',[F/'input.json',F/'design.sha256',F/'features.sha256'])
    freeze(F/'labels.sha256',[F/'sealed.json',F/'counts.json',F/'input.sha256',q,ROOT/'survey/scores.sha256'])


if __name__=='__main__':
    import sys
    test()
    if 'test' not in sys.argv:main()
