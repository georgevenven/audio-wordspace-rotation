"""Test the bias hypothesis for other encoders and tasks. No new model calls."""
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
import csv
import json
import sys

import networkx as nx
import numpy as np

from common import ROOT, check, freeze, save, jread

F = ROOT/'limits'
STUDIES = ('beans','species','esc','isometry')


def acquire(study):
    if study=='isometry':
        return ROOT/'isometry/scores.sha256',ROOT/'isometry/paired.csv',ROOT/'isometry/answers.jsonl'
    return tuple(ROOT/'direct'/f'{study}{ext}' for ext in ['-scores.sha256','-paired.csv','.jsonl'])


def rows(study):
    seal,labels,answers = acquire(study)
    check(seal)
    source = {}
    with (ROOT/'proof/questions.csv').open() as f:
        for r in csv.DictReader(f):
            source[r['item']] = {r[a] for a in 'ABCDQ'}
    with answers.open() as f:
        output = {tuple(r['key']):r for r in map(json.loads,f)}
    with labels.open() as f:
        for v in csv.DictReader(f):
            series,domain,k = v['series'],v['domain'],v['id']
            if study=='isometry':
                arms = output.pop((series,domain,k))['arms']
                pairs = [('center','center_words','centered_cosine'),('raw','raw_words','raw_cosine')]
            else:
                arms = output.pop((series,k))['views']
                pairs = [('random','rigid','nearest')]
                if 'spun' in arms:
                    pairs.append(('spun','rigid','nearest'))
            if domain=='zebra' or int(v['duplicate']):
                continue
            for a,b,c in pairs:
                old,new = arms[a],arms[b]
                for tag,val in [(a,old),(b,new)]:
                    assert v['order']==val['order'] and val['style']=='knn'
                    assert int(v[tag])==(val['prediction'] if val.get('stopped') else -1)
                    if int(v[tag])>=0:
                        assert val['piece']==v['order'][int(v[tag])]
                        assert val['top']==val['choices'][int(v[tag])]
                        assert val['logits'][int(v[tag])]==max(val['logits'])
                assert old['prompt']==new['prompt'] and old['choices']==new['choices']
                assert a!=b and old['vector_sha']!=new['vector_sha']
                x = dict(z=np.array(old['logits']),new_z=np.array(new['logits']),
                         old=int(v[a]),word=int(v[b]),condition=(domain,v['order'],old['prompt'],tuple(old['choices'])),
                         group=v['group'],files=source.get(k,set()),truth=int(v['truth']),nearest=int(v[c]))
                if domain in ('crow','otter','unseen'):
                    assert len(x['files'])==5
                yield series+'/'+a,k,x
    assert not output


def compare(items,target):
    graphs = {label:nx.Graph() for label in ['original','slack']}
    by_text = defaultdict(list)
    for id_,r in items.items():
        by_text[r['condition']].append(id_)
    comparison = []
    for idlist in by_text.values():
        for i,j in combinations(sorted(idlist),2):
            x,y = items[i],items[j]
            a,b = x[target],y[target]
            if a==b or x['group']==y['group'] or x['files'] & y['files']:
                continue
            margin = []
            for name in ['z','new_z']:
                gap = (x[name][b]-x[name][a])+(y[name][a]-y[name][b])
                margin.append(gap)
            comparison.append(margin)
            if margin[0]>0:
                graphs['original'].add_edge(i,j)
            if margin[0]>.1:
                graphs['slack'].add_edge(i,j)
    d = np.array(comparison)
    accuracy = ((d<0)+.5*(d==0)).mean(axis=0)
    summary = dict(n=len(items),pairs=len(d),old_pairs=float(accuracy[0]),word_pairs=float(accuracy[1]),
                   old=sum(r['old']==r[target] for r in items.values()),word=sum(r['word']==r[target] for r in items.values()))
    certs = {}
    for name,graph in graphs.items():
        witness = sorted(sorted(p) for p in nx.max_weight_matching(graph,maxcardinality=True))
        threshold = Fraction(1,10) if name=='slack' else 0
        used = set()
        for i,j in witness:
            x,y = items[i],items[j]
            a,b = x[target],y[target]
            assert x['condition']==y['condition'] and a!=b and x['group']!=y['group']
            assert x['files'].isdisjoint(y['files'])
            assert i!=j and i not in used and j not in used
            used.update([i,j])
            assert (Fraction(float(x['z'][b]))-Fraction(float(x['z'][a]))+
                    Fraction(float(y['z'][a]))-Fraction(float(y['z'][b])))>threshold
        limit = len(items)-len(witness)
        assert summary['old']<=limit
        summary[name] = dict(ceiling=limit,excess=summary['word']-limit,count=len(witness))
        certs[name] = witness
    return summary,certs


def main(study):
    lock = F/'transfer-plan.sha256'
    if study=='plan':
        deps = [ROOT/t for t in ['isometry/plan.sha256','direct/plan.sha256',
                'limits/extension.sha256','proof/export.sha256']]
        for p in deps:
            check(p)
        freeze(lock,[*deps,F/'transfer_bound.py',ROOT/'docs/bias-transfer.md'])
        return
    check(lock)
    assert study in STUDIES
    data = defaultdict(dict)
    for group,k,r in rows(study):
        assert k not in data[group]
        data[group][k]=r
    stats,links={},{}
    for group,bank in data.items():
        for target in ['truth','nearest']:
            label=group+'/'+target
            q,w = compare(bank,target)
            stats[label],links[label] = q,w
            print(study,label,q['n'],q['old'],q['original']['ceiling'],q['word'],q['slack']['ceiling'],
                  round(q['old_pairs'],4),round(q['word_pairs'],4))
    out = F/f'{study}-bounds.json',F/f'{study}-pairs.json'
    save(out[0],stats)
    save(out[1],links,True)
    freeze(F/f'{study}-test.sha256',[*out,lock,acquire(study)[0]])


if __name__=='__main__':
    main(sys.argv[1])
