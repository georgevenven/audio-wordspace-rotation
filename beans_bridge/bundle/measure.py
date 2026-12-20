"""Assess retrieval of four properties from one continuous key per animal."""
from collections import defaultdict
from itertools import combinations
import csv

import numpy as np

from common import ROOT, check, jread, freeze,save
from metrics import csvout,boot_means,reference,letters
from turns import existing
from packing import F,ARMS,WORDS,REAL,SIZES,COUNT,rows


def collect():
    saved = existing(F/'outputs.jsonl')
    official = {}
    for t,size in zip(REAL,SIZES,strict=True):
        cases=rows(t)
        actual=letters(cases,reference(cases))
        with (ROOT/'scenes/reports'/(t+'.csv')).open() as f:
            old={r['id']:r for r in csv.DictReader(f)}
        assert len(old)==len(cases)==size
        for x,v in zip(cases,actual,strict=True):
            prior = old[x['id']]
            assert prior['gold']==v
            official[x['id']] = {k:'ABCD'.index(prior[k]) for k in ('gold','glimmer','rule','text')}
    for p in jread(F/'signals.json'):
        item = p['id']
        outputs = saved.pop((item,))['outputs']
        n = len(p['order'])
        j = p['attribute']
        prior = dict(gold=p['exact'],glimmer=-1,rule=-1,text=-1) if p['synthetic'] else {
            k:p['original'].index(v) for k,v in official.pop(item).items()}
        row = dict(id=item,attribute=WORDS[j],scene=p['scene'],group=p['group'],order=p['order'],
                   synthetic=p['synthetic'],n=n,tied=p['tied'],truth=prior['gold'],missing=p['missing'],
                   earlier=prior['glimmer'],rule=prior['rule'],prior=prior['text'],exact=p['exact'],
                   absolute_exact=p['absolute_exact'],synonym_exact=p['synonym'],sha=p['table_sha'])
        for a in ARMS:
            response = outputs[a]
            assert response['slot_sha']==p['slot_sha'][a] and response['order']==p['order']
            first = response['prediction']
            if first>=0:
                assert response['piece']==p['order'][first] and 'next_token' in response
            row[a]=first if response.get('stopped') else -1
            row[a+'_first']=first
            row[a+'_forced']=response['forced']
        yield row
    assert not saved and not official


def stats(fields,group):
    names = list(fields)
    matrix = np.column_stack([np.asarray(fields[k],float) for k in names])
    ci = np.quantile(boot_means(matrix,group,seed=82530),[.025,.975],axis=0)
    return dict(n=len(matrix),groups=len(set(group)),metrics={k:dict(mean=float(x.mean()),
          total=float(x.sum()),ci95=q.tolist()) for k,x,q in zip(names,matrix.T,ci.T,strict=True)})


def report(block):
    def get(k):
        return np.array([r[k] for r in block])
    n,y,q,m = get('n'),get('truth'),get('exact'),get('primary')
    metrics = dict(tied=get('tied'),expected_chance=1/n,exact=q==y,disagrees_gold=q!=y,
                   absolute_exact=get('absolute_exact')==y,synonym_exact=get('synonym_exact')==y)
    if not block[0]['synthetic']:
        for name in ('earlier','rule','prior'):
            metrics[name]=get(name)==y
    for name in ARMS:
        r=get(name)
        metrics[name]=r==y
        metrics[name+'/first']=get(name+'_first')==y
        metrics[name+'/legal']=get(name+'_first')>=0
        metrics[name+'/complete']=r>=0
        metrics[name+'/forced']=get(name+'_forced')==y
        metrics[name+'/match']=r==q
    for name in ('absolute','synonym'):
        metrics[name+'/ownmatch']=get(name)==get(name+'_exact')
    for name in ('random','absolute','english','synonym','literal','others','move','exact'):
        metrics['over/'+name]=(m==y).astype(int)-(get(name)==y).astype(int)
        metrics['advantage/'+name]=(m==q).astype(int)-(get(name)==q).astype(int)
    metrics['others/unchanged']=(m>=0)&(get('others')==m)
    metrics['move/unchanged']=(m>=0)&(get('move')==m)
    metrics['move/follow']=(m>=0)&(get('move')==(m+1)%n)
    metrics['move/moved_match']=get('move')==(q+1)%n
    metrics['only_language']=(m==y)&(q!=y)
    metrics['only_arithmetic']=(m!=y)&(q==y)
    return stats(metrics,[r['scene'] for r in block])


def paired(block):
    tables = defaultdict(dict)
    for r in block:
        tables[r['group']][r['attribute']]=r
    both,groups,different,all_pairs=[],[],[],[]
    arms = ['exact',*ARMS]
    if not block[0]['synthetic']:
        arms.extend(['earlier','rule','prior'])
    for group,data in tables.items():
        if len(data)<2:
            continue
        assert len({(r['order'],r['sha']) for r in data.values()})==1
        all_items = list(data.values())
        def grade(items):
            obs={k:int(all(z[k]==z['truth'] for z in items)) for k in arms}
            obs.update({k+'/exact':int(all(z[k]==z['exact'] for z in items)) for k in arms})
            obs['scene']=items[0]['scene']
            obs['common_answer']=int(len({r['truth'] for r in items})==1)
            obs['change']=int(len({r['primary'] for r in items})>1 and all(r['primary']>=0 for r in items))
            return obs
        groups.append(grade(all_items))
        if 'high' in data and 'low' in data:
            both.append(grade([data['high'],data['low']]))
        for a,b in combinations(all_items,2):
            z=grade([a,b])
            all_pairs.append(z)
            if a['truth']!=b['truth']:
                different.append(z)
    def describe(part):
        return stats({k:[r[k] for r in part] for k in part[0] if k!='scene'},[r['scene'] for r in part])
    assert len(both)==(192 if block[0]['synthetic'] else 293)
    return dict(high_low=describe(both),all=describe(groups),pairs=describe(all_pairs),distinct=describe(different))


def main():
    check(F/'outputs.sha256')
    check(ROOT/'scenes/locked.sha256')
    table = list(collect())
    assert len(table)==COUNT
    scores={}
    for kind,flag in [('synthetic',True),('real',False)]:
        block = [r for r in table if r['synthetic']==flag]
        parts = {k:[r for r in block if r['attribute']==k] for k in WORDS}
        if flag:
            parts['all']=block
        outcome = scores[kind] = {k:report(v) for k,v in parts.items()}
        for k,d in outcome.items():
            print(kind,k,'of',d['n'],{a:int(d['metrics'][a]['total']) for a in ('exact',*ARMS,'primary/match')})
        outcome['joint']=paired(block)
        for t in ['high_low','all','distinct']:
            d=outcome['joint'][t]
            print(kind,t,'of',d['n'],{a:int(d['metrics'][a]['total']) for a in ('exact','primary','random','synonym','english')})
    csvout(F/'paired.csv',table)
    save(F/'scores.json',scores)
    freeze(F/'scores.sha256',[F/'outputs.sha256',F/'scores.json',F/'paired.csv',
          ROOT/'scenes/locked.sha256',*[ROOT/'scenes/reports'/(k+'.csv') for k in REAL]])


if __name__=='__main__':
    main()
