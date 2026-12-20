"""Evaluate the complete one-token answer, the next token and the underlying comparison."""
import csv
import numpy as np
from common import ROOT, check, freeze, jread, save
from metrics import csvout, boot_means
from ask import F, GROUPS, STANDARD, SHORT, existing


def stratify(group, rows):
    src = {}
    y = np.array([r['truth'] for r in rows])
    targets = [r['group'] for r in rows]
    nearest = np.array([r['nearest'] for r in rows])
    src['arithmetic'] = nearest == y
    for tag in (STANDARD if group in GROUPS[:2] else SHORT):
        first = np.array([r[tag] for r in rows])
        clean = np.array([r[tag+'_complete'] for r in rows])
        forced = np.array([r[tag+'_forced'] for r in rows])
        src[tag+'_valid']=first>=0
        src[tag+'_complete']=clean>=0
        src[tag+'_correct']=clean==y
        src[tag+'_agrees']=clean==nearest
        src[tag+'_first_correct']=first==y
        src[tag+'_forced_correct']=forced==y
        src[tag+'_first_agrees']=first==nearest
        src[tag+'_mass']=np.array([r[tag+'_mass'] for r in rows])
        src['over_'+tag]=src['rigid_correct'].astype(int)-src[tag+'_correct'].astype(int)
    if group in GROUPS[:2]:
        src['both_right']=src['rigid_correct'] & src['remap_correct']
        src['same_match']=np.array([r['rigid_complete']==r['remap_complete']>=0 for r in rows])
        src['order_effect']=src['rigid_agrees'].astype(int) - src['remap_agrees'].astype(int)
    src['over_arithmetic']=src['rigid_correct'].astype(int)-src['arithmetic'].astype(int)
    src['over_pooled']=src['rigid_correct'].astype(int)-np.array([r['basic']==r['truth'] for r in rows])
    table=np.column_stack(list(src.values())).astype(float)
    bounds=np.quantile(boot_means(table,targets,seed=411943),[.025,.975],axis=0)
    measures={}
    for j,k in enumerate(src):
        z=table[:,j]
        measures[k]=dict(mean=float(z.mean()),ci95=bounds[:,j].tolist())
        if not k.endswith('_mass'):
            measures[k].update(numerator=int(z.sum()),plus=int((z>0).sum()),minus=int((z<0).sum()))
    return dict(n=len(rows),unique=len(set(targets)),metrics=measures)


def entries():
    logged=existing(F/'outputs.jsonl')
    extra=jread(ROOT/'timbre/audit.json')
    raw=jread(ROOT/'replica/audit.json')['domains']
    with (ROOT/'span/beans-scored.csv').open() as f:
        for case in csv.DictReader(f):
            g,k=case['domain'],case['id']
            nn=dict(pooled=int(case['nearest']),song=raw[g][k]['song']['nearest'],
                    timbre=extra[g][k]['timbre']['nearest'],noperch=extra[g][k]['noperch']['nearest'])
            base=logged[g,k,'pooled','rigid']['prediction']
            for method in GROUPS:
                row=dict(domain=g,id=k,group=case['group'],duplicate=int(case['duplicate']),encoder=method,
                         truth=int(case['truth']),nearest=nn[method],basic=base)
                for tag in STANDARD:
                    if method not in GROUPS[:2] and tag not in SHORT:
                        row.update({tag+suffix:None for suffix in ('','_complete','_forced','_mass')})
                        continue
                    d=logged.pop((g,k,method,tag))
                    assert d['style']=='knn'
                    ix=d['prediction']
                    assert (ix!=-1)==(d['top'] in d['choices'])
                    if ix>=0:
                        assert d['order'][ix]==d['piece'] and len(d['piece'])==1
                        assert d['forced']==ix and 'next_token' in d and 'stopped' in d
                    row[tag]=ix
                    row[tag+'_complete']=ix if d.get('stopped') else -1
                    row[tag+'_forced']=int(np.argmax(d['logits']))
                    row[tag+'_mass']=d['mass']
                yield row
    assert not logged


def main():
    check(F/'outputs.sha256')
    check(ROOT/'span/beans-scores.sha256')
    table=list(entries())
    assert len(table)==640*4
    results={}
    for name in GROUPS:
        allrows=[r for r in table if r['encoder']==name]
        paper=[r for r in allrows if r['domain']!='zebra']
        pieces={g:[r for r in allrows if r['domain']==g] for g in ('crow','otter','unseen','zebra')}
        pieces.update(paper=paper, distinct=[r for r in paper if not r['duplicate']])
        assert len(paper)==600 and len(pieces['distinct'])==598
        results[name]={k:stratify(name,v) for k,v in pieces.items()}
        stats=results[name]['paper']['metrics']
        print(name,{k:stats[k]['numerator'] for k in ['rigid_valid','rigid_complete','rigid_correct','rigid_agrees',
                                                     'arithmetic','broken_correct','over_arithmetic']})
    assert results['pooled']['paper']['metrics']['rigid_correct']['numerator']==406
    csvout(F/'paired.csv',table)
    save(F/'scores.json',results)
    freeze(F/'scores.sha256',[F/'scores.json',F/'paired.csv',F/'outputs.sha256',
            ROOT/'span/beans-scores.sha256',ROOT/'metrics.py'])


if __name__=='__main__':
    main()
