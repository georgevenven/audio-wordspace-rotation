"""Assemble the ordinary user-turn comparison, using only recorded predictions."""
import csv
import sys

import numpy as np
from common import ROOT, H, jread, check

sys.path.insert(0,str(ROOT/'words'))
from layout import existing, input_cases, unit


def witness(turns):
    check(ROOT/'limits/extension.sha256')
    pairs = jread(ROOT/'limits/pairs.json')['pooled']['truth']
    numbers = jread(ROOT/'limits/bounds.json')['pooled']['truth']
    with (ROOT/'question/paired.csv').open() as f:
        truth = {r['id']:int(r['truth']) for r in csv.DictReader(f) if r['encoder']=='pooled'}
    i,j = next(p for p in pairs if p[0].startswith('beans_next_20ddefcc'))
    raw = [turns['unseen',k,'pooled','random'] for k in [i,j]]
    assert all(r['order']=='ACDB' for r in raw)
    assert [truth[i],truth[j]]==[3,1]
    assert all(turns['unseen',k,'pooled','rigid']['prediction']==truth[k] for k in [i,j])
    diff = [r['logits'][3]-r['logits'][1] for r in raw]
    assert 0 < diff[0]<1<diff[1]<2
    return dict(ids=[i[11:19],j[11:19]],scores=diff,**numbers)


def matching(animals):
    check(ROOT/'question/scores.sha256')
    index = {r['id']:i for i,r in enumerate(animals['examples'])}
    turns = existing(ROOT/'question/outputs.jsonl')
    outcomes = jread(ROOT/'question/scores.json')['pooled']['paper']['metrics']
    cases = []
    names = ['random','rigid','remap','broken']
    total = {}
    for name in names:
        total[name] = dict(right=outcomes[name+'_correct']['numerator'],complete=outcomes[name+'_complete']['numerator'],
                           agrees=outcomes[name+'_agrees']['numerator'])
    spun = (ROOT/'direct/beans-scores.sha256').exists()
    if spun:
        check(ROOT/'direct/beans-scores.sha256')
        other = existing(ROOT/'direct/beans.jsonl')
        cells = jread(ROOT/'direct/beans-scores.json')['pooled']['all_tasks']['metrics']
        names.insert(2,'spun')
        total['spun'] = {k:cells['spun_'+v]['total'] for k,v in [('right','correct'),('complete','complete'),('agrees','agrees')]}
    for (g,k),order,views,error in input_cases():
        if k not in index:
            continue
        row = animals['examples'][index[k]]
        readings = {}
        for tag in names:
            turn = other['pooled',k]['views']['spun'] if tag=='spun' else turns[g,k,'pooled',tag]
            key = dict(random='span',remap='rigid',spun='subspace').get(tag,tag)
            v = views[key]
            assert turn['slot_sha']==H(v.tobytes())
            assert order==turn['order'] or tag=='remap'
            obs = unit(v)
            cosine = obs[:4] @ obs[4]
            if tag!='broken':
                assert row['nearest']==int(np.argmax(cosine))
                np.testing.assert_allclose(cosine,row['values']['span']['cosine'],atol=.00001)
            prob = np.exp(np.asarray(turn['logits'])-turn['lognorm'])
            p = turn['prediction'] if turn.get('stopped') else -1
            if p>=0:
                assert turn['order'][p]==turn['piece']
            readings[tag] = dict(order=turn['order'],cosine=cosine.round(6).tolist(),p=p,
                                 prob=prob.round(7).tolist(),word=turn['piece'],stop=turn.get('stopped',False))
        cases.append(dict(task=g,index=index[k],turns=readings))
    assert len(cases)==len(index)
    # Present one repaired match first. The gallery still contains every audio example.
    def key(row):
        y = animals['examples'][row['index']]['truth']
        repaired = row['turns']['rigid']['p']==y and row['turns']['random']['p']!=y
        return (not repaired,row['index'])
    cases.sort(key=key)
    return dict(examples=cases,all=total,base=outcomes['arithmetic']['numerator'],
                gain=outcomes['over_random'],groups=543,n=600,proof=witness(turns))


def add_published(table):
    check(ROOT/'results/versions.sha256')
    items = {row['task']:row for row in table['rows']}
    for r in items.values():
        r['refs'] = {}
    with (ROOT/'results/versions.csv').open() as f:
        for s in csv.DictReader(f):
            row = items[s['task']]
            col = s['column']
            assert float(s['score'])==row[col]['value']
            ref = row['refs'].setdefault(s['comparator'],dict(value=float(s['target']),source=s['chosen_reference'],
                                  parsed=float(s['parse_rate']) if s['parse_rate'] else None))
            assert ref['value']==float(s['target']) and col not in ref
            ref[col] = s['result']
            if s['comparator']=='specialist':
                assert row['target']==ref['value'] and row[col]['result']==ref[col]
