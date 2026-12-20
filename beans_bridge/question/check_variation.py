"""Explore recording reuse, response bias and geometry on the completed user turns."""
import csv
import json
from collections import Counter

import numpy as np

from common import ROOT,save,check,freeze

Q = ROOT/'question'
A = ('random','rigid','remap','broken','translated')
STATS = [0,.025,.5,.975,1]


def quant(x):
    return np.quantile(x,STATS).tolist()


def paired():
    with (Q/'paired.csv').open() as f:
        scores = {r['id']:r for r in csv.DictReader(f) if r['encoder']=='pooled' and r['domain']!='zebra'}
    with (ROOT/'span/beans-scored.csv').open() as f:
        gap = {r['id']:r for r in csv.DictReader(f)}
    with (ROOT/'proof/questions.csv').open() as f:
        ids = {r['item']:r for r in csv.DictReader(f)}
    with (Q/'outputs.jsonl').open() as f:
        calls = {(r['key'][1],r['key'][3]):r for r in map(json.loads,f) if r['key'][2]=='pooled'}
    for k,r in scores.items():
        s = gap[k]
        y = int(s['truth'])
        assert ids[k]['truth']=='ABCD'[y] and y==int(r['truth'])
        assert s['group']==ids[k]['Q']==r['group']
        d = dict(id=k,domain=r['domain'],files=[ids[k][a] for a in 'ABCDQ'],truth=y,nn=int(r['nearest']),
                 gap=float(s['gap']),spread=float(s['projected_gap']))
        for arm in A:
            pred = int(r[arm+'_complete'])
            rec = calls[k,arm]
            assert pred==(rec['prediction'] if rec.get('stopped') else -1)
            d[arm]=pred
            d[arm+'_token'] = rec['piece'] if pred>=0 else 'other'
            d[arm+'_true_letter'] = rec['order'][y]
        yield d


def measures(block):
    def col(k):
        return np.asarray([r[k] for r in block])
    y,nn = col('truth'),col('nn')
    data = dict(cosine=y==nn)
    for t in A:
        p = col(t)
        data[t] = p==y
        data[t+'_agrees'] = p==nn
    for name,alternative in [('gain','random'),('benefit','cosine'),('query','broken')]:
        data[name] = data['rigid'].astype(int) - data[alternative].astype(int)
    data['fidelity_gain'] = data['rigid_agrees'].astype(int)-data['random_agrees'].astype(int)
    data['held_choice'] = (col('rigid')==col('remap')) & (col('rigid')>=0)
    data['held_letter'] = (col('rigid_token')==col('remap_token')) & (col('rigid')>=0)
    assert not (data['held_letter'] & data['held_choice']).any()
    return data


def cases(rows):
    return dict(n=len(rows),**{k:int(v.sum()) for k,v in measures(rows).items()})


def sample(domain,records,masks):
    rows = [records[k] for k in masks[domain+'_id']]
    m = masks[domain]
    names = {h for r in rows for h in r['files']}
    sizes = m.sum(1)
    for chosen,count in zip(m,sizes,strict=True):
        assert len({h for j in np.flatnonzero(chosen) for h in rows[j]['files']})==5*count
    stats = measures(rows)
    v = np.column_stack(list(stats.values())).astype(float)
    out = m@v/sizes[:,None]
    full = v.mean(0)
    jack = []
    for source in sorted(names):
        keep = [source not in r['files'] for r in rows]
        jack.append(v[keep].mean(0))
    after = np.asarray(jack)
    summary = dict(episodes=len(rows),files=len(names),subsets=len(m),sizes=quant(sizes),measures={})
    for j,name in enumerate(stats):
        x = out[:,j]
        summary['measures'][name] = dict(full=float(full[j]),subsets=quant(x),positive=int((x>0).sum()),
              negative=int((x<0).sum()),leave_one_file_out=[float(after[:,j].min()),float(after[:,j].max())])
    return summary


def main():
    src = [Q/'scores.sha256',ROOT/'results/reuse.sha256',ROOT/'proof/export.sha256']
    for p in src:
        check(p)
    rows = list(paired())
    assert len(rows)==600
    records = {r['id']:r for r in rows}
    with np.load(ROOT/'results/disjoint.npz') as m:
        disjoint = {g:sample(g,records,m) for g in ['combined','crow','otter','unseen']}
    for g,s in disjoint.items():
        a=s['measures']['gain']
        print(g,s['sizes'],a)
    bins = {}
    for x,y in zip([0,.10,.25,.50],[.10,.25,.50,10],strict=True):
        part = [r for r in rows if x<=r['gap']<y]
        if part:
            bins[str(x)] = cases(part)
    assert sum(v['n'] for v in bins.values())==len(rows)
    bias = {t:dict(reference=Counter(r[t] for r in rows),letters=Counter(r[t+'_token'] for r in rows),
                      target=Counter(r[t+'_true_letter'] for r in rows)) for t in A}
    detail = dict(all=cases(rows),by_gap=bins,by_target=[cases([r for r in rows if r['truth']==i]) for i in range(4)],
               by_cosine={str(b):cases([r for r in rows if (r['truth']==r['nn'])==b]) for b in [True,False]},
               bias=bias,quantiles=STATS,disjoint=disjoint)
    print(detail['all'])
    save(Q/'variation.json',detail)
    freeze(Q/'variation.sha256',[*src,Q/'variation.json',Q/'check_variation.py',ROOT/'docs/reuse.md'])


if __name__=='__main__':
    main()
