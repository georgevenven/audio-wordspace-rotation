"""Swap pairs of targets with fixed text to cancel additive position and letter effects."""
from collections import Counter
import csv
import itertools
import json
import sys

import numpy as np

from common import ROOT, check, freeze, jread, save, H

Q = ROOT/'question'
NAMES = ('random','rigid','broken','translated')
SOURCES = [Q/'scores.sha256', ROOT/'proof/export.sha256',ROOT/'results/reuse.sha256',
           ROOT/'induction/codes.sha256',ROOT/'span/beans-scores.sha256']


def read():
    with (ROOT/'proof/questions.csv').open() as f:
        stimuli = {r['item']:r for r in csv.DictReader(f)}
    with (Q/'outputs.jsonl').open() as f:
        records = {tuple(r['key']):r for r in map(json.loads,f)}
    with (ROOT/'span/beans-scored.csv').open() as f:
        gaps = {r['id']:float(r['projected_gap']) for r in csv.DictReader(f)}
    with (Q/'paired.csv').open() as f:
        rows = list(csv.DictReader(f))
    with np.load(ROOT/'induction/codes.npz') as z:
        features = dict(zip(z['sources'],z['codes'],strict=True))
    result = {}
    for name in ('pooled','timbre'):
        out = []
        for r in rows:
            if r['encoder']!=name or r['domain']=='zebra' or int(r['duplicate']):
                continue
            g,k = r['domain'],r['id']
            s = stimuli[k]
            sources = [s[a] for a in 'ABCDQ']
            assert len(set(sources))==5 and sources[-1]==r['group']
            recs = [records[g,k,name,t] for t in NAMES]
            assert len({(a['order'],a['prompt'],tuple(a['choices'])) for a in recs})==1
            y,nn = int(r['truth']),int(r['nearest'])
            scores = [a['logits'] for a in recs]
            if name=='pooled':
                x = np.stack([features[uid] for uid in sources])
                v = x-x[:4].mean(0)
                h = v/np.linalg.norm(v,axis=1,keepdims=True)
                _,_,basis = np.linalg.svd(h[:4].astype(float),full_matrices=False)
                q = h[4].astype(float)@basis[:3].T
                cosine = (h[:4].astype(float)@basis[:3].T)@(q/np.linalg.norm(q))
                assert np.argmax(cosine)==nn
                assert abs(np.diff(np.sort(cosine)[-2:])[0]-gaps[k])<1e-5
                scores.append(cosine.tolist())
            out.append(dict(item=k,group=r['group'],files=set(sources),task=g,order=recs[0]['order'],
                            prompt=recs[0]['prompt'],truth=y,nearest=nn,z=scores))
        assert len(out)==598
        result[name] = out
    return result


def compare(rows,target,arms,masks):
    keys = [(r['task'],r['order'],r['prompt']) for r in rows]
    pairs = []
    cells = []
    for i,j in itertools.combinations(range(len(rows)),2):
        if keys[i]!=keys[j]:
            continue
        p,q = rows[i],rows[j]
        a,b = p[target],q[target]
        if a==b or p['files'] & q['files']:
            continue
        pairs.append((i,j,a,b))
        cells.append('/'.join([p['task'],p['order'],''.join(sorted((p['order'][a],p['order'][b])))]))
    i,j,a,b = np.asarray(pairs).T
    z = np.asarray([r['z'] for r in rows])
    def margin(x):
        return (x[i,:,a]-x[i,:,b])-(x[j,:,a]-x[j,:,b])
    diff = margin(z)
    rng = np.random.default_rng(224782)
    # Static per-template offsets, plus one separate common offset per observation.
    offsets = {k:rng.integers(-200,201,size=z.shape[1:]) for k in sorted(set(keys))}
    v = z+np.asarray([offsets[k] for k in keys])+rng.integers(-100,101,size=(*z.shape[:2],1))
    np.testing.assert_allclose(diff,margin(v),rtol=0,atol=1.e-11)
    good = (diff>0).astype(float)+.5*(diff==0)
    scores = np.column_stack([good,good[:,1]-good[:,0]])
    stats = list(arms)+['gain']
    if target=='nearest' and 'cosine' in arms:
        assert np.all(good[:,arms.index('cosine')]==1)
    _,cell = np.unique(cells,return_inverse=True)
    count = np.bincount(cell)
    macro = np.array([np.mean(np.bincount(cell,weights=c)/count) for c in scores.T])
    g,ix = np.unique([r['group'] for r in rows],return_inverse=True)
    den = len(g)
    rng = np.random.default_rng(873212)
    samples = []
    for start in range(0,9999,96):
        n=min(96,9999-start)
        w = rng.multinomial(den,np.ones(den)/den,size=n)
        sw = w[:,ix[i]]*w[:,ix[j]]
        samples.append((sw@scores)/sw.sum(1)[:,None])
    ci = np.quantile(np.concatenate(samples),[.025,.975],axis=0)
    wins = masks[:,i] & masks[:,j]
    sizes = wins.sum(1)
    assert sizes.min()>0
    changes = (wins@scores)/sizes[:,None]
    ranges = np.quantile(changes,[0,.025,.5,.975,1],axis=0)
    summary = dict(pairs=len(i),represented=int(len(np.unique(np.r_[i,j]))),cells=len(count),
                   groups=den,subset_counts=np.quantile(sizes,[0,.5,1]).tolist(),metrics={},domains={})
    for k,arm in enumerate(stats):
        summary['metrics'][arm]=dict(mean=float(scores[:,k].mean()),equal_cell=float(macro[k]),ci95=ci[:,k].tolist(),
                   subsets=ranges[:,k].tolist(),ties=None if arm=='gain' else int((diff[:,k]==0).sum()))
    domain = np.asarray([r['task'] for r in rows])[i]
    for task in np.unique(domain):
        x = scores[domain==task]
        summary['domains'][str(task)] = dict(n=len(x),values=dict(zip(stats,x.mean(0).tolist(),strict=True)))
    return summary


def main():
    seal=Q/'exchange-plan.sha256'
    for path in SOURCES:
        check(path)
    if 'plan' in sys.argv:
        freeze(seal,[*SOURCES,Q/'exchange.py',ROOT/'docs/exchange.md'])
        return
    check(seal)
    results = {}
    with np.load(ROOT/'results/disjoint.npz') as f:
        masks = dict(zip(f['combined_id'],f['combined'].T,strict=True))
    for name,block in read().items():
        m = np.stack([masks[r['item']] for r in block],axis=1)
        arms = [*NAMES,'cosine'] if name=='pooled' else list(NAMES)
        results[name] = {}
        for target in ['nearest','truth']:
            d=compare(block,target,arms,m)
            results[name][target]=d
            print(name,target,d['pairs'],{k:round(r['mean'],4) for k,r in d['metrics'].items()},d['metrics']['gain']['ci95'])
    save(Q/'exchange.json',results)
    freeze(Q/'exchange.sha256',[seal,Q/'exchange.json'])


if __name__=='__main__':
    main()
