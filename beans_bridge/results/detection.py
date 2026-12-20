"""Decompose the detection comparison into any-target and target identification."""
from common import *
from metrics import reference,parse_choice_set,interval,boot_means,compute_dataset_level_metrics
import csv
import numpy as np
from itertools import permutations

R=ROOT/'results'
GROUPS={'gibbon':3,'dcase':4}
def bits(labs,n):return np.array([[float(s in label) for s in 'ABCD'[:n]] for label in labs])
def text(row):return ', '.join(c for c,x in zip('ABCD',row) if x) or 'None'
def score(p,y):
    return 2*(p*y).sum(0)/np.maximum(1.,p.sum(0)+y.sum(0))
def official(m,y):
    v=compute_dataset_level_metrics([(text(a),text(b)) for a,b in zip(m,y,strict=True)],'multilabel_detection')
    exact=v['macro_f1']
    assert abs(exact-score(m,y).mean())<1.e-10
    return exact

def audit(name,methods,y,g):
    n=len(y);k=GROUPS[name];assert y.shape==(n,k)
    out={}
    for method,p in methods.items():
        any_hit=p.any(1).astype(float)
        overlay=np.repeat(any_hit[:,None],k,1)
        coded=official(p,y);blind=official(overlay,y)
        conf=np.stack([p*y,p+y,overlay*y,overlay+y],axis=1)
        # Full leave-one-query-out influence, with the same absent-label convention.
        def reduce(t):
            typed=(2*t[:,0]/np.maximum(t[:,1],1)).mean(-1)
            generic=(2*t[:,2]/np.maximum(t[:,3],1)).mean(-1)
            return typed,generic
        unique,rev=np.unique(g,return_inverse=True)
        agg=np.zeros((len(unique),4,k))
        np.add.at(agg,rev,conf)
        leave,leave_all=reduce(conf.sum(0)-agg)
        boot=boot_means(conf.reshape(n,-1),g,n=5000,seed=151963).reshape(-1,4,k)*n
        act,allpred=reduce(boot)
        permuted=[float(score(p[:,idx],y).mean()) for idx in permutations(range(k))]
        out[method]=dict(score=coded,typed=score(p,y).tolist(),predicted_counts=p.sum(0).astype(int).tolist(),
            exact=float(np.mean(np.all(p==y,axis=1))),positive=int(any_hit.sum()),
            any_f1=float(score(any_hit,y.any(1).astype(float))),
            all_if_positive=blind,all_per_class=score(overlay,y).tolist(),
            exact_all=float(np.mean(np.all(overlay==y,axis=1))),
            gain=coded-blind,gain_ci=interval(act-allpred),untouched_ci=interval(act),all_if_positive_ci=interval(allpred),
            leave_one=[float(leave.min()),float(leave.max())],leave_all=[float(leave_all.min()),float(leave_all.max())],
            common_permutations=permuted,common_permutation_mean=float(np.mean(permuted)))
    return out

def main():
    deps=[Path(__file__),ROOT/'metrics.py',ROOT/'docs/detection-audit.md']
    for p in [ROOT/'tier4/locked.sha256',ROOT/'sequence/blind.sha256',ROOT/'salience/locked.sha256',ROOT/'salience/matched.sha256']:
        check(p);deps.append(p)
    report={}
    for t,n in GROUPS.items():
        source=jread(D/(T4[t]+'.json'))
        truth=[''.join(sorted(parse_choice_set(v,multiple=True))).upper() or '-' for v in reference(source)]
        y=bits(truth,n);g=[Path(r['paths'][-1]).stem for r in source]
        pools={'always_all':np.ones_like(y)}
        for family in ['tier4','sequence','salience']:
            p=ROOT/family/((t+'.csv') if family=='salience' else 'scored.csv')
            deps.append(p)
            with p.open() as f:table={i['id']:i for i in csv.DictReader(f) if i['task']==t}
            rows=[table[r['id']] for r in source]
            assert len(rows)==len(table)==200 and [r['gold'] for r in rows]==truth
            assert [r.get('audio',r.get('query')) for r in rows]==g
            for name in list(rows[0])[5:]:
                pools[family+'.'+name]=bits([r[name] for r in rows],n)
        if t=='gibbon':
            curve=jread(ROOT/'salience/matched.json')
            gate=np.array([curve[h]['duration']>=.16 and 1080<=curve[h]['center']<=1820 for h in g])
            assert np.array_equal(gate,pools['salience.profile'].any(1))
            pools['query_only']=np.repeat(gate[:,None],n,axis=1).astype(float)
        stats=audit(t,pools,y,g)
        report[t]=dict(n=len(y),queries=len(set(g)),positive=int(y.any(1).sum()),per_class=y.sum(0).astype(int).tolist(),methods=stats)
        for k in ['always_all','query_only','tier4.soft','tier4.hard','sequence.soft','sequence.scale','salience.profile','salience.stationary','salience.stable_lm']:
            if k not in stats:continue
            v=stats[k]
            print(t,k,'any, typed, all if positive, gain CI, exact, max one deletion shift',
              np.round([v['any_f1'],v['score'],v['all_if_positive'],*v['gain_ci'],v['exact'],max(abs(p-v['score']) for p in v['leave_one'])],4))
    dest=R/'detection.json'
    save(dest,report)
    freeze(R/'detection.sha256',[*deps,dest])
if __name__=='__main__':main()
