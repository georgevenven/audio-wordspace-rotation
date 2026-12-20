"""Same complete shuffled transcripts. Vary only their assignment back to the physical sounds."""
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import ROOT,H,jread,check,save,freeze
from metrics import csvout
from listen import PILOT,F,COMPLETE
from report import paired
from evaluation import evaluate

B=9999


def labels(x):
    return np.unique(np.asarray(x),return_inverse=True)[1]


def exact(ref,pred,hits,orders):
    target=np.asarray([q for p,q in hits])
    proposed=np.asarray([p for p,q in hits])
    t=labels([v[2] for v in ref])
    z=labels([v[2] for v in pred])
    n,m=1+int(t.max()),1+int(z.max())
    a=t[target]
    result=np.empty(len(orders))
    for i,order in enumerate(orders):
        table=np.bincount(a*m+z[order[proposed]],minlength=m*n).reshape(n,m)
        p,q=linear_sum_assignment(table,maximize=True)
        result[i]=2*table[p,q].sum()/(len(pred)+len(ref))
    return result


def run(data,times,truth,birds,clips):
    table=[]
    permutation=[]
    rows=[]
    for c in clips:
        entries=data[c]
        reference=truth[c]['ref']
        raw=entries['swapped']
        original=entries['restored']
        units=raw['units']
        n=len(units)
        assert not raw['bad'] and not original['bad'] and n==len(times[c]['bounds'])
        assert original['temporal']==raw['temporal']
        back=np.argsort(times[c]['permutation'])
        assert [units[i][2] for i in back]==[r[2] for r in original['units']]
        rng=np.random.default_rng(int(H('song-shuffle-check/v1/'+c)[:16],16))
        sample=rng.permuted(np.broadcast_to(np.arange(n),(B,n)),axis=1)
        order=np.vstack([back,np.arange(n),sample])
        outcomes=exact(reference,units,raw['temporal'],order)
        for j,k in enumerate(['restored','swapped']):
            s,_=evaluate(entries[k]['units'],reference)
            assert np.isclose(s['joint_f1'],outcomes[j])
            table.append(dict(clip=c,bird=birds[c],arm=k,joint_f1=s['joint_f1']))
        permutation.append(outcomes)
        rows.append(dict(clip=c,bird=birds[c],restored=outcomes[0],identity=outcomes[1],
                    null_mean=float(outcomes[2:].mean()),tail=float((1+np.sum(outcomes[2:]>=outcomes[0]-1e-10))/(1+B)),
                    restored_hits=len(original['correct']),identity_hits=len(raw['correct']),units=n))
    average=np.mean(permutation,axis=0)
    null=average[2:]
    report=dict(paired=paired(table,'restored','swapped') if len(clips)<=16 else None,
            n=len(clips),proposals=sum(x['units'] for x in rows),
            restored=float(average[0]),identity=float(average[1]),null=float(null.mean()),
            null_interval=np.quantile(null,[.025,.975]).tolist(),null_max=float(null.max()),
            restored_hits=sum(x['restored_hits'] for x in rows),identity_hits=sum(x['identity_hits'] for x in rows),
            draws=B,at_least=int(np.sum(null>=average[0]-1e-10)),draw_tail=float((1+np.sum(null>=average[0]-1e-10))/(B+1)))
    return rows,report


def main():
    check(F/'scores.sha256')
    rows,report=run(jread(F/'details.json'),jread(F/'design.json')['clips'],jread(PILOT/'details.json'),
               {k:v['bird'] for k,v in jread(PILOT/'source.json')['clips'].items()},COMPLETE)
    print(report)
    csvout(F/'order-check.csv',rows)
    save(F/'order-check.json',report)
    freeze(F/'order-check.sha256',[F/'scores.sha256',F/'order-check.csv',F/'order-check.json',F/'permute.py'])


if __name__=='__main__':
    main()
