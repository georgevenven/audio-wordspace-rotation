"""Score each readout and both complementary word rules without human timing supervision."""
import sys

import numpy as np
from scipy.stats import spearmanr
from common import ROOT,H,jread,save,check,hashfile,freeze
from metrics import csvout
from slots import PILOT,F,CACHE,FORMS,GUIDE,COMPLETE,FRAME
from acoustics import bounds,center,segment
from assess import assess
from report import summary,paired


def choices(votes,ids):
    scores={}
    control={}
    for form,(v,top) in votes.items():
        j={'semantic':2,'rule':4,'reverse':4}.get(form,0)
        scores[form]=v[:,j+1].astype(float)-v[:,j]
        control[form]=dict(by_choice=int(np.sum(scores[form]>0)),
                winners=int(np.isin(top,ids[j:j+2]).sum()),winner_a=int(np.sum(top==ids[j])),
                winner_b=int(np.sum(top==ids[j+1])))
    scores['contrast']=scores['copy']-scores['swap']
    scores['instruction']=scores['rule']-scores['reverse']
    scores['reverse']*=-1
    scores['swap']*=-1
    return scores,control


def events(v,mid):
    if mid:
        return bounds(v)
    active=v>0.
    runs=np.flatnonzero(np.diff(np.r_[0,active,0])).reshape(-1,2)
    return [(int(a)*5,int(b)*5) for a,b in runs if b-a>=2]


def decode():
    check(F/'observed.sha256')
    claims=jread(F/'observations.json')
    plan=jread(F/'inputs.json')
    coords={}
    decisions={}
    comparisons={}
    for c in COMPLETE:
        z=center(np.load(FRAME)[c],False)
        decisions[c]={}
        comparisons[c]={}
        for g in GUIDE:
            votes={}
            for form in FORMS:
                key='/'.join((c,g,form))
                path=CACHE/(key.replace('/','_')+'.npz')
                assert hashfile(path)==claims[key]['stored']
                with np.load(path) as data:
                    v,top,d=data['logits'],data['top'],data['coordinate']
                assert H(d.tobytes())==plan['trials'][key]['reference']
                votes[form]=(v,top)
            signals,reads=choices(votes,plan['ids'])
            corr={k:float(spearmanr(s,d).statistic) for k,s in signals.items()}
            comparisons[c][g]=dict(reads=reads,rho=corr,
                       changed=float(np.mean((signals['rule']>0)!=(signals['reverse']<0))))
            signals['coordinate']=d
            for name,v in signals.items():
                coords['/'.join((c,g,name))]=v.astype('f')
                for cutoff in ('fixed','center'):
                    intervals=events(v,cutoff=='center')
                    decisions[c]['/'.join((g,name,cutoff))]=segment(z,intervals,False)['ward']
        print(c,len(decisions[c]),'readouts')
    save(F/'diagnosis.json',comparisons)
    save(F/'calls.json',decisions,True)
    p=F/'traces.npz'
    if p.exists():
        with np.load(p) as z:
            for k,y in coords.items():
                np.testing.assert_array_equal(z[k],y)
    else:
        np.savez(p,**coords)
    freeze(F/'calls.sha256',[F/'observed.sha256',p,F/'diagnosis.json',F/'calls.json'])


def score():
    check(F/'calls.sha256')
    check(PILOT/'scores.sha256')
    ref=jread(PILOT/'details.json')
    source=jread(PILOT/'source.json')['clips']
    table,methods=assess(jread(F/'calls.json'),{c:r['ref'] for c,r in ref.items()},
                    {c:r['bird'] for c,r in source.items()})
    scores=summary(table,methods)
    diag=jread(F/'diagnosis.json')
    checks={}
    for name in methods:
        space,arm,cut=name.split('/')
        row=scores['all'][name]
        rho=np.mean([r[space]['rho'].get(arm,1.) for r in diag.values()])
        winners=sum(r[space]['reads'].get(arm,{}).get('winners',0) for r in diag.values())
        print(name,row['total']['n_units'],*[round(row['mean'][k],3) for k in
                   ('joint_f1','event_f1','f1_20','voiced_iou')],round(float(rho),3),winners)
        checks[name]=paired(table,name,space+'/coordinate/'+cut)
    csvout(F/'paired.csv',table)
    save(F/'scores.json',dict(groups=scores,pairs=checks))
    freeze(F/'scores.sha256',[F/'calls.sha256',PILOT/'scores.sha256',F/'scores.json',F/'paired.csv'])


if __name__=='__main__':
    decode()
    score()
