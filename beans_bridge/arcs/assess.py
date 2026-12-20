"""All thresholds and candidate decisions must be frozen for both gibbon releases before evaluation."""
from common import *
from pathlib import Path
import sys
import numpy as np
from metrics import reference,parse_choice_set,csvout
from results.detection import bits,audit
sys.path.insert(0,str(ROOT/'field'))
from field.grade import summary,resample,keys
from evaluator import verify,table,outcome
AR=ROOT/'arcs'
FIELD=ROOT/'field'


def t4(records):
    rows=jread(D/(T4['gibbon']+'.json'))
    assert {v['id'] for v in rows}==records.keys()
    ids=[r['id'] for r in rows]
    def name(indices):return ''.join('ABC'[i] for i in sorted(indices)) or '-'
    truth=[''.join(sorted(parse_choice_set(v,multiple=True))).upper() or '-' for v in reference(rows)]
    y=bits(truth,3)
    groups=[Path(r['paths'][-1]).stem for r in rows]
    names=list(records[ids[0]])
    output=[dict(id=k,query=f,truth=tr,**{m:name(records[k][m]) for m in names}) for k,f,tr in zip(ids,groups,truth,strict=True)]
    csvout(AR/'next-scored.csv',output)
    methods={m:bits([entry[m] for entry in output],3) for m in names}
    scores=audit('gibbon',methods,y,groups)
    for m,v in scores.items():
        print('next',m,round(v['score'],4),'exact',round(v['exact'],4),'any',round(v['any_f1'],4),'all',round(v['all_if_positive'],4))
    return dict(n=len(rows),labels=y.sum(0).astype(int).tolist(),scores=scores)


def previous(records):
    check(ROOT/'overlap/gibbon.sha256')
    truth=keys()
    overlap=jread(ROOT/'overlap/gibbon.json')['queries']
    ids=sorted(records)
    assert len(ids)==len(overlap)==18560
    raw=[truth[k] for k in ids]
    y=table('gibbon',raw)
    cols=y.any(axis=0)
    groups=[overlap[k]['component'] for k in ids]
    splits={mode:np.array([not overlap[k][mode] for k in ids]) for mode in ('matched','adjacent','related')}
    output=[dict(key=k,component=groups[j],truth=raw[j]) for j,k in enumerate(ids)]
    report={}
    all_samples={}
    for m in records[ids[0]]:
        p=np.zeros_like(y)
        for j,k in enumerate(ids):
            p[j,records[k][m]]=1
            output[j][m]=outcome('gibbon',p[j])
        official,actual=verify('gibbon',p,y,raw)
        a=summary(actual,y,cols)
        assert abs(a['named_f1']-official)<1.e-10
        a['score']=official
        a['postprocess_changes']=int(np.sum(np.any(p!=actual,axis=1)))
        for name,keep in splits.items():
            a['without_'+name]=summary(actual[keep],y[keep],cols)
        a['raw']=summary(p,y,cols)
        sample=resample(actual[:,cols],y[:,cols],groups)
        all_samples[m]=sample
        if sample is not None:a['ci95']=np.quantile(sample,[.025,.975]).tolist()
        print('zero',m,round(official,5),'any',round(a['any_f1'],4),
              'outside runs',round(a['without_related']['named_f1'],5),flush=True)
        report[m]=a
    if all_samples['joint'] is not None:
        for name,p in all_samples.items():
            report[name]['joint_minus_ci95']=np.quantile(all_samples['joint']-p,[.025,.975]).tolist()
    csvout(AR/'zero-scored.csv',output)
    return dict(n=len(y),named=cols.tolist(),components=len(set(groups)),scores=report)


def main():
    for file in [AR/'locked.sha256',AR/'shape.sha256',AR/'check.sha256',FIELD/'locked.sha256',
                 AR/'names/inputs.sha256',AR/'examples/inputs.sha256']:
        check(file)
    d=jread(AR/'decisions.json')
    result=dict(next=t4(d['next']),zero=previous(d['zero']))
    save(AR/'scores.json',result)
    freeze(AR/'scores.sha256',[Path(__file__),AR/'scores.json',AR/'locked.sha256',AR/'next-scored.csv',
        AR/'zero-scored.csv',FIELD/'locked.sha256',ROOT/'overlap/gibbon.sha256',ROOT/'metrics.py'])


if __name__=='__main__':main()
