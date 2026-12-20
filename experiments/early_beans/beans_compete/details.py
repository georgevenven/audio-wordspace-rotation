"""Secondary error analysis using archived rankings only. No additional model inference."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from analyze import match, MODELS
from predict import read,check

def main():
    check('results.sha256')
    with (ROOT/'scored.csv').open() as f:
        rows=list(csv.DictReader(f))
    data=read('evidence.json')
    y=np.array([int(r['gold']) for r in rows])
    raw=np.array([[int(r[k][0]) for k in MODELS] for r in rows])
    hits=(raw==y[:,None]).astype(float)
    assert len(data)==len(rows) and all(d['path']==r['path'] for d,r in zip(data,rows))
    main=MODELS.index('perch_full')
    a=raw[:,main]
    # Joint balance of the old bird score and coarse acoustics is post hoc.
    bj=np.array([sum(map(int,r['perch'][:2])) for r in data])
    freq=np.searchsorted([1000,2000,4000],[r['direct'][1] for r in data],side='right')
    joint={}
    for name,k in [('sum_and_band',bj),('binary_and_band',(bj>=9).astype(int))]:
        joint[name]=match([str(x)+'-'+str(b) for x,b in zip(k,freq)],y,hits,MODELS)
    result=dict(comparisons={},repeats={},joint=joint)
    for m in MODELS:
        p=raw[:,MODELS.index(m)]
        out={}
        for c in [0,1,2,3]:
            use=np.ones(len(y),bool) if c==0 else y==c
            disagreement=(a!=p)&use
            primary_wins=int((disagreement&(a==y)).sum())
            secondary_wins=int((disagreement&(p==y)).sum())
            neither=int((disagreement&(a!=y)&(p!=y)).sum())
            out[str(c)]=dict(n=int(use.sum()),same=int(((a==p)&use).sum()),primary_only=primary_wins,
                comparison_only=secondary_wins,neither_on_disagreement=neither,delta_count=primary_wins-secondary_wins)
        result['comparisons'][m]=out
        assert out['0']['same']+out['0']['primary_only']+out['0']['comparison_only']+out['0']['neither_on_disagreement']==len(y)
    for tag,arm in read('batches.json').items():
        groups=defaultdict(list)
        m=arm['method']
        for r,v in zip(rows,data):
            key=tuple(v['direct']) if m=='direct' else ''.join(v[arm['encoder']]['BJELMNX'.index(k)] for k in arm['columns'])
            groups[key].append(r[m])
        repeat=[items for items in groups.values() if len(items)>1]
        result['repeats'][m]=dict(distinct=len(groups),repeated=len(repeat),in_repeats=sum(map(len,repeat)),
                        same_first=sum(len({s[0] for s in z})==1 for z in repeat),same_order=sum(len(set(z))==1 for z in repeat))
    # Exact frequency strata and their contributions to the class-weighted comparison.
    d=read('summary.json')
    for name,v in d['matched'].items():
        print('balanced on',name,'files',v['files'],'mass',v['mass_per_class'],'perch',round(v['accuracy']['perch_full'],4))
    for k in ('perch_bands','perch_repeat','direct','perch_pair'):
        v=result['comparisons'][k]
        print(k,v['0'],'net by class',[v[str(j)]['delta_count'] for j in [1,2,3]])
    print('two-digit patterns',result['repeats']['perch_pair'])
    (ROOT/'details.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    main()
