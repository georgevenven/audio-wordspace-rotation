"""Audit the malformed response and the contribution of each animal class."""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from analyze import csvrows,letter_sensitivity,band_bootstrap,LETTERS,quant
from decode import check
from prompts import read


def main():
    for name in ['locked','joined','replies','results','blind']:
        check(name+'.sha256')
    rows=csvrows('bands.csv')
    digits=letter_sensitivity(rows)
    recovered=[i+1 for i,(x,y) in enumerate(zip(rows,digits)) if any(x[k]!=y[k] for k in y)]
    invalid=[i+1 for i,q in enumerate(digits) if '?' in q.values()]
    assert len(recovered)==9 and invalid==[204]
    out=dict(readable_slots=recovered,unusable_slots=invalid,panels={})
    rng=np.random.default_rng(220708)
    for sub in ['new','previous','all']:
        ids=[i for i,r in enumerate(rows) if sub=='all' or r['panel']==sub]
        y=np.array([LETTERS.index(rows[i]['gold']) for i in ids])
        sp=np.array([rows[i]['species'] for i in ids])
        count=lambda values:np.array([[int(values[i][k]==rows[i]['gold']) for k in ('perch','energy')] for i in ids])
        strict=count(rows)
        relaxed=count(digits)
        boot=band_bootstrap(np.c_[strict,relaxed],y,sp,rng)
        key=dict(n=len(ids),per_class={})
        for name,h,j in [('block',strict,0),('slot',relaxed,2)]:
            key[name]=dict(correct=h.sum(0).tolist(),difference=float(h[:,0].mean()-h[:,1].mean()),
                           ci95=quant(boot[:,j]-boot[:,j+1]))
        for c in range(3):
            results={}
            for i in np.where(y==c)[0]:
                r=results.setdefault(sp[i],[0,0,0])
                r[0]+=1
                r[1]+=int(strict[i,0])
                r[2]+=int(strict[i,1])
            key['per_class'][LETTERS[c]]=dict(correct=strict[y==c].sum(0).tolist(),species=results)
        scores=read('summary.json')['band'][sub]
        assert key['slot']['correct']==scores['sensitivity']['one_slot']
        assert np.allclose(key['block']['ci95'],scores['contrast']['ci95'])
        out['panels'][sub]=key
        print(sub,key['block'],key['slot'])
    (ROOT/'sensitivity.json').write_text(json.dumps(out,indent=1)+'\n')


if __name__=='__main__':
    main()
