"""Repetition wording vs a fixed, label-free score from the original recordings."""
from pathlib import Path
import sys
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from motif_score import decode
from read_patterns import returns

METHODS=['returns','letters','pooled','aligned','dynamic','sliding']


def measure(view,method):
    if method=='returns':
        return returns(view['letters'])
    if method=='sliding':
        return view['sliding']['score']
    return max(decode(view,method,0,'AABB')['totals'])


def main():
    cases=json.loads((ROOT/'patterns.json').read_text())['cases']
    inputs=json.loads((ROOT/'natural_displays.json').read_text())
    rng=np.random.default_rng(218731)
    ix=np.column_stack([rng.choice([i for i,c in enumerate(cases) if c['source']==src],(20000,36))
                        for src in ['inaturalist','xeno-canto']])
    results={}
    for dictionary in ['marked','narrow']:
        for enc in ['song','mel']:
            records=[]
            for c,q in zip(cases,inputs,strict=True):
                scores=np.array([[measure(block,k) for k in METHODS] for block in q[enc]])
                assert scores[:,0].tolist()==c['counts'][enc+'_letters']
                marked=np.array([c[dictionary]['ABCD'.index(t)] for t in c['keys']['gold']])
                delta=scores[marked,None,:]-scores[None,~marked,:]
                records.append([delta.shape[0]*delta.shape[1],*((np.sign(delta)+1)/2).sum(axis=(0,1))])
            m=np.array(records,float)
            raw=m.sum(0)
            draws=m[ix].sum(1)
            r=raw[1:]/raw[0]
            y=draws[:,1:]/draws[:,:1]
            assert np.isfinite(y).all() and raw[0]==(199 if dictionary=='marked' else 145)
            out={}
            for j,k in enumerate(METHODS):
                out[k]=dict(credit=raw[j+1],total=int(raw[0]),fraction=r[j],ci=np.quantile(y[:,j],[.025,.975]).tolist(),
                            difference=r[j]-r[0],difference_ci=np.quantile(y[:,j]-y[:,0],[.025,.975]).tolist())
                print(dictionary,enc,k,'%.1f [%.1f, %.1f] vs returns %+.1f [%+.1f, %+.1f]'%tuple(
                      100*x for x in [r[j],*out[k]['ci'],out[k]['difference'],*out[k]['difference_ci']]))
            results.setdefault(dictionary,{})[enc]=out
    (ROOT/'natural_scores.json').write_text(json.dumps(results,allow_nan=False,indent=1)+'\n')


if __name__=='__main__':
    main()
