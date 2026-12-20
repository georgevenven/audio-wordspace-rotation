"""Mechanistic follow-ups fixed after the first experiment. No new inference here."""
from collections import Counter
import csv
from itertools import permutations
import json
from math import sqrt
from pathlib import Path
import re
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from relabel import build, PAIRS
from decode import check, decode, save_csv
from prompts import read

MAPS=[''.join(p) for p in permutations('ABCD')]


def clean():
    for file in ['locked','replies','blind','joined','relabel_plan','extra_replies']:
        check(file+'.sha256')
    inputs,order=build()
    assert read('relabel.json')['new_to_old_zero_based']==order
    audit=read('extra_audit.json')
    assert set(audit)==set(inputs)=={'h47','a82'}
    for name,a in audit.items():
        assert a['model']=='gpt-6.3-astra' and a['reasoning']=='low' and a['tier']=='default'
        assert a['runs']==a['commands']==1 and a['status']=='completed' and a['other_tools']==0
        assert a['request_matches'] and a['reply_matches'] and a['intact']
        assert inputs[name]==(ROOT/'inputs'/f'{name}.txt').read_text()
    new,bad=decode((ROOT/'responses/h47.txt').read_text(),False)
    assert not bad and all(sorted(p)==list('ABCD') for p in new)
    lines=(ROOT/'responses/a82.txt').read_text().splitlines()
    assert len(lines)==len(order)==72
    out=[]
    for j,(p,w,line) in enumerate(zip(order,new,lines)):
        gid,d=line.split()
        assert gid==f'{j+1:02d}' and re.fullmatch('[0-9]{6}',d)
        assert all(i!=v for i,v in enumerate(p)) and sorted(p)==[0,1,2,3]
        canonical=''.join(w[p.index(i)] for i in range(4))
        out.append(dict(same_screen=w,song_relabel=canonical,language_scores=d))
    return out


def trigrams(s):
    t=' '.join(re.findall(r'[a-z0-9]+',s.lower()))
    return Counter(t[j:j+3] for j in range(len(t)-2))


def lexical(desc):
    xs=[trigrams(v) for v in desc]
    norms=[sqrt(sum(v*v for v in c.values())) for c in xs]
    return [sum(n*xs[j][w] for w,n in xs[i].items())/max(1e-14,norms[i]*norms[j]) for i,j in PAIRS]


def centered(z):
    y=np.asarray(z,dtype=float)
    z=y-y.mean(axis=-1,keepdims=True)
    return z/np.maximum(1.e-13,np.linalg.norm(z,axis=-1,keepdims=True))


def test_geometry(x,y,gold,indices):
    mapped=np.array([[PAIRS.index(tuple(sorted((a[i],a[j])))) for i,j in PAIRS] for a in permutations(range(4))])
    # Each permutation assigns a text to each audio node. All 24 scores share the same scale.
    scores=(centered(x)[:,None,:]*centered(y)[:,mapped]).sum(-1)
    assert scores.shape==(72,24) and abs(scores.mean(1)).max()<1e-10
    answers=np.array([MAPS.index(r) for r in gold])
    true=scores[np.arange(len(gold)),answers]
    best=np.isclose(scores,scores.max(1,keepdims=True),rtol=0.,atol=1.e-11)
    nbest=best.sum(1)
    hits=np.array([[sum(u==v for u,v in zip(p,g)) for p in MAPS] for g in gold])
    credit=(best*hits).sum(1)/nbest
    def corr_p(a,observed):
        return (int(np.count_nonzero(a>=observed-1.e-12))+1)/(len(a)+1)
    random_corr=scores[np.arange(len(gold)),indices].mean(1)
    # A random label assignment for the same predicted candidate sets.
    h=np.array([[sum(u==v for u,v in zip(p,q)) for p in MAPS] for q in MAPS],float)
    expectation=(best@h)/nbest[:,None]
    random_hits=expectation[np.arange(len(gold)),indices].sum(1)
    summary=dict(mean_corr=float(true.mean()),null95=np.quantile(random_corr,[.025,.975]).tolist(),
                 similarity_p=corr_p(random_corr,true.mean()),correct=float(credit.sum()),accuracy=float(credit.mean()/4),
                 assignment_p=corr_p(random_hits,credit.sum()),ties=int((nbest>1).sum()),degenerate=int((nbest==24).sum()))
    details=[dict(optimal=[p for k,p in enumerate(MAPS) if best[i,k]],true_correlation=float(true[i]),
                  points=float(credit[i])) for i in range(72)]
    return summary,details


def main():
    rows=clean()
    save_csv('followup.csv',rows)
    with (ROOT/'language.csv').open() as f:
        data=list(csv.DictReader(f))
    values=read('relations.json')
    gold=[q['gold'] for q in data]
    indices=np.random.default_rng(4938200).integers(24,size=(50000,72))
    summary={}
    checks={}
    for enc in ['song','mel']:
        x=[np.round(np.array(r[enc]['cosine'])*1000) for r in values]
        for text in ['astra','trigrams']:
            y=[list(map(int,r['language_scores'])) for r in rows] if text=='astra' else [lexical(v) for v in read('descriptions.json')]
            key=enc+'_'+text
            summary[key],checks[key]=test_geometry(x,y,gold,indices)
            print(key,summary[key])
    (ROOT/'geometry.json').write_text(json.dumps(dict(summary=summary,cases=checks),indent=1,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
