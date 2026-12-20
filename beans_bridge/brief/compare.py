"""A complete prediction-by-reference matrix for the short acoustic caption study."""
from prepare import *
import csv
import sys
import math
from collections import defaultdict
from caption_run import complete
import numpy as np
sys.path.insert(0,str(ROOT/'results'))
from regrade import clean_answer
from beans_next.metrics._cider import Cider
from beans_next.metrics._cider.cider_scorer import precook


def weights(text,n,counts):
    parts=[{} for _ in range(4)]
    for k,num in precook(text).items():
        val=num*(math.log(n)-math.log(max(1,counts[k])))
        if val>0:parts[len(k)-1][k]=val
    norms=[math.sqrt(sum(z*z for z in p.values())) for p in parts]
    return parts,norms


def grid(pred,y):
    n=len(y)
    appearances=Counter()
    for t in y:appearances.update(precook(t).keys())
    mapped=defaultdict(list)
    for j,t in enumerate(y):
        pieces,norm=weights(t,n,appearances)
        for part,d in zip(pieces,norm):
            for term,v in part.items():mapped[term].append((j,v,v/d))
    lexical=np.zeros((n,n))
    for i,t in enumerate(pred):
        parts,norm=weights(t,n,appearances)
        for part,d in zip(parts,norm):
            for term,v in part.items():
                for j,w,co in mapped.get(term,()):lexical[i,j]+=25.*min(v,w)*co/d
    nr=np.array([max(0,len(t.split())-1) for t in y])
    npred=np.array([max(0,len(t.split())-1) for t in pred])
    return lexical*np.exp(-(nr-npred[:,None])**2/72.),lexical


def compare(pred,gold,shuffles):
    out={}
    n=len(pred)
    ids=np.arange(n)
    oracle={str(i):[s] for i,s in enumerate(gold)}
    for values,name,sigma in zip(grid(pred,gold),('released','unpenalized'),(6.,np.inf)):
        for p in [ids,shuffles[0]]:
            candidate={str(i):[pred[j]] for i,j in enumerate(p)}
            score,official=Cider(sigma=sigma).compute_score(oracle,candidate)
            np.testing.assert_allclose(values[p,ids],official*10.,rtol=1.e-11,atol=1.e-10)
            np.testing.assert_allclose(values[p,ids].mean(),score*10.,rtol=1.e-11,atol=1.e-10)
        out[name]=(float(np.mean(np.diag(values))),values[shuffles,ids].mean(1))
    return out


def record(obs,null):
    return dict(paired=obs,permutation_mean=float(null.mean()),q025_q975=np.quantile(null,[.025,.975]).tolist(),
                excess=obs-float(null.mean()),upper_tail=(1+int(np.sum(null>=obs-1.e-12)))/(1+len(null)))


def assess(observations,reference):
    random=np.random.default_rng(622693)
    draws=np.stack([random.permutation(len(reference)) for j in range(9999)])
    matrices={};results={}
    for name,p in observations.items():
        matrices[name]=compare(p,reference,draws)
        counts=np.array([len(t.split()) for t in p])
        results[name]=dict(words=np.quantile(counts,[.025,.5,.975]).tolist(),
               requested_length=int(((counts>=6)&(counts<=12)).sum()),**{k:record(v,b) for k,(v,b) in matrices[name].items()})
        print(name,results[name])
    if 'brief' in observations:
        result=results['change']={}
        for k,(v,b) in matrices['brief'].items():
            before,old=matrices['original'][k]
            result[k]=record(v-before,b-old)
        print('change',result)
    return results


def run(test):
    file=ROOT/'meaning/reports/t1-caption.csv'
    if not test:
        check(F/'answers/answers.sha256')
        new=complete(F/'answers')
    with file.open() as f:rows=list(csv.DictReader(f))
    pred=dict(original=[clean_answer(r['glimmer']) for r in rows])
    if not test:
        assert set(new)=={r['id'] for r in rows}
        pred['brief']=[clean_answer(new[r['id']]['text']) for r in rows]
    result=assess(pred,[r['gold'] for r in rows])
    formal=jread(file.with_suffix('.json'))['scores']['glimmer']['score']
    assert abs(result['original']['released']['paired']-formal)<1.e-10
    if not test:
        save(F/'scores.json',result)
        freeze(F/'scores.sha256',[file,file.with_suffix('.json'),F/'scores.json',F/'answers/answers.sha256',
                    Path(__file__),ROOT/'results/regrade.py'])


if __name__=='__main__':run('test' in sys.argv)
