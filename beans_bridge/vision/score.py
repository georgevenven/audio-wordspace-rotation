from experiment import read_answers,V,MODES
from metrics import *
check(V/'answers.sha256')
results=read_answers()
assert len(results)==1200
rows=jread(D/'crow-description.json')
pred={k:[results[r['id'],k]['top'] for r in rows] for k in MODES}
gold=letters(rows,reference(rows))
scores=compare({k:np.equal(v,gold) for k,v in pred.items()},'joint')
for k,v in pred.items():
    s=scores[k]
    assert abs(accuracy_official(rows,v,gold)-s['score'])<1e-10
    s['mean_legal_probability']=float(np.mean([np.exp(results[r['id'],k]['logmass']) for r in rows]))
    print(k,s['right'],s['score'],'delta',s['diff'],np.round(s['diff_ci95'],3),s['wins'],s['losses'],round(s['mean_legal_probability'],3))
save(V/'scores.json',scores)
csvout(V/'scored.csv',[dict(id=r['id'],audio=Path(r['paths'][0]).stem,gold=gold[i],**{k:v[i] for k,v in pred.items()}) for i,r in enumerate(rows)])
