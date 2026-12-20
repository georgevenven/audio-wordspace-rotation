"""Exploratory conditional ranks. Hold the Perch bird rule's total fixed within a task."""
from pathlib import Path
import csv
import json
import numpy as np

root=Path(__file__).resolve().parent
items=json.loads((root/'evidence.json').read_text())
with (root/'scored.csv').open() as f:
    rows=list(csv.DictReader(f))
names=['perch_f','perch_t','perch_ft','perch_all','direct']
s=np.array([[int(r[k+'_rating']) for k in names] for r in rows])
total=np.array([sum(map(int,item['perch'][:2])) for item in items])
y=np.array([int(r['gold']) for r in rows])
t=np.arange(len(rows))//120
keys,sp=np.unique([r['species'] for r in rows],return_inverse=True)
rng=np.random.default_rng(745399)
counts=rng.multinomial(len(keys),[1/len(keys)]*len(keys),size=10000).astype(float)
res={}
out=[]
for j in range(4):
    pos,neg=np.nonzero((t[:,None]==j)&(t[None,:]==j)&(total[:,None]==total[None,:])&(y[:,None]>y[None,:]))
    assert len(pos) and np.all(sp[pos]!=sp[neg])
    d=.5+.5*np.sign(s[pos]-s[neg])
    weights=counts[:,sp[pos]]*counts[:,sp[neg]]
    den=weights.sum(1,keepdims=True)
    out.append((weights@d)/np.where(den,den,np.nan))
    res[rows[j*120]['task']]=dict(n_pairs=len(pos),files=len(np.unique(np.r_[pos,neg])),
                                   auc=dict(zip(names,d.mean(0).tolist())))
boot=np.mean(out,axis=0)
report=dict(by_task=res,pairs=sum(v['n_pairs'] for v in res.values()),files=sum(v['files'] for v in res.values()),
            means={},usable_draws=int(np.isfinite(boot[:,0]).sum()))
for k,method in enumerate(names):
    a=float(np.mean([v['auc'][method] for v in res.values()]))
    ci=np.nanquantile(boot[:,k],[.025,.975]).tolist()
    report['means'][method]=dict(auc=a,ci95=ci)
print('Perch equal B + J pair count',report['pairs'],'clips',report['files'])
for name,r in report['means'].items():
    print(name,round(r['auc'],3),np.round(r['ci95'],3))
(root/'same_sum.json').write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')
