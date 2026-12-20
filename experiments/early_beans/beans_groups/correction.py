"""Two exploratory fixed decision rules. Only unlabeled bank scores are used."""
from pathlib import Path
import json,sys,csv
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from predict import TASKS,check_hash
def main():
    check_hash('blind.sha256')
    scores={};means={};lookup={}
    for k in ['perch','song']:
        f=np.load(ROOT/(k+'_readout.npz'))
        if not lookup:lookup={p:i for i,p in enumerate(f['paths'])}
        assert list(lookup)==list(f['paths'])
        for fn in ['group','single']:
            name=k+'_'+fn
            a=f[fn]
            prior=a.mean(0)
            assert np.isclose(prior.sum(),1)
            means[name]=prior.tolist()
            scores[name]=a/prior
    with (ROOT/'blind.csv').open() as fd:
        rows=list(csv.DictReader(fd))
    out=[]
    for r in rows:
        ans=dict(id=r['id'])
        t=TASKS.index(r['task'])
        j=lookup.get(r['path'])
        assert (j is None)==bool(int(r['silent']))
        for name,a in scores.items():
            ans[name+'_excess']=int(j is not None and a[j,t]>1)
            ans[name+'_ratio']=int(j is not None and a[j].argmax()==t)
        out.append(ans)
    (ROOT/'means.json').write_text(json.dumps(means,indent=1)+'\n')
    with (ROOT/'extra_blind.csv').open('w') as fd:
        w=csv.DictWriter(fd,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
if __name__=='__main__':main()
