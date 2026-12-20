"""Exploratory use of the existing 81 blinded individual predictions, no information from the key."""
from pathlib import Path
from hashlib import sha256
import csv,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from predict import TASKS,check_hash
def bank(k):
    z=np.load(ROOT/(k+'.npz'))
    f=np.load(ROOT/(k+'_readout.npz'))
    ix={p:i for i,p in enumerate(z['paths'])}
    v=z['X'][[ix[p] for p in f['paths']]]
    where={p:i for i,p in enumerate(f['paths'])}
    rp=np.array([where[p] for p in f['reps']])
    assert len(set(rp))==81
    sim=v@v[rp].T
    sim[rp,np.arange(len(rp))]=-np.inf
    nearest=np.argsort(-sim,axis=1)[:,:7]
    assert not np.any(np.arange(len(v))[:,None]==rp[nearest])
    z0=f['ratings'].reshape(81,4)[nearest].mean(axis=1)
    nb=np.load(ROOT/(k+'_graph.npz'))['neighbors']
    for _ in range(3):z0=z0[nb].mean(1)
    assert np.allclose(z0.sum(1),1)
    return where,{k+'_local':z0,k+'_mixed':.5*(z0+f['group'])}
def main():
    check_hash('blind.sha256')
    lookup,A=bank('perch');other,B=bank('song')
    assert lookup==other
    scores={**A,**B}
    means={k:a.mean(axis=0) for k,a in scores.items()}
    with (ROOT/'blind.csv').open() as f:rows=list(csv.DictReader(f))
    out=[]
    for t,task in enumerate(TASKS):
        sub=[r for r in rows if r['task']==task]
        block=[]
        for r in sub:
            i=lookup.get(r['path'])
            v={'id':r['id']}
            for k,a in scores.items():
                v[k]=int(i is not None and a[i].argmax()==t)
                v[k+'_score']=float(a[i,t]) if i is not None else 0.
                v[k+'_excess']=int(i is not None and a[i,t]>means[k][t])
            block.append(v)
        for k in scores:
            order=sorted(range(len(block)),key=lambda j:(-block[j][k+'_score'],sha256(block[j]['id'].encode()).hexdigest()))
            pos=set(order[:len(block)//2])
            for j,r in enumerate(block):r[k+'_rank']=int(j in pos)
        out.extend(block)
    with (ROOT/'local_blind.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
if __name__=='__main__':main()
