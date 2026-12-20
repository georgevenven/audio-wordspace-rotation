"""Cluster-level paired swaps for rank and pooled threshold scores. Not a new model run."""
import sys,json
from pathlib import Path
from hashlib import sha256
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from evaluate import TASKS,read,csvread
def analyze(name):
    data=np.load(ROOT/(name+'_readout.npz'))
    paths=data['paths'];g=data['grouped'];s=data['individual'];W=data['W']
    ix={p:i for i,p in enumerate(paths)}
    v=csvread(ROOT/'scored.csv')
    sets=[]
    for task in TASKS:
        rows=sorted([p for p in v if p['task']==task],key=lambda x:sha256(x['id'].encode()).hexdigest())
        ind=np.array([ix.get(r['path'],len(ix)) for r in rows])
        expected=np.array([r['gold']=='1' for r in rows])
        include=np.array([r['shown']=='0' for r in rows])
        sets.append((ind,expected,include))
    def score(a):
        b=len(a);X=(W@a.transpose(1,0,2).reshape(27,-1)).reshape(len(W),b,4)
        mean=X.mean(axis=0)
        X=np.concatenate([X,np.zeros((1,b,4))],axis=0)
        m1=np.zeros(b);m2=np.zeros(b)
        for t,(ind,y,inc) in enumerate(sets):
            h=X[ind,:,t].T.copy()
            # All scores in a tie use the original SHA-256 ID order.
            half=len(y)//2
            pivot=np.partition(h,half,axis=1)[:,half,None]
            win=h>pivot
            equal=h==pivot
            need=half-win.sum(axis=1)
            if not ((equal.sum(axis=1))==need).all():
                win|=equal&(np.cumsum(equal,axis=1)<=need[:,None])
            else:win|=equal
            assert (win.sum(axis=1)==half).all()
            m1+=np.mean(win[:,inc]==y[None,inc],axis=1)*.25
            m2+=np.mean((h[:,inc]>mean[:,t,None])==y[None,inc],axis=1)*.25
        return np.stack([m1,m2],axis=1)
    actual=score(np.stack([g,s]));d=actual[0]-actual[1]
    for j,src in enumerate(['summary.json','exploratory.json']):
        summary=read(ROOT/src)['unshown']['methods'];post=['rank','excess'][j]
        for i,q in enumerate(['group','single']):
            assert abs(actual[i,j]-summary[f'{name}_{q}_{post}']['macro'])<1e-10
    rng=np.random.default_rng(42533)
    response=[]
    for _ in range(100):
        mask=rng.integers(0,2,(100,27,1),dtype=np.int8)
        diff=score(np.where(mask,g,s))-score(np.where(mask,s,g))
        response.append(diff)
    null=np.concatenate(response,axis=0)
    return {k:dict(delta=float(d[i]),swaps=len(null),
             paired_p=float((1+(abs(null[:,i])>=abs(d[i])-1e-12).sum())/(1+len(null))),
             null_range=np.percentile(null[:,i],[2.5,97.5]).tolist()) for i,k in enumerate(['rank','excess'])}
if __name__=='__main__':
    out={}
    for name in ['perch','song']:
        out[name]=analyze(name);print(name,out[name],flush=True)
    (ROOT/'secondary_checks.json').write_text(json.dumps(out,indent=1)+'\n')
