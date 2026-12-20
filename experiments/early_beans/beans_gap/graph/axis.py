"""Exploratory negative control. Does a single unsigned partition plus orientation suffice?"""
from pathlib import Path
import csv,json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parent
def csvread(p):
    with p.open() as f:return list(csv.DictReader(f))
def main():
    # No answers or predictions other than those in the prior blind file.
    z=np.load(ROOT.parent/'full/embeddings.npz')
    idx={p:i for i,p in enumerate(z['paths'])};vec=z['vectors']
    rows=csvread(ROOT/'blind.csv')
    silent={r['path'] for r in csvread(ROOT.parent/'full/blind.csv') if r['silent']=='True'}
    out=[];test={}
    for task in ['bird-presence','amphibian-presence']:
        group=[r for r in rows if r['task']==task]
        queries={r['path']:r for r in group if r['path'] not in silent}
        paths=sorted(queries)
        x=vec[[idx[p] for p in paths]]
        cos=x@x.T
        np.fill_diagonal(cos,-np.inf)
        nb=np.argsort(-cos,axis=1)[:,:32]
        W=csr_matrix((np.ones(nb.size),(np.repeat(np.arange(len(nb)),32),nb.ravel())),shape=cos.shape)
        W=(W+W.T)*.5
        degree=np.asarray(W.sum(axis=1)).ravel()
        assert np.all(degree>0)
        M=W.multiply((degree**-.5)[:,None]).multiply((degree**-.5)[None,:]).tocsr()
        vals,axes=eigsh(M,k=3,which='LA',tol=1e-11,v0=np.random.default_rng(8392).normal(size=len(nb)))
        assert abs(vals[-1]-1)<1e-6 and vals[-2]<1-1e-6
        # The leading non-constant random-walk eigenvector orders the samples.
        axis=axes[:,-2]/np.sqrt(degree)
        corr={v:float(spearmanr(axis,[float(queries[p]['perch_'+v+'_single']) for p in paths]).statistic)
              for v in ['astra','pitch','swapped','clap']}
        orient=np.sign(corr['astra'])
        pred=dict(zip(paths,(axis*orient>np.median(axis*orient)).astype(int)))
        test[task]=dict(eigenvalues=vals.tolist(),orientation_agrees={k:bool(orient*v>0) for k,v in corr.items()},
                          correlations={k:v*orient for k,v in corr.items()})
        for r in group:
            out.append(dict(id=r['id'],task=task,new=r['new'],axis=int(pred.get(r['path'],0)),graph=int(r['perch_astra_graph_balanced'])))
    (ROOT/'axis_blind.json').write_text(json.dumps(out)+'\n')
    key={r['id']:int(r['gold']) for r in csvread(ROOT.parent/'full/scored.csv')}
    for task,record in test.items():
        q=[v for v in out if v['task']==task and v['new']=='1']
        record.update(n=len(q),axis=float(np.mean([r['axis']==key[r['id']] for r in q])),
                 graph=float(np.mean([r['graph']==key[r['id']] for r in q])),
                 agreement=float(np.mean([r['graph']==r['axis'] for r in q])))
        print(task,record)
    (ROOT/'axis.json').write_text(json.dumps(test,indent=1)+'\n')
if __name__=='__main__':main()
