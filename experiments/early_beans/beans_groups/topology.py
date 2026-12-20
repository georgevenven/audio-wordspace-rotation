"""Fixed-embedding similarity graph. Report geometry without labels or species predictions."""
from pathlib import Path
import numpy as np
import networkx as nx
ROOT=Path(__file__).resolve().parent
def graph(key):
    z=np.load(ROOT/(key+'.npz'));p=z['paths'];ix=np.flatnonzero(~z['silent']);x=z['X'][ix]
    cos=x@x.T
    np.fill_diagonal(cos,-np.inf)
    nb=np.argpartition(-cos,31,axis=1)[:,:32]
    nb=np.take_along_axis(nb,np.argsort(-np.take_along_axis(cos,nb,axis=1)),axis=1)
    np.fill_diagonal(cos,1.)
    assert not (np.arange(len(nb))[:,None]==nb).any()
    mat=np.zeros_like(cos,dtype=np.float32)
    np.put_along_axis(mat,nb,1,axis=1)
    adj=mat+mat.T
    G=nx.from_numpy_array(adj)
    return p[ix],cos,nb,adj,G
if __name__=='__main__':
    for k in ['perch','song']:
        if not (ROOT/(k+'.npz')).exists():continue
        p,cos,nb,adj,G=graph(k)
        print(k,len(p),nx.number_connected_components(G))
        for q in [1.,2.,3.]:
            groups=nx.community.louvain_communities(G,seed=7845,resolution=q)
            print(q,len(groups),sorted(map(len,groups),reverse=True)[:45],flush=True)
