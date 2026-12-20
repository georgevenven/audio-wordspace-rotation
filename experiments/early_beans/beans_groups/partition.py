"""Select coverage representatives and relationships using frozen embeddings only."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from topology import graph,nx
CONFIG={'perch':(2.0,84731),'song':(3.6,61347)}
def select(s):
    out=[]
    best=np.full(len(s),-np.inf)
    for r in range(3):
        gain=np.maximum(s,best[None,:]).mean(1)
        gain[out]=-np.inf
        j=int(gain.argmax())
        out.append(j)
        best=np.maximum(best,s[j])
    return np.asarray(out)
def build(k):
    resolution,seed=CONFIG[k]
    paths,cos,nb,adj,G=graph(k)
    groups=nx.community.louvain_communities(G,seed=7845,resolution=resolution)
    assert len(groups)==27
    order=np.random.default_rng(seed).permutation(len(groups))
    groups=[np.array(sorted(groups[i])) for i in order]
    membership=np.full(len(paths),-1)
    for j,g in enumerate(groups):
        assert (membership[g]<0).all()
        membership[g]=j
    assert (membership>=0).all()
    desc=[]
    for j,g in enumerate(groups):
        sub=cos[np.ix_(g,g)]
        reps=g[select(sub)]
        rate=np.bincount(membership[nb[g]].ravel(),minlength=len(groups))/nb[g].size
        nb2=[i for i in np.argsort(-rate) if i!=j][:2]
        desc.append(dict(group=j+1,n=len(g),reps=paths[reps].tolist(),
                         cos=[round(float(cos[reps[a],reps[b]]),3) for a,b in [(0,1),(0,2),(1,2)]],
                         within=round(float(rate[j])*100,1),
                         linked=[[int(i+1),round(float(rate[i])*100,1)] for i in nb2]))
    reps=[p for q in desc for p in q['reps']]
    assert len(set(reps))==81
    np.savez(ROOT/(k+'_graph.npz'),paths=paths,neighbors=nb,group=membership)
    (ROOT/(k+'_groups.json')).write_text(json.dumps(desc,indent=1)+'\n')
    print(k,'sizes',list(map(len,groups)),flush=True)
    return set(reps)
if __name__=='__main__':
    a=build('perch')
    b=build('song')
    print('overlap',len(a&b),'unique representatives',len(a|b))
