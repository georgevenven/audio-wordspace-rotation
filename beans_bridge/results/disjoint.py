"""Disjoint episodes drawn before scoring. Include all roles when checking file reuse."""
from common import *
import numpy as np
R=ROOT/'results'
PAPER=['crow','otter','unseen']


def groups():
    combined=[]
    for g in PAPER:
        rows=[(r['id'],tuple(Path(p).stem for p in r['paths'])) for r in jread(D/(T4[g]+'.json'))]
        combined.extend(rows)
        yield g,rows
    yield 'combined',combined


def sample(rows,rng):
    sets=[set(v) for k,v in rows]
    valid=np.flatnonzero([len(s)==5 for s in sets])
    active=np.zeros((1000,len(rows)),dtype=bool)
    for i in range(1000):
        occupied=set()
        for j in rng.permutation(valid):
            if not occupied.isdisjoint(sets[j]):continue
            active[i,j]=True
            occupied.update(sets[j])
        assert len(occupied)==5*active[i].sum()
        assert all(not sets[j].isdisjoint(occupied) for j in valid)
    return active


def main():
    rng=np.random.default_rng(621401)
    masks={}
    summary={}
    for g,rows in groups():
        m=sample(rows,rng)
        masks[g]=m
        masks[g+'_id']=np.asarray([k for k,p in rows])
        refs=Counter(p for k,v in rows for p in v[:4])
        query=Counter(v[-1] for k,v in rows)
        shared=refs.keys() & query.keys()
        summary[g]=dict(n=len(rows),queries=len(query),supports=len(refs),unique=len(refs.keys()|query.keys()),
                        both_roles=len(shared),max_query=max(query.values()),max_support=max(refs.values()),
                        same_within=sum(1 for k,v in rows if len(v)!=len(set(v))),
                        disjoint_sizes=np.quantile(m.sum(1),[0,.025,.5,.975,1]).tolist(),
                        retained_at_least_once=int(m.any(0).sum()))
        print(g,summary[g])
    dest=R/'disjoint.npz'
    if dest.exists():
        with np.load(dest) as z:
            for k,v in masks.items():np.testing.assert_array_equal(z[k],v)
    else:np.savez_compressed(dest,**masks)
    save(R/'reuse.json',summary)
    freeze(R/'reuse.sha256',[dest,R/'reuse.json',Path(__file__),ROOT/'docs/reuse.md',R/'input_audit.sha256'])


if __name__=='__main__':main()

