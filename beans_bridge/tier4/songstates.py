"""Re-extract frozen SongMAE and its own level estimate for an entirely neural path."""
from song import *
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import time
def pool(z,d,m):
    n=len(z)
    ix=np.arange(0,n,5);den=np.diff(np.append(ix,n))
    def blocks(a):return np.add.reduceat(a,ix,axis=0)/den[:,None]
    h=blocks(z.astype('f').reshape(n,-1))
    def measure(x):
        p=10**np.clip((x.astype('f')-x.max())/10,-13,0)
        power=blocks(p.T)
        return 10*np.log10(power.sum(axis=1)+1e-11)
    # 'direct' is reserved for the non-neural input gating control.
    return dict(z=h.astype('f2'),level=measure(d),direct=measure(m))
def work(p):
    y,s=load(p)
    return p,spec(y,s)
def save_one(dest,p,z,d,m):
    out=dest/(p.stem+'.npz')
    v=pool(z,d,m)
    assert np.isfinite(v['z']).all()
    with out.with_suffix('.tmp').open('wb') as f:np.savez(f,**v)
    out.with_suffix('.tmp').replace(out)
def main():
    net=setup();start=time.time()
    dest=ROOT/'cache/t4song';dest.mkdir(exist_ok=True)
    paths=sorted({locate(p) for t in T4.values() for r in jread(D/(t+'.json')) for p in r['paths']})
    todo=[p for p in paths if not (dest/(p.stem+'.npz')).exists()]
    pending=[]
    for p in todo:
        f=ROOT/'cache/crow-description'/(p.stem+'.npz')
        if f.exists():
            with np.load(f) as d:save_one(dest,p,d['z'],d['decoder'],d['mel'])
        else:pending.append(p)
    print(len(todo),'Total. Fresh:',len(pending),flush=True)
    done=0
    with ThreadPoolExecutor(max_workers=3) as pool:
        for begin in range(0,len(pending),40):
            segments=defaultdict(list);xs={};finished=defaultdict(list)
            for path,m in pool.map(work,pending[begin:begin+40]):
                if m.shape[1]%1000==1 and m.shape[1]>1:m=m[:,:-1]
                xs[path]=m
                for t in range(0,m.shape[1],1000):
                    seg=m[:,t:t+1000];segments[seg.shape[1]].append((path,t,seg))
            for length,items in segments.items():
                for j in range(0,len(items),4):
                    ps=items[j:j+4];z,dec=embed(net,np.stack([q[2] for q in ps]))
                    for (p,t,_),h,d in zip(ps,z,dec):finished[p].append((t,h.astype('f2'),d))
            for p,m in xs.items():
                seq=sorted(finished[p])
                z=np.concatenate([a[1] for a in seq]);d=np.concatenate([a[2] for a in seq],axis=1)
                assert len(z)==m.shape[1]==d.shape[1]
                save_one(dest,p,z,d,m);done+=1
            if begin%160==0 or done==len(pending):print(done,'/',len(pending),round(time.time()-start,2),'s',flush=True)
if __name__=='__main__':main()
