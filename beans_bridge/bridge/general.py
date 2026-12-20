"""Save blind general-purpose SongMAE features for multiple tasks without combining answers across them."""
from song import *
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import time
def one(p):
    y,s=load(p)
    return p,spec(y,s)
def batch(net,tasks):
    dest=ROOT/'cache/general';dest.mkdir(exist_ok=True)
    files=sorted({p for items in questions(tasks).values() for r in items for p in r['paths']})
    paths=[locate(p,False) for p in files if not (dest/(Path(p).stem+'.npz')).exists()]
    print(*tasks,'total',len(files),'cached',len(files)-len(paths),'missing',paths.count(None),flush=True)
    paths=[p for p in paths if p];beg=time.time()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for j in range(0,len(paths),32):
            group=defaultdict(list);src={};rec=defaultdict(list)
            for p,m in pool.map(one,paths[j:j+32]):
                if m.shape[1]>1 and m.shape[1]%1000==1:m=m[:,:-1]
                src[p]=m
                for t in range(0,m.shape[1],1000):
                    y=m[:,t:t+1000]
                    group[y.shape[1]].append((p,t,y))
            for n,clips in group.items():
                for i in range(0,len(clips),4):
                    subset=clips[i:i+4];z,r=embed(net,np.stack([c[2] for c in subset]))
                    for (p,t,_),h,d in zip(subset,z,r):rec[p].append((t,h.astype('f2'),d))
            for p,m in src.items():
                h=np.concatenate([z for i,z,d in sorted(rec[p])]);d=np.concatenate([d for i,z,d in sorted(rec[p])],axis=1)
                assert np.isfinite(h).all() and np.isfinite(d).all() and h.shape[0]==d.shape[1]==m.shape[1]
                ix=np.arange(0,len(h),5)
                y=np.add.reduceat(h.astype('f'),ix,axis=0)/np.diff(np.append(ix,len(h)))[:,None,None]
                out=dest/(p.stem+'.npz')
                with out.with_suffix('.tmp').open('wb') as f:np.savez(f,z=y.reshape(len(y),-1).astype('f2'),decoder=d.astype('f2'),mel=m.astype('f2'))
                out.with_suffix('.tmp').replace(out)
            if not j%160 or j+32>=len(paths):print(min(j+32,len(paths)),'/',len(paths),round(time.time()-beg,1),flush=True)
if __name__=='__main__':
    net=setup()
    for t in sys.argv[1:]:batch(net,[t])
