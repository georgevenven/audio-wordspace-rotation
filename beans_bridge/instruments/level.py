"""Recover the final SongMAE state in the SNR protocol. Only latent inputs reach inversion."""
from invert import *
import sys
from collections import defaultdict
from snr import MCQ,REG
HERE=ROOT/'cache/level'
def chunks():
    paths=sorted({Path(r['paths'][0]).stem for task in [MCQ,REG] for r in jread(D/(task+'.json'))})
    assert len(paths)==398
    groups=defaultdict(list)
    for k in paths:
        with np.load(ROOT/'cache/general'/(k+'.npz')) as d:
            length=d['mel'].shape[1]
        for t in range(0,length,1000):
            groups[min(1000,length-t)].append((k,t))
    return groups
def runpass(mode):
    assert mode in ('extract','invert')
    out=HERE/mode
    out.mkdir(exist_ok=True,parents=True)
    net=setup()
    tasks=chunks()
    n=sum(map(len,tasks.values()))
    total=0
    start=time.time()
    for length,batches in sorted(tasks.items(),reverse=True):
        todo=[]
        for k,t in batches:
            f=out/f'{k}_{t}.npy'
            if f.exists():total+=1
            else:todo.append((k,t,f))
        for i in range(0,len(todo),3):
            part=todo[i:i+3]
            if mode=='extract':
                vals=[]
                for k,t,_ in part:
                    # Recompute the native unrounded features prior to encoding.
                    y,s=load(locate(k+'.wav'))
                    vals.append(spec(y,s)[:,t:t+length])
                data=embed(net,np.stack(vals),decoder=False).astype('f2')
            else:
                v=np.stack([np.load(HERE/'extract'/f.name) for _,_,f in part])
                assert v.shape[1:]==(length,4,384)
                data=solve(net,v,steps=448)
            for (_,_,f),x in zip(part,data):
                assert np.isfinite(x).all()
                with f.with_suffix('.tmp').open('wb') as fp:np.save(fp,x)
                f.with_suffix('.tmp').replace(f)
            total+=len(part)
            if total%10<3 or total==n:
                print(mode,total,'/',n,round(time.time()-start,1),'seconds',round(torch.cuda.max_memory_allocated()/1e6),'MB',flush=True)
    assert total==n
if __name__=='__main__':runpass(sys.argv[1])
