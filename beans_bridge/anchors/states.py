"""Cache final states for independent, previously unscored mean-frequency recordings."""
from song import *
from concurrent.futures import ThreadPoolExecutor
import time
A=ROOT/'anchors'
F0=['f0-mean-heldout-taxa','f0-mean-seen-taxa']
STATES=ROOT/'cache/pitch-layer'
def groups():
    result={};seen=set()
    for t in F0:
        ordered=sorted(jread(D/(t+'.json')),key=lambda r:rank('tone-triple',r['id']))
        one={}
        for r in ordered:one.setdefault(Path(r['paths'][0]).stem,r['id'])
        assert not set(one)&seen
        seen.update(one)
        paths=list(one)
        result[t]=dict(rows=len(ordered),representative=one,triples=[paths[i:i+3] for i in range(0,len(paths)-2,3)],
                       leftover=paths[len(paths)//3*3:])
    assert [len(v['triples']) for v in result.values()]==[190,695]
    assert len(seen)==2656
    return result
def clips(p):
    y,sr=load(p)
    m=spec(y,sr)
    if m.shape[1]%1000==1 and m.shape[1]>1:m=m[:,:-1]
    assert m.shape[0]==128 and m.shape[1]<=2000 and np.isfinite(m).all()
    return p,m
@torch.inference_mode()
def hidden(net,items):
    n=max(v.shape[1] for _,_,v in items)
    x=np.zeros((len(items),1,128,1000),'f')
    for j,(_,_,v) in enumerate(items):x[j,0,:,:v.shape[1]]=(v-net.mean)/net.std
    z,_,_=net.core.conv_features(torch.as_tensor(x,device=net.device))
    x=z[:,:,:,:n].flatten(2).transpose(1,2)
    sizes=np.array([v.shape[1] for _,_,v in items])
    valid=torch.as_tensor(sizes,device=net.device)
    mask=(torch.arange(n,device=net.device)[None]>=valid[:,None]).repeat(1,4)
    h=net.core.encoder(x,src_key_padding_mask=mask)
    h=h.reshape(len(items),4,n,384).transpose(1,2).cpu().numpy()
    return [row[:length] for row,length in zip(h,sizes)]
def put(p,v):
    assert np.isfinite(v).all()
    starts=np.arange(0,len(v),5)
    z=np.add.reduceat(v,starts,axis=0)/np.diff(np.r_[starts,len(v)])[:,None,None]
    dest=STATES/(p.stem+'.npy')
    with dest.with_suffix('.tmp').open('wb') as f:np.save(f,z.astype('f2'))
    dest.with_suffix('.tmp').replace(dest)
def main():
    data=groups()
    save(A/'triads.json',data,True)
    freeze(A/'triads.sha256',[A/'triads.json',Path(__file__),ROOT/'docs/triads.md',ROOT/'bridge/song.py',*[D/(t+'.json') for t in F0]])
    STATES.mkdir(exist_ok=True)
    ps=[locate(r['paths'][0]) for t in F0 for r in jread(D/(t+'.json'))]
    todo=sorted({p for p in ps if not (STATES/(p.stem+'.npy')).exists()})
    net=setup()
    start=time.time()
    print('Final states',len(todo),'remaining',flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i in range(0,len(todo),64):
            files=todo[i:i+64]
            todo_sections=[];done={p:[] for p in files}
            for p,m in pool.map(clips,files):
                for t in range(0,m.shape[1],1000):todo_sections.append((p,t,m[:,t:t+1000]))
            todo_sections.sort(key=lambda x:x[2].shape[1])
            for k in range(0,len(todo_sections),5):
                block=todo_sections[k:k+5]
                z=hidden(net,block)
                if i==0 and k in [0,15,50]:
                    ref=embed(net,block[0][2][None],decoder=False)[0]
                    delta=np.linalg.norm(ref-z[0])/np.linalg.norm(ref)
                    print('full context comparison',ref.shape[0],delta,flush=True)
                    assert delta<.0006
                for (p,t,_),h in zip(block,z):done[p].append((t,h))
            for p,result in done.items():put(p,np.concatenate([v for t,v in sorted(result)],0))
            if i%256==0 or i+64>=len(todo):print(i+len(files),'of',len(todo),round(time.time()-start,1),'seconds',flush=True)
if __name__=='__main__':main()

