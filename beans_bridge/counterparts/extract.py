"""Extract two frozen, unlabelled encoder views of the original sounds and their perturbations."""
from views import *
from concurrent.futures import ThreadPoolExecutor
import torch,time
from aves import load_model
LAYERS=[7,11]
def batches(net,mode,value):
    if mode=='EAT':
        import eat
        items=[eat.preprocess(y) for y in value]
        return np.stack(eat.batch(net,items))
    assert mode=='AVES'
    layers=net.extract_features(torch.as_tensor(value,device='cuda'))[0]
    h=torch.stack([layers[k] for k in LAYERS],dim=1)
    # 80 ms blocks for the waveform model.
    y=h.flatten(0,1).transpose(1,2)
    v=torch.nn.functional.avg_pool1d(y,4,stride=4,ceil_mode=True)
    return v.transpose(1,2).reshape(len(value),2,-1,768).float().cpu().numpy()

@torch.inference_mode()
def run(modes,limit=None):
    assert set(modes)<=set(['EAT','AVES'])
    torch.set_num_threads(2)
    import eat
    eat.describe()
    if limit is None:check(HOME/'inputs.sha256')
    nets={name:eat.setup() if name=='EAT' else load_model('aves-base-all') for name in modes}
    paths=clips();t0=time.monotonic()
    root=OUT/hashfile(HOME/'inputs.sha256')[:16] if limit is None else OUT/'probe'
    for mode in modes:(root/mode).mkdir(parents=True,exist_ok=True)
    dest=lambda p,m:root/m/(p.stem+'.npy')
    todo=[p for p in paths if any(not dest(p,m).exists() for m in modes)] if limit is None else paths[::97][:limit]
    print('models',modes,'to process',len(todo))
    n=0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for j in range(0,len(todo),24):
            for k,x in pool.map(make,todo[j:j+24]):
                for m in modes:
                    f=root/m/(k+'.npy')
                    if limit is None and f.exists():continue
                    step=9 if m=='EAT' or x.shape[1]<=96000 else 5
                    h=np.concatenate([batches(nets[m],m,x[start:start+step]) for start in range(0,len(x),step)])
                    h=h.astype('f2')
                    assert h.ndim==4 and h.shape[:2]==(len(VIEW),2) and h.shape[3]==768 and np.isfinite(h).all()
                    with f.with_suffix('.tmp').open('wb') as stream:np.save(stream,h)
                    f.with_suffix('.tmp').replace(f)
                n+=1
                if n%40==0 or n in (1,len(todo)):
                    print(n,'/',len(todo),'elapsed',round(time.monotonic()-t0,2),'peak',round(torch.cuda.max_memory_allocated()/1e6),'MB',flush=True)
    if limit is None:
        for m in modes:
            hashes={p.stem:hashfile(dest(p,m)) for p in paths}
            target=HOME/(m+'.json')
            if target.exists():assert jread(target)==hashes
            else:save(target,hashes,True)
            freeze(target.with_suffix('.sha256'),[target,HOME/'inputs.sha256'])
if __name__=='__main__':
    run(['EAT','AVES'],7 if 'test' in sys.argv else None)
