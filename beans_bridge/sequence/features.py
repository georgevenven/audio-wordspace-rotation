"""Additional audio-only representations of each public in-context task clip."""
from common import *
import numpy as np,sys,torch,time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(T))
import aves
NAMES={**T4,'zebra':'zebra-4way'}
EXTRA=ROOT/'sequence'
def existing(kind):
    # The original scripts are shared with the locked run. Extend the in-memory task list only.
    T4['zebra']='zebra-4way'
    if kind=='perch':
        import perch
        perch.process(perch.session(),'t4',['zebra-4way'],10)
    elif kind=='song':
        import songstates
        songstates.main()
    else:
        assert kind in aves.HASHES
        aves.run(kind)
def clips():
    return sorted({locate(p) for t in NAMES.values() for r in jread(D/(t+'.json')) for p in r['paths']})
def load_pretrained():
    sys.path.append(str(BASE/'extra_pkgs'))
    import dasheng
    path=Path.home()/'.cache/torch/hub/checkpoints/dasheng_base.pt'
    assert hashfile(path)=='533784d2bfc026e21dde4562fb129d2d4911028fb2c0932615ea0b7b6278481f'
    return dasheng.dasheng_base(path=str(path)).eval().requires_grad_(False)
@torch.inference_mode()
def run(device):
    dest=ROOT/'cache/t4dash';dest.mkdir(exist_ok=True)
    todo=[p for p in clips() if not (dest/(p.stem+'.npz')).exists()]
    print('Dasheng 40ms',len(todo),'remaining',device)
    if not todo:return
    model=load_pretrained().to(device)
    bylen=defaultdict(list)
    start=time.time()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for p,y in pool.map(aves.waveform,todo):bylen[len(y)].append((p,y))
    n=0;prev=0
    for length,items in sorted(bylen.items(),key=lambda z:-z[0]):
        b=min(12,max(1,640000//length))
        for i in range(0,len(items),b):
            paths,waves=zip(*items[i:i+b])
            audio=torch.as_tensor(np.stack(waves),device=device)
            z=model(audio).float().cpu().numpy()
            assert z.shape[0]==len(paths) and z.shape[-1]==768
            assert z.shape[1]>0 and abs(z.shape[1]-length/640)<2,(z.shape,length)
            assert np.isfinite(z).all()
            for p,h in zip(paths,z):
                out=dest/(p.stem+'.npz')
                with out.with_suffix('.tmp').open('wb') as f:np.savez(f,z=h.astype('f2'),n=length)
                out.with_suffix('.tmp').replace(out)
            n+=len(paths)
            if n==len(todo) or n-prev>=100 or n==len(paths):
                print(n,'/',len(todo),round(time.time()-start,2),'seconds',flush=True)
                prev=n
if __name__=='__main__':
    kind=sys.argv[1]
    if kind in ('cpu','cuda'):
        torch.set_num_threads(2 if kind=='cuda' else 5)
        run(kind)
    else:existing(kind)

