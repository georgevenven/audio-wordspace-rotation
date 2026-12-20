"""Unaligned self-supervised waveform features for in-context matching. No label reads."""
from common import *
import torch,torchaudio
import numpy as np,sys,time
import soundfile as sf
from scipy.signal import resample_poly
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
HASHES={'aves-base-all':'5bd781a0c221bf7b8aff0af6cb36d8d46895b9f0d534144356d4e9da9776638c',
        'birdaves-biox-large':'63050b721c103a37cd2fba91c7b744b80075b819f02dbc867344138e2a92c5bf'}
def load_model(key):
    cfg=jread(ROOT/'sources'/(key+'.json'));path=ROOT/'models'/(key+'.pt')
    model=torchaudio.models.wav2vec2_model(**cfg,aux_num_out=None)
    import hashlib
    with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==HASHES[key]
    params=torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(params,strict=True)
    return model.eval().requires_grad_(False).to('cuda')
def waveform(p):
    with sf.SoundFile(p) as f:
        y=f.read(10*f.samplerate,dtype='float32',always_2d=True).mean(axis=1)
        if f.samplerate!=16000:y=resample_poly(y,16000,f.samplerate)
    assert 400<=len(y)<=160000 and np.isfinite(y).all()
    return p,y
@torch.inference_mode()
def run(key):
    dest=ROOT/'cache'/key;dest.mkdir(exist_ok=True)
    paths=sorted({locate(p) for t in T4.values() for r in jread(D/(t+'.json')) for p in r['paths']})
    todo=[p for p in paths if not (dest/(p.stem+'.npz')).exists()]
    print(key,len(todo),'of',len(paths))
    if not todo:return
    net=load_model(key)
    groups=defaultdict(list)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for p,y in pool.map(waveform,todo):groups[len(y)].append((p,y))
    n=0;started=time.time();prev=0
    for length,items in sorted(groups.items(),key=lambda pair:-len(pair[1])):
        batch=min(10,max(1,640000//length))
        for j in range(0,len(items),batch):
            ps,ys=zip(*items[j:j+batch])
            y=torch.as_tensor(np.stack(ys),device='cuda')
            layers=net.extract_features(y)[0]
            k=len(layers)
            pooled=[]
            for t in [k//2-1,k*3//4-1,k-1]:
                v=layers[t].float()
                # Preserve native ~20 ms local granularity for short clips, 40 ms for longer ones.
                step=2 if length>24000 else 1
                if step>1:v=torch.nn.functional.avg_pool1d(v.transpose(1,2),2,stride=2,ceil_mode=True).transpose(1,2)
                pooled.append(v)
            frames=torch.stack(pooled,1).half().cpu().numpy()
            del layers
            assert np.isfinite(frames).all()
            for p,value in zip(ps,frames):
                out=dest/(p.stem+'.npz')
                with out.with_suffix('.tmp').open('wb') as f:np.savez(f,z=value,n=length)
                out.with_suffix('.tmp').replace(out)
            n+=len(ps)
            if n-prev>=200 or n==len(todo):
                print(key,n,'/',len(todo),round(time.time()-started,2),'seconds',round(torch.cuda.max_memory_allocated()/1e9,2),'GB',flush=True);prev=n
if __name__=='__main__':
    torch.set_num_threads(2)
    for name in sys.argv[1:] or HASHES:
        run(name);torch.cuda.empty_cache()
