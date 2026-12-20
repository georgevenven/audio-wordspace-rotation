"""Same frozen speech feature for artificial and human utterances. The natural labels stay out of this process."""
from speech import *
from scipy.ndimage import uniform_filter1d
from collections import defaultdict
from torchaudio.pipelines import HUBERT_BASE
from torchaudio.models import wav2vec2_model
import torch

def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-8)

def normalize(y):
    y=y.astype('f')-y.mean()
    level=uniform_filter1d(y*y,400)
    active=np.flatnonzero(level>=level.max()*.008)
    y=y[max(0,active[0]-640):active[-1]+640]
    y=y/max(1.e-7,float(y.std()))
    extra=(-len(y))%320
    return np.pad(y,(800+extra//2,800+extra-extra//2))

def encoder():
    assert hashfile(HUBERT)==MODEL_HASH
    net=wav2vec2_model(**HUBERT_BASE._params)
    net.load_state_dict(torch.load(HUBERT,map_location='cpu',weights_only=True),strict=True)
    assert HUBERT_BASE.sample_rate==16000 and net.aux is None and len(net.encoder.transformer.layers)==12
    return net.eval().requires_grad_(False).to('cuda')

def pool(h):
    split=int(np.ceil(.6*h.shape[1]))
    parts=[h,h[:,:split],h[:,-split:]]
    return unit(np.concatenate([unit(v.mean(1)) for v in parts],axis=1))

@torch.inference_mode()
def features(net,name):
    by_length=defaultdict(list)
    with np.load(STORE/(name+'.npz')) as f:
        for k in sorted(f.files):
            y=normalize(f[k])
            by_length[len(y)].append((k,y))
    bank={}
    for n,items in sorted(by_length.items()):
        for i in range(0,len(items),16):
            keys,batch=zip(*items[i:i+16])
            inp=torch.as_tensor(np.stack(batch),device='cuda')
            v=net.extract_features(inp,num_layers=9)[0][-1]
            codes=pool(v.cpu().numpy())
            assert codes.shape==(len(keys),2304)
            for k,z in zip(keys,codes,strict=True):bank[k]=z
    print(name,'encoded',len(bank),'waveforms',round(torch.cuda.max_memory_allocated()/1.e6),'MB',flush=True)
    return bank

def main():
    check(J/'design.sha256')
    torch.set_num_threads(2)
    model=encoder()
    artificial=features(model,'synthetic')
    query=features(model,'test')
    assert len(query)==1639
    meta=jread(J/'synthetic.json')
    ref=unit(np.stack([np.mean([artificial[k] for k in sorted(meta) if meta[k]['word']==w],axis=0) for w in LEX]))
    keys=sorted(query)
    values=np.stack([query[k] for k in keys])
    assert ref.shape==(4,2304) and all(np.allclose(np.linalg.norm(v,axis=1),1.) for v in (values,ref))
    dest=J/'vectors.npz'
    if dest.exists():
        with np.load(dest) as f:
            assert np.array_equal(f['keys'],keys) and np.allclose(f['dictionary'],ref,atol=1.e-5) and np.allclose(f['samples'],values,atol=1.e-5)
    else:np.savez(dest,dictionary=ref,keys=np.array(keys),samples=values)
    print('synthetic-only directions after centering')
    a=unit(ref-ref.mean(0))
    print(np.round(a@a.T,3))
    freeze(J/'vectors.sha256',[dest,Path(__file__),J/'design.sha256'])
if __name__=='__main__':main()
