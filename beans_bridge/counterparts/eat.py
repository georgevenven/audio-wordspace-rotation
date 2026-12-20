"""Use the public EAT implementation with the self-supervised ESP-AVES2 release. No classification head."""
from common import *
import sys,time
import torch
import numpy as np
from types import SimpleNamespace
from safetensors.torch import load_file
FILES=ROOT/'cache/eat'
sys.path.insert(0,str(FILES/'local'))
from cache.eat.eat_model import EAT
from cache.eat.processor import EATAudioProcessor
import timm

WEIGHTS=ROOT/'models/esp-aves2-eat-bio.safetensors'
HASH='3790288876133d2479844c4b3fa453bd4cd7bd0902cba670e86a1f779d2a563f'
BASE='6eb95936bf1061cacee1c0b89404a1aca9a3c62a'
REV='2c66b8f610cd961200a60a42a3c5017cc5ba84dd'
HOME=ROOT/'counterparts'
SRC=['config.json','eat_model.py','model_core.py','processor.py','avex-1.4.0-py3-none-any.whl']
# Explicit settings shipped in avex 1.4.0's official_models/esp_aves2_eat_bio.yml.
FRONTEND=EATAudioProcessor(norm_mean=-5.553,norm_std=4.606)

def setup():
    assert hashfile(WEIGHTS)==HASH
    cfg=SimpleNamespace(**jread(FILES/'config.json'))
    model=EAT(cfg)
    params=load_file(WEIGHTS)
    assert len(params)==150 and all(k.startswith('backbone.model.') for k in params)
    model.load_state_dict({k.removeprefix('backbone.model.'):v for k,v in params.items()},strict=True)
    assert len(model.blocks)==12 and isinstance(model.head,torch.nn.Identity)
    return model.eval().requires_grad_(False).cuda()

def describe():
    p=HOME/'source.json'
    info=dict(checkpoint_sha256=HASH,revision=REV,backbone=BASE,package=timm.__version__,
              files={f:hashfile(FILES/f) for f in SRC},mean=-5.553,std=4.606)
    if p.exists():assert jread(p)==info
    else:save(p,info)
    freeze(HOME/'encoder.sha256',[p,Path(__file__)])
def preprocess(y):
    assert y.ndim==1 and len(y)<=160000
    if len(y)<400:y=np.pad(y,(0,400-len(y)))
    count=1+(len(y)-400)//160
    return FRONTEND(torch.as_tensor(y)[None])[0],min(64,(count+15)//16)

@torch.inference_mode()
def batch(net,items):
    # Exclude the learned class token. Keep the number of time patches covering real audio.
    x=torch.stack([p[0] for p in items])[:,None].cuda()
    assert x.shape[1:]==(1,1024,128)
    hooks=[];seen=[]
    def save_output(layer,input,output):seen.append(output[0])
    for ix in [7,11]:hooks.append(net.blocks[ix].register_forward_hook(save_output))
    try:z=net.extract_features(x)
    finally:
        for hook in hooks:hook.remove()
    assert len(seen)==2 and z.shape==(len(items),513,768) and torch.equal(seen[-1],z)
    h=torch.stack([t[:,1:].reshape(len(items),64,8,768).mean(dim=2) for t in seen],1)
    s=h.cpu().numpy()
    return [s[i,:,:n].copy() for i,(_,n) in enumerate(items)]

if __name__=='__main__':
    torch.set_num_threads(2)
    model=setup()
    t=np.arange(64000)/16000.
    ex=[preprocess(np.sin(t[:n]*2*np.pi*440).astype('f')) for n in (8000,32000,64000)]
    y=batch(model,ex)
    for j,r in enumerate(y):
        alone=batch(model,[ex[j]])[0]
        diff=float(np.max(abs(r-alone)))
        print('shape',r.shape,'abs',diff,'relative',float(np.linalg.norm(r-alone)/np.linalg.norm(r)))
        assert np.all(np.isfinite(r)) and np.linalg.norm(r-alone)<1.e-4*np.linalg.norm(r)
    describe()
