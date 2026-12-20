"""Frozen, batched SongMAE and matched log-mel summaries. Retain only the layer-six features."""
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import os,sys,time
import numpy as np
import torch,librosa
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'beans_alignment'))
from anchors import MODEL,REV,SongMAEBackend,encode
def setup():
    assert (Path.home()/'.cache/huggingface/hub/models--georgeven--songmae-base-32x1/refs/main').read_text().strip()==REV
    net=SongMAEBackend(model_source=MODEL,layers=(5,))
    assert net.frames==1000 and net.feature_dim==1536 and net.config.audio_sr==32000
    assert not net.core.training
    torch.set_num_threads(2)
    return net
def cpu_batch(f):
    with np.load(f) as data:
        y=data['audio'];dig=str(data['digest'])
    a=librosa.resample(y,orig_sr=16000,target_sr=32000,axis=-1)
    power=librosa.feature.melspectrogram(y=a,sr=32000,n_fft=1024,hop_length=160,n_mels=128,
                                     fmin=20,fmax=16000,power=2.)
    n=min(power.shape[2],int(np.ceil(a.shape[1]/160)))
    mel=power[:,:,:n]
    spec=np.stack([librosa.power_to_db(m,ref=np.max,top_db=None) for m in mel]).astype(np.float32)
    db=10*np.log10(np.maximum(mel.sum(axis=1),1e-12))
    lo,hi=np.percentile(db,[20,99],axis=1)
    weights=.06+np.clip((db-lo[:,None])/np.maximum(hi-lo,3)[:,None],0,1)**2
    return f,dig,spec,weights.astype(np.float32)
def summarize(x,w):
    def mean(a,b):return (a*b[:,:,None]).sum(1)/b.sum(1)[:,None]
    avg=mean(x,w)
    sd=torch.sqrt(mean((x-avg[:,None,:]).square(),w))
    values=[avg,sd]
    for lag in [4,32]:
        values.append(mean((x[:,lag:]-x[:,:-lag]).abs(),torch.maximum(w[:,lag:],w[:,:-lag])))
    return torch.stack(values,axis=1)
@torch.inference_mode()
def run_batch(net,cell):
    f,digest,spec,wt=cell
    b,n=spec.shape[0],spec.shape[2]
    x=torch.from_numpy(spec).to(net.device)
    w=torch.from_numpy(wt).to(net.device)
    m=x.transpose(1,2).contiguous()
    mel=summarize(m-m.mean(2,keepdim=True),w)
    inp=torch.zeros((b,1,128,1000),dtype=torch.float32,device=net.device)
    inp[:,0,:,:n]=(x-net.mean)/net.std
    valid=torch.full((b,),n,dtype=torch.long,device=net.device) if n<1000 else None
    z,_=net.core.forward_encoder_inference(inp,encoder_layer_idx=5,valid_timebins=valid)
    z=z.reshape(b,4,1000,-1).permute(0,2,1,3)[:,:n].reshape(b,n,-1)
    neural=summarize(z,w)
    return dict(digest=digest,song=neural.cpu().numpy(),mel=mel.cpu().numpy())
def validate(net,f,res,i):
    with np.load(f) as data:y=data['audio'][i]
    old=encode(net,y)
    for dest,src in [('song','neural'),('mel','mel')]:
        x=res[dest][i].astype(float);y=old[src].astype(float)
        rel=np.linalg.norm(x-y)/max(1e-10,np.linalg.norm(y))
        assert rel<.001,(f,dest,rel)
        print('reference match',f.name,i,dest,'relative error',round(rel,8),flush=True)
def main():
    net=setup();print('device',net.device,REV,flush=True)
    started=time.time()
    def name(f):return ROOT/'outputs'/('s'+f.name)
    # Include each completed input once; later invocations skip saved results.
    queue=sorted([f for f in (ROOT/'audio').glob('*.npz') if not name(f).exists()],key=lambda f:(not f.stem.startswith('syn'),f.name))
    print('pending',len(queue),flush=True)
    if not queue:return
    first=True
    done=0
    with ThreadPoolExecutor(max_workers=3) as pool:
        for j in range(0,len(queue),20):
            bl=queue[j:j+20]
            for i,cell in enumerate(pool.map(cpu_batch,bl),j):
                f=cell[0]
                res=run_batch(net,cell)
                if first or f.name in ('0000.npz','0045.npz','0214.npz','0383.npz','0553.npz'):
                    validate(net,f,res,0);validate(net,f,res,-1);first=False
                assert np.isfinite(res['song']).all() and np.isfinite(res['mel']).all()
                path=name(f)
                temp=path.with_suffix('.part')
                with temp.open('wb') as fp:np.savez(fp,**res)
                temp.replace(path)
                done+=len(res['song'])
                if (i+1)%64==0 or i+1==len(queue):print(i+1,'files',done,'waveforms',round(time.time()-started,1),'seconds',flush=True)
if __name__=='__main__':main()
