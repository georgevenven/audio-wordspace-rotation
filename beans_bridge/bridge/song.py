"""Reproduce the public model's 5 ms latent sequence and its built-in decoder."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
import numpy as np, torch, soundfile as sf
import librosa
from songmae_lab.model import SongMAEBackend
from scipy.ndimage import gaussian_filter1d
def setup():
    loc=Path.home()/'.cache/huggingface/hub/models--georgeven--songmae-base-32x1/snapshots'/MODEL_REV
    torch.set_num_threads(2)
    net=SongMAEBackend(model_source=str(loc),layers=(5,))
    assert net.frames==1000 and net.feature_dim==1536 and net.config.audio_sr==32000
    assert not net.core.training
    return net
def spec(y,sr):
    if sr!=32000:y=librosa.resample(y,orig_sr=sr,target_sr=32000,axis=-1)
    p=librosa.feature.melspectrogram(y=y,sr=32000,n_fft=1024,hop_length=160,n_mels=128,fmin=20,fmax=16000,power=2.)
    return (10*np.log10(np.maximum(p,1.e-10)/np.maximum(p.max(axis=(-2,-1),keepdims=True),1.e-10))).astype(np.float32)
def load(p,cap=10):
    with sf.SoundFile(p) as f:return f.read(round(cap*f.samplerate),dtype='float32',always_2d=True).mean(axis=1),f.samplerate
@torch.inference_mode()
def embed(net,spectra,decoder=True,layer=5):
    b,_,n=spectra.shape
    x=torch.zeros((b,1,128,1000),device=net.device,dtype=torch.float32)
    x[:,0,:,:n]=(torch.as_tensor(spectra,device=net.device,dtype=torch.float32)-net.mean)/net.std
    valid=torch.full((b,),n,dtype=torch.long,device=net.device) if n<1000 else None
    core=net.core
    z,_=core.forward_encoder_inference(x,encoder_layer_idx=layer,valid_timebins=valid)
    y=z.reshape(b,4,1000,384)[:,:,:n].permute(0,2,1,3).contiguous()
    if not decoder:return y.cpu().numpy()
    assert layer==5
    # The only model-dependent input to this readout is final-layer z. No waveform or skip connections.
    d=core.encoder_to_decoder(z)+core.encoder_to_decoder(core._pos_enc(4,1000).flatten(2).transpose(1,2))
    valid_tokens=core.valid_token_mask(valid,4,1000,d.device)
    d=core.decoder(d,src_key_padding_mask=None if valid_tokens is None else ~valid_tokens)
    d=d.transpose(1,2).reshape(b,-1,4,1000)
    recon=core.decoder_deconv(core.decoder_patch_conv(d))[:,0,:,:n]*net.std+net.mean
    return y.cpu().numpy(),recon.cpu().numpy()

def recordings(task):
    rows=questions([task])[task];store=D/(task+'.json')
    if not store.exists():save(store,rows,True)
    assert jread(store)==rows
    for r in rows:
        p=locate(r['paths'][0])
        assert hashfile(p)==p.stem
        yield p
def extract(net,task):
    out=ROOT/'cache'/task;out.mkdir(exist_ok=True)
    paths=list(dict.fromkeys(recordings(task)))
    paths=[p for p in paths if not (out/(p.stem+'.npz')).exists()]
    for start in range(0,len(paths),6):
        ps=paths[start:start+6]
        y,s=zip(*[load(p) for p in ps])
        assert set(s)=={16000}
        x=spec(np.stack(y),16000)
        z,recon=embed(net,x)
        if not start:
            official=net.embed_waveform(y[0],16000)[0]
            rel=np.linalg.norm(official-z[0].reshape(len(official),1536))/np.linalg.norm(official)
            print('public v batch encoder relative difference',rel,flush=True)
            assert rel<.0005
        for p,h,m,a in zip(ps,z,x,recon):
            dest=out/(p.stem+'.npz')
            assert np.isfinite(h).all() and np.isfinite(a).all()
            with dest.with_suffix('.tmp').open('wb') as f:
                np.savez(f,z=h.astype('f2'),mel=m.astype('f4'),decoder=a.astype('f4'))
            dest.with_suffix('.tmp').replace(dest)
        if not start%30 or start+6>=len(paths):print(task,start+len(ps),'/',len(paths),flush=True)
if __name__=='__main__':
    net=setup()
    print('SongMAE',MODEL_REV,net.device)
    extract(net,'crow-description')
