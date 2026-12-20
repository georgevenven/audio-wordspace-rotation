"""Blind acoustic evidence from fixed procedural references. No answer-key access."""
from pathlib import Path
import json
import sys
import os
import numpy as np
import soundfile as sf
import librosa
from scipy.signal import butter, sosfilt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/"beans_crow"))
from prepare import SongMAEBackend, MODEL, REV

SR = 16000
HZ = [230, 400, 700, 1200, 2000, 3300, 5400]
KINDS = ("steady tone", "rising whistle", "falling whistle", "wavy trill", "harmonic moan",
         "rough buzz", "raspy noise", "clicks", "pulsed trill", "short chirps", "varied notes")
def synth(kind, pitch, variant):
    # Two reference variants per family and band. The third is reserved for validation.
    rng = np.random.default_rng(7169 + 103*variant + 31*KINDS.index(kind) + HZ.index(pitch))
    t = np.arange(3*SR)/SR
    f = pitch * [0.97, 1.03, 1.09][variant]
    cycles = [1.45, 2.35, 1.85][variant]
    if kind in ("clicks", "short chirps", "varied notes"):
        cycles *= 3.1
    if kind == "pulsed trill":
        cycles *= 7.3
    u = (t - 0.1)*cycles
    p = u%1
    d = {"clicks":0.052, "short chirps":0.26, "steady tone":0.94,
         "varied notes":0.7,"pulsed trill":0.51}.get(kind, 0.68)
    a = np.clip(p/d, 0, 1)
    env = np.minimum(1, np.minimum(a, 1-a)*8)**1.5
    env *= np.minimum(1,np.minimum(t,3-t)*25)
    mult = np.ones_like(t)
    if kind in ("rising whistle","falling whistle"):
        mult = 2**((a-.5)*(.87 if kind=="rising whistle" else -.87))
    elif kind == "wavy trill":
        mult = 1+.15*np.sin(2*np.pi*(cycles*6)*t)
    elif kind == "harmonic moan":
        mult = 1+.09*np.sin(2*np.pi*a)
    elif kind == "varied notes":
        mult = rng.choice([.61,.79,1,1.18,1.31],32)[np.floor(u).astype(int)%32]*(1+.055*np.sin(2*np.pi*a))
    elif kind == "short chirps":
        mult = 1-.23*a
    phase = np.cumsum(2*np.pi*f*mult/SR)
    x = np.sin(phase)
    if kind in ("harmonic moan","rough buzz"):
        for k in range(2,8):
            if k*f*mult.max()<7600:
                x += k**(-.6)*np.sin(k*phase+rng.uniform(-1,1))
        if kind == "rough buzz":
            x *= 1+.92*np.sin(2*np.pi*min(116, f/5)*t)
    if kind in ("clicks","raspy noise","rough buzz"):
        noise = sosfilt(butter(3,[f*.47,min(7750,f*1.65)],fs=SR,btype="band",output="sos"),rng.normal(size=len(t)))
        noise /= np.std(noise)
        x = x*.5 + noise*.55 if kind=="rough buzz" else noise
    # Change noise colour and level. Every signal receives a quiet broadband floor.
    x = env*x/np.std(x)
    white = rng.normal(size=len(t))
    bg = sosfilt(butter(1,[5300,1700,3500][variant],fs=SR,output="sos"), white)
    x += [0.032,0.13,0.083][variant]*bg/np.std(bg)
    return (x/np.max(np.abs(x))).astype('float32')

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-9)

def load(path):
    with sf.SoundFile(path) as f:
        y=f.read(10*f.samplerate, dtype='float32',always_2d=True).mean(axis=1)
        if f.samplerate!=SR:
            y=librosa.resample(y,orig_sr=f.samplerate,target_sr=SR)
    assert 0<len(y)<=SR*10 and np.isfinite(y).all()
    return y

def summary(x, weights):
    # Measure dynamics at two scales without finding or labeling individual events.
    avg = np.average(x,axis=0,weights=weights)
    std = np.sqrt(np.average((x-avg)**2,axis=0,weights=weights))
    terms=[avg,std]
    for lag in (4,32):
        w = np.maximum(weights[lag:],weights[:-lag])
        terms.append(np.average(abs(x[lag:]-x[:-lag]),axis=0,weights=w))
    return np.stack(terms).astype('float32')

def encode(net,y):
    y=librosa.resample(y,orig_sr=SR,target_sr=32000)
    mel=librosa.feature.melspectrogram(y=y,sr=32000,n_fft=1024,hop_length=160,
            n_mels=128,fmin=20,fmax=16000,power=2.0)
    n = min(mel.shape[1],int(np.ceil(len(y)/160)))
    mel=mel[:,:n]
    spec=librosa.power_to_db(mel,ref=np.max,top_db=None).astype('float32')
    frames=np.concatenate([net.embed_spectrogram(spec[:,i:i+1000])[0] for i in range(0,n,1000)])
    # Active-frame emphasis is identical for the two encoders.
    power=mel.sum(0)
    db=10*np.log10(np.maximum(power,1e-12))
    lo,hi=np.percentile(db,[20,99])
    weights=.06+np.clip((db-lo)/max(hi-lo,3),0,1)**2
    bands=spec.T
    bands=bands-bands.mean(axis=1,keepdims=True)
    return {'neural':summary(frames,weights),'mel':summary(bands,weights)}

def similarity(bank, queries):
    # Each of the four descriptor blocks is centred using synthetic sounds alone.
    centre=bank.mean(axis=0)
    sims=np.einsum("qfd,afd->qaf",unit(queries-centre),unit(bank-centre))
    return sims @ np.array([.5,.24,.13,.13])

def main():
    data=json.loads((ROOT/'manifest.json').read_text())
    ref=Path.home()/'.cache/huggingface/hub/models--georgeven--songmae-base-32x1/refs/main'
    assert ref.read_text().strip()==REV
    net=SongMAEBackend(model_source=MODEL,layers=(5,))
    assert net.frames==1000
    print('model ready',net.device,flush=True)
    labs=[(k,f) for k in KINDS for f in HZ]
    all_features=[]
    for variant in range(3):
        for k,f in labs:
            all_features.append(encode(net,synth(k,f,variant)))
        print('synthetic set',variant,len(all_features),flush=True)
    for i,r in enumerate(data):
        all_features.append(encode(net,load(ROOT/'cache'/Path(r['path']).name)))
        if i%24==23: print('field',i+1,flush=True)
    arrays={k:np.stack([q[k] for q in all_features]) for k in ['neural','mel']}
    assert all(np.isfinite(a).all() for a in arrays.values())
    np.savez(ROOT/'vectors.npz',**arrays,ids=[r['id'] for r in data],kinds=KINDS,hz=HZ)
    print('feature matrices', {k:a.shape for k,a in arrays.items()})
if __name__=='__main__':
    main()
