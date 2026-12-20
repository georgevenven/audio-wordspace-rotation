"""Generate deterministic audio edits after the sample table is frozen. No evaluation labels."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json,sys,os
import numpy as np
import librosa,soundfile as sf
from scipy import signal,ndimage
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
sys.path[:0]=[str(BASE/'beans_groups'),str(BASE/'beans_alignment/paired')]
from features import path_map
from measurements import describe,load,SR
EDIT=['original','reverse','faded_control','shuffle_50ms','flatten_level','pitch_up_20pct',
      'remove_below_1k','remove_1_to_2k','remove_2_to_4k','remove_above_4k']
COMPS=[(0,1),(2,3),(0,4),(0,5),(0,6),(0,7),(0,8),(0,9)]
def read(p):return json.loads(p.read_text())
def save(p,**data):
    tmp=p.with_suffix('.part')
    with tmp.open('wb') as f:np.savez(f,**data)
    tmp.replace(p)
def paths():return [r['path'] for r in read(ROOT/'manifest.json')]+read(ROOT/'reference.json')
def norm(y):
    return (y/max(abs(y).max(),1e-12)*.8).astype(np.float32)
def excerpt(y):
    # Trim below 50 ms precision so that shuffling is a true block permutation.
    n=SR//20
    y=y[:len(y)//n*n]
    assert len(y)>=SR and np.isfinite(y).all()
    start=0
    if len(y)>5*SR:
        v=signal.sosfilt(signal.butter(3,[155.,7600.],fs=SR,btype='bandpass',output='sos'),y)
        power=np.mean(v.reshape(-1,n)**2,axis=1)
        active=np.log1p(power/(np.percentile(power,15)+power.max()*1.e-5+1.e-16))
        start=int(np.argmax(np.convolve(active,np.ones(100),mode='valid'))*n)
        y=y[start:start+5*SR]
    return norm(y),start
def edits(y):
    assert len(y)%800==0
    chunks=y.reshape(-1,800).copy()
    # A sham branch has the same boundary fades and original order.
    w=np.sin(np.linspace(0,np.pi/2,32))**2
    chunks[:,:32]*=w
    chunks[:,-32:]*=w[::-1]
    seq=np.random.default_rng(70536+len(y)).permutation(len(chunks))
    energy=ndimage.uniform_filter1d(y.astype(float)**2,512,mode='reflect')
    level=y/np.sqrt(np.maximum(energy,0)+.003*energy.max()+1.e-16)
    up=librosa.effects.pitch_shift(y,sr=SR,n_steps=12*np.log2(1.2),n_fft=1024,hop_length=128)
    z=[y,y[::-1],chunks.ravel(),chunks[seq].ravel(),level,up]
    for kind,f in [('highpass',1000.),('bandstop',[1000.,2000.]),('bandstop',[2000.,4000.]),('lowpass',4000.)]:
        sos=signal.butter(6,f,btype=kind,fs=SR,output='sos')
        z.append(signal.sosfiltfilt(sos,y))
    v=np.stack([norm(a) for a in z])
    assert len(v)==len(EDIT) and np.isfinite(v).all()
    return v
def one(args):
    index,p,f=args
    out=ROOT/'audio'/f'{index:04}.npz'
    if out.is_file():
        with np.load(out) as z:
            assert str(z['path'])==p
            return str(z['digest'].item())
    assert sha256(f.read_bytes()).hexdigest()==f.stem
    raw=load(f);y,start=excerpt(raw)
    sig=sha256(y.tobytes()).hexdigest()
    if np.any(y):
        features=describe(y)
        audio=edits(y)
    else:
        features=[0]*8;audio=np.zeros((len(EDIT),len(y)),np.float32)
    save(out,path=p,raw_len=len(raw),start=start,digest=sig,audio=audio,direct=features,silent=not np.any(y))
    return sig
def main():
    files=path_map()
    items=paths()
    assert len(items)==len(set(items))==608
    jobs=[(i,p,files[p]) for i,p in enumerate(items)]
    seen=set()
    for i in range(min(1,len(jobs))):seen.add(one(jobs[i]))
    with ThreadPoolExecutor(max_workers=5) as pool:
        for n,x in enumerate(pool.map(one,jobs[1:]),2):
            assert x not in seen
            seen.add(x)
            if n%64==0 or n==len(items):print('audio',n,flush=True)
    print('distinct',len(seen))
if __name__=='__main__':main()
