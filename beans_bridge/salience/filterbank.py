"""Real and counterfactual audio with phase-preserving suppression and steady-state controls."""
from common import *
import numpy as np,time,sys,soundfile as sf
from concurrent.futures import ThreadPoolExecutor
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter
from scipy.special import expit
FOCUS=ROOT/'salience'
DEST=ROOT/'cache/salience'
KIND=['original','focused','stationary']
RATE=32000
TYPES=['gibbon','dcase']
def paths(t):return sorted({locate(p) for r in jread(D/(T4[t]+'.json')) for p in r['paths']})
def maximum(y):
    return (y-y.mean())/(np.max(np.abs(y-y.mean()))+1.e-10)
def source(x,limited=False):
    # Compare short and long structure relative to the local stationary level.
    n=2048 if limited else 1024
    f,t,z=stft(x,RATE,nperseg=n,noverlap=n-256)
    mag=np.abs(z)
    ceiling=mag.max()
    low=np.quantile(mag,.30,axis=1)[:,None]
    eps=max(1.e-10,ceiling*1.e-5)
    ratio=20*np.log10((mag+eps)/(low+eps))
    clarity=gaussian_filter(ratio,(.9,1.7))
    smooth=gaussian_filter(ratio,(.8,4.))
    # Power-based view for fast events and a coherence view for slow sweeps.
    power=10*np.log10(gaussian_filter(10**(.1*ratio),(1.2,1.5))+1.e-9)
    support=np.maximum(clarity-6.,power-9.)
    support=np.maximum(support,smooth-5.2)
    tonal=expit((support-1.0)/1.65)
    mask=np.maximum(.002,tonal**2)
    region=expit((f-115)/32)*expit((13700-f)/500)
    if limited:region=expit((f-1050)/35)*expit((1900-f)/75)
    boost=(low+eps+ceiling*.0007)**-.68
    def reconstruct(sign):
        y=istft(sign,RATE,nperseg=n,noverlap=n-256)[1][:len(x)]
        assert len(y)==len(x) and np.isfinite(y).all()
        return maximum(y).astype('f')
    focused=reconstruct(z*mask*region[:,None]*boost)
    # Use a content-independent noise signal with the same low-quantile spectral envelope.
    white=np.random.default_rng(71931).standard_normal(len(x)).astype('f')
    noise=stft(white,RATE,nperseg=n,noverlap=n-256)[2]
    stationary=reconstruct(noise*low)
    return focused,stationary
def process(p):
    y,sr=sf.read(p,dtype='float32')
    assert y.ndim==1 and sr==RATE and len(y) in (2*RATE,4*RATE)
    target=DEST/(p.stem+'.npy')
    if target.exists():return
    waves=[maximum(y),*source(y)]
    if len(y)==4*RATE:waves.append(source(y,True)[0])
    z=np.stack(waves).astype('f')
    assert z.shape[1]==len(y) and np.isfinite(z).all()
    with target.with_suffix('.tmp').open('wb') as f:np.save(f,z)
    target.with_suffix('.tmp').replace(target)
def main():
    DEST.mkdir(exist_ok=True)
    clips=[p for t in TYPES for p in paths(t)]
    assert len(clips)==len(set(clips))==631
    start=time.time()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,_ in enumerate(pool.map(process,clips),1):
            if i%100==0 or i==len(clips):print(i,'/',len(clips),round(time.time()-start,1),'sec',flush=True)
    files={p.stem:hashfile(DEST/(p.stem+'.npy')) for p in clips}
    save(FOCUS/'waveforms.json',files,True)
    freeze(FOCUS/'waveforms.sha256',[Path(__file__),FOCUS/'waveforms.json',ROOT/'docs/salience.md',
        *[D/(T4[t]+'.json') for t in TYPES]])
if __name__=='__main__':main()

