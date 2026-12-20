"""Generate transformations independently of all support/query roles."""
from common import *
import sys
import numpy as np
from scipy.signal import stft,istft,resample_poly
from scipy.ndimage import gaussian_filter
from scipy.special import expit
sys.path.insert(0,str(T))
from aves import waveform
HOME=ROOT/'counterparts'
OUT=ROOT/'cache/counterparts'
RATE=16000
NAMES={**T4,'zebra':'zebra-4way'}
VIEW=['original','foreground','floor','lower','higher','room','focus_low','focus_high','focus_room']
def clips():
    return sorted({locate(p) for t in NAMES.values() for r in jread(D/(t+'.json')) for p in r['paths']})
def scale(y):
    v=y-y.mean()
    return v/(v.std()+1.e-8)
def separate(y):
    n=min(768,len(y))
    f,t,z=stft(y,RATE,nperseg=n,noverlap=n-128)
    a=np.abs(z)
    floor=np.quantile(a,.28,axis=1,keepdims=True)
    eps=max(a.max()*.00005,1.e-8)
    excess=20*np.log10((a+eps)/(floor+eps))
    contrast=gaussian_filter(excess,(.8,1.8))
    gain=(floor+a.max()*.002+eps)**(-.55)
    gain=gain*expit((f[:,None]-90)/22)
    mask=.018+.982*expit((contrast-6.)/1.25)
    w=np.random.default_rng(385027).normal(size=len(y))
    w=stft(w,RATE,nperseg=n,noverlap=n-128)[2]
    def recover(s):
        return scale(istft(s,RATE,nperseg=n,noverlap=n-128)[1][:len(y)])
    return recover(z*mask*gain),recover(w*floor)
def alter(y,step):
    rng=np.random.default_rng(184418+step)
    n=len(y)
    if step==0:voice=resample_poly(y,104,100)
    elif step==1:voice=resample_poly(y,97,100)
    else:voice=y
    voice=np.roll(np.resize(voice,n),round(n*[.18,-.23,.34][step]))
    x=voice.copy()
    for delay in rng.uniform(.006,.068,size=5):
        offset=int(RATE*delay)
        x[offset:]+=voice[:-offset]*rng.uniform(.11,.35)*(1 if rng.random()<.5 else -1)
    noise=rng.normal(size=n)
    colored=np.fft.irfft(np.fft.rfft(noise)/np.maximum(np.fft.rfftfreq(n,1/RATE),50.)**(.5+.15*step),n=n)
    return scale(x+scale(colored)*[.12,.28,.48][step])
def make(path):
    p,x=waveform(path)
    assert hashfile(p)==p.stem
    raw=scale(x.copy())
    focus,floor=separate(raw)
    output=np.stack([raw,focus,floor,*[alter(y,j) for y in [raw,focus] for j in range(3)]]).astype('f')*.08
    assert output.shape==(len(VIEW),len(raw)) and np.isfinite(output).all()
    return p.stem,output
def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    paths=clips()
    assert len(paths)==1577
    sig=HOME/'inputs.sha256'
    freeze(sig,[Path(__file__),HOME/'encoder.sha256',ROOT/'docs/counterparts.md',HOME/'extract.py',
           T/'aves.py',*[D/(k+'.json') for k in NAMES.values()]])
    print('files',len(paths),'views',len(VIEW),'total encodings per model',len(paths)*len(VIEW))
if __name__=='__main__':prepare()
