"""Energy comparisons, synthetic-template responses and controls, with no access to target labels."""
from common import *
import math,time,sys
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import soundfile as sf
from scipy.fft import rfft,rfftfreq
from scipy.signal import resample_poly
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
import numpy as np
from path import track,edges
G=ROOT/'ridges'
CACHE=ROOT/'cache/ridges'
SYNTH=ROOT/'cache/ridge-audio'
F0=['f0-mean-heldout-taxa','f0-mean-seen-taxa']


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-9)


@lru_cache(maxsize=1)
def bank():
    check(G/'dictionary.sha256')
    with np.load(G/'dictionary.npz') as z:
        on=z['on'].astype('f');off=z['off'].astype('f')
        f=z['frequency']
    absolute=unit(unit(on).mean(1))
    response=unit((unit(on)-unit(off)).mean(1))
    def patches(x):return unit(x.reshape(len(x),x.shape[1],4,384))
    local=(patches(on)-patches(off)).mean(1)
    local=unit(local.reshape(len(on),-1))
    assert np.isfinite(local).all()
    return f,absolute,response,local


def comb(delta,hz):
    # Resolve strong overtones by looking for a regularly spaced series of narrow peaks.
    field=gaussian_filter1d(delta,.75,axis=1)
    prominence=np.maximum(field-gaussian_filter1d(field,5.,axis=1),0)
    nearby=maximum_filter1d(prominence,3,axis=1)
    def shift(k):
        q=int(np.rint(24*np.log2(k)))
        return np.pad(nearby[:,q:],((0,0),(0,q)))
    assert np.allclose(hz[24:],2*hz[:-24])
    result=prominence.copy()
    gated=prominence.copy()
    peak=prominence.max(axis=1,keepdims=True)
    support=np.clip((prominence/(peak+1.e-9)-.08)/.24,0,1)
    for k,weight in zip(range(2,7),[.86,.77,.6,.42,.32]):
        contrast=weight*(shift(k)-.48*shift(k-.5))
        result+=contrast
        gated+=support*contrast
    return result,gated


def latent(z):
    hz,absref,relref,patchref=bank()
    clip=unit(z.astype('f'))
    side=edges(len(clip))
    h=clip-clip[side].mean(0)
    local=unit(clip.reshape(len(z),4,384)).reshape(len(z),-1)
    local-=local[side].mean(0)
    short=len(z)<=180
    def identify(s,prior=True):
        return track(gaussian_filter1d(s,1.,axis=1),hz,short,center=prior)
    delta=h@relref.T
    comb_score,gated=comb(delta,hz)
    return dict(displacement=identify(delta),no_prior=identify(delta,False),
            harmonic=track(comb_score,hz,short),supported=track(gated,hz,short),
            absolute=identify(clip@absref.T),direction=identify(clip@relref.T),
            blocks=identify(local@patchref.T))


@lru_cache(maxsize=1)
def centers():
    import librosa
    return librosa.mel_frequencies(n_mels=130,fmin=20,fmax=16000)[1:-1]


def whiten(p,f):
    # Time flanks estimate the local noise spectrum. Cap amplification of empty bands.
    base=np.percentile(p[edges(len(p))],60,axis=0)
    floor=gaussian_filter1d(np.maximum(base,p.max()-65),1.7)
    s=p-.79*floor
    return s


def mel(x):
    p=x.T.astype(float)
    hz=centers()
    signal=whiten(p,hz)
    return track(signal,hz,len(p)<=180)


def spectrum(y,s):
    if s>48000:y=resample_poly(y,48000,s);s=48000
    duration=len(y)/s
    short=duration<=.9
    length=min(round((.011 if short else .038)*s),len(y))
    nfft=2**math.ceil(np.log2(length*2))
    hop=.0025 if short else max(.006,duration/500)
    grid=np.linspace(0,len(y)-length,max(5,int(duration/hop)),dtype=int)
    frames=np.lib.stride_tricks.sliding_window_view(y,length)[grid]
    taper=np.hanning(length).astype('f')
    vals=rfft((frames-frames.mean(1,keepdims=True))*taper,nfft,axis=1)
    hz=rfftfreq(nfft,1/s)
    include=(hz>=max(45,1.2*s/length))&(hz<min(.48*s,15000))
    hz=hz[include]
    magnitude=abs(vals[:,include])
    p=20*np.log10(np.maximum(magnitude,1.e-10))
    w=whiten(p,hz)
    return dict(fourier=track(w,hz,short),unwhitened=track(p,hz,short))


def measure(p):
    with np.load(CACHE/(p.stem+'.npz')) as z:
        reading=latent(z['z'])
        reading['decoder']=mel(z['decoder'])
        reading['mel']=mel(z['mel'])
    with sf.SoundFile(p) as f:
        y=f.read(f.samplerate*10,dtype='float32',always_2d=True).mean(1)
        reading.update(spectrum(y,f.samplerate))
    return p.stem,reading


def run(synthetic):
    for fn in ['dictionary','encoding']:check(G/(fn+'.sha256'))
    if synthetic:paths=sorted(SYNTH.glob('*.wav'))
    else:paths=sorted({locate(r['paths'][0]) for t in F0 for r in jread(D/(t+'.json'))})
    assert len(paths)==(384 if synthetic else 2656)
    hashes=jread(G/'encodings.json')
    assert all(hashfile(CACHE/(p.stem+'.npz'))==hashes[p.stem] for p in paths)
    bank();centers()
    start=time.time()
    measure(paths[0])
    output={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,(k,v) in enumerate(pool.map(measure,paths),1):
            output[k]=v
            if i%250==0 or i==len(paths):print(i,'/',len(paths),round(time.time()-start,1),'s',flush=True)
    if synthetic:
        key=jread(G/'synthetic.json')
        by={}
        for test in ['all','tone','slide','whistle','chord']:
            use=[k for k in key if test=='all' or key[k]['mode']==test]
            scores={}
            for name in output[use[0]]:
                p=np.array([output[k][name]['value'] for k in use])
                y=np.array([key[k]['answer'] for k in use])
                scores[name]=dict(mae=float(abs(p-y).mean()),median=float(np.median(abs(p-y))),close=float(np.mean(abs(p/y-1)<.08)))
            print(test,len(use),'within 8%',{k:round(v['close'],2) for k,v in scores.items()})
            by[test]=scores
        save(G/'synthetic-check.json',by)
        save(G/'synthetic-readings.json',output,True)
    else:
        save(G/'readings.json',output,True)
        freeze(G/'readings.sha256',[G/'readings.json',G/'synthetic-check.json',G/'synthetic-readings.json',G/'dictionary.sha256',
             G/'encoding.sha256',Path(__file__),G/'path.py',ROOT/'docs/ridges-estimator.md'])


if __name__=='__main__':run('synthetic' in sys.argv)
