"""Direct, visually interpretable spectrogram and envelope statistics."""
from pathlib import Path
import json,sys
import numpy as np
from scipy import signal,ndimage
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from anchors import load, SR

def describe(y):
    hop=128
    f,t,s=signal.stft(y,fs=SR,nperseg=512,noverlap=512-hop)
    keep=(f>=170)&(f<=7700)
    f=f[keep]
    p=np.abs(s[keep])**2
    # Emphasize peaks standing out from stationary background without whitening silence.
    noise=np.quantile(p,.20,axis=1,keepdims=True)
    residual=np.maximum(p-noise,0)
    score=residual / (noise + np.max(noise)*1e-4 + np.max(p)*1e-7 + 1e-16)**.45
    peak=score.argmax(axis=0)
    dom=f[peak]
    level=10*np.log10(ndimage.gaussian_filter1d(score.sum(axis=0),1.1)+1e-18)
    floor,high=np.percentile(level,[20,99.5])
    cutoff=max(high-19,min(high-5,(floor+high)/2))
    active=ndimage.binary_closing(level>=cutoff,np.ones(4))
    if not active.any():active=level>=level.max()-1
    edges=np.diff(np.r_[0,active.astype(int),0])
    starts,ends=np.where(edges==1)[0],np.where(edges==-1)[0]
    lengths=ends-starts
    # Share near the strongest bin. A pure tone approaches one.
    concentration=ndimage.uniform_filter1d(score,size=5,axis=0,mode='constant')*5
    tonality=concentration[peak,np.arange(len(t))]/np.maximum(1e-16,score.sum(0))
    lo,mid,hi=np.percentile(dom[active],[10,50,90])
    # Frequency change over 48 ms, rejecting discontinuous jumps.
    a,b=dom[:-6],dom[6:]
    delta=np.log2(b/a)
    valid=active[6:]&active[:-6]&(abs(delta)<.75)
    bend=np.clip(np.mean(delta[valid])*100 if valid.any() else 0,-50,50)
    return [round(v) for v in [lo,mid,hi,100*np.median(tonality[active]),bend,
                              100*active.mean(),len(starts),8*np.median(lengths)]]

def main():
    data=json.loads((ROOT/'manifest.json').read_text())
    cards={r['id']:describe(load(ROOT.parent/'cache'/Path(r['path']).name)) for r in data}
    (ROOT/'measurements.json').write_text(json.dumps(cards,indent=1)+'\n')
    print(np.percentile(list(cards.values()),[0,10,50,90,100],axis=0))
if __name__=='__main__':main()
