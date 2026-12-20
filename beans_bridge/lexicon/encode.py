"""The only input from the feature archive is two anonymous time series.
No audio-text model output, labels, filenames or role metadata are loaded.
"""
from common import *
import numpy as np
from scipy.special import softmax
EXP=ROOT/'lexicon'
VIEWS=('songmae','dasheng')
def unit(z):
    return z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1.e-7)
def prob(d):
    # Subtract a support-specific offset for sounds similar to everything.
    r=np.log(np.maximum(d,1e-6))
    h=r[:4][~np.eye(4,dtype=bool)].reshape(4,3)
    value=-r[4:]+.33*h.mean(1)
    spread=np.maximum(.035,.5*h.std()+.23*value.std(1,keepdims=True))
    return softmax(value/spread,axis=1)
def profile(x):
    mean=unit(x.mean(1))
    spread=unit(x.std(1))
    frames=unit(x)
    scores=[prob(1-y@y[:4].T) for y in (mean,spread)]
    # Symmetric average of each frame's nearest-neighbor distance.
    sim=(frames.reshape(-1,x.shape[-1])@frames[:4].reshape(-1,x.shape[-1]).T).reshape(11,50,4,50)
    local=.5*(sim.max(1).mean(-1)+sim.max(-1).mean(1))
    scores.append(prob(1-local))
    return np.mean(scores,axis=0)
def combined(r):
    # Average evidence in log space, with a small floor on each acoustic view.
    return softmax(np.mean([np.log(np.array(r[k])+.003) for k in VIEWS],axis=0),axis=1)
def main():
    cases=jread(EXP/'cases.json')
    archive=BASE/'esc/feats.npz'
    assert hashfile(archive)==jread(EXP/'origin.json')['archive_sha']
    result={k:{} for k in cases}
    with np.load(archive,allow_pickle=False) as f:
        for key in VIEWS:
            bank=f[key]
            for k,r in cases.items():
                x=bank[r['support']+r['query']].astype('f')
                assert x.shape[:2]==(11,50)
                p=profile(x)
                assert p.shape==(7,4) and np.isfinite(p).all()
                result[k][key]=np.round(p,8).tolist()
    for v in result.values():v['soft']=combined(v).round(8).tolist()
    save(EXP/'evidence.json',result,True)
    for k in ['soft',*VIEWS]:
        print(k,'mean peak probability',np.mean([np.max(v[k],axis=1) for v in result.values()]).round(3))
if __name__=='__main__':main()
