"""Read time-frequency evidence from the mel and anonymous SongMAE tone paths."""
from sonic import bank,SIG,SONIC
from collect import A,SUBSET
from encode import signal_id
from common import *
import numpy as np
from scipy.ndimage import maximum_filter1d,uniform_filter1d,gaussian_filter1d
from functools import lru_cache
import time

TRACE=SONIC.parent/'events'
SIGN=H(SIG+hashfile(Path(__file__)))
GRID=bank()[0]


def around(v,index,frac=.6):
    ok=v>=frac*v[index]
    lo=hi=index
    while lo>0 and ok[lo-1]:
        lo-=1
    while hi+1<len(v) and ok[hi+1]:
        hi+=1
    return (hi+1-lo)*.025


def underwater(x,mel):
    assert x.shape[0]==400
    d=x-np.median(x,axis=0,keepdims=True)
    d-=np.median(d,axis=1,keepdims=True)
    # Local sustained tonal change with a separate check for brief events.
    short=uniform_filter1d(d,14,axis=0,mode='constant')
    long=uniform_filter1d(d,46,axis=0,mode='constant')
    field=(.4*short+.6*long)
    local=field-gaussian_filter1d(field,4,axis=1)
    curve=field+.33*local
    ranked=curve.copy()
    events=[]
    for _ in range(12):
        j,i=np.unravel_index(ranked.argmax(),ranked.shape)
        assert ranked[j,i]>-99
        val=curve[j,i]
        seconds=around(curve[:,i],j)
        start,stop=max(0,j-15),min(len(x),j+16)
        idx=np.arange(max(0,i-2),min(len(GRID),i+3))
        local_best=GRID[idx][curve[start:stop][:,idx].argmax(1)]
        a,b,c=[int(round(np.median(a))) for a in np.array_split(local_best,3)]
        events.append([int(round(GRID[i])),round(j*.025,3),round(seconds,3),round(float(val),5),[a,b,c]])
        ranked[:,max(0,i-1):i+2]=-100.
    return events


def insects(x,mel):
    if mel:x=x+27
    # Preserve slowly moving tones in clips with substantial sustained activity.
    z=x-np.median(x,axis=1,keepdims=True)
    a=.5*x+.5*z
    lo=np.flatnonzero((GRID>=245)&(GRID<=1000))
    h2=np.argmin(abs(2*GRID[lo,None]-GRID[None,:]),axis=1)
    h3=np.argmin(abs(3*GRID[lo,None]-GRID[None,:]),axis=1)
    blurred=maximum_filter1d(a,3,axis=1)
    response=a[:,lo]+.42*np.maximum(blurred[:,h2],0)+.19*np.maximum(blurred[:,h3],0)
    track=uniform_filter1d(response,min(9,len(response)),axis=0)
    scores=track.copy()
    candidates=[]
    for _ in range(5):
        j,i=np.unravel_index(scores.argmax(),scores.shape)
        assert scores[j,i]>-99
        start,stop=max(0,j-4),min(j+5,len(a))
        pitch=GRID[lo[i]]
        profile=np.stack([a[:,lo[i]],blurred[:,h2[i]],blurred[:,h3[i]]])
        candidates.append([int(round(pitch)),round(j*.025,3),round(around(track[:,i],j),3),
              round(float(scores[j,i]),5),*[round(float(y),5) for y in profile[:,start:stop].mean(1)]])
        scores[:,abs(GRID[lo]-pitch)<max(35,pitch*.09)]=-100.
    return candidates


def process():
    TRACE.mkdir(exist_ok=True)
    start=time.monotonic()
    for path in sorted(SONIC.glob('part-*.json'),reverse=True):
        part=int(path.stem.split('-')[1])
        audit=jread(path)
        assert audit['signature']==SIG and hashfile(path.with_suffix('.npz'))==audit['digest']
        target=TRACE/path.name
        if target.exists():
            out=jread(target)
            assert out['sig']==SIGN and out['source']==audit['digest']
            continue
        meta=jread(SUBSET/str(part)/'view.json')
        assert meta['waveforms']==audit['waveforms']
        task={signal_id(r):r['task'] for r in meta['rows'] if r['task'] in ('hiceas','humbugdb')}
        result={}
        with np.load(path.with_suffix('.npz'),allow_pickle=False) as f:
            assert list(task)==audit['keys']==f.files
            for k,t in task.items():
                pair=f[k].astype('f')
                fn=insects if t=='humbugdb' else underwater
                result[k]=dict(latent=fn(pair[0],False),mel=fn(pair[1],True))
        save(target,dict(sig=SIGN,source=audit['digest'],items=result),True)
        print(part,len(result),round(time.monotonic()-start,1),'s')


if __name__=='__main__':
    process()
