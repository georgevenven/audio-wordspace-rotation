"""A graded similarity scale shared by encoders and episode types. No text or keyed answers."""
from common import *
import numpy as np
import sys,time,functools
from scipy.signal import stft,resample_poly
from scipy.ndimage import gaussian_filter1d
from itertools import combinations
import soundfile as sf

EXTRA=ROOT/'sequence'
TASKS={**T4,'zebra':'zebra-4way'}
DETECT={'gibbon':3,'dcase':4}
MODELS=['SongMAE','AVES','BirdAVES','Dasheng','Perch']
def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-8)
def grid(n):
    return (np.arange(n)+.5)/n
def activation(x):
    x=np.asarray(x)
    floor,peak=np.percentile(x,[20,99])
    m=np.clip((x-floor)/max(peak-floor,1.e-5),0,1)
    return m
def activity(path):
    with sf.SoundFile(locate(path)) as w:
        a=w.read(10*w.samplerate,dtype='float32',always_2d=True).mean(1)
        if w.samplerate!=16000:a=resample_poly(a,16000,w.samplerate)
    m=abs(stft(a,16000,nperseg=640,noverlap=480)[2][4:])
    # Reject a persistent noise floor. Compare the strongest few local spectral changes.
    x=20*np.log10(m+m.max()*1.e-5+1.e-12)
    delta=x-np.percentile(x,30,axis=1,keepdims=True)
    energy=np.maximum(delta-6,0)**2
    a=np.partition(energy,-10,axis=0)[-10:].mean(0)**.5
    return activation(gaussian_filter1d(a,1.5))
def cache(key,kind):
    return np.load(ROOT/'cache'/kind/key)
def parts(path):
    key=Path(path).stem+'.npz'
    with cache(key,'t4song') as d:
        levels=activation(d['level'])
        x=[d['z'][None].astype('f')]
    contrast=activity(path)
    for k in ('aves-base-all','birdaves-biox-large','t4dash'):
        with cache(key,k) as d:
            y=d['z'].astype('f')
            if y.ndim==2:y=y[None]
            x.append(y)
    with cache(key,'t4') as d:
        assert 'l' not in d
        mean=d['e'].astype('f').mean(0)
        cells=d['z'].astype('f').mean(2).reshape(-1,len(mean))
        times=(d['offsets'][:,None]+5000+np.arange(16)*10000).ravel()
        ix=np.argsort(times);ix=ix[times[ix]<=max(5000,int(d['samples']))]
        x.append(cells[ix][None])
    return [features(layer,levels,contrast,mean if i==len(x)-1 else None) for i,layer in enumerate(x)]

def features(layer,levels,contrast,mean):
    l,n,dim=layer.shape
    t=grid(n)
    envelope=np.interp(t,grid(len(levels)),levels)
    detail=np.interp(t,grid(len(contrast)),contrast)
    w=.04+.5*envelope**2+.5*detail**2
    quiet=.02+(.5*(2-envelope-detail))**3
    w=(w/w.sum()).astype('f')
    quiet=(quiet/quiet.sum()).astype('f')
    center=layer.mean(1) if mean is None else mean[None]
    fg=(w@layer)
    floor=(quiet@layer)
    std=np.sqrt(np.maximum(w@np.square(layer-fg[:,None]),0))
    stats=norm(np.stack([center,fg,std,fg-floor,floor],axis=1))
    # Keep frames with high activity. Retain meaningful time structure on small excerpts.
    ids=np.flatnonzero(w>=np.quantile(w,.45))
    if len(ids)>64:ids=ids[np.floor(grid(64)*len(ids)).astype(int)]
    return stats,norm(layer[:,ids]),w[ids]/w[ids].sum()
def distances(a,b):
    u,x,w=a;v,y,h=b
    global_d=1-np.sum(u*v,axis=-1)
    sim=x@y.transpose(0,2,1)
    local_d=1-.5*(sim.max(2)@w+sim.max(1)@h)
    d=np.column_stack([global_d,local_d])
    # A constant recording has no residual direction. Ignore the associated zero-vector angle.
    valid=np.isfinite(d)
    assert valid.all()
    return np.log(np.clip(d,.0003,2.)).mean(0)

def compare_set(items,n,detect):
    r=len(items)-1
    assert r in ([n,n+1] if detect else [n])
    a=np.zeros((r+1,r+1,5,6))
    for i,j in combinations(range(r+1),2):
        a[i,j]=a[j,i]=[distances(x,y) for x,y in zip(items[i],items[j],strict=True)]
    # The references supply an unrelated-sound scale. The query supplies a relative ranking.
    other=a[:r,:r][~np.eye(r,dtype=bool)].reshape(r,r-1,5,6)
    med=np.median(other,axis=(0,1))
    ref_offset=.35*(np.median(other,axis=1)-med)
    scale=np.maximum(np.std(other,axis=(0,1)),.07)
    gap=med+ref_offset-a[-1,:r]
    absolute=gap/scale
    relative=(gap-gap.mean(0))/(.50*scale+.50*np.maximum(.05,gap.std(0)))
    if detect:
        raw=.64*absolute+.36*relative
        if r>n:
            # When a true ambient reference is provided, softly suppress worse matches.
            raw-=.35*np.maximum(0,raw[-1]-raw)
    else:
        raw=relative
    # Adjacent AVES layers are part of a single view.
    raw=np.clip(raw[:n],-3.,4.)
    global_,focus,std,contrast,quiet,local=np.moveaxis(raw,-1,0)
    summary=.25*global_+.25*focus+.12*std+.13*contrast+.25*local
    return dict(scale=summary.round(7).tolist(),quiet=quiet.round(7).tolist(),
        global_only=global_.round(7).tolist(),foreground=((focus+local)*.5).round(7).tolist(),
        detail=raw.round(6).tolist())
def features_for(t):
    task=TASKS[t];start=time.time();rows=jread(D/(task+'.json'))
    assert len(rows)==(40 if t=='zebra' else 200)
    data=functools.lru_cache(maxsize=None)(parts)
    scores={}
    for i,r in enumerate(rows,1):
        clips=[data(p) for p in r['paths']]
        scores[r['id']]=compare_set(clips,DETECT.get(t,4),t in DETECT)
        if i%100==0:print(t,i,data.cache_info(),round(time.time()-start,2),'s',flush=True)
    p=EXTRA/(t+'-distances.json')
    if p.exists():assert jread(p)==scores
    else:save(p,scores,True)
    x=np.array([v['scale'] for v in scores.values()])
    print(t,'range of average and max support',np.round(np.quantile(x.mean(-1),[0,.25,.50,.75,1]),2),
        np.round(np.quantile(x.mean(-1).max(1),[0,.25,.50,.75,1]),2),flush=True)
    data.cache_clear()
if __name__=='__main__':
    for task in sys.argv[1:] or TASKS:features_for(task)

