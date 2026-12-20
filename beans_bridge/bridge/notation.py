"""Convert frozen SongMAE states into a short line of notes without species labels."""
from common import *
from more import CALLS
import sys,math,time
import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from concurrent.futures import ThreadPoolExecutor
import librosa
TASKS=CALLS+['t1-caption','t2-captioning','t1-description-mcq','t2-behavior','crow-description','zebra-description']
F0=librosa.mel_frequencies(n_mels=130,fmin=20,fmax=16000)[1:-1]
OK=(F0>=125)&(F0<=8200)
F=F0[OK]
def unit(z):return z/np.maximum(1.e-6,np.linalg.norm(z,axis=-1,keepdims=True))
def spans(mask):
    a=np.flatnonzero(mask)
    return [(int(x[0]),int(x[-1]+1)) for x in np.split(a,np.flatnonzero(np.diff(a)>5)+1) if len(x)>=3]
def describe(m,z):
    q=m[OK].astype('f')
    p=10**np.clip((q-q.max())*.1,-10,0)
    base=np.percentile(p,17,axis=1,keepdims=True)
    v=np.maximum(0.,p-base)
    mag=v.sum(0)
    env=gaussian_filter1d(10*np.log10(mag+1.e-8),1.25)
    lo,hi=np.percentile(env,[20,99.7])
    cut=max(lo+.40*(hi-lo),hi-22.)
    runs=spans(env>=cut) or [(0,len(env))]
    events=[(a,b) for a,b in runs if env[a:b].max()>=hi-17.]
    if not events:events=runs
    center=np.median(z,axis=0)
    latent=unit(np.array([z[a//5:max(a//5+1,(b+4)//5)].mean(0)-center for a,b in events]))
    # Represent similar note types with the same local letter. Never reuse across clips.
    chosen=[];types=[]
    for j,feature in enumerate(latent):
        if not chosen or (latent[chosen]@feature).max()<.55:chosen.append(j)
        types.append(chr(65+int(np.argmax(latent[chosen]@feature))%26))
    active=env>=cut
    if not active.any():active[:]=True
    series=F[v.argmax(0)]
    moment=maximum_filter1d(v,3,axis=0)
    concentration=(moment.argmax(0)+1).clip(1,len(F)-2)
    cols=np.arange(len(series))
    frac=sum(v[concentration+d,cols] for d in [-1,0,1])/(mag+1.e-9)
    purity=np.clip(frac,0,1)
    lengths=np.array([(b-a)*5 for a,b in events])
    starts=np.array([a for a,b in events])*.005
    gaps=np.diff(starts)
    gap_ms=int(np.median(gaps)*1000+.5) if len(gaps) else None
    consistency=float(np.median(abs(gaps-np.median(gaps)))/max(.01,np.median(gaps))) if len(gaps)>=3 else None
    keep=sorted(sorted(range(len(events)),key=lambda j:-env[events[j][0]:events[j][1]].max())[:10])
    phrases=[]
    changes=[]
    for j in keep:
        a,b=events[j]
        pch=series[a:b]
        thirds=[int(round(np.median(x)/50)*50) for x in np.array_split(pch,3) if len(x)]
        clarity=float(np.median(purity[a:b]))
        category='clear' if clarity>.8 else 'mixed' if clarity>.47 else 'diffuse'
        hz='→'.join(str(v) for v in thirds)
        phrases.append(f"{types[j]} {lengths[j]}ms {hz}Hz {category}")
        changes.append(abs(math.log(max(thirds)/min(thirds))))
    q10,median,q90=np.round(np.percentile(series[active],[10,50,90])/50).astype(int)*50
    ms=int(np.median(lengths))
    dur=round(len(env)*.005,3)
    activity=int(round(active.mean()*100))
    tonal=int(round((purity[active]>.7).mean()*100))
    summary=f'{dur:g} s, {len(events)} events, {activity}% occupied. Median duration {ms} ms. Main band {q10}–{q90} Hz, median peak {median} Hz. Strong narrow tone in {tonal}% of active frames.'
    if gap_ms is not None:
        summary+=f' Typical onset spacing {gap_ms} ms.'
    if consistency is not None:
        summary+=' Spacing is '+('regular.' if consistency<.17 else 'variable.')
    summary+=f' {len(chosen)} recurring or distinct timbres.'
    return dict(summary=summary,phrase=phrases,event_count=len(events),timbres=len(chosen),duration=dur,ms=ms,
        pitch=int(median),band=[int(q10),int(q90)],tonal=tonal,active=activity,spacing=gap_ms,regularity=consistency,
        movement=round(float(np.median(changes)),4))
def record(f):
    path=ROOT/'cache/general'/(f+'.npz')
    if not path.exists():
        with np.load(ROOT/'cache/crow-description'/(f+'.npz')) as d:
            z=d['z'].astype('f').reshape(len(d['z']),-1)
            idx=np.arange(0,len(z),5)
            z=np.add.reduceat(z,idx,axis=0)/np.diff(np.r_[idx,len(z)])[:,None]
            return f,describe(d['decoder'],z)
    with np.load(path) as d:return f,describe(d['decoder'],d['z'].astype('f'))
def main():
    files=sorted({Path(r['paths'][0]).stem for t in TASKS for r in jread(D/(t+'.json'))})
    cache=ROOT/'cache/notation'
    cache.mkdir(exist_ok=True)
    missing=[f for f in files if not (cache/(f+'.json')).exists()]
    tic=time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for j,(key,val) in enumerate(pool.map(record,missing),1):
            save(cache/(key+'.json'),val,True)
            if j%500==0:print(j,'/',len(missing),round(time.monotonic()-tic,1),'s',flush=True)
    save(ROOT/'results/notation.json',{f:jread(cache/(f+'.json')) for f in files},True)
    print('complete',len(files))
if __name__=='__main__':main()
