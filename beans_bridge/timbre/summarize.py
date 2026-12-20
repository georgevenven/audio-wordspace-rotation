"""Compress the dynamics of one frozen encoder output at a time. No episode or target is supplied."""
from common import *
import numpy as np
import time
F=ROOT/'timbre'
L=ROOT/'counterparts'
SERIES={k:T4[k] for k in ('crow','otter','unseen')}
SERIES['zebra']='zebra-4way'
VIEWS=['mean','active','spread','change']
WEIGHTS=[.35,.4,.15,.10]
MODELS=['song','aves','bird','dasheng','perch','eat']
DIMS=[1536,768,1024,768,1536,768]
LAYERS=[1,3,3,1,1,2]
CONTROL='envelope'


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-10)


def grid(n):
    return (np.arange(n)+.5)/n


def stats(x,envelope,global_mean=None):
    # Unit vectors in each measurement family, separately for each network layer.
    if x.ndim==2:x=x[None]
    x=x.astype(float)
    frames=x.shape[1]
    a=np.interp(grid(frames),grid(len(envelope)),envelope)
    w=.05+a**2
    w/=w.sum()
    fg=w@x
    spread=np.sqrt(w@np.square(x-fg[:,None]))
    if frames==1:
        spread[:]=0
        change=np.zeros_like(fg)
    else:
        change=np.mean(np.abs(np.diff(x,axis=1)),axis=1)
    mean=x.mean(1) if global_mean is None else global_mean[None]
    return unit(np.stack([mean,fg,spread,change],axis=1)).astype('f')


def clip_features(key,aux,hashes):
    def read(d):return np.load(ROOT/'cache'/d/(key+'.npz'))
    with read('t4song') as z:
        lev=z['level'].astype(float)
        low,high=np.quantile(lev,[.20,.99])
        envelope=np.clip((lev-low)/max(high-low,1.e-6),0.,1.)
        out=[stats(z['z'],envelope)]
    for name in ['aves-base-all','birdaves-biox-large','t4dash']:
        with read(name) as z:
            out.append(stats(z['z'],envelope))
            n=int(z['n'])
    with read('t4') as z:
        assert 'l' not in z
        mean=z['e'].astype(float).mean(0)
        cells=z['z'].astype(float).mean(2).reshape(-1,len(mean))
        ticks=(z['offsets'][:,None]+5000+np.arange(16)*10000).ravel()
        index=np.argsort(ticks)
        keep=index[ticks[index]<=max(5000,int(z['samples']))]
        out.append(stats(cells[keep],envelope,mean))
    p=aux/(key+'.npy')
    assert hashfile(p)==hashes[key]
    out.append(stats(np.load(p,mmap_mode='r')[0],envelope))
    assert all(v.shape==(l,4,d) and np.isfinite(v).all() for v,l,d in zip(out,LAYERS,DIMS,strict=True))
    duration=n/16000.
    # Same energy information with no spectra or hidden states. One continuous log-duration trace.
    shape=np.interp(grid(64),grid(len(envelope)),envelope)
    profile=np.exp(-.5*((np.linspace(-4,2.5,64)-np.log(duration))/.35)**2)
    return out,unit(np.r_[unit(shape),unit(profile)]).astype('f'),n


def main():
    for p in [L/'inputs.sha256',L/'EAT.sha256',ROOT/'induction/codes.sha256']:check(p)
    paths=sorted({Path(p).stem for t in SERIES.values() for r in jread(D/(t+'.json')) for p in r['paths']})
    assert len(paths)==946
    aux=ROOT/'cache/counterparts'/hashfile(L/'inputs.sha256')[:16]/'EAT'
    hashes=jread(L/'EAT.json')
    result=[];start=time.time()
    for i,h in enumerate(paths,1):
        result.append(clip_features(h,aux,hashes))
        if i%200==0 or i==len(paths):print(i,'/',len(paths),round(time.time()-start,1),'s')
    features,control,samples=zip(*result)
    arrays={name:np.stack(v) for name,v in zip(MODELS,zip(*features),strict=True)}
    arrays.update(envelope=np.stack(control),samples=np.array(samples),sources=np.array(paths))
    target=F/'views.npz'
    if target.exists():
        with np.load(target) as data:
            for k,v in arrays.items():np.testing.assert_array_equal(v,data[k])
    else:np.savez(target,**arrays)
    print('arrays',[(k,v.shape) for k,v in arrays.items()])
    freeze(F/'views.sha256',[Path(__file__),target,ROOT/'docs/timbre.md',ROOT/'induction/codes.sha256',
            L/'EAT.sha256',L/'inputs.sha256'])


if __name__=='__main__':main()
