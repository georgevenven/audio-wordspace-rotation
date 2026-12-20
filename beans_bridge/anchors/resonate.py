"""Read untouched SongMAE final states by similarity to a procedural vocabulary."""
from physical import A,unit
from common import *
import numpy as np,sys,time
from functools import lru_cache
from scipy.special import softmax
from scipy.ndimage import gaussian_filter1d

STATES=ROOT/'cache/pitch-layer'
F0=['f0-mean-heldout-taxa','f0-mean-seen-taxa']
SLOTS=5
def form_matrix(index,style,snr,on,off):
    # A prototype is the direction of the mean unit vector. No data fit or decoder.
    coords=style*288+np.searchsorted(np.unique(snr),snr)*96+index
    assert np.all(np.bincount(coords)>0)
    template=np.zeros((864,1536),'f')
    np.add.at(template,coords,unit(on))
    quiet=np.stack([unit(off[snr==s]).mean(0) for s in np.unique(snr)])
    return np.concatenate([unit(template),unit(quiet)]).astype('f')
@lru_cache(maxsize=1)
def probes():
    check(A/'vocabulary.sha256')
    with np.load(A/'vocabulary.npz') as d:
        return d['freq'],form_matrix(d['index'],d['style'],d['snr'],d['on'].astype('f'),d['off'].astype('f'))
def similarities(h,instrument):
    z=unit(h.reshape(len(h),-1).astype('f'))
    score=z@instrument.T
    a=score[:,:864].reshape(len(h),3,3,96)
    return a,score[:,864:].max(1)
def contours(h):
    freq,matrix=probes()
    a,noise=similarities(h,matrix)
    across=a.max(2)
    broad=across.max(1)
    pure=across[:,0]
    # Retain top candidates, up to the physiological ambiguity of competing harmonics.
    return dict(mixed=broad,pure=pure,harmonic=across[:,1],missing=across[:,2]),noise
def readout(a,noise,keep=False):
    freq=probes()[0]
    best=a.max(1)
    score=best-noise
    detail=best-np.median(a,axis=1)
    # Form foreground weights from contrast with noise and competing pitches.
    activity=score+.5*detail
    w=np.exp(np.clip(20*(activity-np.max(activity)),-5,0)).astype(float)
    w/=w.sum()
    # A discrete center plus neighborhood probabilities in a limited musical interval.
    regional=gaussian_filter1d(a,.7,axis=1)
    peak=regional.argmax(1)
    candidates=np.abs(np.arange(96)[None]-peak[:,None])<=3
    posterior=softmax(np.where(candidates,95*(a-best[:,None]),-np.inf),axis=1)
    p=posterior@freq
    c=np.argsort(p);mid=p[c[np.searchsorted(np.cumsum(w[c]),.5)]]
    good=(np.abs(np.log2(p/mid))<.8)
    mean=np.average(p,weights=w*good)
    result=dict(estimate=round(float(mean),3),untrimmed=round(float(p@w),3),median=round(float(mid),3))
    if keep:
        # Five equal-mass intervals. Use the overlap of each frame with each interval.
        u=np.cumsum(w)
        bins=np.linspace(0,1,SLOTS+1)
        mass=np.maximum(0,np.minimum(bins[1:,None],u[None])-np.maximum(bins[:-1,None],(u-w)[None]))
        readings=SLOTS*mass@posterior
        assert np.allclose(readings.sum(1),1,atol=2e-5) and np.isfinite(readings).all()
        result['slots']=np.round(readings,7).tolist()
        result['strength']=float(activity@w)
    return result
def read_file(path):
    h=np.load(STATES/(path+'.npy'))
    a,noise=contours(h)
    return {k:readout(v,noise,k in ['mixed','pure']) for k,v in a.items()}
def synthetic():
    # Leave out one repetition of each pitch, level and timbre. This checks the scale independently of BEANS labels.
    check(A/'vocabulary.sha256')
    with np.load(A/'vocabulary.npz') as d:
        index,style,snr,on,off=d['index'],d['style'],d['snr'],d['on'].astype('f'),d['off'].astype('f')
    test=np.arange(len(on))%768<96
    m=form_matrix(*[x[~test] for x in (index,style,snr,on,off)])
    a,quiet=similarities(on[test],m)
    v=a.max((1,2));q=v.argmax(1)
    diff=np.abs(q-index[test])
    values={}
    for num in range(3):
        pick=style[test]==num
        values[['pure','harmonic','missing'][num]]=dict(n=int(pick.sum()),within_tone=float(np.mean(diff[pick]<=2)),
          within_octave=float(np.mean(diff[pick]<12)),positive=float(np.mean(v[pick].max(1)>quiet[pick])))
    print('own-tone check',values)
    save(A/'selftest.json',values)
def main():
    check(A/'triads.sha256')
    data=jread(A/'triads.json')
    paths=[p for t in F0 for p in data[t]['representative']]
    now=time.time()
    readings={}
    for i,f in enumerate(paths,1):
        readings[f]=read_file(f)
        if i%250==0 or i==len(paths):print(i,'/',len(paths),round(time.time()-now,1),'seconds',flush=True)
    assert len(readings)==len(paths)==2656
    output=A/'readings.json'
    if output.exists():assert jread(output)==readings
    else:save(output,readings,True)
    freeze(A/'readings.sha256',[output,A/'triads.sha256',A/'vocabulary.sha256',Path(__file__),A/'physical.py'])
    for t in F0:
        p=np.array([readings[k]['mixed']['estimate'] for k in data[t]['representative']])
        print(t,'Hz from blind method',np.quantile(p,[0,.05,.25,.50,.75,.95,1]).round(1))
if __name__=='__main__':
    synthetic()
    main()

