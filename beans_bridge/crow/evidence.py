"""Turn a sequence into a compact, question-independent acoustic description.
The same instrument is applied to input mel, unmasked decoder, and latent-only renderings.
The direct latent trace uses a different readout and does not access any of these arrays.
"""
from common import *
import numpy as np, math
from scipy.ndimage import gaussian_filter1d as smooth, maximum_filter1d, minimum_filter1d
from scipy.signal import find_peaks
import librosa
FREQ=librosa.mel_frequencies(n_mels=130,fmin=20,fmax=16000)[1:-1]
GOOD=(FREQ>125)&(FREQ<7600)
F=FREQ[GOOD]
WIDTH=np.gradient(F)
CAND=np.geomspace(145,1700,96)
# Score stacks against the nearest integer harmonic. Lower density tolerance at low frequency.
K=np.rint(F[:,None]/CAND).astype(int)
DELTA=np.abs(F[:,None]-CAND*K)
MATCH=(K>=1)*(K<=10)*np.exp(-.5*(DELTA/np.maximum(23,WIDTH[:,None]*.76))**2)
PEN=np.minimum(1,2.0*WIDTH[:,None]/CAND)
PROFILE=MATCH*(1.05-.52*PEN)*(1+.13*(K==1))
def db(p):return 10*np.log10(np.maximum(1.e-13,p))
def power(x):return 10**np.clip(x/10,-12,4)
def ir(x,step=1):return int(round(float(x)/step)*step)
def spans(mask,gap=7):
    t=np.flatnonzero(mask)
    if not len(t):return []
    return [(int(a[0]),int(a[-1])+1) for a in np.split(t,np.flatnonzero(np.diff(t)>gap+1)+1)]
def wquant(x,w,qs):
    x=np.asarray(x)
    if np.sum(w)<1.e-9:return np.full(len(qs),np.median(x))
    z=np.argsort(x);u=np.cumsum(w[z]);return np.interp(np.asarray(qs)*u[-1],u-.5*w[z],x[z])
def event(e,centre=True):
    # Locate the strongest sustained sound near the middle, allowing neighboring repetitions.
    lo=np.percentile(e,18);hi=np.percentile(e,99.65)
    t=np.arange(len(e));mid=len(e)/2
    range_db=max(hi-lo,1.e-3)
    cut=max(lo+.36*range_db,hi-min(22.,max(10.,.48*range_db)))
    mask=e>=cut
    candidates=spans(mask)
    if not candidates:candidates=[(0,len(e))]
    def score(ab):
        a,b=ab;peak=e[a:b].max()
        dist=max(0,mid-b,a-mid)/200
        return peak+min(3,(b-a)*.18)-min(2,max(0,(b-a)-200)*.01)-(17*dist if centre else 0)
    a,b=max(candidates,key=score)
    # Trim low-energy tails and join a closely adjacent accented note.
    local=max(lo+4,e[a:b].max()-min(20,.65*range_db))
    parts=spans(e>local,8)
    if parts:
        near=[(c,d) for c,d in parts if d>a and c<b]
        if near:
            a,b=max(near,key=score)
            for c,d in parts:
                if 0<a-d<17 and (d-c<32 or b-a<32) and e[c:d].max()>e[a:b].max()-13:a=c
                if 0<c-b<17 and (d-c<32 or b-a<32) and e[c:d].max()>e[a:b].max()-13:b=d
    if b-a<4:a=max(0,a-2);b=min(len(e),b+2)
    extra=[(c,d) for c,d in candidates if (d<a-4 or c>b+4) and e[c:d].max()>=e[a:b].max()-10 and d-c>=3]
    return a,b,extra,float(range_db)
def modulation(e):
    if len(e)<6:return 0,0,0
    u=e-smooth(e,5)
    depth=np.percentile(u,90)-np.percentile(u,10)
    pp,_=find_peaks(e,prominence=3.5,distance=3)
    n=len(e)
    if n<16:return ir(depth),0,len(pp)
    freq=np.fft.rfftfreq(512,.005)
    r=abs(np.fft.rfft((e-smooth(e,6))*np.hanning(n),512))
    sel=(freq>max(7,410/n))&(freq<58)
    rate=freq[sel][r[sel].argmax()]
    if r[sel].max()<np.median(r[sel])*2.3 or depth<3:rate=0
    return ir(depth),ir(rate),len(pp)
def frames(q):
    # Power envelope, resolved peaks, pitch by harmonic sieve, and relative bandwidth.
    sharp=q-smooth(q,2.2,axis=0)
    peaks=(q>=maximum_filter1d(q,3,axis=0)-1.e-4)&(sharp>1.35)&(q>=q.max(0)-23)
    weights=peaks*np.sqrt(power(q-q.max(0)))*np.clip(sharp/5,.12,1.)
    weights=weights/(weights.sum(axis=0,keepdims=True)+1.e-8)
    odds=PROFILE.T@weights
    ids=odds.argmax(axis=0);pitch=CAND[ids]
    strength=(MATCH.T@weights).max(axis=0)
    # A lone peak cannot resolve a fundamental. Report it as a spectral peak only.
    power_frac=(MATCH[:,ids]*weights).sum(0)
    local=(MATCH[:,ids]>.52)&peaks
    nonfund=(local & (K[:,ids]>1)).sum(0)
    fund=(local & (K[:,ids]==1)).any(0)
    multi=(local.sum(0)>=2)&(nonfund>0)
    harmonic=np.where(multi&(power_frac>.53)&(fund|(local.sum(0)>=3)),power_frac,0.)
    return pitch,harmonic,peaks.sum(0),np.max(sharp,axis=0),F[q.argmax(0)]
def breakpoints(z,e):
    # Changes in local shape, excluding the initial attack and the release.
    n=len(e)
    if n<16:return []
    z=z.reshape(n,-1)
    z=z/(np.linalg.norm(z,axis=1,keepdims=True)+1.e-7)
    gap=max(2,min(5,n//10))
    d=np.r_[np.zeros(gap),1-(z[2*gap:]*z[:-2*gap]).sum(1),np.zeros(gap)]
    d=smooth(d,1.25)
    contrast=np.maximum(0,smooth(e,5)-e)
    d=d+.016*contrast
    trim=max(4,ir(n*.09));d[:trim]=0;d[-trim:]=0
    idx,prop=find_peaks(d,distance=max(6,n//8),prominence=.125)
    return [ir(i*5) for i in sorted(sorted(idx,key=lambda i:-d[i])[:2]) if d[i]>max(.28,2.6*np.median(d))]
def describe(m,latent=None):
    assert np.isfinite(m).all() and m.shape[0]==128
    x=np.array(m[GOOD],float)
    # Bound the edge artifacts common to embeddings reconstructed with zero padding.
    x[:,:3]=x[:,3:4];x[:,-3:]=x[:,-4:-3]
    x=smooth(x,.65,axis=1)
    baseline=np.percentile(x,20,axis=1,keepdims=True)
    p=power(x-x.max())*np.minimum(1.,power((x-baseline)-6))
    p=p*np.sqrt(30/WIDTH[:,None])
    e=smooth(db(p.sum(0)),.9)
    a,b,other,range_db=event(e)
    # Use the non-subtracted level to estimate onset contrast / relative modulation.
    raw=smooth(db(power(x-x.max()).sum(0)),.75)
    dur=(b-a)*5;local_e=raw[a:b]
    contrast=float(np.percentile(local_e,92)-np.percentile(raw,20))
    amp=power(local_e-local_e.max())
    signal=p[:,a:b];ps=signal.sum(1);ps/=max(ps.sum(),1.e-12)
    center=float(F[ps.argmax()])
    p10,p50,p90=wquant(F,ps,[.1,.5,.9])
    width=float(p90-p10)
    q=x[:,a:b]
    f0,harm,npeaks,sharp,peak=frames(q)
    good=local_e>max(local_e.max()-17,np.percentile(local_e,15)-2)
    harmonic=np.mean(harm[good]>.5)
    has=(harm>0)&good
    height=np.median(f0[has]) if np.any(has) else 0.
    med_count=np.median(npeaks[good]);med_sharp=np.median(sharp[good])
    # Pitch, strongest spectral peak, and relative level in temporal order.
    slices=np.array_split(np.arange(b-a),min(max(2,ir(dur/70)),9,b-a))
    times=[]
    for ys in slices:
        w=amp[ys]**.5
        f=f0[ys][has[ys]]
        score=ir(np.median(f),25) if len(f)>=len(ys)*.25 else 0
        part_peak=ir(wquant(peak[ys],w,[.5])[0],25)
        times.append([part_peak,score,ir(np.percentile(local_e[ys],75)-local_e.max())])
    # Frequency bands carrying persistent spectral peaks.
    pm=db(ps)
    prominent,_=find_peaks(pm,distance=2,prominence=1.7)
    top=sorted([j for j in prominent if pm[j]>pm.max()-18],key=lambda i:-pm[i])[:6]
    dominant=[ir(F[w],25) for w in top]
    depth,rate,nump=modulation(local_e)
    changes=breakpoints(np.sqrt(signal.T),local_e)
    extras=[int((d-c)*5) for c,d in sorted(other,key=lambda z:abs(z[0]+z[1]-a-b))[:4]]
    feat=dict(start_ms=5*a,duration=dur,contrast=ir(contrast),extra=extras,peak=ir(center,25),
              span=[ir(p10,25),ir(p90,25)],median=ir(p50,25),bands=dominant,harmonic=ir(100*harmonic),
              spacing=ir(height,25),peaks=ir(med_count),sharp=ir(med_sharp),depth=depth,rate=rate,
              pulses=nump,changes=changes,trace=times)
    if latent is not None:
        hp=latent[a:b].reshape(b-a,-1).astype('f')
        mu=np.median(latent.reshape(len(e),-1).astype('f'),axis=0)
        feat['changes']=breakpoints(hp-mu,local_e)
        u=hp-mu
        u=u/(np.linalg.norm(u,axis=1,keepdims=True)+1e-9)
        feat['persistence']=ir(np.linalg.norm(u.mean(axis=0))*100)
    return feat
def line(d,extended=False):
    n=d['duration'];peak=d['peak']
    rep='' if not d['extra'] else ' Other nearby bouts last '+', '.join(str(x) for x in d['extra'])+' ms.'
    hz=str(d['spacing'])+' Hz' if d['spacing'] else 'unresolved'
    am=f", rate ~{d['rate']} Hz" if d['rate'] else ''
    extra=' Detected changes near '+', '.join(str(x) for x in d['changes'])+' ms.' if d['changes'] else ''
    series=lambda k:' '.join(str(v[k]) if v[k] or k==2 else '?' for v in d['trace'])
    harm=' '.join(str(x) for x in d['bands']) or 'none'
    text=(f"Main call lasts {n} ms, {d['contrast']} dB above background.{rep}\n"
          f"Strongest energy {peak} Hz. Middle 80% of power {d['span'][0]}–{d['span'][1]} Hz. Spectral peaks in order of strength (Hz) {harm}.\n"
          f"Typically {d['peaks']} resolved spectral peaks per frame. Harmonic stacks detected in {d['harmonic']}% of frames, estimated spacing {hz}. "
          f"Fast amplitude variation {d['depth']} dB{am}, {d['pulses']} pulses.{extra}\n"
          f"Successive slices from start to end of this call\nPeak Hz | {series(0)}\nHarmonic spacing Hz | {series(1)}\nRelative dB | {series(2)}")
    if extended:text+=f"\nSimilarity of the latent frames to their average {d['persistence']}%."
    return text
def generate(mode):
    rows=jread(D/'crow-description.json');out={}
    for i,item in enumerate(rows):
        key=Path(item['paths'][0]).stem
        with np.load(ROOT/'cache/crow-description'/(key+'.npz')) as data:
            if mode in ['render','neural']:
                mel=np.load(ROOT/'cache/crow-description-render'/(key+'.npy'))
            elif mode in ['mel','decoder']:mel=data[mode]
            else:raise ValueError(mode)
            feat=describe(mel,data['z'] if mode=='neural' else None)
            out[item['id']]=dict(feature=feat,text=line(feat,mode=='neural'))
    save(C/('evidence_'+mode+'.json'),out)
    print(mode,'duration percentiles',np.percentile([x['feature']['duration'] for x in out.values()],[5,25,50,75,95]))
if __name__=='__main__':
    import sys
    for mode in sys.argv[1:]:generate(mode)
