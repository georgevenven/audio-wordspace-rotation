"""A single salient frequency trajectory with a soft time prior and capped jump costs."""
import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from numba import njit


def edges(n):
    k=max(1,round(.17*n))
    return np.r_[0:k,n-k:n]


@njit(cache=True)
def trace(power,hz):
    n,m=power.shape
    scores=power[0].copy()
    back=np.zeros((n,m),dtype=np.int32)
    logs=np.log2(hz+110.)
    for t in range(1,n):
        value=np.empty(m)
        for j in range(m):
            best=-1.e30
            for i in range(m):
                jump=abs(logs[t,j]-logs[t-1,i])
                candidate=scores[i]-min(1.7,2.8*jump+14.*jump*jump)
                if candidate>best:
                    best=candidate
                    back[t,j]=i
            value[j]=best+power[t,j]
        scores=value
    path=np.zeros(n,dtype=np.int32)
    path[n-1]=np.argmax(scores)
    for t in range(n-1,0,-1):path[t-1]=back[t,path[t]]
    return path


def location(f,w,p):
    order=np.argsort(f)
    mass=w[order]
    return np.interp(p*mass.sum(),np.cumsum(mass)-.5*mass,f[order])


def peaks(s,hz,count=10):
    # Include enough local maxima to let a weak, continuous tone pass a stronger burst.
    view=np.where(maximum_filter1d(s,3,axis=1)==s,s,-1.e15)
    ids=np.argpartition(view,-count,axis=1)[:,-count:]
    rows=np.arange(len(ids))[:,None]
    height=view[rows,ids]
    idx=np.clip(ids,1,len(hz)-2)
    l=s[rows,idx-1];m=s[rows,idx];r=s[rows,idx+1]
    delta=(r-l)/np.maximum(2*(2*m-l-r),1.e-10)
    valid=(ids!=0)&(ids!=len(hz)-1)
    fractional=ids+valid*np.clip(delta,-.5,.5)
    freq=np.interp(fractional,np.arange(len(hz)),hz)
    return height,freq


def track(s,hz,short,center=True):
    assert s.ndim==2 and s.shape[1]==len(hz) and len(s)>=4
    s=gaussian_filter1d(s.astype(float),.65,axis=0)
    level,freq=peaks(s,hz)
    n=len(s);flank=edges(n)
    peak=level.max(1)
    background=np.median(peak[flank])
    high=np.percentile(peak,97)
    scale=max(high-background,.30*(high-np.median(s)),1.e-9)
    relative=(level-background)/scale
    # The path may cross a gap between active frames. Do not force an arbitrary noise peak there.
    strong=np.clip(relative,-.4,1.8)
    strong[relative < -1.e6]=-5
    path=trace(strong,freq)
    time=np.arange(n)
    f=freq[time,path]
    strength=relative[time,path]
    prior=np.exp(-.5*(((time+.5)/n-.5)/(.22 if short else .32))**2) if center else np.ones(n)
    w=prior*np.clip((strength-.065)/.40,0,1)
    if w.sum()<.05*n:
        w=prior*np.exp(np.clip(4*(strength-strength.max()),-5,0))
    median=location(f,w,.50)
    close=abs(np.log2(f/median))<.74
    a=w*close
    estimate=np.average(f,weights=a) if a.sum()>.0 else median
    return dict(value=int(max(10,np.rint(estimate/10)*10)),median=int(round(median)),
                raw=round(float(np.average(f,weights=w)),2),coverage=round(float(np.mean(w>.18)),4),
                low=round(float(location(f,w,.10))),high=round(float(location(f,w,.90))),
                strength=round(float(np.clip((high-background)/scale,-3,3)),4),
                stable=round(float(a.sum()/max(w.sum(),1.e-9)),4))

