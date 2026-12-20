"""A clip becomes a texture and an envelope. No access to any other clip or to the generating program."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

TIMING=128
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-8)
def pool(x):
    index=np.arange(0,len(x),5)
    widths=np.diff(np.r_[index,len(x)]).astype('f')
    return np.add.reduceat(x.astype('f'),index,axis=0)/widths[:,None]

def energy(h,kind):
    if kind=='mel':
        m=h[:,2:100]
        power=10.**(.1*np.clip(m,-100.,0.))
        curve=10.*np.log10(1.e-12+power.sum(1))
    else:
        assert kind=='song' and h.shape[1]==1536
        # Average patch-wise changes in direction relative to the stationary acoustic background.
        patches=unit(h.reshape(len(h),4,384))
        background=unit(np.median(patches,axis=0))
        contrast=(1.-(patches*background).sum(-1))[:,:3]
        curve=.50*contrast.mean(1)+.50*contrast.max(1)
    s=gaussian_filter1d(curve,.6)
    lower,upper=np.quantile(s,[.18,.995])
    if upper-lower<1.e-7:return np.ones(len(h))
    return np.clip((s-lower)/(upper-lower),0.,1.)

def regions(y):
    keys=np.flatnonzero(y>.44)
    if not len(keys):return [(0,len(y))]
    return [(int(z[0]),int(z[-1]+1)) for z in np.split(keys,np.where(np.diff(keys)>2)[0]+1)]
def dominant(zones,y):
    def strength(pair):
        a,b=pair
        d=max(0,len(y)*.5-b,a-len(y)*.5)
        return float(np.max(y[a:b]))-.033*d+.06*min((b-a)/4.,1.)
    a,b=max(zones,key=strength)
    for i,j in zones:
        if (0<a-j<=3 or 0<i-b<=3) and (b-a<=6 or j-i<=6):
            a=min(a,i);b=max(b,j)
    return [(a,b)]

def envelope(regs,y):
    # A soft duration histogram and the profile surrounding typical event centers.
    duration=np.geomspace(.025,2.8,48)
    weights=np.sqrt([b-a for a,b in regs])
    hist=[];trace=[]
    for a,b in regs:
        hist.append(np.exp(-.5*(np.log(duration/((b-a)*.025))/.33)**2))
        mid=(a+b-1)*.5
        trace.append(np.interp(mid+np.arange(-39.5,40.),np.arange(len(y)),y,left=0.,right=0.))
    return unit(np.r_[unit(weights@np.stack(hist)),unit(weights@np.stack(trace))*.82])

def encode(h,kind,central):
    assert h.ndim==2 and len(h)>=2
    y=energy(h,kind)
    regs=regions(y)
    if central:regs=dominant(regs,y)
    mask=np.zeros(len(y))
    for a,b in regs:mask[a:b]=1.
    w=mask*(.1+y**1.6)
    w/=w.sum()
    active=w@h
    spread=np.sqrt(w@((h-active)**2))
    base=h[y<=np.quantile(y,.27)].mean(0)
    if kind=='mel':
        active=active-active.mean()
        base=base-base.mean()
    timbre=unit(np.r_[unit(active),unit(active-base),unit(spread)])
    timing=envelope(regs,y)
    result=unit(np.r_[np.sqrt(.63)*timbre,np.sqrt(.37)*timing]).astype('f')
    assert np.isfinite(result).all() and result.shape==(3*h.shape[1]+TIMING,)
    return result

def single(z,m,central):
    return dict(song=encode(z,'song',central),mel=encode(m,'mel',central))
