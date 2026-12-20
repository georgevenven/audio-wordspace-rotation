"""A bank of slanted windows in log spectrum. All estimates are internal to one clip."""
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d, maximum_filter
from scipy.fft import rfft

FREQ=np.arange(500,2610,10)
COLUMNS=np.flatnonzero((FREQ>=1080)&(FREQ<=1820))
STEPS=200
TIME=np.arange(STEPS)
HANN=np.hanning(640).astype('f')
FLAT=(0,-80,80)
DOWN=(-180,-350,-525,-725)
RISE=(180,280,390,520,670,830)
FAST=(1200,1550,2000,2550,3250,4100,5100)


def filtered(x):
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(x,(320,320)),640)[::192][:STEPS]
    power=np.abs(rfft(frames*HANN,n=960,axis=1)[:,50:261])
    db=20.*np.log10(np.maximum(power,1.e-8))
    db-=np.median(db,axis=0)
    db-=np.median(db,axis=1,keepdims=True)
    v=np.clip(db,-6.,24.)
    contrast=v-gaussian_filter1d(v,7.,axis=1)
    steady=gaussian_filter1d(contrast,.93,axis=1)
    quick=gaussian_filter1d(contrast,2.3,axis=1)
    return steady,quick


@lru_cache(maxsize=60)
def indices(rate):
    shift=np.rint(TIME*.02*rate/10).astype(int)[:,None]
    direct=(np.arange(len(FREQ))+shift)%len(FREQ)
    inverse=(COLUMNS-shift)%len(FREQ)
    offsets=TIME[:,None]*len(FREQ)
    return (direct+offsets).ravel(),inverse+offsets


def bank(x,rates,size):
    planes=[]
    for slope in rates:
        ix,undo=indices(slope)
        sheared=x.ravel()[ix].reshape(x.shape)
        average=uniform_filter1d(sheared,size=size,axis=0,mode='constant')
        a=average.ravel()[undo]
        planes.append(a)
    return np.stack(planes)


def peaks(planes,rates,space,levels):
    top=planes.max(0)
    local=(top==maximum_filter(top,size=space))&(top>=levels)
    locs=np.argwhere(local)
    selected=[]
    for i,j in locs:
        slope=rates[planes[:,i,j].argmax()]
        selected.append([round(float(top[i,j]),2),round(i*.02,2),int(FREQ[COLUMNS[j]]),slope])
    return sorted(selected,reverse=True)[:10]


def measure(x):
    assert x.shape==(38400,) and x.dtype==np.float32 and np.isfinite(x).all()
    slow,short=filtered(x)
    data={}
    for name,rates,a,width in [('flat',FLAT,slow,19),('down',DOWN,slow,19),('rise',RISE,slow,19),('fast',FAST,short,9)]:
        planes=bank(a,rates,width)
        data[name]=peaks(planes,rates,(15,13),1.0)
    return data


def peak(d,kind):
    return d[kind][0][0] if d[kind] else 0.
