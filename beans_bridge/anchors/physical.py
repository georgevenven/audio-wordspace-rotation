"""A query-independent, non-iterative readout in the coordinates of synthetic tones."""
from common import *
import numpy as np
from functools import lru_cache
from scipy.ndimage import gaussian_filter1d
from scipy.special import softmax
A=ROOT/'anchors'
BINS=np.arange(3,96)
def unit(x,axis=-1):
    return x/np.maximum(1.e-7,np.linalg.norm(x,axis=axis,keepdims=True))
@lru_cache(maxsize=1)
def reference():
    check(A/'bank.sha256')
    with np.load(A/'measurements.npz') as d:
        h=d['active']-d['quiet']
        keys=d['index']
        on=d['active'];off=d['quiet'];freq=d['frequency']
    h=np.stack([unit(h[keys==i],axis=(1,2)).mean(0) for i in range(96)])
    z=np.stack([unit(on[keys==i],axis=(1,2)).mean(0) for i in range(96)])
    full=unit(h.reshape(96,-1))
    natural=unit(z.reshape(96,-1))
    local=np.stack([h[j,j//32] for j in range(96)]).reshape(3,32,384)
    focused=unit(local)
    centered=unit(local-local.mean(1,keepdims=True))
    quiet=unit(unit(off.reshape(len(off),-1)).mean(0))
    return full,natural,focused,centered,quiet,freq
def read_state(f):
    path=ROOT/'cache/crow-description'/(f+'.npz')
    if not path.exists():path=ROOT/'cache/general'/(f+'.npz')
    with np.load(path) as a:h=a['z'].astype('f')
    return h.reshape(len(h),4,384)
def projections(h):
    full,natural,focused,centered,quiet,_=reference()
    frames=h.reshape(len(h),-1)
    y=np.median(h,axis=0)
    z=h-y
    v=z.reshape(len(h),-1)
    s=unit(frames)
    def local_dot(t,d):
        return (t[:,:3].transpose(1,0,2)@d.transpose(0,2,1)).transpose(1,0,2).reshape(len(h),96)
    fields={'full':v@full.T,'surface':s@natural.T-(s@quiet)[:,None],
        'local':local_dot(z,focused),'cosine':local_dot(unit(z),focused),
        'specific':local_dot(z,centered),'absolute':local_dot(h,centered)}
    # A quiet interval with no contrast has no preferred direction.
    for k,x in fields.items():assert x.shape==(len(h),96) and np.isfinite(x).all()
    return fields
def frequency():
    return reference()[-1][BINS]
def primary(h):
    # Preserve evidential strength. The scale is relative to the recording's own motion.
    q=projections(h)
    active=q['local'][:,BINS]
    focus=q['specific'][:,BINS]
    def stretch(x):return x/max(1.e-6,np.percentile(np.abs(x),98))
    return .5*stretch(active)+.5*stretch(focus)
def stem(row):return Path(row['paths'][0]).stem

