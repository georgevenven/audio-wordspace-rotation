"""Phase-sensitive detection in a heterodyned 2,400 Hz analytic channel."""
import numpy as np
from scipy.fft import fft,rfft,ifft
from scipy.ndimage import uniform_filter1d, maximum_filter, gaussian_filter1d
from functools import lru_cache

SR=2400
CENTER=1450
N=4*SR
STEP=120
TIME=np.arange(80)
TARGET=np.arange(1082,1823,4)
BIN=((TARGET-CENTER)//4)%600
HORIZONTAL=(-75,0,75)
RISING=(150,225,300,375,450,525,600,675,750,825,900)
FALLING=(-200,-400,-600)
BURST=(1250,1550,1850,2150,2450,2800,3200,3650,4200,4900)


def analytic(x):
    # Translate positive frequencies down by the center of the spectral window.
    full=rfft(x)
    spectrum=full[(CENTER*4-N//2):(CENTER*4+N//2)]
    return ifft(np.roll(spectrum,-N//2))


@lru_cache(maxsize=8)
def basis(rates,length):
    t=(np.arange(length)-length/2)/SR
    win=np.hanning(length)
    return (win*np.exp(-1j*np.pi*np.array(rates)[:,None]*t**2)).astype('complex64')


@lru_cache(maxsize=128)
def path(rate,delta):
    # For the central frequency in a frame, select its location delta frames earlier or later.
    dt=TIME+delta
    shift=round(rate*.05*delta/4)
    idx=(np.clip(dt,0,len(TIME)-1)*600)[:,None]+(BIN+shift)%600
    return idx,((dt>=0)&(dt<len(TIME)))[:,None]


def response(z,rates,length,context):
    # Amplitude relative to a background spectrum for this very window.
    x=np.lib.stride_tricks.sliding_window_view(np.pad(z,(length//2,length//2)),length)[::STEP][:80]
    spec=fft(basis(rates,length)[:,None,:]*x[None,:,:],600,axis=2)
    mag=np.abs(spec)
    local=np.median(mag[0],axis=0)
    typical=np.maximum(.08*np.median(local),gaussian_filter1d(local,3.,mode='wrap'))
    raw=20.*np.log10(np.maximum(mag,1.e-8)/np.maximum(typical,1.e-8)[None,None,:])
    # Whiten broad frequency-independent bursts, keep enough of the original time course.
    raw-=np.median(raw[:, :, BIN],axis=-1,keepdims=True)
    raw=np.clip(raw,-5.,28.)
    raw=gaussian_filter1d(raw,.7,axis=-1,mode='wrap')
    results=np.zeros((len(rates),len(TIME),len(TARGET)),'f')
    for j,r in enumerate(rates):
        for delta in range(-context,context+1):
            ix,keep=path(r,delta)
            results[j]+=raw[j].ravel()[ix]*keep
    return results/(2*context+1)


def peaks(planes,rates):
    top=planes.max(0)
    pos=np.argwhere((top==maximum_filter(top,size=(7,19)))&(top>1.5))
    matches=[]
    for i,j in pos:
        matches.append([round(float(top[i,j]),2),int(i)*.05,int(TARGET[j]),rates[planes[:,i,j].argmax()]])
    return sorted(matches,reverse=True)[:12]


def measure(x):
    z=analytic(x)
    # Use an unchirped first row when estimating a noise floor.
    rates=(0,)+HORIZONTAL+RISING+FALLING
    y=response(z,rates,480,2)
    fast=response(z,(0,)+BURST,240,1)
    a,b=1+len(HORIZONTAL),1+len(HORIZONTAL)+len(RISING)
    return dict(rise=peaks(y[a:b],RISING),flat=peaks(y[1:a],HORIZONTAL),
                down=peaks(y[b:],FALLING),fast=peaks(fast[1:],BURST))
