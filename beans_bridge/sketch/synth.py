"""A deterministic renderer for the seven audible attributes. No recordings in this module."""
import numpy as np
from scipy.signal import butter,sosfilt
from scipy.special import softmax

RATE=16000
LEN=RATE*3
REPS=12
DURATION=np.array([.04,.09,.16,.28,.45,.7,1.1,2.])
PEAK=np.array([250,400,650,1000,1500,2200,3400,5200])
PITCH=np.array([90,170,260,400,600,900,1300,2000])
AM=np.array([0,5,18,35,90])
SIZES=dict(span=8,peak=8,spacing=8,texture=7,pattern=7,bend=8,am=5)
def program(logits,rep):
    """Play the mode three times and sample the remaining nine programs with common quantiles."""
    rng=np.random.default_rng(7233+rep)
    values={}
    for k,n in SIZES.items():
        row=logits[k]
        assert len(row)==n
        p=softmax(np.asarray(row,float)/1.3)
        values[k]=int(p.argmax() if rep<3 else rng.choice(n,p=p))
    return values

def intervals(pattern,duration,rng):
    if pattern==0:return [(0.,1.)]
    if pattern==1:return [(0.,.16),(.21,1.)]
    if pattern==2:return [(0.,.74),(.81,1.)]
    if pattern==3:return [(0.,.44),(.53,1.)]
    size=[rng.integers(3,7),rng.integers(9,18),rng.integers(3,8)][pattern-4]
    n=max(2,min(int(size),int(duration/.02)))
    edges=np.linspace(0,1,n+1)
    if pattern==6:edges[1:-1]+=rng.uniform(-.29,.29,n-1)/n
    gate=rng.uniform(.42,.85)
    return [(a,a+(gate if i<n-1 else 1.)*(b-a)) for i,(a,b) in enumerate(zip(edges,edges[1:]))]

def curve(bend,x,step,amt):
    simple=[0,.5-x,x-.5,.5-np.abs(2*x-1),np.abs(2*x-1)-.5,step,-step,.38*np.sin(11*x)]
    shape=simple[bend]
    return 2.**(amt*shape)

def level(y):
    return y/max(1.e-8,float(np.sqrt(np.mean(y*y))))
def band(n,rng,peak,width):
    y=rng.normal(size=n)
    lo=peak/width;hi=min(peak*width,.482*RATE)
    lo=max(45.,min(lo,.89*hi))
    sos=butter(2,[lo,hi],btype='bandpass',fs=RATE,output='sos')
    return level(sosfilt(sos,y))

def note(freq,peak,texture,rng):
    n=len(freq)
    mist=band(n,rng,peak,[1.4,2.,2.,2.3,3.,3.2,1.18][texture])
    if texture in (4,6):return mist
    if texture==5:return level(mist*np.exp(-np.arange(n)/(n*.18)))
    hmax=1 if texture==0 else min(23,max(3,int(7700/np.median(freq))))
    phase=np.cumsum(freq)*(2*np.pi/RATE)
    tone=np.zeros(n)
    for j in range(1,hmax+1):
        relative=j*np.median(freq)/peak
        amp=.95*np.exp(-.5*(np.log(relative)/.48)**2)+.28/j
        amp*=rng.uniform(.65,1.35)
        taper=np.clip((.48*RATE-freq*j)/450.,0.,1.)
        tone+=amp*taper*np.sin(j*phase+rng.uniform(0.,2*np.pi))
    return level(tone)+[.022,.065,.28,.69][texture]*mist

def render(c,rep):
    base=201652+rep
    rng=np.random.default_rng(base)
    exact=(rep==0)
    span=DURATION[c['span']]*(1 if exact else np.exp(rng.normal(0,.18)))
    span=float(np.clip(span,.025,2.68))
    peak=PEAK[c['peak']]*(1 if exact else np.exp(rng.normal(0,.16)))
    peak=float(np.clip(peak,100,6650))
    base_pitch=PITCH[c['spacing']]*(1 if exact else np.exp(rng.normal(0,.14)))
    f0=peak if c['texture']==0 else min(peak,base_pitch)
    am=AM[c['am']]*rng.uniform(.84,1.16)
    move=rng.uniform(.4,1.1)
    regions=intervals(c['pattern'],span,rng)
    audio=np.zeros(LEN)
    for j,(a,b) in enumerate(regions):
        loc=round((1.5+span*(a-.5))*RATE)
        n=max(12,round(span*(b-a)*RATE))
        t=np.arange(n)/RATE
        u=np.linspace(a,b,n)
        step=j/max(1,len(regions)-1)-.5 if len(regions)>1 else u-.5
        pitch=curve(c['bend'],u,step,move)
        tremor=rng.uniform(.003,.028)
        pitch=pitch*(1.+tremor*np.sin(2*np.pi*t*rng.uniform(4,15)))
        if c['texture']==3:pitch=pitch*np.exp(rng.normal(0.,.13,n))
        y=note(f0*pitch,peak*float(np.mean(pitch)),c['texture'],rng)
        ramp=min(.015,n/RATE*.22)
        env=.5-.5*np.cos(np.pi*np.clip(np.minimum(t,t[-1]-t)/ramp,0,1))
        if am:env*=1.+rng.uniform(.43,.98)*np.cos(2*np.pi*am*t)
        audio[loc:loc+n]=y*env*rng.uniform(.78,1.22)
    # Environmental noise varies by replicate only. It carries no part of the chosen option.
    nr=np.random.default_rng(base+72155)
    white=nr.normal(size=LEN)
    freq=np.fft.rfftfreq(LEN,1./RATE)
    tilt=(0.,.5,1.,.5)[rep%4]
    floor=level(np.fft.irfft(np.fft.rfft(white)/np.maximum(freq,50.)**tilt,n=LEN))
    snr=(18,30,8,12)[rep%4]
    rms=np.sqrt(np.sum(audio*audio)/(RATE*span))
    assert rms>1.e-6
    wave=audio/rms+floor*10.**(-snr/20.)
    return (.94*wave/np.max(np.abs(wave))).astype('f')

if __name__=='__main__':
    rng=np.random.default_rng(94517)
    for i in range(300):
        c={k:int(rng.integers(n)) for k,n in SIZES.items()}
        y=render(c,i%REPS)
        assert len(y)==LEN and np.isfinite(y).all() and abs(np.max(np.abs(y))-.94)<1.e-6
    x={k:np.zeros(n) for k,n in SIZES.items()}
    assert np.array_equal(render(program(x,6),6),render(program(x,6),6))
    print('300 random sound programs and reproducibility check passed')

