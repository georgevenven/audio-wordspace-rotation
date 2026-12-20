"""Generate single-factor acoustic contrasts. Parameters shared between the two members of each pair."""
from pathlib import Path
import numpy as np
from scipy import signal
ROOT=Path(__file__).resolve().parent
SR=16000
AXES=['higher_pitch','more_tonal','more_harmonics','rising_note','pitch_variety','faster_pulses','more_regular','shorter_notes']
BANK=32
HELD=16
def rms(x):
    return x/np.maximum(np.sqrt(np.mean(x*x)),1.e-12)
def sound(j,i,positive):
    assert 0<=j<len(AXES)
    rng=np.random.default_rng(965487+1003*j+37*i)
    # Draw all nuisance parameters before modifying the single chosen factor.
    u=rng.uniform
    base=2**u(np.log2(360),np.log2(2850))
    rate=u(3.0,9.0)
    duty=u(.32,.74)
    jitter=u(.0,.12)
    melodic=u(0,.29)
    glide=u(-.38,.38)
    over=u(.10,.77)
    airy=u(.01,.41)
    snr=u(8,24) if i<BANK else u(4,19)
    phase0=u(0,2*np.pi)
    if j==0:base=2**u(np.log2(370),np.log2(850))*(5.0 if positive else 1)
    if j==1:airy=.02 if positive else 3.4
    if j==2:
        base=2**u(np.log2(290),np.log2(1300))
        over=1.1 if positive else 0.0
    if j==3:glide=.85 if positive else -.85
    if j==4:melodic=.82 if positive else .0
    if j==5:rate=16.0 if positive else 3.0
    if j==6:
        jitter=0 if positive else .34
        duty=.29
    if j==7:duty=.14 if positive else .85
    # Continuous phase and one active envelope for each pulse.
    seconds=3.5 if i<BANK else 4.25
    t=np.arange(round(seconds*SR))/SR
    shift=rng.uniform(-1,1,100)*jitter
    offsets=rng.uniform(-1,1,100)*melodic
    starts=(np.arange(100)+.37+shift)/rate
    notes=np.maximum(0,np.searchsorted(starts,t,side='right')-1)
    progress=(t-starts[notes])*rate/duty
    u0=np.clip(progress,0,1)
    env=np.minimum(1,np.minimum(u0,1-u0)*7.5)**1.35
    freq=base*2**(offsets[notes]+glide*(u0-.5))
    freq=np.minimum(7350,freq)
    phase=np.cumsum(freq)*(2*np.pi/SR)+phase0
    tonal=np.sin(phase)
    phases=rng.uniform(-np.pi,np.pi,7)
    for h in range(2,7):
        tonal+=over*h**(-.61)*np.sin(h*phase+phases[h])*np.clip((7700-h*freq)/700,0,1)
    # Filtered noise in the same approximate band; all other realizations fixed.
    noise=signal.sosfilt(signal.butter(3,[max(100,base*.53),min(7540,base*1.78)],btype='bandpass',fs=SR,output='sos'),rng.normal(size=len(t)))
    fg=rms(env*(rms(tonal)+airy*rms(noise)))
    bg=signal.sosfilt(signal.butter(1,u(1300,6700),fs=SR,output='sos'),rng.normal(size=len(t)))
    y=(fg+10**(-snr/20)*rms(bg))*np.minimum(1,np.minimum(t,seconds-t)*40)
    return (.8*y/np.max(abs(y))).astype(np.float32)
def main():
    for j,name in enumerate(AXES):
        for i in range(BANK+HELD):
            # First negative, then positive for every matched comparison.
            a=np.stack([sound(j,i,False),sound(j,i,True)])
            assert np.isfinite(a).all() and (a[0]!=a[1]).any()
            n=j*(BANK+HELD)+i
            out=ROOT/'audio'/f'syn{n:04}.npz'
            with out.with_suffix('.part').open('wb') as f:
                np.savez(f,digest=f'{name}/{i}',audio=a,held=i>=BANK,axis=j)
            out.with_suffix('.part').replace(out)
        print(name,BANK,HELD,flush=True)
if __name__=='__main__':main()
