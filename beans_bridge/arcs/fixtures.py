"""Synthetic sweeps in colored noise, including missing and confusing events."""
import numpy as np

SR=9600
TIME=np.arange(4*SR)/SR
FREQ=np.fft.rfftfreq(len(TIME),1/SR)
LEVELS=(-28,-23,-18,-13)


def fixture(index,block):
    rng=np.random.default_rng(384628+block*100000+index)
    signal=np.fft.rfft(rng.standard_normal(len(TIME)))
    signal/=np.maximum(FREQ,210)**rng.uniform(0,.75)
    x=np.fft.irfft(signal,n=len(TIME))
    x/=x.std()
    for _ in range(rng.integers(0,6)):
        p=rng.uniform(300,3200)
        x+=rng.uniform(.05,.28)*np.sin(2*np.pi*p*TIME+rng.uniform(-np.pi,np.pi))
    for _ in range(2):
        x+=rng.uniform(.1,2.)*np.exp(-.5*((TIME-rng.uniform(.2,3.8))/.018)**2)*rng.standard_normal(len(TIME))
    snr=LEVELS[(index//8)%4]
    label=['empty','flat','down','accent','single','multiple','duet','single'][index%8]
    gain=10**(snr/20)*np.sqrt(2)
    center=rng.uniform(.48,2.9)

    def note(t,hz,slope,duration,rel=1.,modulate=False):
        u=TIME-t
        a=np.clip((duration*.5-abs(u))/min(.042,duration*.38),0.,1.)
        a*=.85+.15*np.cos(2*np.pi*rng.uniform(2,11)*u)
        phase=2*np.pi*(hz*u+.5*slope*u**2)
        if modulate:
            phase+=rng.uniform(.4,1.7)*np.sin(2*np.pi*rng.uniform(5,13)*u)
        x[:]+=gain*rel*a*np.sin(phase+rng.uniform(0,6.28))

    if label=='flat':
        note(center,rng.uniform(1180,1720),0.,.9,1.5)
    if label=='down':
        note(center,rng.uniform(1220,1670),-rng.uniform(230,600),.84,1.25)
    if label=='accent':
        note(center,rng.uniform(1190,1640),rng.uniform(1500,4000),.08,1.5)
    if label in ('single','multiple','duet'):
        width=rng.uniform(.55,1.05)
        rate=rng.uniform(200,650)
        pitch=rng.uniform(1320,1500)
        note(center,pitch,rate,width,modulate=True)
        if label=='multiple':
            when=center+.55*width
            for j in range(rng.integers(1,3)):
                note(when+j*.31,rng.uniform(1320,1580),rng.uniform(1400,3100),.23,1.1,True)
        if label=='duet':
            for j in range(4):
                note(center+rng.uniform(-.08,.09)+.38*j,rng.choice([1160,1650])+rng.uniform(-60,60),
                     rng.uniform(-320,450),.9,1.1,True)
                note(center+.22+.38*j,1470,rng.uniform(-450,400),.81,1.15,True)
    return (x/np.max(abs(x))).astype('f'),label,snr
