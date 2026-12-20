"""Sensitivity to analogues of four pulse patterns in colored backgrounds, using no wildlife recording."""
import numpy as np
N=9600
LENGTH=4*N
T=np.arange(LENGTH)/N
FREQ=np.fft.rfftfreq(LENGTH,1/N)


def generate(seed,count):
    for i in range(count):
        rng=np.random.default_rng(66363+10000*seed+i)
        spectrum=np.fft.rfft(rng.normal(size=LENGTH))
        spectrum/=np.maximum(FREQ,90)**rng.uniform(0.,.8)
        y=np.fft.irfft(spectrum,n=LENGTH);y/=y.std()
        for j in range(4):
            pitch=rng.uniform(400,3600)
            y+=rng.uniform(0,.30)*np.sin(2*np.pi*pitch*T+rng.uniform(0,2*np.pi))
        kind=['none','single','multiple','duet'][i%4]
        snr=[-25,-20,-15,-10][(i//4)%4]
        x=y.copy()
        def add(center,frequency,rate,length):
            u=T-center
            amplitude=np.clip((.50*length-abs(u))/.047,0,1)
            phase=(frequency+.5*rate*u)*u
            x[:]+=y.std()*10**(snr/20)*np.sqrt(2)*amplitude*np.sin(2*np.pi*phase)
        pos=rng.uniform(.65,2.50)
        if kind!='none':
            add(pos,rng.uniform(1250,1480),rng.uniform(150,580),rng.uniform(.27,.49))
        if kind=='duet':
            add(pos+.045,rng.uniform(1620,1720),rng.uniform(-230,100),.46)
        if kind=='multiple':
            reps=rng.integers(1,4)
            for j in range(1,reps+1):
                add(pos+j*.42,rng.uniform(1280,1570),rng.uniform(-160,350),.23)
        if i//16%2==0:
            add(rng.uniform(.3,3.7),rng.choice([620,2430]),180.,.34)
        yield f'{i:04d}',(x/abs(x).max()).astype('f'),kind,snr

