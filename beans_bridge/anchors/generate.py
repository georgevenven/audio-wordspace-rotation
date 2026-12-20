"""Encode an analytic bank of tone bursts. No real recording can enter this program."""
from song import *
A=ROOT/'anchors'
FREQUENCIES=librosa.mel_frequencies(n_mels=130,fmin=20,fmax=16000)[1:-1]
SR=32000
COUNT=20
LENGTH=8000
TIMING=LENGTH//160
def tone_sequences(n=120):
    rng=np.random.default_rng(19271)
    t=np.arange(LENGTH)/SR
    gate=np.clip(np.minimum(t-.052,.198-t)/.02,0,1)
    index=np.stack([rng.permutation(100) for _ in range(n//5)]).reshape(n,COUNT)
    assert n%5==0
    for i,ids in enumerate(index):
        # Vary level, phase, small detuning, and noise color across repetitions.
        f=FREQUENCIES[ids]+rng.uniform(-.32,.32,size=COUNT)*np.gradient(FREQUENCIES)[ids]
        x=np.sin(2*np.pi*t[None]*f[:,None]+rng.uniform(0,2*np.pi,(COUNT,1)))
        noise=rng.normal(size=(COUNT,LENGTH)).ravel()
        if i//5%2:
            ff=np.fft.rfftfreq(len(noise),1/SR)
            noise=np.fft.irfft(np.fft.rfft(noise)/np.sqrt(np.maximum(60,ff)),n=len(noise))
            noise=noise/noise.std()
        level=[4.,14.,24.,34.][(i//10)%4]
        y=gate[None]*x
        audio=y.ravel()+10**(-level/20)*noise
        yield ids,spec(audio.astype('f'),SR)[:,:1000],level

def main():
    net=setup()
    source=list(tone_sequences())
    values=[]
    for i in range(0,len(source),4):
        ex=source[i:i+4]
        h=embed(net,np.stack([x[1] for x in ex]),decoder=False)
        z=h.reshape(len(ex),COUNT,TIMING,4,384)
        on=z[:,:,18:32].mean(2)
        off=.5*(z[:,:,4:8].mean(2)+z[:,:,42:46].mean(2))
        for j,(ids,x,level) in enumerate(ex):
            values.extend([(int(f),level,u,v) for f,u,v in zip(ids,on[j],off[j])])
    a,b,c,d=map(np.asarray,zip(*values))
    assert np.all(np.bincount(a)==24)
    assert c.shape==d.shape==(2400,4,384) and np.isfinite(c).all() and np.isfinite(d).all()
    dest=A/'measurements.npz'
    if dest.exists():
        with np.load(dest) as z:
            for k,v in dict(index=a,snr=b,active=c,quiet=d).items():assert np.allclose(z[k],v,atol=.003)
    else:np.savez(dest,index=a,snr=b,active=c,quiet=d,frequency=FREQUENCIES[:100])
    print('final layer',c.shape,'at',FREQUENCIES[0],'to',FREQUENCIES[99],'Hz')
    freeze(A/'bank.sha256',[dest,Path(__file__),ROOT/'docs/anchors.md',ROOT/'bridge/song.py'])
if __name__=='__main__':main()

