"""An analytical vocabulary of tones, extending over eight octaves with three timbres."""
from song import *
from physical import unit,A
import time
SR=32000
FREQ=440.*2**((np.arange(96)-45)/12.)
HEIGHT=8000
SLOTS=16
FRAMES=HEIGHT//160
T=np.arange(HEIGHT)/SR
GATE=np.clip(np.minimum(T-.045,.205-T)/.018,0,1)
def generate(rng,index,style,strength,case):
    # Small detuning and FM. The reference identity is a pitch, never an animal.
    f=FREQ[index,None]*2**(rng.uniform(-.46,.46,(SLOTS,1))/12.)
    rate=rng.uniform(-1.2,1.2,(SLOTS,1)) if case%3 else 0.
    phase=2*np.pi*f*(T[None]+rate*(T[None]-.125)**2*.25)
    waves=np.zeros((SLOTS,HEIGHT))
    count=[1,9,14][style]
    for m in range(1,count+1):
        if style==0:level=1.
        elif style==1:level=rng.uniform(.45,1.0,(SLOTS,1))/m**.88
        elif m==1:level=.08
        else:level=rng.uniform(.5,1.,(SLOTS,1))/m**.50
        waves+=np.sin(m*phase+rng.uniform(0,2*np.pi,(SLOTS,1)))*level*(m*f<13500)
    # For high pitches the last style may have no overtone in the audible band.
    waves/=np.maximum(.001,waves.std(1,keepdims=True))
    noise=rng.standard_normal(size=SLOTS*HEIGHT)
    hz=np.fft.rfftfreq(len(noise),1/SR)
    color=[0.,.5,1.,.5][case%4]
    noise=np.fft.irfft(np.fft.rfft(noise)/np.maximum(hz,50)**color,n=len(noise))
    noise/=noise.std()
    signal=(waves*GATE[None]).ravel()+noise*10**(-strength/20.)
    if case%4>=2:
        # Randomize the instrument bandwidth without truncating an intended fundamental.
        response=np.where(hz<8500,1.,.0001)
        signal=np.fft.irfft(np.fft.rfft(signal)*response,n=len(noise))
    m=spec(signal.astype('f'),SR)[:,:SLOTS*FRAMES]
    return m
def sources():
    rng=np.random.default_rng(92429)
    for style in range(3):
        for snr in (5.,18.,33.):
            for repeat in range(8):
                groups=rng.permutation(len(FREQ)).reshape(-1,SLOTS)
                for ids in groups:
                    yield ids,style,snr,generate(rng,ids,style,snr,repeat)
def main():
    net=setup()
    data=[];buf=[];start=time.time()
    for i,item in enumerate(sources(),1):
        buf.append(item)
        if len(buf)!=4:continue
        h=embed(net,np.stack([x[3] for x in buf]),decoder=False)
        v=h.reshape(len(buf),SLOTS,FRAMES,-1)
        core=v[:,:,16:34].mean(2);off=(v[:,:,3:7].mean(2)+v[:,:,43:47].mean(2))/2
        for j,(ids,style,snr,m) in enumerate(buf):
            data.extend((int(k),style,snr,a,b) for k,a,b in zip(ids,core[j],off[j]))
        buf=[]
        if i%72==0:print(i,'sequences',len(data),'tones',round(time.time()-start,1),'seconds',flush=True)
    assert not buf and len(data)==6912
    index,style,snr,on,off=map(np.array,zip(*data))
    assert on.shape==off.shape==(6912,1536)
    assert np.isfinite(on).all() and np.isfinite(off).all()
    assert np.all(np.bincount(index)==72)
    dst=A/'vocabulary.npz'
    if dst.exists():raise FileExistsError(dst)
    np.savez(dst,index=index,style=style,snr=snr,on=on.astype('f2'),off=off.astype('f2'),freq=FREQ)
    freeze(A/'vocabulary.sha256',[dst,Path(__file__),ROOT/'bridge/song.py',A/'physical.py',ROOT/'docs/triads.md'])
if __name__=='__main__':main()

