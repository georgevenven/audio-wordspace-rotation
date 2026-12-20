"""Build half-semitone movement templates from analytic carriers and their matched noise flanks."""
from extract import *
FREQUENCIES=440*2**((np.arange(208)-90)/24)
BATCH=16
SEGMENT=8000
NREPS=24


def clips():
    rng=np.random.default_rng(819262)
    t=np.arange(SEGMENT)/RATE
    envelope=np.clip(np.minimum(t-.058,.192-t)/.022,0,1)**.8
    for rep in range(NREPS):
        for ids in rng.permutation(len(FREQUENCIES)).reshape(-1,BATCH):
            f=FREQUENCIES[ids,None]*2**(rng.uniform(-.45,.45,size=(BATCH,1))/24.)
            # Symmetric frequency modulation around the dictionary key.
            slide=rng.uniform(-1,1,size=(BATCH,1))*[0,.32,1.][rep%3]
            phase=2*np.pi*f*(t+slide*(t-.125)**2*.5)+rng.random((BATCH,1))*2*np.pi
            voice=(np.sin(phase)*envelope).reshape(-1)
            noise=rng.normal(size=len(voice))
            f_bins=np.maximum(np.fft.rfftfreq(len(noise),1/RATE),45)
            slope=[0.,.45,.90,.65][rep%4]
            noise=np.fft.irfft(np.fft.rfft(noise)/f_bins**slope,n=len(voice))
            snr=[-6.,4.,15.,27.][rep//6]
            x=voice+noise/noise.std()*(10**(-snr/20))
            m=spec(x.astype('f'),RATE)[:,:BATCH*50]
            yield ids,m


def main():
    net=setup()
    on=np.zeros((len(FREQUENCIES),NREPS,1536),'f')
    off=np.zeros_like(on);used=np.zeros(len(on),int)
    block=[]
    for i,(ids,m) in enumerate(clips(),1):
        block.append((ids,m))
        if len(block)==4:
            h=embed(net,np.stack([x[1] for x in block]),decoder=False)
            z=h.reshape(4,BATCH,50,-1)
            core=z[:,:,22:28].mean(2)
            margin=(z[:,:,3:9].mean(2)+z[:,:,41:47].mean(2))*.5
            for j,(idx,_) in enumerate(block):
                on[idx,used[idx]]=core[j];off[idx,used[idx]]=margin[j]
                used[idx]+=1
            block=[]
        if not i%52:print('tone examples',i*BATCH,flush=True)
    assert not block and np.all(used==NREPS)
    assert np.isfinite(on).all() and np.isfinite(off).all() and np.min(np.linalg.norm(on-off,axis=-1))>0
    target=G/'dictionary.npz'
    values=dict(frequency=FREQUENCIES,on=on.astype('f2'),off=off.astype('f2'))
    if target.exists():
        with np.load(target) as z:
            for k,v in values.items():np.testing.assert_array_equal(v,z[k])
    else:np.savez(target,**values)
    freeze(G/'dictionary.sha256',[target,Path(__file__),G/'extract.py',ROOT/'bridge/song.py',ROOT/'docs/ridges.md'])
    print('tones',used.sum(),'frequency limits',FREQUENCIES[[0,-1]])


if __name__=='__main__':main()
