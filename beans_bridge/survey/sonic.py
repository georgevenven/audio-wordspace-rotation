"""A common frozen SongMAE frequency readout for both detector tasks. No selected frequency is used here."""
from common import *
import numpy as np
from encode import signals,signal_id,SUBSET,blocks
from collect import A
from concurrent.futures import ThreadPoolExecutor
from scipy.signal import resample_poly
from scipy.ndimage import gaussian_filter1d,uniform_filter
import time
import sys
import librosa

SONIC=SUBSET.parent/'sonic'
R=ROOT/'ridges'
PITCHES=librosa.mel_frequencies(n_mels=130,fmin=20,fmax=16000)[1:-1]
RETAIN=(PITCHES>=120)&(PITCHES<=3800)
SIG=H(''.join(hashfile(f) for f in [Path(__file__),A/'encode.py',ROOT/'bridge/song.py',R/'dictionary.sha256']))


def unit(v):
    return v/np.maximum(1.e-7,np.linalg.norm(v,axis=-1,keepdims=True))


def bank():
    check(R/'dictionary.sha256')
    with np.load(R/'dictionary.npz') as h:
        grid=h['frequency']
        ix=(grid>140)&(grid<3400)
        model=unit(np.mean(unit(h['on'][ix].astype('f'))-unit(h['off'][ix].astype('f')),axis=1))
    return grid[ix],model


def prepare(pair):
    from song import spec
    x,sr=pair
    y=resample_poly(x,32000,sr)
    n=len(y)
    assert 0<n<=320000
    # The first and last segments cover only this waveform. Use a cyclic continuation for very short sounds.
    if n<=160000:
        starts=[0]
        waves=np.resize(y,(1,160000))
    else:
        starts=[0,n-160000]
        waves=np.stack([y[:160000],y[-160000:]])
    a=spec(waves,32000)[:,:,:1000]
    assert a.shape==(len(starts),128,1000)
    w=a[:,RETAIN,:]
    rough=gaussian_filter1d(w,4,axis=1)
    height=np.quantile(w,.25,axis=2,keepdims=True)
    d1=w-height
    d1-=np.median(d1,axis=1,keepdims=True)
    # Increase local peaks while keeping sustained pitched events visible.
    q=1.3*(w-rough)+.95*d1-27.
    a.fill(-40.)
    a[:,RETAIN]=np.clip(q,-40.,0.)
    return a,n


def sequence(z,n):
    # Output every 25 ms. For two windows, choose the center-nearest frame.
    count=max(1,int(np.ceil(n/800)))
    if len(z)==1:return z[0,:count]
    middle=count//2
    return np.concatenate([z[0,:middle],z[1,-(count-middle):]])


def measure(net,tones,prepared):
    from song import embed
    f,template=tones
    power=np.concatenate([w for w,n in prepared])
    hidden=embed(net,power,decoder=False).reshape(len(power),1000,1536)
    # This is the only model output used for the latent condition.
    direct=unit(hidden)@template.T
    nearest=np.argmin(abs(PITCHES[RETAIN,None]-f[None,:]),axis=0)
    mel=power[:,RETAIN].transpose(0,2,1)[:,:,nearest]
    def reduce(a):
        return a.reshape(len(a),200,5,len(f)).mean(2)
    source=reduce(direct);baseline=reduce(mel)
    k=0
    for data,n in prepared:
        sel=slice(k,k+len(data))
        a=sequence(source[sel],n)
        b=sequence(baseline[sel],n)
        assert a.shape==b.shape and len(a)<=400
        yield np.stack((a,b)).astype('f2')
        k+=len(data)
    assert k==len(power)


def read(net,stream,tones,pool):
    for items in blocks(stream,20):
        for group in blocks(pool.map(prepare,items),3):
            yield from measure(net,tones,group)


def run(test=False):
    from song import setup
    from zero.collect_release import digest
    net=setup();tones=bank()
    SONIC.mkdir(exist_ok=True)
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        if test:
            t=np.arange(10*16000)/16000
            bands=[300,480,730,970,1390,1750]
            rng=np.random.default_rng(405)
            stream=[(np.asarray(.02*rng.standard_normal(len(t))+.10*((t>=2)&(t<4.5))*np.sin(2*np.pi*b*t),dtype='f'),16000) for b in bands]
            for b,pair in zip(bands,read(net,stream,tones,pool),strict=True):
                for matrix in pair:
                    contrast=matrix[90:170].astype('f').mean(0)-matrix[5:65].astype('f').mean(0)
                    hz=tones[0][contrast.argmax()]
                    print(b,'best',round(hz,2),'margin',round(float(contrast.max()),5))
                    assert abs(np.log2(hz/b))<.18
            return
        for path in sorted(SUBSET.glob('*/view.json'),key=lambda p:-int(p.parent.name)):
            meta=jread(path)
            rows=[r for r in meta['rows'] if r['task'] in ('hiceas','humbugdb')]
            need={signal_id(r):r['key'] for r in rows}
            target=SONIC/f'part-{int(path.parent.name):02d}.npz'
            side=target.with_suffix('.json')
            stamp=dict(signature=SIG,keys=list(need),waveforms=meta['waveforms'])
            if target.exists() and side.exists():
                assert jread(side)==dict(stamp,digest=digest(target))
                continue
            assert digest(path.parent/'waveforms.npz')==meta['waveforms']
            maps=dict(zip(need,read(net,signals(path.parent,need),tones,pool),strict=True))
            tmp=target.with_suffix('.part')
            with tmp.open('wb') as f:np.savez(f,**maps)
            tmp.replace(target)
            save(side,dict(stamp,digest=digest(target)),True)
            print(path.parent.name,len(need),'took',round(time.monotonic()-start,1),'s',flush=True)


if __name__=='__main__':
    run('test' in sys.argv)
