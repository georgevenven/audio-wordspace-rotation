"""Final SongMAE-layer trajectories and two direct controls for a pitch follow-up."""
from song import *
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import time
F0=['f0-mean-heldout-taxa','f0-mean-seen-taxa']
G=ROOT/'ridges'
CACHE=ROOT/'cache/ridges'
SYNTH=ROOT/'cache/ridge-audio'
RATE=32000


def examples():
    rng=np.random.default_rng(980732)
    for i in range(384):
        mode=['tone','slide','whistle','chord'][i%4]
        snr=[-6,6,18][(i//4)%3]
        duration=rng.uniform(.34,.72) if mode!='chord' else rng.uniform(1.,2.25)
        ratio=rng.uniform(.16,.5) if mode!='chord' else rng.uniform(.38,.72)
        offset=rng.uniform(-.13,.13)
        t=np.arange(round(duration*RATE))/RATE
        u=(t/duration-.5-offset)/ratio
        amp=np.clip((.5-abs(u))*12,0,1)**1.5
        central=np.exp(rng.uniform(np.log(230),np.log(10900)))
        slide=0
        if mode=='slide':slide=rng.uniform(.10,.65)*rng.choice([-1,1])
        if mode=='whistle':central=rng.uniform(2600,11000)
        if mode=='chord':central=rng.uniform(140,1200)
        f=central*(1+slide*np.clip(u,-.5,.5))
        f+=.02*central*np.sin(8*np.pi*u)
        angle=2*np.pi*np.cumsum(f)/RATE
        voice=np.sin(angle)
        if mode=='chord':
            voice=.60*voice+np.sin(2*angle)+.6*np.sin(3*angle)+.42*np.sin(4*angle)
        signal=voice*amp
        signal/=signal[amp>.5].std()
        noise=rng.normal(size=len(t))
        floor=np.fft.rfftfreq(len(noise),1/RATE).clip(60)
        noise=np.fft.irfft(np.fft.rfft(noise)/floor**rng.uniform(0,.85),n=len(noise))
        noise/=noise.std()
        if mode=='whistle':
            interferer=np.sin(2*np.pi*t*rng.uniform(170,1400)+rng.uniform(0,2*np.pi))
            noise+=3.*interferer
            noise/=noise.std()
        x=signal+10**(-snr/20)*noise
        x=(.85*x/abs(x).max()).astype('f')
        yield str(i).zfill(4),x,dict(mode=mode,snr=snr,answer=round(float(np.mean(f[np.abs(u)<.5])),4))


def synthesize():
    SYNTH.mkdir(exist_ok=True)
    answers={};files={}
    for item,y,info in examples():
        dest=SYNTH/(item+'.wav')
        if dest.exists():
            signal,s=load(dest)
            assert s==RATE and np.array_equal(y,signal)
        else:sf.write(dest,y,RATE,subtype='FLOAT')
        answers[item]=info;files[item]=hashfile(dest)
    save(G/'synthetic.json',answers)
    save(G/'waveforms.json',files)


def clip(p):
    x,s=load(p)
    m=spec(x,s)
    if m.shape[1]%1000==1 and m.shape[1]>1:m=m[:,:-1]
    return p,m


def paths():
    recordings={locate(r['paths'][0]) for t in F0 for r in jread(D/(t+'.json'))}
    assert len(recordings)==2656
    return sorted(SYNTH.glob('*.wav'))+sorted(recordings)


def extract():
    synthesize()
    CACHE.mkdir(exist_ok=True)
    allfiles=paths();assert len(allfiles)==2656+384
    dest=lambda p:CACHE/(p.stem+'.npz')
    todo=[p for p in allfiles if not dest(p).exists()]
    net=setup();start=time.time()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i in range(0,len(todo),160):
            files=todo[i:i+160]
            grouped=defaultdict(list);complete=defaultdict(list);mel={}
            for p,m in pool.map(clip,files):
                mel[p]=m
                for a in range(0,m.shape[1],1000):
                    v=m[:,a:a+1000]
                    grouped[v.shape[1]].append((p,a,v))
            for width,frames in grouped.items():
                for j in range(0,len(frames),4):
                    block=frames[j:j+4]
                    z,d=embed(net,np.stack([r[2] for r in block]))
                    for (p,t,_),h,y in zip(block,z,d,strict=True):
                        complete[p].append((t,h.reshape(width,-1).astype('f2'),y.astype('f2')))
            for p in files:
                x=sorted(complete[p])
                h=np.concatenate([a[1] for a in x]);y=np.concatenate([a[2] for a in x],axis=1)
                assert len(h)==y.shape[1]==mel[p].shape[1] and np.isfinite(h).all() and np.isfinite(y).all()
                with dest(p).with_suffix('.tmp').open('wb') as f:np.savez(f,z=h,decoder=y,mel=mel[p].astype('f2'))
                dest(p).with_suffix('.tmp').replace(dest(p))
            print(i+len(files),'/',len(todo),'elapsed',round(time.time()-start,1),'peak MB',int(torch.cuda.max_memory_allocated()/1e6),flush=True)
    keys={p.stem:hashfile(dest(p)) for p in allfiles}
    save(G/'encodings.json',keys,True)
    freeze(G/'encoding.sha256',[G/'encodings.json',G/'waveforms.json',G/'synthetic.json',Path(__file__),
          ROOT/'bridge/song.py',ROOT/'docs/ridges.md',*[D/(t+'.json') for t in F0]])


if __name__=='__main__':extract()
