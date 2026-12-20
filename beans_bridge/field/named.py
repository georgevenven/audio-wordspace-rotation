"""Probe only declared DCASE species and global ranks in independent two-second windows."""
from base import *
import perch
sys.path.insert(0,str(ROOT/'scenes'))
import birdnet
from scipy.signal import resample_poly,stft,istft
from scipy.ndimage import gaussian_filter1d,label,binary_closing
from concurrent.futures import ThreadPoolExecutor
import csv,time
AVIAN=ROOT/'sources/bn_labels.txt'
PERCH=perch.ASSET/'labels.csv'
BIRD_LABEL=[x.partition('_')[0] for x in AVIAN.read_text().splitlines()]
with PERCH.open() as f:PERCH_LABEL=[r[0] for r in list(csv.reader(f))[1:]]
assert len(PERCH_LABEL)==14795 and len(BIRD_LABEL)==6522
SPECIES=['Setophaga ruticilla','Setophaga castanea','Setophaga caerulescens','Coloeus monedula',
         'Suricata suricatta','Spizella passerina','Geothlypis trichas','Catharus minimus',
         'Crocuta crocuta','Crocuta crocuta','Seiurus aurocapilla',None,'Pheucticus ludovicianus',
         'Passerculus sandwichensis','Suricata suricatta','Crocuta crocuta','Catharus ustulatus',
         'Zonotrichia albicollis']
UNIQUE=list(dict.fromkeys(x for x in SPECIES if x is not None))
BIRDS=[x for x in UNIQUE if x not in ['Suricata suricatta','Crocuta crocuta']]
assert len(UNIQUE)==14 and len(BIRDS)==12
BID=[BIRD_LABEL.index('Corvus monedula' if x=='Coloeus monedula' else x) for x in BIRDS]
PID=[PERCH_LABEL.index(x) for x in UNIQUE]
INPUTS=[FIELD/'base.py',Path(__file__),ROOT/'bridge/perch.py',ROOT/'scenes/birdnet.py',AVIAN]


def labels():
    return dict(species=SPECIES,task_names=LABELS['dcase'],perch=UNIQUE,birdnet=BIRDS,perch_id=PID,
            birdnet_id=BID,perch_sha=hashfile(PERCH),config=hashfile(CONFIG))


def normalize(x):
    a=x-x.mean(-1,keepdims=True)
    return (a*(.25/np.maximum(abs(a).max(-1,keepdims=True),1.e-8))).astype('f')


def acoustic(wave):
    f,t,z=stft(wave,16000,nperseg=512,noverlap=432)
    p=abs(z);floor=np.quantile(p,.30,axis=1)[:,None]
    rng=np.random.default_rng(1759)
    noise=stft(rng.standard_normal(len(wave)),16000,nperseg=512,noverlap=432)[2]
    stationary=istft(noise*floor,16000,nperseg=512,noverlap=432)[1][:len(wave)]
    eps=max(float(p.max())*1.e-5,1.e-9)
    excess=20*np.log10((p+eps)/(floor+eps))
    contrast=(20*np.log10(p+eps)+.7*excess)
    contrast[f<110]=-300.
    peak=contrast.argmax(0)
    h=contrast[peak,np.arange(len(t))]
    confidence=gaussian_filter1d(h,1.4)
    threshold=max(np.quantile(confidence,.33)+8,confidence.max()-19)
    active=confidence>=threshold
    groups,n=label(binary_closing(active,structure=np.ones(5)))
    out=[]
    for j in range(1,n+1):
        times=np.flatnonzero((groups==j)&active)
        if len(times)<4:continue
        r=f[peak[times]]
        duration=round(1000*(t[times[-1]]-t[times[0]]+.005))
        tones=[round(np.median(b)/50)*50 for b in np.array_split(r,3)]
        concentration=np.mean(np.max(p[:,times]**2,axis=0)/(p[:,times]**2).sum(0).clip(1.e-12))
        out.append([round(float(confidence[times].max()),1),round(t[times[0]]*1000),duration,tones,round(float(concentration),2)])
    notes=[[b,c,d,e] for _,b,c,d,e in sorted(out,reverse=True)[:4]]
    return stationary.astype('f'),dict(total=len(out),notes=notes)


def views(x):
    background,notes=acoustic(x)
    slow=resample_poly(x,4,3)
    raw=[]
    for a in [x,slow,background]:
        # The two systems need different sample rates and context lengths.
        pa=np.resize(resample_poly(a,2,1),160000)
        ba=np.resize(resample_poly(a,3,1),144000)
        raw.append((pa,ba))
    p,b=zip(*raw)
    return normalize(np.stack(p)),normalize(np.stack(b)),notes


def statistics(logits,indices):
    assert np.isfinite(logits).all()
    x=logits[:,indices]
    rank=np.stack([np.sum(logits>w[:,None],axis=1)+1 for w in x.T],axis=1)
    return dict(value=x.astype(float).round(5).tolist(),rank=rank.tolist(),
           maximum=logits.max(1).astype(float).round(5).tolist())


def main(test):
    if test:sections=[partial('dcase',64)]
    else:
        files=fileset('dcase');sections=batches('dcase')
        directory=cache_dir('dcase',INPUTS+[Z/'release.sha256',PERCH])
    pc=perch.session();bn=birdnet.session()
    assert pc.get_providers()[0]==bn.get_providers()[0]=='CUDAExecutionProvider'
    t0=time.monotonic();n=0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for keys,signals in sections:
            n+=len(keys)
            if not test and (directory/(keys[0]+'.json')).exists():continue
            out={}
            for start in range(0,len(keys),3):
                k=keys[start:start+3]
                perch_data,bird_data,notes=zip(*pool.map(views,signals[start:start+3]))
                p=pc.run(['label'],{'inputs':np.concatenate(perch_data)})[0]
                b=birdnet.predict(bn,np.concatenate(bird_data))
                assert p.shape==(3*len(k),14795) and b.shape==(3*len(k),6522)
                for j,key in enumerate(k):
                    r=slice(3*j,3*j+3)
                    out[key]=dict(perch=statistics(p[r],PID),birdnet=statistics(b[r],BID),events=notes[j])
            if test:save(ROOT/'cache/dcase-probe.json',out)
            else:save_batch(directory,keys[0],out)
            print(n,'DCASE windows',round(time.monotonic()-t0,1),'s',flush=True)
    if test:return
    merged=finish(directory,files)
    dest=FIELD/'named.json';save(dest,merged,True)
    config=FIELD/'mapping.json';save(config,labels())
    commit('named',[*INPUTS,dest,config])


if __name__=='__main__':main('test' in sys.argv)
