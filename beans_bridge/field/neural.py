"""Detect latent movements in the directions of artificial tones. Only the input spectral normalization sees audio."""
from base import *
from song import setup,embed,spec
import time
from scipy.signal import resample_poly
from concurrent.futures import ThreadPoolExecutor
from tones import generate
import librosa
FEATURES=ROOT/'ridges'
SR=32000
INPUTS=[FIELD/'base.py',FIELD/'tones.py',Path(__file__),FEATURES/'dictionary.sha256',ROOT/'bridge/song.py']
FREQ=librosa.mel_frequencies(n_mels=130,fmin=20,fmax=16000)[1:-1]
BAND=(FREQ>=575)&(FREQ<=2600)


def unit(x):
    return x/np.maximum(1.e-7,np.linalg.norm(x,axis=-1,keepdims=True))


def dictionary():
    check(FEATURES/'dictionary.sha256')
    with np.load(FEATURES/'dictionary.npz') as r:
        f=r['frequency']
        keep=(f>=570)&(f<2750)
        on=unit(r['on'][keep].astype('f'))
        off=unit(r['off'][keep].astype('f'))
        return f[keep],unit((on-off).mean(1))


def representation(x):
    y=resample_poly(x,10,3)
    power=spec(y,SR)
    # Remove persistent frequencies and broad clicks before encoding.
    keep=power[BAND].copy()
    contrast=keep-np.quantile(keep,.3,axis=1,keepdims=True)
    contrast-=np.median(contrast,0,keepdims=True)
    power.fill(-40.)
    power[BAND]=np.clip(1.55*contrast-26,-40.,4.)
    return power


def encode(net,template,inputs):
    # The last hidden state, no decoder, entropy, species probabilities or salience mask.
    h=embed(net,inputs,decoder=False).reshape(len(inputs),801,-1)
    v=unit(h)
    # Retain a pitch response every 10 ms. Averaging is linear in centered responses.
    diff=v-v.mean(1,keepdims=True)
    field=diff@template.T
    return .5*(field[:,:-1:2]+field[:,1::2])


def run(mode):
    raw=mode=='corpus'
    if raw:
        meta=fileset('gibbon')
        out=cache_dir('neural',INPUTS+[Z/'release.sha256'])
        sections=batches('gibbon')
    elif mode=='test':
        out=ROOT/'cache';sections=[partial('gibbon',64)]
    else:
        out=ROOT/'cache'
        seed=0 if mode=='pilot' else 1
        names,samples,labels,levels=zip(*generate(seed,256))
        sections=[(list(names),np.stack(samples))]
    net=setup();freq,template=dictionary();start=time.monotonic()
    done=0;manifest={};seen=set()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for keys,data in sections:
            dest=out/((keys[0] if raw else 'field-'+mode)+'.npz')
            assert not set(keys)&seen
            seen.update(keys)
            done+=len(keys)
            if not raw or not dest.exists():
                responses=[]
                for j in range(0,len(keys),16):
                    x=np.stack(list(pool.map(representation,data[j:j+16])))
                    for k in range(0,len(x),4):responses.append(encode(net,template,x[k:k+4]))
                a=np.concatenate(responses).astype('f2')
                assert a.shape==(len(keys),400,len(freq)) and np.isfinite(a).all()
                with dest.with_suffix('.part').open('wb') as f:np.savez(f,hz=freq,keys=np.array(keys),activation=a)
                dest.with_suffix('.part').replace(dest)
            with np.load(dest) as d:assert list(d['keys'])==keys
            manifest[str(dest.relative_to(ROOT))]=hashfile(dest)
            print(mode,done,'x',len(freq),'time',round(time.monotonic()-start,1),flush=True)
    if raw:
        assert seen==meta.keys()
        p=FIELD/'activations.json';save(p,manifest)
        commit('activations',[p,*INPUTS])


if __name__=='__main__':run(sys.argv[1])
