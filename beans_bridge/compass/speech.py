"""A small synthetic dictionary, plus a blind input table for the four public words."""
from common import *
from itertools import product
from scipy.signal import resample_poly
import io,tarfile
import numpy as np
import ctypes as ct
import soundfile as sf
J=ROOT/'compass'
STORE=ROOT/'cache/compass'
LEX=['up','right','down','left']
DIRECTIONS=4
TEST=STORE/'test.tar.gz'
HUBERT=ROOT/'models/hubert_fairseq_base_ls960.pth'
TEST_HASH='cc2a00c1147c2254e9be3fa0f779d8c17421dc349b86366567a8edfa9acd51df'
MODEL_HASH='2809382725ea3b9b3d62c8e94168d7587923603cca5e05e50ed3fb65502c5b75'
LIB=Path('/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1')
VOICES=['en-us','en','en+m2','en+f3','en-us+m3','en+f1']
RATES=[135,175,210];PITCHES=[35,65]

def dictionary():
    engine=ct.CDLL(str(LIB))
    sr=engine.espeak_Initialize(2,0,None,0)
    assert sr>0
    parts=[]
    @ct.CFUNCTYPE(ct.c_int,ct.POINTER(ct.c_int16),ct.c_int,ct.c_void_p)
    def collect(wav,n,events):
        if wav and n:parts.append(np.ctypeslib.as_array(wav,(n,)).copy())
        return 0
    engine.espeak_SetSynthCallback(collect)
    signals={};meta={}
    for word,voice,rate,pitch in product(LEX,VOICES,RATES,PITCHES):
        assert engine.espeak_SetVoiceByName(voice.encode())==0,voice
        assert engine.espeak_SetParameter(1,rate,0)==0 and engine.espeak_SetParameter(3,pitch,0)==0
        parts.clear()
        assert engine.espeak_Synth(word.encode(),len(word)+1,0,1,0,1,None,None)==0
        y=resample_poly(np.concatenate(parts).astype('f')/32768.,16000,sr)
        assert 1200<len(y)<24000 and np.isfinite(y).all() and np.max(np.abs(y))>.01
        k=H(f'{word}|{voice}|{rate}|{pitch}')[:20]
        signals[k]=y
        meta[k]=dict(word=word,voice=voice,rate=rate,pitch=pitch,sha=H(y.tobytes()))
    engine.espeak_Terminate()
    return signals,meta

def public():
    assert hashfile(TEST)==TEST_HASH
    with tarfile.open(TEST) as arc:
        for item in arc:
            p=Path(item.name)
            if not item.isfile() or p.parent.name not in LEX or p.suffix!='.wav':continue
            raw=arc.extractfile(item).read()
            y,sr=sf.read(io.BytesIO(raw),dtype='float32')
            assert sr==16000 and y.ndim==1 and 500<=len(y)<=16000 and np.isfinite(y).all()
            k=rank('compass-track',H(raw)+p.name)[:24]
            yield k,y,dict(word=p.parent.name,group=rank('compass-speaker',p.name.split('_nohash_')[0])[:20],sha=H(raw))

def store(p,w):
    if p.exists():assert jread(p)==w
    else:save(p,w,True)

def main():
    STORE.mkdir(exist_ok=True,parents=True)
    assert hashfile(HUBERT)==MODEL_HASH
    synth,meta=dictionary()
    query={};key={}
    for k,s,v in public():
        assert k not in query
        query[k]=s;key[k]=v
    assert len(query)==1639 and len({v['group'] for v in key.values()})==229
    print('synthetic',len(synth),'natural',len(query),'groups',len({v['group'] for v in key.values()}))
    print('pitch and rate variation in samples',min(map(len,synth.values())),max(map(len,synth.values())))
    origin=dict(test=TEST_HASH,checkpoint=MODEL_HASH,library=hashfile(LIB),training='none',observations=len(query))
    store(J/'source.json',origin)
    store(J/'key.json',{k:key[k] for k in sorted(key)})
    store(J/'synthetic.json',meta)
    for tag,files in [('test',query),('synthetic',synth)]:
        dest=STORE/(tag+'.npz')
        if dest.exists():
            with np.load(dest) as f:
                assert f.files==sorted(files)
                assert all(np.array_equal(f[k],v) for k,v in files.items())
        else:np.savez(dest,**{k:files[k] for k in sorted(files)})
    freeze(J/'design.sha256',[Path(__file__),ROOT/'docs/compass.md',J/'source.json',J/'key.json',J/'synthetic.json'])
if __name__=='__main__':main()
