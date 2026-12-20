"""Copy selected timing channels without changing the language model or its inputs."""
from functools import lru_cache
import ctypes as ct
import sys
import time

import numpy as np
from scipy.special import logsumexp

from common import ROOT,H,hashfile,check,freeze,save,jread
sys.path.insert(0,str(ROOT/'syllables'))
from stream import Stream,FP,IP,gguf,MODEL
from ask_song import prompt,cases,saved,bases
from extract import F as SONG,COMPLETE
from rotation import at

F = ROOT/'song_attention'
CACHE = ROOT/'cache/song_attention'
GROUPS = ('selected','matched','random','mass')
BANK = ('bare','full','random','projected','native','permuted','delayed')
PER_HEAD=128
CACHE.mkdir(exist_ok=True)


def sites():
    old = jread(ROOT/'heads/selection.json')['heads']
    old['mass'] = jread(ROOT/'heads/mass-control.json')['heads']
    allsites = sorted({tuple(p) for g in GROUPS for p in old[g]})
    groups = {g:[allsites.index(tuple(p)) for p in old[g]] for g in GROUPS}
    assert len(allsites)==62 and all(len(v)==16 for v in groups.values())
    return np.array(allsites,np.int32),groups


def register():
    files = [ROOT/k for k in ('heads/selected.sha256','heads/inputs.sha256','syllables/outputs.sha256',
              'syllables/inputs.sha256','docs/song-attention.md','song_attention/compile.sh',
              'song_attention/capture.cpp','song_attention/observe.py','song_attention/measure.py')]
    for p in files:
        if p.suffix=='.sha256':
            check(p)
    pos,groups=sites()
    data = dict(sites=pos.tolist(),groups=groups,source=hashfile(SONG/'turns.json'))
    target=F/'sites.json'
    if target.exists():
        assert jread(target)==data
    else:
        save(target,data)
    freeze(F/'plan.sha256',[*files,target])
    print('Selected channels fixed before inspecting any song attention weights.',len(pos))


class Observer(Stream):
    def __init__(self):
        self.context=4096
        self.closed=False
        self.lib=lib=ct.CDLL(str(F/'observation.so'))
        lib.begin_model.argtypes=[ct.c_char_p,ct.c_int]
        lib.tokenize.argtypes=[ct.c_char_p,IP,ct.c_int,ct.c_bool]
        lib.piece.argtypes=[ct.c_int,ct.c_char_p,ct.c_int]
        lib.capture_frames.argtypes=[FP,ct.c_int,ct.c_int,FP,IP,ct.c_int,FP,FP,FP,FP]
        self.n=lib.begin_model(str(ROOT/'models'/MODEL).encode(),self.context)
        assert self.n==202048
        self.previously=self.tokens=self.calls=self.cached=0
        self.out=np.empty(self.n,dtype=np.float32)
        self.out_ptr=self.out.ctypes.data_as(FP)
        self.reader=gguf.GGUFReader(str(ROOT/'models'/MODEL))
        self.emb=next(t for t in self.reader.tensors if t.name=='token_embd.weight')
        self.dim=6656
        self.t0=time.monotonic()

    def observe(self,x,locations):
        assert x.dtype==np.float32 and x.flags.c_contiguous and len(x)<2048
        assert locations.dtype==np.int32 and locations.flags.c_contiguous
        fields = [np.empty((len(locations),len(x),PER_HEAD),np.float32) for _ in range(4)]
        rc = self.lib.capture_frames(x.ctypes.data_as(FP),*x.shape,self.out_ptr,
                       locations.ctypes.data_as(IP),len(locations),*[a.ctypes.data_as(FP) for a in fields])
        assert rc==0,rc
        assert all(np.isfinite(v).all() for v in fields)
        self.calls+=1
        self.tokens+=len(x)
        return self.out.copy(),fields


def read_channels(fields,where,groups):
    """Softmax runs over all accessible text and audio. Only then gather the desired submatrix."""
    q,k,v,o=fields
    assert len(where)==1000
    n = q.shape[1]
    take = np.unique(np.r_[where[::100],0,510,511,512,513,1022,1023,1024,1025,n-2,n-1])
    checked = np.union1d(where,take)
    guide = np.searchsorted(checked,take)
    music = np.searchsorted(checked,where)
    future = np.arange(n)[None,:]>checked[:,None]
    causal = np.tri(len(where),dtype=bool)
    values = {field:np.zeros((len(GROUPS),1000,1000),np.float32) for field in ('weights','dots')}
    k16,v16 = [x.astype(np.float16).astype(np.float32) for x in (k,v)]
    error=[]
    for h in range(len(q)):
        s = (q[h,checked]@k16[h].T)/np.float32(np.sqrt(PER_HEAD))
        raw = s[np.ix_(music,where)]
        raw[~causal]=0
        s[future]=-np.inf
        s-=s.max(axis=1,keepdims=True)
        np.exp(s,out=s)
        s/=s.sum(axis=1,keepdims=True)
        weights = s[np.ix_(music,where)]
        assert not np.any(weights[~causal])
        replay=s[guide]@v16[h]
        error.append(float(np.linalg.norm(replay-o[h,take])/max(1.e-8,np.linalg.norm(o[h,take]))))
        for j,g in enumerate(GROUPS):
            if h in groups[g]:
                values['weights'][j]+=weights/len(groups[g])
                values['dots'][j]+=raw/len(groups[g])
    assert max(error)<.01,(max(error),int(np.argmax(error)))
    # Compact continuous observations retained solely for subsequent, untrained readout studies.
    for key,field in [('query',q),('key',k16),('attended',o)]:
        values[key] = np.stack([a[:,where].transpose(1,0,2) for a in
            [field[groups[g]] for g in ('selected','matched')]]).astype('f2')
        assert np.isfinite(values[key]).all()
    return values,dict(max_relative=max(error),mean_relative=float(np.mean(error)),times=take.tolist())


def file_for(c,a):
    return CACHE/f'{c}-{a}.npz'


def capture(g,c,a,old,locations,groups):
    raw=prompt(a=='bare')
    signals=at(bases(c),a,c)
    x=g.fill(raw,signals)
    where=g.arrangement(raw)[1]
    assert H(x.tobytes())==old['sha'] and H(signals.tobytes())==old['slot_sha']
    logits,fields = g.observe(x,locations)
    first=int(logits.argmax())
    p=float(np.exp(float(logits[first])-logsumexp(logits.astype(float))))
    diff=abs(p-old['first_probability'])
    assert first==old['tokens'][0] and diff<.005,(c,a,first,old['tokens'][0],diff)
    data,quality=read_channels(fields,where,groups)
    data['positions']=where
    target=file_for(c,a)
    temp=target.with_suffix('.partial')
    with temp.open('wb') as f:
        np.savez(f,**data)
    temp.replace(target)
    return dict(sha=hashfile(target),input_sha=old['sha'],token=first,probability=p,
                probability_difference=diff,**quality)


def main():
    check(F/'plan.sha256')
    locations,groups=sites()
    old = saved(SONG/'outputs.jsonl')
    output=F/'observations.json'
    records=jread(output) if output.exists() else {}
    with Observer() as g:
        for i,(c,a) in enumerate(((c,a) for c in COMPLETE for a in BANK),1):
            name=c+'/'+a
            if name in records:
                assert hashfile(file_for(c,a))==records[name]['sha']
                continue
            info=capture(g,c,a,old[c,a],locations,groups)
            records[name]=info
            save(output,records)
            print(i,'/',84,c,a,'relative error',round(info['max_relative'],6),g.report())
    assert len(records)==84 and set(records)=={c+'/'+a for c,a in cases()}
    freeze(F/'observed.sha256',[F/'plan.sha256',output])


if __name__=='__main__':
    register() if 'plan' in sys.argv else main()
