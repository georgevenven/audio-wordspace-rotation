"""Read Glimmer's natural response to every continuous frame in a fresh sequence."""
import sys
import ctypes as ct
import time

import numpy as np
from scipy.special import logsumexp

from common import ROOT,H,hashfile,jread,check,freeze,save
sys.path.insert(0,str(ROOT/'syllables'))
from extract import F as SONG,COMPLETE
from stream import Stream,FP,IP,gguf,MODEL
from rotation import at,WORDS
from ask_song import prompt,bases,saved
from token_check import Vocabulary

F=ROOT/'song_states'
CACHE=ROOT/'cache/song_states'
CACHE.mkdir(exist_ok=True)
CONTROL='fork bag kite sand rice door cloud rain beach bell hill ice coin leaf cake ball bear field red bus cup box storm iron'.split()
MAIN=('full','random','projected','native')
EXTRA=('permuted','clock')
METHODS=[(c,r) for c in MAIN for r in (False,True)]+[(t,False) for t in EXTRA]
TRIALS=[(c,m,r) for c in COMPLETE for m,r in METHODS]
K=432


def name(clip,m,r):
    return clip+'-'+m+('-reversed' if r else '')


def vocabulary(v):
    words = [v.token(' '+w) for w in [*WORDS,*CONTROL]]
    assert len(set(words))==len(words)==48
    other = np.setdiff1d(np.arange(1024,195000),np.array(words))
    extras = np.random.default_rng(673343).choice(other,size=384,replace=False)
    return np.array([*words,*extras],dtype=np.int32)


def setup():
    source=[SONG/'inputs.sha256',SONG/'outputs.sha256']
    for p in source:
        check(p)
    with Vocabulary() as v:
        ids=vocabulary(v)
    layouts=jread(SONG/'rotations.json')
    turns=jread(SONG/'turns.json')
    plans={}
    for c,m,r in TRIALS:
        x,raw=signals(c,m,r)
        digest=H(x.tobytes())
        if not r:
            assert digest==layouts[c]['slots']['full' if m=='clock' else m]
        kind='full' if m=='clock' else 'bare'
        s=turns[c+'/'+kind]
        assert H(raw)==s['prompt_sha']
        plans[name(c,m,r)]=dict(sha=digest,prompt=s['prompt_sha'])
    entry=dict(words=WORDS,control=CONTROL,ids=ids.tolist(),cases=plans)
    p=F/'design.json'
    if p.exists():
        assert jread(p)==entry
    else:
        save(p,entry,True)
    print('Verified',len(plans),'song streams and',len(ids),'vocabulary rows')
    freeze(F/'inputs.sha256',[*source,p,F/'compile.sh',F/'readout.cpp',F/'read_frames.py',
        F/'parse_states.py',F/'assess.py',ROOT/'docs/song-states.md'])


class Listener(Stream):
    def __init__(self):
        self.context=4096
        self.closed=False
        self.lib=lib=ct.CDLL(str(F/'all_logits.so'))
        lib.begin_model.argtypes=[ct.c_char_p,ct.c_int]
        lib.tokenize.argtypes=[ct.c_char_p,IP,ct.c_int,ct.c_bool]
        lib.piece.argtypes=[ct.c_int,ct.c_char_p,ct.c_int]
        lib.start_frames.argtypes=[FP,ct.c_int,ct.c_int,FP]
        lib.observe_sequence.argtypes=[FP,ct.c_int,ct.c_int,IP,ct.c_int,IP,ct.c_int,FP,IP,FP]
        self.n=lib.begin_model(str(ROOT/'models'/MODEL).encode(),self.context)
        assert self.n==202048
        self.out=np.empty(self.n,dtype=np.float32)
        self.out_ptr=self.out.ctypes.data_as(FP)
        self.previously=self.tokens=self.calls=self.cached=0
        self.reader=gguf.GGUFReader(str(ROOT/'models'/MODEL))
        self.emb=next(x for x in self.reader.tensors if x.name=='token_embd.weight')
        self.dim=6656
        self.t0=time.monotonic()

    def series(self,x,pos,ids):
        assert x.flags.c_contiguous and x.dtype==np.float32
        assert ids.flags.c_contiguous and ids.dtype==np.int32
        pos=np.ascontiguousarray(pos,dtype=np.int32)
        values=np.empty((len(pos),len(ids)),np.float32)
        top=np.empty(len(pos),np.int32)
        rc=self.lib.observe_sequence(x.ctypes.data_as(FP),*x.shape,ids.ctypes.data_as(IP),len(ids),
                pos.ctypes.data_as(IP),len(pos),values.ctypes.data_as(FP),top.ctypes.data_as(IP),self.out_ptr)
        assert rc==0 and np.isfinite(values).all() and np.isfinite(self.out).all(),rc
        assert (top>=0).all() and (top<self.n).all()
        self.tokens+=len(x)
        self.calls+=1
        return values,top,self.out.copy()


def signals(c,m,r):
    frames=at(bases(c),'full' if m=='clock' else m,c)
    if r:
        frames=np.ascontiguousarray(frames[::-1])
    return frames,prompt(m!='clock')


def replay(g,x,positions,ids,values,tokens,out):
    checks=[]
    for j in [0,97,535,811,999]:
        copied=g.forward(x[:positions[j]+1])
        v=values[j]
        delta=float(np.max(np.abs(copied[ids]-v)))
        checks.append(dict(frame=j,gap=delta,same=bool(copied.argmax()==tokens[j])))
    final=g.forward(x)
    last=float(np.max(np.abs(out-final)))
    # GPU uses different kernels when prefilling a shorter prefix or many outputs.
    assert max(v['gap'] for v in checks)<.2 and last<.15,(checks,last)
    assert sum(v['same'] for v in checks)>=4,checks
    return dict(prefixes=checks,final_delta=last,final_same=bool(final.argmax()==out.argmax()))


def one(g,clip,m,r,ids,old,verify=False):
    frames,raw=signals(clip,m,r)
    x=g.fill(raw,frames)
    pos=g.arrangement(raw)[1]
    v,top,out=g.series(x,pos,ids)
    result=dict(sha=H(frames.tobytes()),input_sha=H(x.tobytes()),prompt=H(raw),token=int(out.argmax()),
                probability=float(np.exp(out.max()-logsumexp(out.astype(float)))))
    if not r and m in ('full','clock'):
        record = old[clip,'full' if m=='clock' else 'bare']
        assert record['sha']==result['input_sha']
        result['repeat']=bool(result['token']==record['tokens'][0])
        result['diff']=abs(result['probability']-record['first_probability'])
        assert result['diff']<.02
    if verify:
        result['check']=replay(g,x,pos,ids,v,top,out)
    if r:
        v,top=v[::-1].copy(),top[::-1].copy()
    return dict(logits=v,winners=top),result


def main():
    check(F/'inputs.sha256')
    prior=saved(SONG/'outputs.jsonl')
    plan=jread(F/'design.json')
    observations=F/'readings.json'
    done=jread(observations) if observations.exists() else {}
    with Listener() as g:
        ids=vocabulary(g)
        assert ids.tolist()==plan['ids']
        for i,(clip,m,r) in enumerate(TRIALS,1):
            label=name(clip,m,r)
            dest=CACHE/(label+'.npz')
            expected=plan['cases'].pop(label)
            if label in done:
                assert all(done[label][k]==v for k,v in expected.items()) and hashfile(dest)==done[label]['stored']
                continue
            values,info=one(g,clip,m,r,ids,prior,verify=(clip=='Z1' or (clip in ('B1','C1') and m=='full')))
            assert all(info[k]==v for k,v in expected.items())
            with dest.with_suffix('.partial').open('wb') as f:
                np.savez(f,**values)
            dest.with_suffix('.partial').replace(dest)
            info['stored']=hashfile(dest)
            done[label]=info
            save(observations,done)
            print(i,'/',len(TRIALS),label,info.get('diff',''),g.report())
    assert len(done)==120 and not plan['cases']
    freeze(F/'observed.sha256',[F/'inputs.sha256',observations])


if __name__=='__main__':
    setup() if 'plan' in sys.argv else main()
