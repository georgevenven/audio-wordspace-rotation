"""Verify the original multi-position logits by a separate fixed-shape, causal read."""
import ctypes as ct
import sys
import time

import numpy as np
from scipy.special import logsumexp

from common import ROOT,H,jread,save,freeze,hashfile,check
sys.path[:0]=[str(ROOT/p) for p in ('song_states','syllables','song_gate')]
import read_frames as states
import slots as gate
from stream import IP,FP,MODEL,gguf

F=ROOT/'song_batches'


class Checked(states.Listener):
    def __init__(self):
        self.context=4096
        self.closed=False
        self.lib=lib=ct.CDLL(str(F/'prefix.so'))
        lib.begin_model.argtypes=[ct.c_char_p,ct.c_int]
        lib.tokenize.argtypes=[ct.c_char_p,IP,ct.c_int,ct.c_bool]
        lib.piece.argtypes=[ct.c_int,ct.c_char_p,ct.c_int]
        lib.start_frames.argtypes=[FP,ct.c_int,ct.c_int,FP]
        lib.observe_sequence.argtypes=[FP,ct.c_int,ct.c_int,IP,ct.c_int,IP,ct.c_int,FP,IP,FP]
        lib.fixed_prefix.argtypes=[FP,ct.c_int,ct.c_int,IP,ct.c_int,ct.c_int,FP]
        self.n=lib.begin_model(str(ROOT/'models'/MODEL).encode(),self.context)
        assert self.n==202048
        self.out=np.empty(self.n,dtype=np.float32)
        self.out_ptr=self.out.ctypes.data_as(FP)
        self.previously=self.tokens=self.calls=self.cached=0
        self.reader=gguf.GGUFReader(str(ROOT/'models'/MODEL))
        self.emb=next(x for x in self.reader.tensors if x.name=='token_embd.weight')
        self.dim=6656
        self.t0=time.monotonic()

    def fixed(self,x,positions,j):
        assert x.flags.c_contiguous and x.dtype==np.float32
        positions=np.ascontiguousarray(positions,dtype=np.int32)
        end=int(positions[j])
        rc=self.lib.fixed_prefix(x.ctypes.data_as(FP),*x.shape,positions.ctypes.data_as(IP),
                                 len(positions),end,self.out_ptr)
        assert rc==0 and np.isfinite(self.out).all(),rc
        self.tokens+=min(len(x),512*((end//512)+1))
        self.calls+=1
        return self.out.copy()

    def verify(self,x,pos,ids,values,tokens,out,steps):
        findings=[]
        for j in steps:
            masked=self.fixed(x,pos,j)
            delta=float(np.max(np.abs(masked[ids]-values[j])))
            assert delta<.0001 and masked.argmax()==tokens[j],(j,delta,masked.argmax(),tokens[j])
            short=self.forward(x[:pos[j]+1]).copy()
            y=short[ids]
            err=float(np.max(np.abs(y-values[j])))
            findings.append(dict(frame=j,fixed=delta,gap=err,same=bool(short.argmax()==tokens[j]),
                relative=float(np.linalg.norm(y-values[j])/np.linalg.norm(y)),
                correlation=float(np.corrcoef(y,values[j])[0,1])))
        final=self.forward(x).copy()
        gap=float(np.max(np.abs(final-out)))
        p=float(np.exp(final.max()-logsumexp(final.astype(float))))
        passed=bool(max(t['gap'] for t in findings)<.2 and gap<.15 and
                    sum(t['same'] for t in findings)>=len(steps)-1)
        return dict(prefixes=findings,final_delta=gap,final_same=bool(final.argmax()==out.argmax()),
              short_guard=passed,ordinary_first=int(final.argmax()),ordinary_probability=p)


def register():
    deps=[states.F/'inputs.sha256',gate.F/'inputs.sha256',F/'audit.cpp',F/'checked.py',F/'compile.sh',
          F/'first-failure.txt',ROOT/'docs/song-batches.md']
    check(deps[0])
    check(deps[1])
    freeze(F/'revision.sha256',deps)


def store(path,arrays):
    with path.with_suffix('.partial').open('wb') as f:
        np.savez(f,**arrays)
    path.with_suffix('.partial').replace(path)
    return hashfile(path)


def state_read():
    check(states.F/'inputs.sha256')
    prior=states.saved(states.SONG/'outputs.jsonl')
    plan=jread(states.F/'design.json')
    observations=states.F/'readings.json'
    done=jread(observations) if observations.exists() else {}
    with Checked() as g:
        ids=states.vocabulary(g)
        assert ids.tolist()==plan['ids']
        for i,(clip,m,r) in enumerate(states.TRIALS,1):
            label=states.name(clip,m,r)
            dest=states.CACHE/(label+'.npz')
            expected=plan['cases'].pop(label)
            if label in done:
                assert all(done[label][k]==v for k,v in expected.items()) and hashfile(dest)==done[label]['stored']
                continue
            frames,raw=states.signals(clip,m,r)
            x=g.fill(raw,frames)
            pos=g.arrangement(raw)[1]
            logits,top,out=g.series(x,pos,ids)
            info=dict(sha=H(frames.tobytes()),input_sha=H(x.tobytes()),prompt=H(raw),token=int(out.argmax()),
                        probability=float(np.exp(out.max()-logsumexp(out.astype(float)))))
            assert all(info[k]==v for k,v in expected.items())
            standard=not r and m in ('full','clock')
            if standard:
                rec=prior[clip,'full' if m=='clock' else 'bare']
                assert rec['sha']==info['input_sha']
                info.update(repeat=bool(rec['tokens'][0]==info['token']),
                    diff=abs(info['probability']-rec['first_probability']))
            if clip=='Z1' or (clip in ('B1','C1') and m=='full'):
                proof=g.verify(x,pos,ids,logits,top,out,[0,97,535,811,999])
                info['check']=proof
                if standard:
                    assert proof['ordinary_first']==rec['tokens'][0]
                    assert abs(proof['ordinary_probability']-rec['first_probability'])<1.e-6
            if r:
                logits,top=logits[::-1].copy(),top[::-1].copy()
            info['stored']=store(dest,dict(logits=logits,winners=top))
            done[label]=info
            save(observations,done)
            print(i,'/',len(states.TRIALS),label,info.get('diff',''),g.report())
    assert len(done)==120 and not plan['cases']
    freeze(states.F/'observed.sha256',[F/'revision.sha256',states.F/'inputs.sha256',observations])


def gate_read():
    check(gate.F/'inputs.sha256')
    table,words,sites=gate.vocabulary()
    plan=jread(gate.F/'inputs.json')
    assert table.tolist()==plan['ids']
    p=gate.F/'observations.json'
    done=jread(p) if p.exists() else {}
    with Checked() as g:
        for clip in gate.COMPLETE:
            for k,meta,x,pos,d in gate.inputs(clip,words,sites):
                dest=gate.CACHE/(k.replace('/','_')+'.npz')
                assert plan['trials'].pop(k)==meta
                if k in done:
                    assert done[k]['stored']==hashfile(dest)
                    continue
                v,top,out=g.series(x,pos,table)
                proof=g.verify(x,pos,table,v,top,out,[0,413,999]) if clip=='Z1' else None
                if proof:
                    proof['gate_guard']=max(t['gap'] for t in proof['prefixes'])<.25
                name=store(dest,dict(logits=v,top=top,coordinate=d))
                done[k]=dict(stored=name,checks=proof)
                save(p,done)
                print(k,len(done),'/',len(done)+len(plan['trials']),g.report())
    assert not plan['trials'] and len(done)==168
    freeze(gate.F/'observed.sha256',[F/'revision.sha256',gate.F/'inputs.sha256',p])


if __name__=='__main__':
    if 'plan' in sys.argv:
        register()
    else:
        check(F/'revision.sha256')
        {'states':state_read,'gate':gate_read}[sys.argv[1]]()
