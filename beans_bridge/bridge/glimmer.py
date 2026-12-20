"""Constrained local Glimmer classifier. Shared prefixes must match token for token."""
import ctypes as ct
import sys,re,time,math
from pathlib import Path
import numpy as np
import jinja2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
MODEL='Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf'
SHA='ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91'
def template():
    source=(ROOT/'sources/chat_template.jinja').read_text()
    # Generation markers only record text spans and emit no characters.
    source=re.sub(r'{%-?\s*(?:end)?generation\s*-?%}','',source)
    tmpl=jinja2.Environment(trim_blocks=True,lstrip_blocks=True).from_string(source)
    return tmpl
TMPL=template()
def render(prompt,system=None,prefix=''):
    assert all('<|' not in x for x in (prompt,system or '',prefix))
    messages=([dict(role='system',content=system)] if system else [])+[dict(role='user',content=prompt)]
    s=TMPL.render(messages=messages,add_generation_prompt=True,current_date='2026-12-19',reasoning_effort='low',bos_token='<|begin_of_text|>')
    assert s.endswith('<|start|>assistant')
    return s+' to=user<|message|>'+prefix
class Glimmer:
    def __init__(self,context=4096):
        self.context=context;self.closed=False
        self.lib=lib=ct.CDLL(str(ROOT/'tools/read.so'))
        ip=ct.POINTER(ct.c_int);fp=ct.POINTER(ct.c_float)
        lib.begin_model.argtypes=[ct.c_char_p,ct.c_int]
        lib.tokenize.argtypes=[ct.c_char_p,ip,ct.c_int,ct.c_bool]
        lib.piece.argtypes=[ct.c_int,ct.c_char_p,ct.c_int]
        lib.infer.argtypes=[ip,ct.c_int,fp]
        self.n=lib.begin_model(str(ROOT/'models'/MODEL).encode(),context)
        assert self.n==202048,self.n
        self.out=np.empty(self.n,dtype=np.float32)
        self.out_ptr=self.out.ctypes.data_as(fp)
        self.previously=0; self.tokens=0; self.calls=0; self.cached=0
        self.t0=time.monotonic()
        assert len(self.toks('<|start|><|eom|><|eot|><|message|><|begin_of_text|>'))==5
    def toks(self,s,special=True):
        a=np.empty(max(4,len(s.encode())+5),dtype=np.int32)
        n=self.lib.tokenize(s.encode(),a.ctypes.data_as(ct.POINTER(ct.c_int)),len(a),special)
        assert n>=0,n
        return a[:n]
    def token(self,s):
        ids=self.toks(s,False)
        assert len(ids)==1,(s,ids)
        return int(ids[0])
    def piece(self,t):
        buf=ct.create_string_buffer(512);n=self.lib.piece(int(t),buf,len(buf))
        assert n>=0,n
        return buf.raw[:n]
    def logits(self,ids,clear=False):
        ids=np.ascontiguousarray(ids,dtype='i4')
        assert ids.ndim==1 and 0<len(ids)<=self.context,len(ids)
        if clear:self.lib.clear_model()
        n=self.lib.infer(ids.ctypes.data_as(ct.POINTER(ct.c_int)),len(ids),self.out_ptr)
        assert 0<=n<len(ids),n
        assert np.isfinite(self.out).all()
        self.previously=n;self.tokens+=len(ids)-n;self.cached+=n;self.calls+=1
        return self.out
    def score(self,prompt,letters='ABCD',system=None,prefix='',clear=False):
        raw=render(prompt,system,prefix);ids=self.toks(raw)
        tok=[self.token(c) for c in letters]
        logits=self.logits(ids,clear)
        values=logits[tok].astype(float)
        logmass=float(np.logaddexp.reduce(values)-np.log(np.sum(np.exp(logits-logits.max()),dtype=np.float64))-logits.max())
        return dict(input_sha=H(raw),tokens=len(ids),symbols=list(letters),logits=values.tolist(),
                    logmass=logmass,top=letters[int(values.argmax())])
    def generate(self,prompt,system=None,prefix='',limit=64):
        ids=self.toks(render(prompt,system,prefix))
        pieces=[]
        for _ in range(limit):
            t=int(self.logits(ids).argmax())
            if self.lib.is_end(t):break
            p=self.piece(t)
            if p.startswith(b'<|'):break
            pieces.append(p)
            ids=np.append(ids,np.int32(t))
        return b''.join(pieces).decode(errors='replace')
    def close(self):
        if not self.closed:self.lib.end_model();self.closed=True
    def __enter__(self):return self
    def __exit__(self,*a):self.close()
    def report(self):
        elapsed=time.monotonic()-self.t0
        return dict(calls=self.calls,evaluated=self.tokens,reused=self.cached,elapsed=round(elapsed,3),tokens_per_second=round(self.tokens/max(1e-4,elapsed),1))
def soft(x):
    x=np.asarray(x,dtype=np.float64);u=np.exp(x-x.max(axis=-1,keepdims=True))
    return u/u.sum(axis=-1,keepdims=True)
def smoke():
    with Glimmer() as g:
        questions=[('Which is larger? A) 15 B) 1','A'),('Which is larger? A) 1 B) 15','B'),('Which instrument most likely produced a sound with a steady pitched tone? A) snare B) tambourine C) flute D) cymbal','C'),('Which item echoes the sound of a crow? A) Oink B) Blub C) Neigh D) Caw','D')]
        def test(i,clear):
            q,expect=questions[i];r=g.score(q+'\nReply with only the letter.',clear=clear)
            print(i,r['top'],np.round(soft(r['logits']),4),round(np.exp(r['logmass']),3),g.previously,flush=True)
            assert r['top']==expect
            return r['logits']
        a=[test(i,True) for i in range(4)]
        b=[test(i,False) for i in range(4)]
        print('max logit difference replay with matching prefix',np.max(np.abs(np.array(a)-b)))
        print('short completion',g.generate('Output just the word WREN in upper case.',limit=12))
        print(g.report())
if __name__=='__main__':smoke()
