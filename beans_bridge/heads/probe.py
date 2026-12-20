"""Last-position interventions in an isolated copy of the original continuous input path."""
from common import *
import sys, time
from dataclasses import dataclass
sys.path[:0]=[str(ROOT/'span'),str(ROOT/'induction')]
from sample import samples,change
from carrier import Reader,make_prompt,unit,mix,CODES,DIM,ct,np,gguf,MODEL,soft

F=ROOT/'heads'
LAYERS,HEADS,D,KV=52,32,128,2
SHAPE=(LAYERS,HEADS,D)
ALL=np.ones(SHAPE[:2],np.uint8)
FP=ct.POINTER(ct.c_float)
IP=ct.POINTER(ct.c_int)
UP=ct.POINTER(ct.c_uint8)
def ptr(a,kind=FP): return None if a is None else a.ctypes.data_as(kind)
def matrix(shape):return np.empty(shape,np.float32)

@dataclass
class Result:
    logits:np.ndarray
    heads:np.ndarray
    weights:np.ndarray|None
    error:dict|None

class Monitor(Reader):
    def __init__(self):
        self.context=4096
        self.closed=False
        self.lib=lib=ct.CDLL(str(F/'hooks.so'))
        lib.begin_model.argtypes=[ct.c_char_p,ct.c_int]
        lib.tokenize.argtypes=[ct.c_char_p,IP,ct.c_int,ct.c_bool]
        lib.piece.argtypes=[ct.c_int,ct.c_char_p,ct.c_int,ct.c_bool]
        lib.infer.argtypes=[IP,ct.c_int,FP]
        lib.vector_infer.argtypes=[FP,ct.c_int,ct.c_int,FP]
        lib.record_pass.argtypes=[FP,ct.c_int,ct.c_int,FP,FP,FP,FP,FP,FP,UP]
        self.n=lib.begin_model(str(ROOT/'models'/MODEL).encode(),self.context)
        assert self.n==202048
        self.out=matrix(self.n)
        self.out_ptr=ptr(self.out)
        self.previously=self.tokens=self.calls=self.cached=0
        self.reader=gguf.GGUFReader(str(ROOT/'models'/MODEL))
        self.emb=next(x for x in self.reader.tensors if x.name=='token_embd.weight')
        self.dim=DIM
        self.t0=time.monotonic()
        ids=np.random.default_rng(35188).choice(np.arange(1024,195000),size=1024,replace=False)
        self.natural=np.median(np.linalg.norm(self.embed(ids),axis=1)).item()
        self.base,self.where,self.letters,self.template_hash=self.blank('copy',1)
        self.symbols=self.where[:4]+1
        ids=self.toks(make_prompt('copy',1)[0])
        assert self.where[-1]==len(ids)-1 and np.array_equal(ids[self.symbols],self.letters)
        self.length=len(ids)

    def prepare(self,x,word=False):
        z=self.base.copy()
        if word:
            z[self.where]=self.embed(x)
        else:
            z[self.where]=mix(x,1000)*(self.natural*5.)
        return z

    def rotate(self,h):
        x=h.copy()
        x[self.symbols]=np.roll(h[self.symbols],-1,axis=0)
        return x

    def run(self,x,source=None,mask=None,measure=False,validate=False):
        n=len(x)
        assert n==self.length and x.shape==(n,DIM)
        assert x.dtype==np.float32 and x.flags.c_contiguous
        if mask is not None:
            assert mask.shape==(LAYERS,HEADS) and mask.dtype==np.uint8 and mask.flags.c_contiguous
            assert source.shape==SHAPE and source.dtype==np.float32 and source.flags.c_contiguous
        else:assert source is None
        q=k=v=None
        result=matrix(SHAPE)
        if measure or validate:
            q=matrix(SHAPE)
            k=matrix((LAYERS,n,KV,D))
            if validate:v=np.empty_like(k)
        code=self.lib.record_pass(ptr(x),n,DIM,self.out_ptr,ptr(q),ptr(k),ptr(v),
                                  ptr(result),ptr(source),ptr(mask,UP))
        assert code==0,code
        assert np.isfinite(self.out).all() and np.isfinite(result).all()
        if mask is not None: assert np.array_equal(result[mask>0],source[mask>0])
        self.calls+=1; self.tokens+=n
        weights=error=None
        if q is not None:
            # Grouped query attention. The CUDA KV cache uses F16. No future mask on the last token.
            a=q.reshape(LAYERS,KV,HEADS//KV,D)
            b=k.astype('e').astype('f')
            scores=np.einsum('lkhd,ltkd->lkht',a,b)/np.sqrt(float(D))
            scores-=scores.max(-1,keepdims=True)
            probs=np.exp(scores)
            probs/=probs.sum(-1,keepdims=True)
            weights=probs.reshape(LAYERS,HEADS,n)[:,:,np.r_[self.where[:4],self.symbols]].astype('f')
            assert np.isfinite(weights).all()
            if validate:
                assert mask is None
                calc=np.einsum('lkht,ltkd->lkhd',probs,v.astype('e').astype('f')).reshape(SHAPE)
                norms=np.linalg.norm(result,axis=-1)
                diff=np.linalg.norm(calc-result,axis=-1)
                error=dict(relative=float(np.linalg.norm(calc-result)/np.linalg.norm(result)),
                    worst_layer=float(np.max(np.linalg.norm(diff,axis=1)/np.linalg.norm(norms,axis=1))),
                    median_head=float(np.median(diff/np.maximum(norms,1e-6))))
        return Result(self.out[self.letters].copy(),result,weights,error)

def artificial(stage):
    rng=np.random.default_rng({'select':41195,'tokens':120541,'gaussian':155164}[stage])
    n=256 if stage=='select' else 128
    pos=rng.permutation(np.arange(n)%4)
    if stage!='gaussian':
        vocab=rng.choice(np.arange(1024,195000),4*n,replace=False).reshape(n,4)
        for w,b in zip(vocab,pos,strict=True):
            yield np.r_[w,w[b]],int(b)
    else:
        for b in pos:
            points=np.linalg.qr(rng.normal(size=(384,5)))[0].T
            points[4]=.60*points[b]+.80*points[4]
            yield points.astype('f'),int(b)

def animal_stream():
    for name,key,x,U in samples():
        if name=='speech':return
        yield name,key,x,change(x,'span',U)

def trial_readings():
    # Compare only scores and digests, never a correctness label.
    return {tuple(r['key'][:2]):r for r in map(json.loads,(ROOT/'span/beans.jsonl').read_text().splitlines()) if r['key'][2]=='s100'}

def smoke():
    with Monitor() as g:
        check(ROOT/'span/beans.sha256')
        print(g.length,g.natural,g.where,g.symbols,g.letters,flush=True)
        stored=trial_readings()
        for i,(name,key,x,y) in enumerate(animal_stream()):
            if i>=4:break
            z=g.prepare(y); v=g.rotate(z)
            a=stored[name,key]
            assert a['vector_sha']==H(z.tobytes())
            old=g.forward(z)[g.letters].copy()
            base=g.run(z,validate=True)
            print(name,key,old,base.logits,base.error,flush=True)
            assert np.max(np.abs(old-a['logits']))<.04
            assert np.max(np.abs(base.logits-old))<.04
            assert base.error['relative']<.02 and base.error['worst_layer']<.07
            donor=g.run(v,measure=True)
            swapped=g.run(z,donor.heads,ALL)
            null=g.run(z,base.heads,ALL)
            print('swapped and donor',swapped.logits,donor.logits,'self',null.logits,flush=True)
            assert np.max(abs(swapped.logits-donor.logits))<.015
            assert np.max(abs(null.logits-base.logits))<.015
        print(g.report())
if __name__=='__main__':smoke()
