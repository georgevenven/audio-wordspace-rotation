"""Glimmer with its native input-vector API, and a training-free acoustic soft-token interface."""
from glimmer import *
import functools
sys.path.insert(0,str(ROOT/'tools/llama/gguf-py'))
import gguf
class Vectors(Glimmer):
    def __init__(self,context=4096):
        self.context=context;self.closed=False
        self.lib=lib=ct.CDLL(str(ROOT/'tools/vectors.so'))
        ip=ct.POINTER(ct.c_int);fp=ct.POINTER(ct.c_float)
        lib.begin_model.argtypes=[ct.c_char_p,ct.c_int]
        lib.tokenize.argtypes=[ct.c_char_p,ip,ct.c_int,ct.c_bool]
        lib.piece.argtypes=[ct.c_int,ct.c_char_p,ct.c_int]
        lib.infer.argtypes=[ip,ct.c_int,fp]
        lib.vector_infer.argtypes=[fp,ct.c_int,ct.c_int,fp]
        self.n=lib.begin_model(str(ROOT/'models'/MODEL).encode(),context)
        assert self.n==202048,self.n
        self.out=np.empty(self.n,dtype=np.float32)
        self.out_ptr=self.out.ctypes.data_as(fp)
        self.previously=0; self.tokens=0; self.calls=0; self.cached=0
        self.reader=gguf.GGUFReader(str(ROOT/'models'/MODEL))
        self.emb=next(x for x in self.reader.tensors if x.name=='token_embd.weight')
        self.dim=6656
        assert self.emb.data.shape==(self.n,3744)
        self.t0=time.monotonic()
    @functools.lru_cache(maxsize=8192)
    def row(self,token):
        return gguf.dequantize(self.emb.data[token:token+1],self.emb.tensor_type)[0]
    def embed(self,tokens):
        return np.stack([self.row(int(i)) for i in tokens])
    def forward(self,x):
        x=np.ascontiguousarray(x,dtype='f')
        assert x.ndim==2 and x.shape[1]==self.dim and np.isfinite(x).all()
        n=self.lib.vector_infer(x.ctypes.data_as(ct.POINTER(ct.c_float)),*x.shape,self.out_ptr)
        assert n==0 and np.isfinite(self.out).all(),n
        self.tokens+=len(x);self.calls+=1
        return self.out
    def inject(self,raw,anchor_tokens,weights,marker=' @',normalize=True):
        # Every indicated marker is replaced in place. The residual stream only sees vectors.
        tokens=self.toks(raw)
        slot=self.token(marker)
        where=np.flatnonzero(tokens==slot)
        p=np.asarray(weights,dtype='f')
        assert p.ndim==2 and p.shape==(len(where),len(anchor_tokens)),(p.shape,len(where),len(anchor_tokens))
        assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1.e-5)
        x=self.embed(tokens)
        dictionary=self.embed([self.token(c) for c in anchor_tokens])
        if normalize:dictionary/=np.linalg.norm(dictionary,axis=1,keepdims=True)
        x[where]=p@dictionary
        return x
    def answer(self,prompt,anchors,weights,letters='ABCD',system=None,prefix='',marker=' @',normalize=True):
        raw=render(prompt,system,prefix)
        x=self.inject(raw,anchors,weights,marker,normalize)
        logits=self.forward(x);s=logits[[self.token(c) for c in letters]].astype(float)
        return dict(input_sha=H(raw),vector_sha=H(x.tobytes()),tokens=len(x),symbols=list(letters),logits=s.tolist(),
                    top=letters[int(s.argmax())],logmass=float(np.logaddexp.reduce(s)-np.log(np.sum(np.exp(logits-logits.max()),dtype=np.float64))-logits.max()))
def test():
    records=[]
    with Vectors() as g:
        # Require natural token outputs and dequantized vectors to agree before using mixtures.
        for label in 'ABCD':
            q='Read the sequence. Which letter occurs most often? Reply with just that letter.\nSequence'+(' '+label)*6
            ids=g.toks(render(q));actual=g.logits(ids,True).copy()
            h=g.embed(ids);got=g.forward(h).copy()
            s=np.array([g.token(c) for c in 'ABCD'])
            print('parity',label,np.max(np.abs(actual-got)),np.argmax(actual),np.argmax(got),np.round(soft(got[s]),4))
            assert np.argmax(actual)==np.argmax(got)==g.token(label)
            assert np.allclose(soft(actual[s]),soft(got[s]),atol=.01)
        # The prompt text and sequence length are identical here. Only the injected tensors differ.
        q='Read the sequence. Which letter occurs most often? Reply with just that letter.\nSequence'+(' @'*10)
        print('marker',g.token(' @'),[g.piece(t) for t in g.toks('Sequence @ @ @')])
        for i in range(4):
            w=np.ones((10,4))*.06;w[:,i]=.82
            r=g.answer(q,[' A',' B',' C',' D'],w)
            print('mix',i,r['top'],np.round(soft(r['logits']),4),flush=True)
            assert r['top']=='ABCD'[i]
            records.append(r)
        assert len(set(x['input_sha'] for x in records))==1
        assert len(set(x['vector_sha'] for x in records))==4
        print(g.report());save(I/'vectors_check.json',records)
if __name__=='__main__':test()
