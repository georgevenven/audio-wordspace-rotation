"""Extend the thin Procrustes rotation to k references. The query never enters the frame estimate."""
from design import *
import hashlib
import sys
from functools import lru_cache
sys.path[:0]=[str(ROOT/'induction'),str(ROOT/'orient')]
from carrier import Reader,make_prompt,unit,mix,gguf,MODEL,render
from token_check import Vocabulary

NATIVE=5.131447792053223
GAIN=NATIVE*5


def digest(x):return hashlib.sha256(x.tobytes()).digest()


def basis(x):
    _,s,vt=np.linalg.svd(x.astype('d'),full_matrices=False)
    if not (s[-2]>1.e-6*s[0] and s[-1]<1.e-6*s[0]):
        return None
    return vt[:-1]


def spin(size,key):
    rng=np.random.default_rng(int.from_bytes(key[:8],'little'))
    q,r=np.linalg.qr(rng.normal(size=(size,size)))
    return q*np.sign(np.diag(r))


class Target:
    def __init__(self,word_vectors):
        v=word_vectors.astype('d')
        self.origin=v.mean(0)
        c=v-self.origin
        self.radius=np.linalg.norm(c,axis=1).mean()
        self.right=basis(c)
        assert self.right is not None
        self.xy=c@self.right.T


def build(x,target):
    n=len(x)-1
    centered=unit(x-x[:n].mean(0))
    order=sorted(range(n),key=lambda i:digest(centered[i]))
    source=centered[order].astype('d')
    left=basis(source)
    if left is None:return None
    # Project using the original support order, as in the four-way experiment.
    proj=basis(centered[:n])
    if proj is None:return None
    q=centered[-1].astype('d')
    projected=(q@proj.T)@proj
    norm=float(np.linalg.norm(projected))
    if norm<1.e-8:return None
    y=centered.copy()
    y[-1]=projected/norm
    u,s,v=np.linalg.svd((source@left.T).T@target.xy,full_matrices=False)
    if s.min()<=1.e-6*s.max():return None
    orient=left.T@(u@v)
    h=y.astype('d')@orient
    wrong=h.copy()
    wrong[-1]=h[-1]@spin(n-1,digest(y[-1]))
    z=h@target.right
    turn=h@spin(n-1,digest(source))
    slots=dict(centered=mix(centered,1000)*GAIN,random=mix(y,1000)*GAIN,
         rigid=z.astype('f')*GAIN,spun=(turn@target.right).astype('f')*GAIN,
         broken=(wrong@target.right).astype('f')*GAIN,
         translated=(target.origin+target.radius*z).astype('f'))
    for arm,t in slots.items():
        assert t.dtype==np.float32 and t.shape==(n+1,6656) and np.isfinite(t).all(),arm
    return slots,centered,y,norm


def prompt(n):
    q='Look up the last key in this list. Keys may have slight noise. Complete the pattern with its value, one letter only.'
    prefix='\n'.join(' @ '+s for s in ABC[:n])+'\n @'
    text=render(q,prefix=prefix)
    replies=[' '+c for c in ABC[:n]]
    if n==4:assert (text,replies)==make_prompt('copy',1)
    return text,replies


def make(v,n):
    raw,choices=prompt(n)
    tokens=v.toks(raw)
    pos=np.flatnonzero(tokens==v.token(' @'))
    target=[v.token(t) for t in choices]
    assert len(pos)==n+1 and pos[-1]==len(tokens)-1 and tokens[pos[:-1]+1].tolist()==target
    assert len(set(target))==n
    return tokens,pos,target,H(raw)


def dictionary():
    data=gguf.GGUFReader(str(ROOT/'models'/MODEL))
    es=next(t for t in data.tensors if t.name=='token_embd.weight')
    with Vocabulary() as v:
        for n in LENGTHS:make(v,n)
        idx=[v.token(' '+w) for w in WORDS]
    return np.stack([gguf.dequantize(es.data[i:i+1],es.tensor_type)[0] for i in idx])


def verify():
    refs=dictionary()
    assert len(refs)==16
    np.testing.assert_array_equal(np.load(ROOT/'orient/keys.npy'),refs[:8])
    old={tuple(r['key']):r['slot_sha'] for r in map(json.loads,(ROOT/'orient/beans.jsonl').open())}
    from run import dataset
    goal=Target(refs[:4]);count=0
    for g,k,i,x in dataset():
        if i>=3:continue
        slots,a,b,norm=build(x,goal)
        for name in ['rigid','spun','translated','broken']:
            ix='subspace' if name=='spun' else name
            assert H(slots[name].tobytes())==old[g,k,ix],(g,k,ix)
            count+=1
    print('Old logged slots reproduced',count)
    assert count==48
    rng=np.random.default_rng(302)
    for n in LENGTHS:
        target=Target(refs[:n])
        for _ in range(18):
            x=unit(rng.normal(size=(n+1,96)).astype('f'))
            out,c,y,s=build(x,target)
            Q=out['rigid'].astype('d')/GAIN
            np.testing.assert_allclose(Q@Q.T,y@y.T,atol=8e-7)
            assert np.argmax(y[:-1]@y[-1])==np.argmax(c[:-1]@c[-1])
            assert np.array_equal(out['broken'][:-1],out['rigid'][:-1])
            assert set(out)==set(ARMS)
        assert build(np.zeros_like(x),target) is None
    out=F/'words.npy'
    if out.exists():np.testing.assert_array_equal(np.load(out),refs)
    else:np.save(out,refs)


if __name__=='__main__':verify()
