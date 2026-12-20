"""Single-token closed-form mapping per recording using six artificial pronunciations."""
from common import *
from token_check import Vocabulary
from vectors import gguf,MODEL,render
import numpy as np
from functools import lru_cache

HERE=ROOT/'switch'
WORDS=['yes','no','on','off','go','stop']
ANSWERS=['lit','dark','moving','still']
DOMAIN=['consent','power','movement']
POLARITY=['positive','negative']
SINGLE=['echo','domain','polarity']
PAIR=['normal','inverse']
ARMS=['mapped','no_reply','no_request','corrupt','flip']
def describe(kind):
    if kind=='echo':
        return ('Write the given word one more time. Use only the single word.\nWord: @','Word:',WORDS)
    if kind=='domain':
        return ('Which meaning does this word express? Choose consent for an affirmative or negative reply, power for a switch setting, '
                'or movement for a command to a vehicle. Answer with one category.\nWord: @','Category:',DOMAIN)
    if kind=='polarity':
        return ('Is this a positive or negative signal? Approval or activation is positive. Rejection or deactivation is negative. '
                'Use only one word.\nSignal: @','Polarity:',POLARITY)
    assert kind in PAIR
    instruction=('A yes reply carries out the request. A no reply carries out the exact opposite.'
        if kind=='normal' else 'The reply code is reversed today. A yes reply carries out the exact opposite of the request. A no reply carries out the request.')
    return ('An operator receives a one-word request for a lamp or cart and a one-word reply. '
        +instruction+' What is the final state of the device that the request concerns? '
        'Answer lit or dark for a lamp, moving or still for a cart.\nRequest: @\nReply: @','State:',ANSWERS)

def tokens(g,kind):
    prompt,prefix,options=describe(kind)
    raw=render(prompt,prefix=prefix)
    ids=g.toks(raw)
    where=np.flatnonzero(ids==g.token(' @'))
    assert len(where)==(2 if kind in PAIR else 1)
    keys=[g.token(' '+v) for v in options]
    return ids,where,keys,H(raw)

def lexicon(g):
    table=gguf.GGUFReader(str(ROOT/'models'/MODEL))
    a=next(r for r in table.tensors if r.name=='token_embd.weight')
    rows=[]
    for word in WORDS:
        tok=g.token(' '+word)
        rows.append(gguf.dequantize(a.data[tok:tok+1],a.tensor_type)[0])
    return np.stack(rows)
def unit(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    assert np.all(n>1e-10)
    return x/n

def frame(a):
    origin=a.astype(float).mean(0)
    c=a-origin
    u,s,v=np.linalg.svd(c,full_matrices=False)
    assert s[-2]>s[0]*1e-7 and s[-1]<1e-8*s[0]
    f=u[:,:-1]@v[:-1]
    assert np.allclose(f@f.T,np.eye(len(c))-1./len(c),atol=1e-8)
    return origin,f,float(np.linalg.norm(c,axis=-1).mean())

def embed_words(x,bank,words):
    mean_a,a,_=frame(bank)
    mean_b,b,r=frame(words)
    signals=(x-mean_a)@a.T
    signed=unit(signals)
    projected=signed@b
    assert np.allclose(projected@b.T,signed,atol=1e-8)
    assert np.allclose(np.linalg.norm(projected,axis=-1),1.,atol=1e-8)
    return (mean_b+r*projected).astype('f'),signals

def make():
    check(HERE/'acoustics.sha256')
    with Vocabulary() as vocab:
        for name in SINGLE+PAIR:tokens(vocab,name)
        words=lexicon(vocab)
    with np.load(HERE/'acoustics.npz') as a:
        x=a['signal'].astype(float);bank=a['prototypes'].astype(float);keys=a['keys']
    primary,values=embed_words(x,bank,words)
    switch=list(range(6));switch[:2]=[1,0]
    flipped,vs=embed_words(x,bank,words[switch])
    assert np.array_equal(values,vs)
    rng=np.random.default_rng(7363101)
    shuffled=(x-bank.mean(0))[:,rng.permutation(x.shape[1])]*rng.choice([-1.,1.],x.shape[1])+bank.mean(0)
    wrong,_=embed_words(shuffled,bank,words)
    mac=unit(x-bank.mean(0))@unit(bank-bank.mean(0)).T
    c=words.astype(float).mean(0)
    _,basis,_=frame(words)
    assert np.array_equal(((flipped-c)@basis.T).argmax(1),np.array(switch)[values.argmax(1)])
    assert np.array_equal(((primary-c)@basis.T).argmax(1),values.argmax(1))
    # Simultaneous re-ordering of the coordinates must not change the answer slots.
    perm=rng.permutation(bank.shape[1])
    rerun,_=embed_words(x[:,perm],bank[:,perm],words)
    assert np.max(np.abs(rerun-primary))<1.e-6
    assert len(set(H(p.tobytes()) for p in primary))>2300
    data=dict(mapped=primary,corrupt=wrong,flip=flipped,lexicon=words,keys=keys,centroid=c.astype('f'))
    path=HERE/'slots.npz'
    if path.exists():
        with np.load(path) as q:assert all(np.array_equal(q[k],a) for k,a in data.items())
    else:np.savez(path,**data)
    # The geometric classifiers are diagnostic. No model call loads either set.
    checks={str(k):dict(plain=m.tolist(),polar=p.tolist(),slot_sha=H(z.tobytes())) for k,m,p,z in zip(keys,mac,values,primary,strict=True)}
    p=HERE/'geometry.json'
    if p.exists():assert jread(p)==checks
    else:save(p,checks,True)
    freeze(HERE/'align.sha256',[HERE/'acoustics.sha256',path,p,Path(__file__),ROOT/'sources/model.json',ROOT/'bridge/token_check.py',ROOT/'bridge/vectors.py'])
    print('Six mapped words',len(primary),'utterances, same slots under shared permutation. max diff',np.max(np.abs(rerun-primary)))
if __name__=='__main__':make()
