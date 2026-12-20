"""Make paired interventions before consulting any answer. Run with the local Glimmer library."""
from common import *
import sys
sys.path[:0]=[str(ROOT/'passport'),str(ROOT/'orient')]
import ask
import arrange
from rotate import Carrier, token
from token_check import Vocabulary
from carrier import render,gguf,MODEL
from functools import lru_cache
import numpy as np
import itertools

E=ROOT/'grounding'
ARMS=['rigid','translated','grounded']
CONDITIONS=['natural','reassigned','broken']
SUBJECTS=list(ask.WORDS)
N=(640*len(ARMS)*len(CONDITIONS)+4)*len(SUBJECTS)


def one_word(q):
    return render("Reply with just this country's "+ask.REQUESTS[q]+".\nCountry: @")


def one_template(v,q):
    text=one_word(q)
    tokens=v.toks(text)
    pos=np.flatnonzero(tokens==v.token(' @'))
    a=[v.token(w) for w in ask.WORDS[q]]
    b=[v.token(' '+w) for w in ask.WORDS[q]]
    assert len(pos)==1 and not set(a+b).intersection(tokens) and len(set(a+b))==8
    return tokens,pos,a,b,H(text)


class Ask(ask.Interpreter):
    @lru_cache(maxsize=84)
    def prepare(self,style,q,b):
        if style=='user':return super().prepare(style,q,b)
        assert style=='grounded'
        seq,pos,left,right,tag=one_template(self,q)
        return self.embed(seq),pos,left,right,tag


def country_vectors():
    gg=gguf.GGUFReader(str(ROOT/'models'/MODEL))
    emb=next(t for t in gg.tensors if t.name=='token_embd.weight')
    with Vocabulary() as v:
        for q in SUBJECTS:one_template(v,q)
        ids=[v.token(' '+w) for w in ask.WORDS['country']]
    return np.stack([gguf.dequantize(emb.data[i:i+1],emb.tensor_type)[0] for i in ids])


def aligned(x,b,words):
    order=sorted(range(4),key=lambda i:token(x[i]))
    assigned=words[[b[i] for i in order]]
    return Carrier(x[:4],assigned)


def inputs(words):
    for i in range(4):
        yield 'text',str(i),'grounded','literal',tuple(range(4)),words[i:i+1]
    prior={tuple(r['key']):r['slot_sha'] for r in map(json.loads,(arrange.E/'beans.jsonl').open())}
    for g,k,x,frame in arrange.experiments('beans',arrange.vocab()):
        board=ask.assign(k)
        alternate=ask.shifted(board)
        mapped=frame.place(x)
        remapped=frame.place(x,broken=True)
        for arm in ARMS[:2]:
            is_t=arm=='translated'
            def place(v):
                if is_t:return frame.translate(v)
                return v.astype('f')*(5*arrange.NATIVE)
            v=place(mapped)
            w=place(remapped)
            assert H(v.tobytes())==prior[g,k,arm]
            assert H(w.tobytes())==prior[g,k,'broken_t' if is_t else 'broken']
            yield g,k,arm,'natural',board,v
            yield g,k,arm,'reassigned',alternate,v
            yield g,k,arm,'broken',board,w
        s=aligned(x,board,words)
        t=aligned(x,alternate,words)
        for c,b,f in [('natural',board,s),('reassigned',alternate,t),('broken',board,s)]:
            y=f.translate(f.place(x[-1:],broken=c=='broken'))
            assert y.shape==(1,6656)
            yield g,k,'grounded',c,b,y


def prepare():
    for file in [arrange.E/'beans.sha256',ask.E/'inputs.sha256']:check(file)
    words=country_vectors()
    path=E/'countries.npy'
    if path.exists():np.testing.assert_array_equal(np.load(path),words)
    else:np.save(path,words)
    stamps={}
    for g,k,arm,c,b,x in inputs(words):
        assert x.dtype==np.float32 and np.isfinite(x).all()
        stamp=H(x.tobytes())
        if c in ['reassigned','broken']:
            assert (stamps[g,k,arm,'natural']==stamp)==(arm!='grounded' and c=='reassigned')
        stamps[g,k,arm,c]=stamp
    assert len(stamps)*3==N
    print(N,'requests checked,',len(stamps),'sets of three, including all earlier slot digests')
    save(E/'stamps.json',list(stamps.values()),True)
    freeze(E/'inputs.sha256',[Path(__file__),path,E/'stamps.json',E/'report.py',ROOT/'docs/grounding.md',
                ask.E/'inputs.sha256',arrange.E/'beans.sha256',ROOT/'orient/rotate.py',ROOT/'orient/arrange.py'])


def stored():
    path=E/'output.jsonl'
    data={}
    if path.exists():
        for r in map(json.loads,path.open()):
            key=tuple(r['key'])
            assert key not in data and np.argmax(r['logits'])==r['answer']
            data[key]=r
    return data


def main():
    check(E/'inputs.sha256')
    words=np.load(E/'countries.npy')
    stamps=jread(E/'stamps.json')
    found=stored()
    n=0
    with Ask() as reader,(E/'output.jsonl').open('a',buffering=1) as fp:
        np.testing.assert_array_equal(words,reader.embed([reader.token(' '+w) for w in ask.WORDS['country']]))
        for j,(g,k,arm,c,b,x) in enumerate(inputs(words)):
            stamp=H(x.tobytes())
            assert stamp==stamps[j]
            style='grounded' if arm=='grounded' else 'user'
            for q in SUBJECTS:
                key=(g,k,c,arm,q)
                n+=1
                if key in found:
                    assert found[key]['slots']==stamp and found[key]['board']==list(b)
                    continue
                r=reader.request(x,style,q,b)
                record=dict(key=key,board=b,slots=stamp,repeat=None,**r)
                print(json.dumps(record,separators=(',',':'),allow_nan=False),file=fp)
                if n%256==0:print(n,'/',N,reader.report())
    assert len(stored())==n==N
    freeze(E/'output.sha256',[E/'inputs.sha256',E/'output.jsonl'])
    print(n,'grounding test responses frozen')


if __name__=='__main__':
    if 'prepare' in sys.argv:prepare()
    else:main()
