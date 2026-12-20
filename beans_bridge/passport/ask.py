"""Follow the same anonymous sound with different arbitrary meanings. No labels are loaded here."""
from common import *
import sys
import itertools
from functools import lru_cache
import numpy as np
sys.path.insert(0,str(ROOT/'span'))
from sample import dataset,independent,directions,change,Z
from carrier import Reader,mix,render
from token_check import Vocabulary
from scipy.special import logsumexp

E=ROOT/'passport'
WORDS={'country':['France','Germany','Italy','Japan'],
       'capital':['Paris','Berlin','Rome','Tokyo'],
       'language':['French','German','Italian','Japanese']}
REQUESTS={'country':'country name','capital':'capital city','language':'primary spoken language'}
BOARDS=list(itertools.permutations(range(4)))
STYLES=['user','assistant']
CONDITIONS=['natural','reassigned','broken','exact']
TEXT=[' lake',' salt',' rope',' tank']
N=640*len(CONDITIONS)*6+len(BOARDS)*4*6


def assign(k):
    return BOARDS[int(rank('country-label',k)[:12],16)%len(BOARDS)]


def shifted(b):
    return tuple((v+1)%4 for v in b)


def prompt(style,request,b):
    assert b in BOARDS
    msg=('Each key below identifies a country. The last key is a slightly noisy version of one of the first four. '
         "Find its country and reply only with that country's "+REQUESTS[request]+'.')
    lines='\n'.join(' @ '+WORDS['country'][c] for c in b)
    text=lines+'\n @'
    if style=='user':
        raw=render(msg+'\n\n'+text)
        initial=''
    else:
        raw=render(msg,prefix=text+' | '+REQUESTS[request]+':')
        initial=' '
    assert raw.count(' @')==5
    return raw,[initial+s for s in WORDS[request]]


def template(v,style,request,b):
    raw,answers=prompt(style,request,b)
    tokens=v.toks(raw)
    loc=np.flatnonzero(tokens==v.token(' @'))
    ids=[v.token(a) for a in answers]
    alternate=[v.token(a.strip() if a.startswith(' ') else ' '+a) for a in answers]
    assert len(loc)==5 and len(set(ids+alternate))==8
    if request!='country':
        assert not set(ids+alternate).intersection(tokens)
    return tokens,loc,ids,alternate,H(raw)


def clips():
    for domain,k,i,raw in dataset():
        x=independent(raw,'centered')
        h=change(x,'span',directions(x[:4]))
        yield domain,k,i%4,h


def prepare():
    check(Z/'beans.sha256');check(Z/'inputs.sha256')
    lengths=[]
    with Vocabulary() as v:
        for b,style,q in itertools.product(BOARDS,STYLES,WORDS):
            t,*_=template(v,style,q,b)
            lengths.append(len(t))
        for item in TEXT:v.token(item)
    tally=Counter(t for g,k,t,h in clips())
    assert tally=={k:160 for k in range(4)}
    print('Templates',len(lengths),'tokens',min(lengths),max(lengths),'calls',N)
    freeze(E/'inputs.sha256',[Z/'beans.sha256',Z/'inputs.sha256',ROOT/'docs/meaning-switch.md',Path(__file__),
        E/'grade.py',ROOT/'induction/carrier.py',ROOT/'span/sample.py',ROOT/'span/geometry.py',ROOT/'bridge/vectors.py'])


class Interpreter(Reader):
    @lru_cache(maxsize=148)
    def prepare(self,style,q,board):
        tokens,loc,l,r,sha=template(self,style,q,board)
        return self.embed(tokens),loc,l,r,sha

    def request(self,values,style,q,board):
        base,pos,target,other,hsh=self.prepare(style,q,board)
        inputs=base.copy()
        inputs[pos]=values
        full=self.forward(inputs).astype(float)
        z=full[target]
        total=logsumexp(full)
        best=int(full.argmax())
        return dict(sha=hsh,input_hash=H(inputs.tobytes()),logits=z.tolist(),alternative=full[other].tolist(),
             answer=int(z.argmax()),mass=float(np.exp(logsumexp(z)-total)),
             available=float(np.exp(logsumexp(full[target+other])-total)),token=best,
             free_answer=(target+other).index(best)%4 if best in target+other else -1)


def signals(reader):
    native=reader.embed([reader.token(s) for s in TEXT])
    for i,b in enumerate(BOARDS):
        for target in range(4):
            repeat=np.vstack([native,native[target]])
            yield 'text',str(i*4+target),target,'text',b,repeat
    original={}
    for r in map(json.loads,(Z/'beans.jsonl').open()):
        domain,k,tag=r['key']
        if tag in ('s100','broken'):original[domain,k,tag]=r['vector_sha']
    assert len(original)==1280
    base,pos,_,_=reader.blank('copy',1)
    for domain,k,target,h in clips():
        main=mix(h,1000)*float(reader.natural*5)
        changed=main.copy()
        changed[-1]=mix(h[-1:],51000)[0]*float(reader.natural*5)
        for which,v in [('s100',main),('broken',changed)]:
            old=base.copy()
            old[pos]=v
            assert H(old.tobytes())==original[domain,k,which]
        board=assign(k)
        yield domain,k,target,'natural',board,main
        yield domain,k,target,'reassigned',shifted(board),main
        yield domain,k,target,'broken',board,changed
        yield domain,k,target,'exact',board,np.vstack([main[:4],main[target]])


def stored():
    rows={}
    data=E/'output.jsonl'
    if data.exists():
        for r in map(json.loads,data.open()):
            key=tuple(r['key'])
            assert key not in rows and r['answer']==np.argmax(r['logits'])
            rows[key]=r
    return rows


def run():
    check(E/'inputs.sha256')
    found=stored();n=0
    with Interpreter() as reader,(E/'output.jsonl').open('a',buffering=1) as f:
        for domain,k,target,cond,b,v in signals(reader):
            stamp=H(v.tobytes())
            for style,q in itertools.product(STYLES,WORDS):
                key=domain,k,cond,style,q
                n+=1
                if key in found:
                    record=found[key]
                    assert record['slots']==stamp and record['board']==list(b)
                    continue
                record=reader.request(v,style,q,b)
                row=dict(key=key,board=b,slots=stamp,repeat=target,**record)
                print(json.dumps(row,separators=(',',':'),allow_nan=False),file=f)
                if n%256==0:print(n,'of',N,reader.report())
    assert len(stored())==n==N
    freeze(E/'output.sha256',[E/'inputs.sha256',E/'output.jsonl'])
    print(n,'responses sealed')


if __name__=='__main__':
    if 'prepare' in sys.argv:prepare()
    else:run()
