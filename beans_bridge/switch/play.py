"""Run the same one or two acoustic slots under different questions, no access to real word keys."""
from align import *
from vectors import Vectors
from itertools import product
import sys

def data():
    with np.load(HERE/'slots.npz') as f:
        return {name:f[name] for name in f.files}
def readings(z):
    for t in SINGLE:
        for j in range(6):yield ('token',j,t),z['lexicon'][j:j+1]
    for i,j in product(range(6),repeat=2):
        for t in PAIR:yield ('literal',i,j,t),z['lexicon'][[i,j]]
    keys=[str(v) for v in z['keys']]
    indexes={k:i for i,k in enumerate(keys)}
    for i,k in enumerate(keys):
        for t in SINGLE:yield ('human',k,t),z['mapped'][i:i+1]
    origin=z['centroid']
    for k,(a,b) in jread(HERE/'pairings.json').items():
        i,j=indexes[a],indexes[b]
        x,y=z['mapped'][i],z['mapped'][j]
        choices=[[x,y],[x,origin],[origin,y],[x,z['corrupt'][j]],[x,z['flip'][j]]]
        for arm,slots in zip(ARMS,choices,strict=True):
            stacked=np.stack(slots)
            for t in PAIR:yield ('cross',k,arm,t),stacked
def lock():
    check(HERE/'align.sha256')
    check(HERE/'design.sha256')
    freeze(HERE/'inputs.sha256',[HERE/'align.sha256',HERE/'design.sha256',Path(__file__),HERE/'grade.py',
        ROOT/'bridge/glimmer.py',ROOT/'tools/vectors.cpp',ROOT/'tools/read.cpp',ROOT/'sources/chat_template.jinja'])
def done():
    p=HERE/'results.jsonl'
    seen={}
    if p.exists():
        for line in p.open():
            r=json.loads(line);k=tuple(r['key'])
            assert k not in seen and int(np.argmax(r['logits']))==r['choice']
            seen[k]=r
    return seen

def run(dry=False):
    lock()
    z=data();prev=done()
    total=sum(1 for _ in readings(z))
    assert total==18+72+2435*3+1512*10
    if dry:print(total,'fixed inputs');return
    path=HERE/'results.jsonl'
    with Vectors() as g,path.open('a',buffering=1) as f:
        cache={}
        for t in SINGLE+PAIR:
            ids,where,labels,origin=tokens(g,t)
            cache[t]=g.embed(ids),where,labels,origin
            assert np.array_equal(g.embed([g.token(' '+w) for w in WORDS]),z['lexicon'])
        for i,(key,slots) in enumerate(readings(z),1):
            base,loc,labels,digest=cache[key[-1]]
            h=base.copy();h[loc]=slots
            x=H(h.tobytes())
            if key in prev:
                assert prev[key]['input']==x
                continue
            value=g.forward(h)[labels].astype(float).tolist()
            row=dict(key=key,input=x,prompt=digest,slots=[H(s.tobytes()) for s in slots],logits=value,choice=int(np.argmax(value)))
            print(json.dumps(row,allow_nan=False,separators=(',',':')),file=f)
            if i==1 or i%256==0:print(i,'/',total,g.report(),flush=True)
    results=done()
    assert len(results)==total
    for key,slots in readings(z):
        assert [H(s.tobytes()) for s in slots]==results[key]['slots']
    freeze(HERE/'answers.sha256',[HERE/'inputs.sha256',path])
    print('All tested slots validated',total)

if __name__=='__main__':run('plan' in sys.argv)
