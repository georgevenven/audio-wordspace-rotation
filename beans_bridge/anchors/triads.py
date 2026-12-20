"""A fixed word-vector representation of each pitch triple, independently queried three ways."""
from resonate import *
from vectors import Vectors,render
WORDS=[' tiny',' small',' medium',' large',' huge']
LABELS3='ABC'
TASKS3=['highest','lowest','middle']
MODES=['size','reversed','rotate','discrete','pure','scalar']
GRID=np.array([-1.6,-.8,0,.8,1.6])
def prompt(what,measurements=None):
    assert what in TASKS3
    if measurements is None:
        opening=('Three animal vocalizations are represented by five estimates apiece. '
            'Sizes are proportional to pitch. A larger size means a higher fundamental frequency. '
            'The scale runs from tiny through small, medium, large and huge. Each row is one animal sound.')
        table='\n'.join(k+' |'+' @'*SLOTS for k in LABELS3)
    else:
        opening='Estimated fundamental frequencies of three animal vocalizations, five readings per recording, in Hz.'
        table='\n'.join(k+' | '+' '.join(str(int(round(x))) for x in row) for k,row in zip(LABELS3,measurements,strict=True))
    query=('Which recording has the middle average pitch, between the other two?' if what=='middle'
           else f'Which recording has the {what} average pitch?')
    return opening+'\n'+table+'\n'+query+' Answer with just A, B or C.'
def project(slots):
    # The same affine change of log-frequency coordinates applies to all three traces.
    # Do not rank the clips, use a reference label or inspect the requested comparison.
    freq=probes()[0]
    c=slots@np.log2(freq)
    center=c.mean()
    spread=max(.14,c.std())
    axis=(np.log2(freq)-center)/spread
    m=np.stack([np.interp(axis,GRID,r) for r in np.eye(5)],axis=1)
    return slots@m
def values(sound,keys,which):
    z=np.array([sound[k][which]['slots'] for k in keys])
    assert z.shape==(3,SLOTS,96)
    assert np.max(np.abs(z.sum(-1)-1))<.001
    z/=z.sum(-1,keepdims=True)
    return project(z),z@probes()[0]
def make():
    check(A/'readings.sha256')
    cases=jread(A/'triads.json');sound=jread(A/'readings.json')
    groups={}
    for task in F0:
        groups[task]=[]
        for clips in cases[task]['triples']:
            soft,hz=values(sound,clips,'mixed')
            pure,phz=values(sound,clips,'pure')
            groups[task].append(dict(size=soft.tolist(),hz=hz.tolist(),pure=pure.tolist(),
                pure_hz=phz.tolist(),clips=clips))
    dest=A/'embeddings.json'
    if dest.exists():assert jread(dest)==groups
    else:save(dest,groups,True)
    freeze(A/'embeddings.sha256',[dest,A/'readings.sha256',A/'selftest.json',Path(__file__),ROOT/'tools/vectors.cpp',
       ROOT/'tools/read.cpp',ROOT/'bridge/glimmer.py',ROOT/'bridge/vectors.py',ROOT/'sources/model.json',
       ROOT/'sources/chat_template.jinja',ROOT/'sources/llama_sha.txt',ROOT/'docs/triads.md'])
    print(sum(map(len,groups.values())),'trios ready')
def weights(row,mode):
    z=np.asarray(row['pure' if mode=='pure' else 'size'])
    if mode=='reversed':z=z[:,:,::-1]
    if mode=='rotate':z=np.roll(z,1,axis=0)
    if mode=='discrete':z=np.eye(5)[z.argmax(-1)]
    return z.reshape(-1,5)
def jobs():
    check(A/'embeddings.sha256')
    blank=np.full((3*SLOTS,5),.2)
    for q in TASKS3:yield ('flat',-1,'flat',q),blank,prompt(q)
    for t,group in jread(A/'embeddings.json').items():
        for i,row in enumerate(group):
            for mode in MODES:
                w=weights(row,mode) if mode!='scalar' else None
                for what in TASKS3:
                    yield (t,i,mode,what),w,prompt(what,row['hz'] if mode=='scalar' else None)
def fp(w):return H(np.ascontiguousarray(w,dtype='f').tobytes()) if w is not None else None
def read():
    data={}
    path=A/'answers.jsonl'
    if path.exists():
        for row in map(json.loads,path.read_text().splitlines()):
            k=tuple(row['key'])
            assert k not in data and row['top']==LABELS3[np.argmax(row['logits'])]
            data[k]=row
    return data
def verify():
    data=read();n=0
    for k,w,q in jobs():
        r=data[k]
        assert r['symbols']==list(LABELS3) and fp(w)==r['array_sha'] and H(render(q))==r['input_sha']
        n+=1
    assert n==len(data)==15933
    assert len({v['input_sha'] for k,v in data.items() if k[2]!='scalar'})==3
    return data
def run():
    existing=read()
    with Vectors() as g,(A/'answers.jsonl').open('a',buffering=1) as f:
        for i,(k,w,q) in enumerate(jobs(),1):
            if k in existing:continue
            if w is None:r=g.score(q,LABELS3,clear=True)
            else:r=g.answer(q,WORDS,w,letters=LABELS3,normalize=False)
            print(json.dumps(dict(key=k,array_sha=fp(w),**r),separators=(',',':'),allow_nan=False),file=f)
            if i in (1,15933) or i%300==0:print(k[0],i,'of 15933',g.report(),flush=True)
    verify();freeze(A/'answers.sha256',[A/'embeddings.sha256',A/'answers.jsonl'])
if __name__=='__main__':
    if 'prepare' in sys.argv:make();print('calls',sum(1 for _ in jobs()))
    else:run()

