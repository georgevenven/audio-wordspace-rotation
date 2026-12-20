"""Use artificial lookup alone to choose a projection scale and prompt format."""
from carrier import *
from itertools import product
from collections import defaultdict
STYLES=['copy','table','instruction']
SPACES=['isometry','native']
GAINS=[.5,1.,2.,5.]
SETTINGS=[dict(repeats=r,style=k,space=p,gain=a) for r,k,p,a in product([1,3],STYLES,SPACES,GAINS)]
SITUATIONS=[(1.,0.),(.75,0.),(.4,0.),(.75,.90)]
def trials(which):
    rng=np.random.default_rng(734894 if which=='pilot' else 987711)
    n=2 if which=='pilot' else 16
    for i in range(n):
        for j,(cos,common) in enumerate(SITUATIONS):
            for target in rng.permutation(4):
                q,_=np.linalg.qr(rng.normal(size=(NO_AUDIO_DIM,6)))
                base=q.T.copy();ref=base[:4]
                query=cos*ref[target]+(1.-cos*cos)**.5*base[4]
                x=np.vstack([ref,query])*(1-common)**.5+base[5]*common**.5
                assert np.isclose(x[-1]@x[target],common+(1-common)*cos)
                yield (i,j,int(target)),x.astype('f')
def metrics(rows):
    hit=[];ll=[]
    for r in rows:
        y=r['key'][2];p=soft(r['logits'])
        hit.append(r['top']==CODES[y])
        ll.append(np.log(p[y]+1.e-30))
    return dict(n=len(rows),score=float(np.mean(hit)),logp=float(np.mean(ll)))
def select(table):
    groups=defaultdict(list)
    for x in table:groups[x['setting']].append(x)
    assert len(groups)==len(SETTINGS)
    stats={i:metrics(groups[i]) for i in range(len(SETTINGS))}
    best={}
    for length in [1,3]:
        ix=[i for i,k in enumerate(SETTINGS) if k['repeats']==length]
        win=max(ix,key=lambda i:(stats[i]['score'],stats[i]['logp'],-i))
        best[str(length)]=dict(index=win,options=SETTINGS[win],**stats[win])
    return stats,best
def read(p):
    existing={}
    if p.exists():
        for r in map(json.loads,p.read_text().splitlines()):
            k=r['setting'],tuple(r['key'])
            assert k not in existing and r['top']==CODES[np.argmax(r['logits'])]
            existing[k]=r
    return existing
def prepare():
    files=['docs/induction.md','induction/carrier.py','induction/check_synthetic.py','common.py',
        'bridge/vectors.py','bridge/glimmer.py','tools/vectors.cpp','tools/read.cpp',
        'sources/model.json','sources/llama_sha.txt','sources/chat_template.jinja']
    freeze(B/'simulation-inputs.sha256',[ROOT/f for f in files])
def sanity(reader):
    result=[]
    for style in STYLES:
        for i in range(4):
            v=reader.call(np.eye(4,dtype='f')[[0,1,2,3,i]],dict(repeats=1,space='discrete',style=style))
            result.append(dict(key=[0,0,i],style=style,**v))
    print('native discrete accuracy',metrics(result),flush=True)
    save(B/'token-check.json',result)
def simulate(reader,part,allowed):
    check(B/'simulation-inputs.sha256')
    p=B/(part+'.jsonl')
    old=read(p)
    n=0
    with p.open('a',buffering=1) as out:
        for k,x in trials(part):
            if part=="cycle":
                x=np.vstack([np.roll(x[:4],1,axis=0),x[-1:]])
                k=(k[0],k[1],(k[2]+1)%4)
            for i in allowed:
                n+=1
                if (i,k) in old:continue
                r=reader.call(x,SETTINGS[i],seed=int(k[0]%3))
                print(json.dumps(dict(key=k,setting=i,**r),separators=(',',':'),allow_nan=False),file=out)
                if n%128==0:print(part,n,reader.report(),flush=True)
    data=list(read(p).values());assert len(data)==n
    return data
def run():
    prepare()
    with Reader() as g:
        sanity(g)
        pilot=simulate(g,'pilot',list(range(len(SETTINGS))))
        stats,best=select(pilot)
        print('chosen',best,flush=True)
        summary=dict(lookup=SETTINGS,results={str(i):v for i,v in stats.items()},chosen=best)
        dest=B/'selection.json'
        if dest.exists():assert jread(dest)==summary
        else:save(dest,summary)
        freeze(B/'selection.sha256',[dest,B/'simulation-inputs.sha256',B/'pilot.jsonl'])
        ids=[k['index'] for k in best.values()]
        data=simulate(g,'test',ids)
        moved=simulate(g,"cycle",ids)
        report={}
        for i in ids:
            group=[r for r in data if r['setting']==i]
            scores=[metrics([r for r in group if r['key'][1]==c]) for c in range(len(SITUATIONS))]
            report[str(i)]=dict(total=metrics(group),conditions=scores)
            m=[r for r in moved if r["setting"]==i]
            assert all((r["key"][2]+1)%4==s["key"][2] for r,s in zip(group,m,strict=True))
            report[str(i)].update(cycled=metrics(m),cycle_consistency=float(np.mean([(CODES.index(r["top"])+1)%4==CODES.index(s["top"]) for r,s in zip(group,m,strict=True)])))
            print(SETTINGS[i],np.round([a['score'] for a in scores],4),flush=True)
        save(B/'simulation.json',dict(conditions=SITUATIONS,results=report))
        freeze(B/'simulation.sha256',[B/'selection.sha256',B/'token-check.json',B/'test.jsonl',B/'cycle.jsonl',B/'simulation.json'])
if __name__=='__main__':
    if 'prepare' in sys.argv:prepare()
    else:run()

