"""Inject recording-level vectors. This process does not read answers or rank the references."""
from clips import *
from carrier import *

MODES=['independent','centered']
RUNS=['s100','s101','s102','cycle','broken','triple','noperch','song','repeat']

def settings():
    for name in ['simulation-inputs','selection','simulation','codes']:
        check(B/(name+'.sha256'))
    choices=jread(B/'selection.json')['chosen']
    return {key:choices[key]['options'] for key in ['1','3']}

def codes():
    with np.load(B/'codes.npz') as npz:
        return dict(zip(npz['sources'],npz['codes'],strict=True))

def dataset():
    states=codes()
    for task,fullname in SERIES.items():
        for i,r in enumerate(jread(D/(fullname+'.json'))):
            x=np.stack([states[Path(p).stem] for p in r['paths']])
            assert x.shape==(5,sum(PARTS.values()))
            yield task,r['id'],i,x

def subset(x,kind):
    if kind=='noperch':return unit(x[:,:-PARTS['Perch']])
    if kind=='song':return unit(x[:,:PARTS['SongMAE']])
    return x

def cases():
    for task,item,i,x in dataset():
        for mode in MODES:
            for kind in RUNS:
                y=independent(subset(x,kind),mode)
                if kind=='cycle':y=np.vstack([np.roll(y[:4],1,axis=0),y[-1]])
                if kind=='repeat':y=np.vstack([y[:4],y[i%4]])
                seed=int(kind[1:]) if kind in RUNS[:3] else 100
                yield (task,item,mode,kind),y,seed,'3' if kind=='triple' else '1'

def read():
    old={}
    dest=B/'predictions.jsonl'
    if dest.exists():
        for r in map(json.loads,dest.read_text().splitlines()):
            k=tuple(r['key'])
            assert k not in old and r['symbols']==list(CODES) and r['top']==CODES[np.argmax(r['logits'])]
            old[k]=r
    return old

def validate():
    old=read()
    used=set()
    for k,x,seed,configuration in cases():
        if k not in old:continue
        used.add(k)
        r=old[k]
        assert r['seed']==seed and r['length']==configuration and r['signal_sha']==H(np.ascontiguousarray(x,dtype='f').tobytes())
    assert used==set(old)
    return old

def main():
    cfg=settings()
    freeze(B/'inputs.sha256',[B/f for f in ['simulation.sha256','codes.sha256','plan.md','run.py','score.py']])
    prior=validate()
    size=640*len(MODES)*len(RUNS)
    if len(prior)<size:
        with Reader() as reader,(B/'predictions.jsonl').open('a',buffering=1) as out:
            for i,(k,x,seed,length) in enumerate(cases(),1):
                if k in prior:continue
                r=reader.call(x,cfg[length],seed,broken=(k[-1]=='broken'))
                obj=dict(key=k,seed=seed,length=length,**r)
                print(json.dumps(obj,allow_nan=False,separators=(',',':')),file=out)
                if i%256==0:print(i,'/',size,reader.report(),flush=True)
    rows=validate()
    assert len(rows)==size and len({r['input_sha'] for r in rows.values()})==2
    check(B/'inputs.sha256')
    freeze(B/'predictions.sha256',[B/'inputs.sha256',B/'predictions.jsonl'])
    print('Locked',size,'predictions')
if __name__=='__main__':main()
