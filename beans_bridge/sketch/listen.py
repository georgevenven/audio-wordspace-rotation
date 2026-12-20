"""Re-introduce raw encoded sounds as keys. Neither prose nor pairwise similarities enter this stage."""
from common import *
import sys
sys.path.insert(0,str(ROOT/'induction'))
from carrier import *
K=ROOT/'sketch'
VIEWS=['song','mel']
RUNS=['s100','s101','s102','raw','broken']

def check_inputs():
    for root,tags in [(K,['dictionary','natural','synthesis','programs/inputs','programs/answers']),
                      (B,['simulation-inputs','selection'])]:
        for tag in tags:check(root/(tag+'.sha256'))

def bank(file,view):
    with np.load(K/(file+'.npz')) as f:
        return dict(zip(f['keys'],f[view],strict=True))

def episodes(view):
    entries=bank('natural',view);refs=bank('dictionary',view)
    for domain,rows in jread(K/'questions.json').items():
        files=[r['sound'] for r in rows.values()]
        shift=next(m for m in range(1,len(files)) if all(p!=q for p,q in zip(files,np.roll(files,-m))))
        for i,(k,r) in enumerate(rows.items()):
            x=np.stack([refs[a] for a in r['options']]+[entries[r['sound']]])
            yield domain,k,x,entries[files[(i+shift)%len(files)]]

def inputs():
    for domain,k,x,_ in episodes('song'):
        centered=independent(x,'centered')
        for cond in RUNS:
            seed=int(cond[1:]) if cond in RUNS[:3] else 100
            yield (domain,k,cond),x if cond=='raw' else centered,seed
def recorded():
    dest=K/'lookup.jsonl'
    prior={}
    if dest.exists():
        for r in map(json.loads,dest.read_text().splitlines()):
            k=tuple(r['key'])
            assert k not in prior and r['top']==CODES[np.argmax(r['logits'])]
            prior[k]=r
    used=set()
    for k,h,seed in inputs():
        if k not in prior:continue
        used.add(k)
        assert prior[k]['signal_sha']==H(np.ascontiguousarray(h,dtype='f').tobytes()) and prior[k]['seed']==seed
    assert used==set(prior)
    return prior
def main():
    check_inputs()
    check(K/'readout.sha256')
    freeze(K/'inputs.sha256',[K/'readout.sha256',K/'dictionary.sha256',B/'selection.sha256',B/'simulation-inputs.sha256'])
    cfg=jread(B/'selection.json')['chosen']['1']['options']
    existing=recorded()
    with Reader() as g,(K/'lookup.jsonl').open('a',buffering=1) as out:
        for i,(k,h,seed) in enumerate(inputs(),1):
            if k in existing:continue
            r=g.call(h,cfg,seed=seed,broken=k[-1]=='broken')
            print(json.dumps(dict(key=k,seed=seed,**r),allow_nan=False,separators=(',',':')),file=out)
            if i%200==0:print(i,'/',529*len(RUNS),g.report(),flush=True)
    assert len(recorded())==529*len(RUNS)
    freeze(K/'answers.sha256',[K/'inputs.sha256',K/'lookup.jsonl'])
if __name__=='__main__':main()
