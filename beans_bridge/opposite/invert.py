"""A counterfactual read with the same prompt, support vectors, map and positions."""
from common import *
import sys
import numpy as np
sys.path.insert(0,str(ROOT/'span'))
from sample import samples, change, J, B, Z
from run import dataset, independent
from carrier import Reader, CODES
from play import Compass, board, relabel

O=ROOT/'opposite'
SOURCES=('beans','speech')
SEEDS=['s100','s101','s102']
MODES={'beans':['independent','centered','span'],'speech':['centered','span']}
N={'beans':640,'speech':1639}


def tests(study):
    if study=='speech':
        return [*SEEDS,'broken','map','remap','map_broken']
    return [*SEEDS,'broken','cycle']


def examples(study):
    if study=='beans':
        for g,k,_,raw in dataset():
            a=independent(raw,'centered')
            yield g,k,dict(independent=raw, centered=a, span=change(a,'span'))
    elif study=='speech':
        for g,k,a,basis in samples():
            if g=='speech':
                yield g,k,dict(centered=a,span=change(a,'span',basis))
    else:raise ValueError(study)


def cases(study):
    for g,k,observations in examples(study):
        for mode,x in observations.items():
            for arm in tests(study):
                v=x.copy()
                if arm=='cycle':v[:4]=np.roll(x[:4],1,axis=0)
                key=g,k,mode,arm
                seed=int(arm[1:]) if arm in SEEDS else 100
                b=board(k) if arm.startswith('map') or arm=='remap' else None
                if arm=='remap':b=relabel(b)
                sha=H(np.ascontiguousarray(v,dtype='f').tobytes())
                v[-1]*=-1
                yield key,v,seed,b,sha


def prepare():
    for f in [B/'inputs.sha256',J/'inputs.sha256',Z/'audit.sha256']:check(f)
    for name in SOURCES:
        counts=Counter()
        for (g,k,m,a),x,seed,b,sha in cases(name):
            assert np.isfinite(x).all() and np.allclose(np.linalg.norm(x,axis=1),1.)
            counts[m,a]+=1
        assert set(counts)=={(m,a) for m in MODES[name] for a in tests(name)}
        assert set(counts.values())=={N[name]}
        print(name,sum(counts.values()),'opposite readings')
    freeze(O/'inputs.sha256',[B/'inputs.sha256',J/'inputs.sha256',Z/'audit.sha256',
        ROOT/'docs/opposite.md',O/'invert.py',O/'evaluate.py'])


def load(study):
    dest=O/(study+'.jsonl')
    data={}
    if dest.exists():
        for r in map(json.loads,dest.read_text().splitlines()):
            k=tuple(r['key'])
            assert k not in data and r['top']==CODES[np.argmax(r['logits'])]
            data[k]=r
    return data


def verify(study):
    data=load(study);seen=set()
    for key,v,seed,b,sha in cases(study):
        if key in data:
            r=data[key]
            assert r['signal_sha']==H(np.ascontiguousarray(v,dtype='f').tobytes())
            assert r['positive_sha']==sha and r['seed']==seed
            assert r['board']==(list(b) if b else None)
            seen.add(key)
    assert set(data)==seen
    return data


def run(study):
    check(O/'inputs.sha256')
    previous=verify(study)
    cfg=jread(B/'selection.json')['chosen']['1']['options']
    total=N[study]*len(MODES[study])*len(tests(study))
    output=O/(study+'.jsonl')
    cls=Compass if study=='speech' else Reader
    with cls() as model,output.open('a',buffering=1) as f:
        for i,(key,z,seed,b,sha) in enumerate(cases(study),1):
            if key in previous:continue
            if b:
                result=model.move(z,cfg,b,broken=key[-1]=='map_broken')
            else:
                result=model.call(z,cfg,seed,broken=key[-1]=='broken')
            row=dict(key=key,seed=seed,board=b,positive_sha=sha,**result)
            print(json.dumps(row,allow_nan=False,separators=(',',':')),file=f)
            if i%256==0:print(i,'of',total,model.report(),flush=True)
    assert len(verify(study))==total
    freeze(O/(study+'.sha256'),[output,O/'inputs.sha256'])
    print('Locked',total)


if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:run(sys.argv[1])

