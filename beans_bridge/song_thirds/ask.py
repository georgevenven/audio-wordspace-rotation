"""Continuous early, middle and late input vectors. Only the downstream judge loads annotations."""
import json
from functools import lru_cache
import sys
import numpy as np

from common import ROOT,H,check,freeze,jread,save

sys.path[:0]=[str(ROOT/k) for k in ('new_songs','song_internal')]
from questions import (F as NEW,PILOT,SLOTS,gguf,MODEL,Vocabulary,GROUP_LIMIT,positions,
                       dataset,Stream,dryrun,saved)
from decisions import group_decision
from extract import COMPLETE
from rotation import load
from listen import LEAD,END,REQUEST,F as GROUP
from events import pool
from glimmer import render

F=ROOT/'song_thirds'
ARMS=('ordered','constant','reverse','mixed','random','random_constant','limited','limited_constant')


def question(n,limited):
    pre=LEAD.replace('in time order','in random order')
    info=('The ID is followed by three continuous vectors describing the sound from beginning '
          'to middle to end. Compare corresponding parts of different sounds. ')
    prompt=pre+info+END
    if limited:
        prompt+='Use only letters A through L. Use as few types as the sounds justify.\n'
    items='\n'.join(str(j+1)+' @ @ @' for j in range(n))
    return render(prompt+items+'\n'+REQUEST)


def records():
    previous=jread(GROUP/'design.json')['clips']
    locked=jread(NEW/'representations.json')
    original=jread(PILOT/'rotations.json')
    assert not set(COMPLETE)&set(dataset())
    for c in COMPLETE:
        bank=load(c)
        for key in ('full','random'):
            assert H(bank[key].tobytes())==original[c]['slots'][key]
        yield c,bank,previous[c]['bounds'],previous[c]['permutation']
    for c in dataset():
        with np.load(SLOTS/(c+'.npz')) as bundle:
            bank={k:bundle[k] for k in ('full','random')}
        for key,z in bank.items():
            assert H(z.tobytes())==locked[c]['signals'][key]
        times=locked[c]['timing']['energy']
        yield c,bank,times,positions(c,len(times),'primary').tolist()


def sections(c,bank,times,order):
    n=len(order)
    assert n==len(times) and n>1 and sorted(order)==list(range(n))
    sections=pool(times,3)
    wholes=pool(times)
    cubes={}
    for k in ('full','random'):
        z=bank[k]
        cube=(sections@z).reshape(n,3,-1)
        avg=wholes@z
        np.testing.assert_allclose(cube.mean(1),avg,atol=1.e-7,rtol=0)
        cubes[k]=cube.astype('f')
        cubes[k+'_constant']=np.repeat(avg[:,None,:],3,axis=1).astype('f')
    ranked=sorted(range(n),key=lambda i:H(f'song-third-v1/{c}/{i}'))
    indices=ranked[:n//2]
    main=cubes['full']
    alt=main.copy()
    alt[indices]=alt[indices,::-1]
    audit=np.linalg.norm(np.diff(main.astype(float).reshape(n,-1),axis=0),axis=1)
    for q in (main[:,::-1],cubes['random']):
        check=np.linalg.norm(np.diff(q.astype(float).reshape(n,-1),axis=0),axis=1)
        np.testing.assert_allclose(audit,check,rtol=1.e-6,atol=1.e-6)
    for arm,raw in zip(ARMS,[main,cubes['full_constant'],main[:,::-1],alt,cubes['random'],cubes['random_constant'],
                             main,cubes['full_constant']],strict=True):
        slots=raw[order].reshape(n*3,-1).copy()
        yield arm,question(n,arm.startswith('limited')),slots


def receipt(slots,raw,x):
    assert len(x)+GROUP_LIMIT<4096
    return dict(sha=H(x.tobytes()),slots=H(slots.tobytes()),text=H(raw),tokens=len(x))


def plan():
    deps=[NEW/'prompts.sha256',NEW/'grade-plan.sha256',ROOT/'song_internal/validation.sha256',
          GROUP/'scores.sha256',ROOT/'docs/song-thirds.md',F/'ask.py',F/'outcomes.py']
    for p in deps[:4]:
        check(p)
    assert not (NEW/'reference.json').exists()
    gg=gguf.GGUFReader(str(ROOT/'models'/MODEL))
    native=next(v for v in gg.tensors if v.name=='token_embd.weight')
    @lru_cache(None)
    def value(i):
        return gguf.dequantize(native.data[i:i+1],native.tensor_type)[0]
    data={}
    with Vocabulary() as vocab:
        @lru_cache(maxsize=12)
        def raw_input(raw):
            ids=vocab.toks(raw)
            idx=np.flatnonzero(ids==vocab.token(' @'))
            return np.stack([value(int(i)) for i in ids]),idx
        for c,bank,times,order in records():
            asks={}
            for a,raw,slots in sections(c,bank,times,order):
                source,indices=raw_input(raw)
                assert len(indices)==3*len(times)
                x=source.copy()
                x[indices]=slots
                asks[a]=receipt(slots,raw,x)
            assert len({r['text'] for r in asks.values()})==2
            assert len({r['sha'] for r in asks.values()})==8
            assert asks['ordered']['slots']==asks['limited']['slots']
            data[c]=dict(times=times,order=order,arms=asks)
            print(c,len(data),len(asks)*len(data))
    assert len(data)==102 and sum(len(r['times']) for r in data.values())==3315
    p=F/'plan.json'
    save(p,data,True)
    freeze(F/'plan.sha256',[*deps,p])


def run():
    check(F/'plan.sha256')
    plans=jread(F/'plan.json')
    p=F/'turns.jsonl'
    old=saved(p)
    i=0
    with Stream() as g,p.open('a') as writer:
        assert dryrun(g)==jread(PILOT/'decoder-test.json')
        for c,bank,times,order in records():
            design=plans.pop(c)
            assert times==design['times'] and order==design['order']
            for a,raw,slots in sections(c,bank,times,order):
                i+=1
                expected=design['arms'].pop(a)
                if (c,a) in old:
                    assert old.pop((c,a))['sha']==expected['sha']
                    continue
                x=g.fill(raw,slots)
                assert receipt(slots,raw,x)==expected
                trial=g.decode(x,GROUP_LIMIT)
                assert trial['sha']==expected['sha']
                record=dict(clip=c,arm=a,**trial)
                print(json.dumps(record,ensure_ascii=False,allow_nan=False,separators=(',',':')),file=writer,flush=True)
                print(i,'/',816,c,a,trial['generated'],g.report())
            assert not design['arms']
    assert len(saved(p))==i==816 and not old and not plans
    freeze(F/'turns.sha256',[F/'plan.sha256',p])


def declare():
    check(F/'turns.sha256')
    outputs=saved(F/'turns.jsonl')
    plans=jread(F/'plan.json')
    entries={}
    for c,design in plans.items():
        rows={}
        for a in ARMS:
            info=outputs.pop((c,a))
            assert info['sha']==design['arms'][a]['sha']
            result=group_decision(info,design['times'],design['order'])
            rows[a]=result
            if a=='ordered':
                rows['printed']=group_decision(info,design['times'],list(range(len(design['times']))))
        entries[c]=rows
    assert not outputs
    p=F/'decisions.json'
    save(p,entries,True)
    freeze(F/'decisions.sha256',[F/'turns.sha256',p])


if __name__=='__main__':
    if 'plan' in sys.argv:
        plan()
    else:
        run()
        declare()
