"""Freeze the text, ordering and every continuous slot before any labels enter the study."""
from functools import lru_cache
import json
import sys

import numpy as np

from common import ROOT,H,jread,check,freeze,save
from select_audio import F,PILOT,CACHE,dataset
from represent import SLOTS,unit,GAIN,gguf,MODEL,Vocabulary
sys.path.insert(0,str(ROOT/'song_groups'))
from listen import interval_prompt,LIMIT as GROUP_LIMIT
from ask_song import prompt,dryrun,saved,LIMIT as FULL_LIMIT
from rotation import shuffle
from stream import Stream

FREE=('bare','full','permuted')
LISTS=('primary','control','alternative','baseline','direction','length','constant',
       'honest','chronological','repeat','frequent','null')
ALL=FREE+LISTS


def positions(c,n,condition):
    if condition=='chronological':
        return np.arange(n)
    salt='order-replay/' if condition=='repeat' else 'note-shuffle/'
    return np.random.default_rng(int(H(salt+c)[:16],16)).permutation(n)


def enter(c,r):
    with np.load(SLOTS/(c+'.npz')) as bundle:
        slots={k:bundle[k] for k in bundle.files}
    assert all(H(v.tobytes())==r['signals'][k] for k,v in slots.items())
    frames=slots['full']
    assert frames.shape==(1000,6656)
    for arm in FREE:
        x=frames[shuffle(c)] if arm=='permuted' else frames
        yield arm,prompt(arm=='bare'),x,None
    main=slots['primary'].astype(float)
    origin=unit(main.mean(0))
    norm=np.linalg.norm(main,axis=1,keepdims=True)
    bank=dict(slots)
    bank['direction']=(GAIN*unit(main)).astype('f')
    bank['length']=(norm*origin[None,:]).astype('f')
    bank['constant']=np.broadcast_to(origin*GAIN,main.shape).astype('f')
    for arm in LISTS:
        items=bank[arm] if arm in bank else slots['primary']
        n=len(items)
        assert n==len(r['timing'][arm if arm in ('frequent','null') else 'energy'])
        take=positions(c,n,arm)
        text=interval_prompt([1]*n,False)
        if arm=='honest':
            text=text.replace('numbered from 1 in time order','numbered from 1 in random order')
            assert 'in random order' in text
        yield arm,text,items[take],take.tolist()


def receipt(arm,raw,v,p,x):
    limit=FULL_LIMIT if arm in FREE else GROUP_LIMIT
    assert len(x)+limit<4096
    return dict(text=H(raw),slots=H(v.tobytes()),sha=H(x.tobytes()),tokens=len(x),limit=limit,order=p)


def plan():
    deps=[F/'representations.sha256',PILOT/'outputs.sha256',ROOT/'song_groups/scores.sha256']
    for p in deps:
        check(p)
    signals=jread(F/'representations.json')
    gg=gguf.GGUFReader(str(ROOT/'models'/MODEL))
    token=next(v for v in gg.tensors if v.name=='token_embd.weight')
    @lru_cache(None)
    def row(i):
        return gguf.dequantize(token.data[i:i+1],token.tensor_type)[0]
    plans={}
    with Vocabulary() as vocab:
        @lru_cache(maxsize=32)
        def template(text):
            ids=vocab.toks(text)
            return np.stack([row(int(i)) for i in ids]),np.flatnonzero(ids==vocab.token(' @'))
        for i,c in enumerate(dataset(),1):
            turns={}
            for arm,raw,v,p in enter(c,signals[c]):
                source,pos=template(raw)
                assert len(v)==len(pos)
                x=source.copy()
                x[pos]=v
                turns[arm]=receipt(arm,raw,v,p,x)
            assert tuple(turns)==ALL
            same=LISTS[:8]
            assert all(turns[a]['order']==turns['primary']['order'] for a in same)
            assert turns['honest']['slots']==turns['primary']['slots']
            assert len({turns[a]['text'] for a in same[:-1]})==1
            assert turns['primary']['order']!=turns['chronological']['order']
            plans[c]=turns
            if i%5==0:
                print(i,len(plans)*len(ALL),'tensors')
    assert len(plans)==90
    p=F/'prompts.json'
    if p.exists():
        assert jread(p)==plans
    else:
        save(p,plans,True)
    freeze(F/'prompts.sha256',[*deps,F/'questions.py',p])


def ask():
    check(F/'prompts.sha256')
    check(F/'grade-plan.sha256')
    plans=jread(F/'prompts.json')
    signals=jread(F/'representations.json')
    path=F/'replies.jsonl'
    previous=saved(path)
    count=0
    goal=len(plans)*len(ALL)
    with Stream() as g,path.open('a') as out:
        assert dryrun(g)==jread(PILOT/'decoder-test.json')
        for c in dataset():
            todo=plans.pop(c)
            for arm,raw,v,p in enter(c,signals[c]):
                count+=1
                intended=todo.pop(arm)
                if (c,arm) in previous:
                    assert previous.pop((c,arm))['sha']==intended['sha']
                    continue
                x=g.fill(raw,v)
                assert receipt(arm,raw,v,p,x)==intended
                if len(v):
                    trial=g.decode(x,intended['limit'])
                else:
                    trial=dict(answer='',sha=intended['sha'],tokens=[],ended=False,generated=0,reason='no events')
                line=dict(clip=c,arm=arm,**trial)
                print(json.dumps(line,ensure_ascii=False,separators=(',',':'),allow_nan=False),file=out,flush=True)
                print(count,'/',goal,c,arm,line['generated'],line['ended'],g.report())
            assert not todo
    assert not plans and not previous and len(saved(path))==count==goal
    freeze(F/'replies.sha256',[F/'prompts.sha256',F/'grade-plan.sha256',path])


if __name__=='__main__':
    plan() if 'plan' in sys.argv else ask()
