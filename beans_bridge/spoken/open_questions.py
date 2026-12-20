"""Ordinary single-turn questions with one or two continuous positions and no restricted answer."""
from functools import lru_cache
import json
import sys
import numpy as np

from common import ROOT,H,jread,check,save,freeze
sys.path[:0]=[str(ROOT/k) for k in ('native','syllables','switch')]
from prepare import G,BOARDS,LEX,THINGS,board,relabel,situation
from stream import Stream
from ask_song import dryrun
from align import HERE as S,WORDS,PAIR,describe
from glimmer import render
from token_check import Vocabulary

F=ROOT/'spoken'
QUESTIONS=('copy','cardinal','map','remap','opposite','clock')
STYLES=('primary','broken','reassign')
CHOICES=('mapped','constant')
LIMIT=16


def prompt(q,b):
    if q=='copy':
        s='Repeat the given direction. Write only the single word.\nDirection: @'
    elif q=='cardinal':
        s=('On a standard map with north at the top, which cardinal direction does this move point to? '
           'Write only the single compass direction.\nMove direction: @')
    elif q=='clock':
        s=('On a standard round analog clock the hour hand points exactly in the direction given. '
           'What hour number is it pointing at? Write only the number in digits.\nDirection: @')
    elif q=='opposite':
        s='Give the exact opposite of the indicated direction. Write only the single English word.\nDirection: @'
    elif q in ('map','remap'):
        layout=b if q=='map' else relabel(b)
        original=situation(layout,word=4)
        assert original.endswith(' up')
        s=original[:-2]+'@'
        s=s.replace('you land on.','you land on. Write only its name.')
    else:
        raise ValueError(q)
    assert s.count(' @')==1
    return render(s)


def dual_input(task):
    text=describe(task)[0]
    assert text.count(' @')==2
    return render(text.replace('\nRequest:',' Write only one word.\nRequest:'))


def constants():
    for q in QUESTIONS:
        if q=='remap':
            continue
        for i,b in enumerate(BOARDS):
            if i and q!='map':
                continue
            yield q,i,prompt(q,b)


def samples():
    with np.load(G/'slots.npz',allow_pickle=False) as src:
        data={k:src[k] for k in (*STYLES,'keys','lexicon','centroid')}
    assert data['lexicon'].shape==(4,6656)
    for q,i,raw in constants():
        for j in range(5):
            v=data['centroid'][None,:] if j==4 else data['lexicon'][j:j+1]
            yield ('reference',q,i,j),raw,v
    for i,k in enumerate(data['keys']):
        k=str(k)
        b=board(k)
        for q in QUESTIONS:
            raw=prompt(q,b)
            for m in STYLES:
                yield ('recording',q,k,m),raw,data[m][i:i+1]
    with np.load(S/'slots.npz',allow_pickle=False) as src:
        data={k:src[k] for k in ('mapped','lexicon','keys','centroid')}
    index={str(v):i for i,v in enumerate(data['keys'])}
    for q in PAIR:
        text=dual_input(q)
        for i in range(6):
            for j in range(6):
                yield ('literal_pair',q,i,j),text,data['lexicon'][[i,j]]
        for tag,(a,b) in jread(S/'pairings.json').items():
            t=data['mapped'][[index[a],index[b]]]
            empty=t.copy()
            empty[1]=data['centroid']
            yield ('pair',q,tag,'mapped'),text,t
            yield ('pair',q,tag,'constant'),text,empty


def fingerprints():
    prompts={}
    rows={}
    for uid,raw,z in samples():
        key='/'.join(map(str,uid))
        assert z.dtype==np.float32 and np.isfinite(z).all()
        name=H(raw)
        prompts[name]=raw
        assert key not in rows
        rows[key]=[name,H(z.tobytes())]
    assert len(rows)==(24+4)*5+1639*6*3+72+1512*4
    return dict(rows=rows,prompts=prompts)


def plan():
    deps=[G/'scores.sha256',S/'inputs.sha256',ROOT/'syllables/outputs.sha256',ROOT/'docs/spoken.md',
          F/'open_questions.py',F/'record.py']
    for p in deps[:3]:
        check(p)
    data=fingerprints()
    with Vocabulary() as v:
        for raw in data['prompts'].values():
            ids=v.toks(raw)
            positions=np.flatnonzero(ids==v.token(' @'))
            assert len(positions) in (1,2)
            assert len(ids)+LIMIT<4096
            for wd in (LEX if len(positions)==1 else WORDS):
                trial=ids.copy()
                trial[positions]=v.token(' '+wd)
                np.testing.assert_array_equal(v.toks(raw.replace(' @',' '+wd)),trial)
    p=F/'prompts.json'
    save(p,data,True)
    freeze(F/'inputs.sha256',[*deps,p])
    print(len(data['rows']),'questions',len(data['prompts']),'templates')


def records():
    out={}
    p=F/'answers.jsonl'
    if p.exists():
        for r in map(json.loads,p.open()):
            k=tuple(r['key'])
            assert k not in out and 1<=r['generated']==len(r['tokens'])<=LIMIT
            assert r['ended'] or r['generated']==LIMIT
            out[k]=r
    return out


def main():
    check(F/'inputs.sha256')
    plan=jread(F/'prompts.json')
    rows=plan['rows']
    seen=records()
    p=F/'answers.jsonl'
    total=len(rows)
    with Stream() as g,p.open('a',buffering=1) as dst:
        assert dryrun(g)==jread(ROOT/'syllables/decoder-test.json')
        for i,(uid,raw,z) in enumerate(samples(),1):
            name='/'.join(map(str,uid))
            assert rows.pop(name)==[H(raw),H(z.tobytes())]
            x=g.fill(raw,z)
            if uid in seen:
                assert seen.pop(uid)['sha']==H(x.tobytes())
                continue
            if uid[0] in ('reference','literal_pair') and (uid[0]=='literal_pair' or uid[-1]<4):
                actual=raw
                letters=[WORDS[wd] for wd in uid[2:]] if uid[0]=='literal_pair' else [LEX[uid[-1]]]
                for wd in letters:
                    actual=actual.replace(' @',' '+wd,1)
                np.testing.assert_array_equal(g.embed(g.toks(actual)),x)
            report=g.decode(x,LIMIT)
            print(json.dumps(dict(key=uid,**report),ensure_ascii=False,allow_nan=False,separators=(',',':')),file=dst)
            if i%250==0 or i in (1,total):
                print(i,'/',total,g.report())
    assert not seen and not rows and len(records())==total
    freeze(F/'answers.sha256',[F/'inputs.sha256',p])


if __name__=='__main__':
    plan() if 'plan' in sys.argv else main()
