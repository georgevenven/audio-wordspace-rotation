"""Causal version of the simple one-letter experiment, now with one ID for each anonymous sound."""
from functools import lru_cache
import json
import sys

import numpy as np
from scipy.special import logsumexp

from common import ROOT,H,check,freeze,jread,save
from examples import F,GROUPS,COMPLETE,METHODS,template,cases
from token_check import Vocabulary
from stream import Stream,IP
from vectors import gguf,MODEL
from ask_song import dryrun


def stamp(x,layout,v,order):
    return dict(sha=H(x.tobytes()),slots=H(v.tobytes()),text=H(layout),rows=order,tokens=len(x))


def make():
    check(GROUPS/'scores.sha256')
    model=gguf.GGUFReader(str(ROOT/'models'/MODEL))
    tok=next(v for v in model.tensors if v.name=='token_embd.weight')
    @lru_cache(None)
    def row(i):
        return gguf.dequantize(tok.data[i:i+1],tok.tensor_type)[0]
    designs={}
    with Vocabulary() as v:
        ids=[v.token(str(j)) for j in range(1,90)]
        assert len(set(ids))==len(ids)
        @lru_cache(maxsize=12)
        def view(lengths):
            prompt=template(lengths)
            sequence=v.toks(prompt)
            table=np.stack([row(int(i)) for i in sequence])
            pos=np.flatnonzero(sequence==v.token(' @'))
            assert len(sequence)<4094 and len(pos)==sum(lengths)
            return table,pos,prompt
        for c in COMPLETE:
            for tag,lengths,vectors,order in cases(c):
                table,spots,raw=view(lengths)
                x=table.copy()
                x[spots]=vectors
                designs[tag]=stamp(x,raw,vectors,order)
            print(c,len(designs))
    assert len(designs)==429*len(METHODS)
    p=F/'plan.json'
    content=dict(ids=ids,jobs=designs)
    if p.exists():
        assert jread(p)==content
    else:
        save(p,content,True)
    freeze(F/'plan.sha256',[p,F/'point.py',F/'examples.py',F/'measure.py',ROOT/'docs/song-lookup.md',
           GROUPS/'scores.sha256',ROOT/'syllables/inputs.sha256'])


def read(g,x,ids):
    logits=g.forward(x).astype(float)
    selected=logits[ids]
    free=int(logits.argmax())
    events=np.full(2,-1,np.int32)
    n=g.lib.generate_frames(len(x),2,events.ctypes.data_as(IP))
    assert n in (1,2) and int(events[0])==free
    g.tokens+=n-1
    closed=bool(n==2 and g.lib.is_end(int(events[1])))
    j=ids.index(free) if free in ids else -1
    return dict(raw=events[:n].tolist(),open=j,exact=j if closed else -1,restricted=int(selected.argmax()),
                closed=closed,probability=float(np.exp(logsumexp(selected)-logsumexp(logits))),
                choice_scores=selected.tolist())


def prior(p):
    out={}
    if p.exists():
        for item in map(json.loads,p.open()):
            assert item['id'] not in out
            out[item['id']]=item
    return out


def main():
    check(F/'plan.sha256')
    meta=jread(F/'plan.json')
    todo=meta['jobs']
    path=F/'answers.jsonl'
    seen=prior(path)
    total=len(todo)
    with Stream() as g,path.open('a',buffering=1) as f:
        assert dryrun(g)==jread(ROOT/'syllables/decoder-test.json')
        for c in COMPLETE:
            for tag,lengths,vectors,order in cases(c):
                receipt=todo.pop(tag)
                if tag in seen:
                    assert receipt['sha']==seen.pop(tag)['sha']
                    continue
                prompt=template(lengths)
                x=g.fill(prompt,vectors)
                assert receipt==stamp(x,prompt,vectors,order)
                r=read(g,x,meta['ids'][:len(order)-1])
                result=dict(id=tag,sha=receipt['sha'],**r)
                print(json.dumps(result,separators=(',',':'),allow_nan=False),file=f)
                count=total-len(todo)
                if count%50==0 or count==total:
                    print(count,'/',total,tag,g.report())
    assert not todo and not seen and len(prior(path))==total
    freeze(F/'answers.sha256',[path,F/'plan.sha256'])


if __name__=='__main__':
    make() if 'plan' in sys.argv else main()
