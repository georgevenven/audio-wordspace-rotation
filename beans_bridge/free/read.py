"""Replay frozen inputs, keeping the winner across all 202,048 tokens."""
from common import *
import sys
sys.path[:0]=[str(ROOT/'orient'),str(ROOT/'demo')]
import arrange
from raw_lookup import prepare,slots
from carrier import Reader
from run import dataset
from scipy.special import logsumexp
import numpy as np

F=ROOT/'free'
ARM=['centered','span','rigid','subspace','translated','broken','broken_t']


def old():
    data={}
    for root,name in [('induction','predictions'),('span','beans'),('orient','beans')]:
        check(ROOT/root/(name+'.sha256'))
        for r in map(json.loads,(ROOT/root/(name+'.jsonl')).open()):
            g,k,*tag=r['key']
            if root=='induction' and tag==['centered','s100']:m='centered'
            elif root=='span' and tag==['s100']:m='span'
            elif root=='orient' and tag[0] in ARM[2:]:m=tag[0]
            else:continue
            assert (g,k,m) not in data
            data[g,k,m]=r
    assert len(data)==len(ARM)*640
    return data


def trial():
    archive=old()
    props=arrange.vocab()
    for g,k,i,x in dataset():
        y=prepare(x,'span')
        frame=arrange.Carrier(y[:4],props[:4])
        v=dict(arrange.package(y,frame,props,'beans'))
        v.update(centered=slots(prepare(x,'centered'),100),span=slots(y,100))
        for a in ARM:
            tag=g,k,a
            yield tag,v[a],archive.pop(tag)
    assert not archive


def plan():
    assert len(old())==4480
    freeze(F/'inputs.sha256',[F/'read.py',F/'report.py',ROOT/'docs/free-choice.md',ROOT/'orient/beans.sha256',
      ROOT/'span/beans.sha256',ROOT/'induction/predictions.sha256',ROOT/'bridge/vectors.py',ROOT/'demo/raw_lookup.py'])


def stored():
    path=F/'out.jsonl'
    data={}
    if path.exists():
        for v in map(json.loads,path.open()):
            k=tuple(v['key'])
            assert k not in data
            data[k]=v
    return data


def run():
    check(F/'inputs.sha256')
    done=stored()
    with Reader() as lang,(F/'out.jsonl').open('a',buffering=1) as out:
        base,pos,letters,sha=lang.blank('copy',1)
        for i,(tag,v,prev) in enumerate(trial(),1):
            x=base.copy()
            x[pos]=v
            digest=H(x.tobytes())
            assert sha==prev['input_sha'] and digest==prev['vector_sha'],tag
            if tag in done:
                assert done.pop(tag)['input']==digest
                continue
            full=lang.forward(x).astype('d')
            selected=full[letters]
            norm=logsumexp(full)
            best=int(full.argmax())
            text=lang.piece(best).decode(errors='replace')
            exact=letters.index(best) if best in letters else -1
            token='ABCD'.index(text.strip()) if text.strip() in list('ABCD') else -1
            err=float(np.max(np.abs(selected-prev['logits'])))
            score=float(logsumexp(selected)-norm)
            same='ABCD'[int(selected.argmax())]==prev['top']
            rank=int(np.sum(full>selected.max()))+1
            assert len(full)==202048 and (exact<0 or rank==1 and exact==int(selected.argmax()))
            if 'logmass' in prev:assert abs(score-prev['logmass'])<.003
            rec=dict(key=tag,input=digest,logits=selected.tolist(),mass=float(np.exp(score)),same=same,error=err,
                     top=best,probability=float(np.exp(full[best]-norm)),piece=text,strict=exact,lenient=token,
                     rank=rank,forced=int(selected.argmax()))
            print(json.dumps(rec,separators=(',',':'),allow_nan=False),file=out)
            if i%140==0:print(i,'/ 4480',lang.report())
    assert not done and len(stored())==4480
    freeze(F/'outputs.sha256',[F/'inputs.sha256',F/'out.jsonl'])


if __name__=='__main__':
    if 'plan' in sys.argv:plan()
    else:run()
