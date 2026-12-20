"""Rotate the same audio into four unrelated word directions, using a fixed Glimmer prompt."""
from pathlib import Path
import argparse
import contextlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'demo'),str(ROOT/'orient')]
import raw_lookup as demo
from rotate import Carrier
import numpy as np

WORDS=(' lake',' salt',' rope',' tank')
ARMS=('random','rigid','translated','broken')
GROUPS=('crow','otter','unseen','zebra')


def frames(x,words):
    if words.shape!=(4,6656) or not np.isfinite(words).all():
        raise ValueError('Expected the four Glimmer input embeddings.')
    if x.shape[1]<4 or len(np.unique(x[:4],axis=0))!=4:
        raise ValueError('Need four distinct, non-degenerate references of dimension at least four.')
    try:
        f=Carrier(x[:4],words)
    except AssertionError as exc:
        raise ValueError('The four sound directions must span three dimensions after centering.') from exc
    placed=f.place(x)
    return dict(random=demo.slots(x,100),rigid=placed.astype('f')*(5*demo.BASE_NORM),
                translated=f.translate(placed),broken=f.place(x,broken=True).astype('f')*(5*demo.BASE_NORM))


def observe(model,values):
    h,pos,tokens,signature=model.blank('copy',1)
    v=h.copy()
    v[pos]=values
    raw=model.forward(v)
    z=raw[tokens].astype('d')
    return dict(slot_sha=demo.digest(values),vector_sha=demo.digest(v),input_sha=signature,
                logits=z.tolist(),top=demo.LETTERS[int(z.argmax())])


def readings(group,ex,signal):
    records={'random':ex['reads']['span']['100']}
    with (ROOT/'orient/beans.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            g,k,a=r['key']
            if g==group and k==ex['id'] and a in ARMS:
                assert a not in records
                records[a]=r
    assert set(records)==set(ARMS)
    if any(r['signal_sha']!=demo.digest(signal) for r in records.values()):
        raise ValueError('Stored outputs do not match these projected features.')
    return records


def execute(signal,model,store=None):
    keys=model.embed([model.token(w) for w in WORDS])
    v=frames(signal,keys)
    if store:
        with store.open('xb') as f:np.savez(f,**v)
    return {arm:observe(model,v[arm]) for arm in ARMS}


def check(model=None):
    for name in GROUPS:
        raw,ex=demo.load_inputs(demo.parser().parse_args(['--example',name]))
        signal=demo.prepare(raw,'span')
        archive=readings(name,ex,signal)
        if model is not None:
            now=execute(signal,model)
            for a,t in archive.items():
                for field in ['top','slot_sha','vector_sha','input_sha']:
                    assert now[a][field]==t[field],(name,a,field)
                np.testing.assert_allclose(t['logits'],now[a]['logits'],rtol=0.,atol=1.e-5)
        print(name,ex['id'],' '.join(a+'='+archive[a]['top'] for a in ARMS))


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group()
    source.add_argument('--example',choices=GROUPS,default='crow')
    source.add_argument('--audio',nargs=5,type=Path,metavar=('A','B','C','D','QUERY'))
    source.add_argument('--vectors',type=Path,help='NumPy array with five floating point rows.')
    source.add_argument('--check',action='store_true',help='Test all four bundled cases.')
    p.add_argument('--save-slots',type=Path)
    p.add_argument('--live',action='store_true',help='Load a local Glimmer checkpoint for actual inference.')
    args=p.parse_args()
    if not args.live and any((args.audio,args.vectors,args.save_slots)):
        p.error('New inputs or exporting actual Glimmer slots require --live.')
    if args.save_slots and args.check:p.error('Use --save-slots with one case.')
    with contextlib.redirect_stdout(sys.stderr):
        if not args.check:
            raw,ex=demo.load_inputs(args)
            x=demo.prepare(raw,'span')
        if args.live:
            from carrier import Reader
            context=Reader()
        else:context=contextlib.nullcontext()
    with context as model:
        if args.check:
            check(model)
            return
        if args.live:response=execute(x,model,args.save_slots)
        else:response=readings(args.example,ex,x)
    result={'source':'live' if args.live else 'recorded','conditional_on':'one of A B C D',
            'projected_input_sha256':demo.digest(x)}
    for arm in ARMS:
        row=response[arm]
        z=np.asarray(row['logits'])
        y=np.exp(z-z.max())
        result[arm]=dict(letter=row['top'],probability=dict(zip(demo.LETTERS,(y/y.sum()).tolist())),
                         sequence_sha256=row['vector_sha'])
    result['cosine_control']=demo.LETTERS[int((x[:4].astype('d')@x[4].astype('d')).argmax())]
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':cli()
