"""Ask Glimmer which reference recording matches a query, without a vocabulary mask."""
import argparse
import contextlib
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'turn'), str(ROOT/'letters')]
from listen import demo, frames, WORDS, GROUPS
from templates import placement, reorder, template

KEYS = 'ABCD'


def question(order):
    text, _ = template(lambda raw: raw, 'knn', order)
    for tag in (*KEYS, 'query'):
        text = text.replace(' @', '['+tag+' audio]', 1)
    return text


def predict(model, signal, order, save=None):
    """Make two greedy next-token calls for legal first letters. No post-hoc correction."""
    from glimmer import render, H
    words = model.embed([model.token(s) for s in WORDS])
    vectors = frames(signal, words)['rigid']
    raw, ids, where, keys = placement(model, render, 'knn', order)
    x = model.embed(ids)
    x[where] = vectors
    if save:
        with save.open('xb') as fp:
            np.savez(fp, vectors=vectors, positions=where, original_tokens=ids, binding=np.array(list(order)))
    scores = model.forward(x).astype(float)
    top = int(scores.argmax())
    log_norm = float(np.logaddexp.reduce(scores))
    record = dict(order=order, prompt=H(raw), vector_sha=demo.digest(x), slot_sha=demo.digest(vectors),
                  top=top, piece=model.piece(top).decode(errors='replace'), choices=keys,
                  logits=scores[keys].tolist(), lognorm=log_norm,
                  prediction=keys.index(top) if top in keys else -1)
    if top in keys:
        second = int(model.forward(np.vstack([x, model.row(top)])).argmax())
        record.update(next_token=second, stopped=bool(model.lib.is_end(second)),
                      next_piece=model.piece(second).decode(errors='replace'))
    return record


def verify(row, expected):
    for key in ('order','prompt','vector_sha','slot_sha','choices','top','piece','prediction',
                'next_token','next_piece','stopped'):
        if row.get(key) != expected.get(key):
            raise ValueError('Stored example disagrees on '+key)
    np.testing.assert_allclose(row['logits'],expected['logits'],rtol=0.,atol=1e-5)
    np.testing.assert_allclose(row['lognorm'],expected['lognorm'],rtol=0.,atol=1e-5)


def validate_signal(signal, identifier, stamp):
    if demo.digest(signal) == stamp:
        return 'exact'
    roundoff = json.loads((ROOT/'proof/roundoff.json').read_text())
    entry = identifier+'/span'
    reference = roundoff['pairs'].get(entry+'/100')
    pair = [demo.digest(signal),demo.digest(demo.slots(signal,100))]
    if reference != pair:
        raise ValueError('Projection digest changed. Verify the numerical libraries before comparing.')
    difference = roundoff['differences'][entry]
    if float(signal[4,difference['coordinate']]) != difference['openblas']:
        raise ValueError('The documented rounding case could not be confirmed.')
    return 'verified OpenBLAS rounding case'


def summarize(r):
    valid = r['prediction']>=0 and r.get('stopped', False)
    p = np.exp(np.asarray(r['logits']) - r['lognorm'])
    return dict(reference=KEYS[r['prediction']] if valid else None,
                complete_one_letter=bool(valid), first_token=r['piece'], next_token=r.get('next_piece'),
                probability_by_reference=dict(zip(KEYS,p.tolist())),
                other_token_probability=max(0.,1-float(p.sum())), input_sha256=r['vector_sha'])


def read_examples():
    with (ROOT/'proof/questions.csv').open() as f:
        order = list(csv.DictReader(f))
    with (ROOT/'speak/outputs.jsonl').open() as f:
        result={(k['key'][0],k['key'][1]):k for k in map(json.loads,f) if k['key'][2]=='user'}
    assert len(result)==len(order)==640
    frames = {}
    with (ROOT/'orient/beans.jsonl').open() as f:
        for r in map(json.loads,f):
            g,i,a = r['key']
            if a=='rigid':
                assert r['slot_sha']==result[g,i]['slot_sha']
                frames[g,i]=r['signal_sha']
    with np.load(ROOT/'induction/codes.npz',allow_pickle=False) as bank:
        audio = dict(zip(bank['sources'],bank['codes'],strict=True))
    count = {k:0 for k in GROUPS}
    for row in order:
        g,i = row['group'],row['item']
        key=(g,i)
        count[g]+=1
        codes=np.stack([audio[row[tag]] for tag in 'ABCDQ'])
        yield g,count[g],i,codes,result[key],frames[key],row['truth']


def describe(signal, row, model, identifier=None, truth=None):
    result = dict(source='live' if model is not None else 'stored model outputs')
    if identifier is not None:
        result['item']=identifier
    result['reference_to_letter']=dict(zip(KEYS,row['order']))
    result['question_for_display']=question(row['order'])
    result.update(summarize(row))
    # Never use either the comparator or the answer to build the model input.
    direct=(signal[:4].astype(float) @ signal[-1].astype(float)).argmax()
    result['cosine_reference']=KEYS[direct]
    if truth is not None:
        result['released_reference']=truth
    return result


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--example', choices=GROUPS, default='crow')
    source.add_argument('--vectors', type=Path, help='NumPy floating-point matrix, references A–D then query')
    source.add_argument('--audio', nargs=5, type=Path, metavar=('A','B','C','D','QUERY'))
    source.add_argument('--check',action='store_true',help='Check the first stored case for each task.')
    p.add_argument('--row',type=int,default=1,help='One-based position within the specified example task')
    p.add_argument('--live',action='store_true',help='Run the model locally. By default, replay a saved answer.')
    p.add_argument('--save-slots',type=Path,help='Store the five Glimmer input vectors for a live run')
    a=p.parse_args()
    if (a.audio or a.vectors or a.save_slots) and not a.live:
        p.error('New inputs and vector export require --live.')
    if a.check and a.save_slots:
        p.error('Choose a single example for vector export.')
    if a.row<1 or a.row>(40 if a.example=='zebra' else 200):
        p.error('The requested example number is outside this task.')
    if a.row!=1 and (a.check or a.audio or a.vectors):
        p.error('--row only applies to a stored example.')
    return a


def cli():
    args=arguments()
    with contextlib.redirect_stdout(sys.stderr):
        if args.vectors or args.audio:
            raw,_=demo.load_inputs(args)
            requests=[(None,None,None,raw,None,None,None)]
        else:
            requests=[r for r in read_examples() if r[1]==args.row and (args.check or r[0]==args.example)]
        assert len(requests)==(4 if args.check else 1)
        if args.live:
            from carrier import Reader
            ctx=Reader()
        else:
            ctx=contextlib.nullcontext()
    with ctx as net:
        for group,n,identifier,raw,expected,stamp,truth in requests:
            signal=demo.prepare(raw,'span')
            check=validate_signal(signal,identifier,stamp) if stamp else 'new input'
            if net is not None:
                labels=expected['order'] if expected else reorder(4,0)
                row=predict(net,signal,labels,args.save_slots)
                if expected:
                    verify(row,expected)
            else:
                row=expected
            if args.check:
                print(group,n,identifier,'verified',summarize(row)['reference'])
            else:
                print(json.dumps(dict(projection_check=check,**describe(signal,row,net,identifier,truth)),
                                 allow_nan=False,indent=2))


if __name__=='__main__':
    cli()
