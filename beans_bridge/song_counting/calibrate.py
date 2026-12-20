"""Known boundaries and exact repeats as a calibration of the reporting task."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import groupby
import json
import sys

import numpy as np
from common import ROOT, H, check, jread, freeze, save
from metrics import csvout

sys.path.insert(0, str(ROOT/'syllables'))
from ask_song import (F as PILOT, COMPLETE, END, LIMIT, Stream, prompt, render, gguf, MODEL,
                      saved, dryrun, bases, Vocabulary)
from evaluation import interpret, evaluate

HERE = ROOT/'song_counting'
BANK = ROOT/'song_vocabulary'
METHODS = ('native','aligned','random')
LAYOUTS = ('bare','clock','bare_rule','clock_rule','blocks')
RULE = ('This five-second test sequence has 1000 frames of 5 ms each. It uses a small number '
        'of distinct vectors. All frames of a type have exactly the same vector. The most frequent '
        'vector is silence. Every uninterrupted run of any one other vector is one syllable. '
        'Identical vectors always have the same type. Use no written meaning of the symbols. '
        'Identify recurring syllables, boundaries, silent gaps and any repeated motif. ')


def text(layout):
    if layout in ('bare','clock'):
        return prompt(layout=='bare')
    if layout=='bare_rule':
        body = 'The frame stream starts at 0 and runs through 999.\n'+' @'*1000
    elif layout=='clock_rule':
        body = ('Each line begins with its first frame index, followed by exactly 20 frames. '
                'Line breaks mark the clock only. A syllable can cross them.\n')
        body += '\n'.join(str(i)+' @'*20 for i in range(0,1000,20))
    else:
        assert layout=='blocks'
        body = ('Each line begins with its first frame index, followed by one vector for all '
                '20 identical frames of that line. A syllable can cross lines.\n')
        body += '\n'.join(str(i)+' @' for i in range(0,1000,20))
    return render(RULE+body+'\n'+END)


def song(c):
    k, reps = [(3,3),(4,3),(5,2),(5,3)][int(c[1:])-1]
    rng = np.random.default_rng(int(H('clock-test-v1/'+c)[:16],16))
    alphabet = rng.permutation(24)[:k+1].tolist()
    notes = alphabet[1:]*reps
    # Positive durations, always summing to 50. Give at least half to silence.
    durations = 1 + rng.multinomial(23-len(notes), np.full(len(notes),1/len(notes)))
    gaps = 1 + rng.multinomial(26-len(notes), np.full(len(notes)+1,1/(len(notes)+1)))
    rows = []
    seq = [alphabet[0]]*int(gaps[0])
    for i,(d,v) in enumerate(zip(durations,notes,strict=True)):
        start = len(seq)
        seq += [v]*int(d)
        rows.append([100*start,100*len(seq),v])
        seq += [alphabet[0]]*int(gaps[i+1])
    assert len(seq)==50 and seq.count(alphabet[0])==27
    return np.array(seq), rows


def read_equal(z, width):
    """An equality-only readout for these artificial sequences."""
    hashes = [H(v.tobytes()) for v in z]
    silence = Counter(hashes).most_common(1)[0][0]
    rows = []
    t = 0
    for token, run in groupby(hashes):
        stop = t+width*sum(1 for _ in run)
        if token!=silence:
            rows.append([t,stop,token])
        t=stop
    assert t==5000
    return rows


def exact(pred, ref, stats):
    return bool(stats['exact_sequence'] and [list(r[:2]) for r in pred]==[r[:2] for r in ref])


def variants():
    measured = jread(BANK/'measurements.json')
    words = np.load(PILOT/'words.npy')
    for c in COMPLETE:
        seq, rows = song(c)
        index = measured[c]['assigned']
        with np.load(BANK/(c+'.npz')) as data:
            np.testing.assert_array_equal(data['full_id'][index],measured[c]['words'])
        original = bases(c)
        for frame, table in zip(METHODS,[words,original['full'][index],original['random'][index]],strict=True):
            blocks = table[seq]
            full = np.repeat(blocks,20,axis=0)
            for layout in LAYOUTS:
                v = blocks if layout=='blocks' else full
                assert np.array_equal(v if len(v)==1000 else np.repeat(v,20,axis=0), full)
                yield c,frame,layout,v,rows


def plan():
    deps = [PILOT/'inputs.sha256', PILOT/'outputs.sha256', BANK/'geometry.sha256']
    for f in deps:
        check(f)
    model = gguf.GGUFReader(str(ROOT/'models'/MODEL))
    tensor = next(x for x in model.tensors if x.name=='token_embd.weight')
    @lru_cache(None)
    def row(i):
        return gguf.dequantize(tensor.data[i:i+1],tensor.tensor_type)[0]
    grid = {}
    with Vocabulary() as g:
        for k in LAYOUTS:
            ids = g.toks(text(k))
            spots = np.flatnonzero(ids == g.token(' @'))
            grid[k] = np.stack([row(int(i)) for i in ids]),spots
    rec = {}
    for c,frame,layout,v,rows in variants():
        x,spots = grid[layout]
        assert len(spots)==len(v) and len(x)+LIMIT<4096
        x[spots] = v
        trial = read_equal(v,5000//len(v))
        stats = evaluate(trial,rows)[0]
        assert exact(trial,rows,stats) and stats['joint_f1']==1
        rec[c+'/'+frame+'/'+layout] = dict(sha=H(x.tobytes()), template=H(text(layout)),
                frames=H(v.tobytes()), input_length=len(x), reference=rows, count=len(v))
    assert len(rec)==180 and len({z['sha'] for z in rec.values()})==len(rec)
    target = HERE/'plan.json'
    save(target,rec)
    freeze(HERE/'plan.sha256',[*deps, target, HERE/'calibrate.py', ROOT/'docs/song-counting.md',
                               PILOT/'evaluation.py'])
    print(len(rec),'complete prompt digests, perfect event and type reconstruction from equality')


def ask():
    check(HERE/'plan.sha256')
    planned = jread(HERE/'plan.json')
    path = HERE/'answers.jsonl'
    old = saved(path)
    with Stream() as g, path.open('a') as f:
        dryrun(g)
        for i,(c,frame,layout,v,_) in enumerate(variants(),1):
            arm = frame+'/'+layout
            r = planned.pop(c+'/'+arm)
            x = g.fill(text(layout),v)
            assert H(x.tobytes())==r['sha']
            if (c,arm) in old:
                assert old.pop((c,arm))['sha']==r['sha']
                continue
            result = g.decode(x,LIMIT)
            assert result['sha']==r['sha']
            print(json.dumps(dict(clip=c,arm=arm,**result),allow_nan=False),file=f,flush=True)
            print(i,'/ 180',c,arm,result['generated'],result['ended'],g.report())
    assert not old and not planned and len(saved(path))==180
    freeze(HERE/'answers.sha256',[path,HERE/'plan.sha256'])


def report():
    check(HERE/'answers.sha256')
    planned = jread(HERE/'plan.json')
    replies = saved(HERE/'answers.jsonl')
    by_arm = defaultdict(list)
    details = []
    for i,c in enumerate(COMPLETE):
        other = COMPLETE[(i+1)%len(COMPLETE)]
        for frame in METHODS:
            for layout in LAYOUTS:
                arm = frame+'/'+layout
                d = replies.pop((c,arm))
                info = planned[c+'/'+arm]
                assert d['sha']==info['sha']
                pred,motif,errors = interpret(d['answer'])
                ref = info['reference']
                stats = evaluate(pred,ref,motif)[0]
                alternate = evaluate(pred,planned[other+'/'+arm]['reference'],motif)[0]
                a = dict(clip=c,arm=arm,**stats,ended=d['ended'],strict=d['ended'] and not errors,
                         perfect=exact(pred,ref,stats),other_joint=alternate['joint_f1'])
                by_arm[arm].append(a)
                details.append(a)
    assert not replies and len(details)==180
    results = {}
    for arm,rows in by_arm.items():
        stats = {k:float(np.mean([z[k] for z in rows])) for k in
                 ('joint_f1','event_f1','f1_20','other_joint','voiced_iou','silent_iou')}
        stats.update({k:sum(int(z[k]) for z in rows) for k in
                      ('ended','strict','perfect','exact_sequence','motif_claimed','motif_supported')})
        results[arm] = stats
        print(arm,*[round(stats[k],4) for k in ['joint_f1','event_f1','other_joint','perfect','motif_supported']])
    f,p = HERE/'summary.json',HERE/'scores.csv'
    save(f,results)
    csvout(p,details)
    freeze(HERE/'results.sha256',[f,p,HERE/'answers.sha256'])


if __name__=='__main__':
    {'plan':plan,'ask':ask,'report':report}[sys.argv[1]]()
