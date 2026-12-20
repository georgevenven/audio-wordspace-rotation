"""Intentional snapping controls. Independent of the preceding continuous results."""
from functools import lru_cache
import json
import sys

import numpy as np

from scan import (F, PILOT, NEW, FIRST, H, ROOT, jread, check, save, freeze, hashfile, COMPLETE,
                  gguf, MODEL, Vocabulary, clips, signals, norm64, basis)
from questions import (prompt, interval_prompt, Stream, saved, dryrun, positions, FULL_LIMIT, GROUP_LIMIT)
from decisions import free_decision, group_decision

FRAME_ARMS = ('bare_token', 'clock_token', 'clock_scaled')
MEAN_ARMS = ('token', 'scaled', 'bank', 'span', 'remainder')
ARMS = FRAME_ARMS + MEAN_ARMS


class Table:
    def __init__(self):
        self.model = gguf.GGUFReader(str(ROOT/'models'/MODEL))
        self.tensor = next(t for t in self.model.tensors if t.name=='token_embd.weight')

    @lru_cache(maxsize=16384)
    def row(self, i):
        return gguf.dequantize(self.tensor.data[i:i+1],self.tensor.tensor_type)[0]

    def rows(self, ids):
        return np.stack([self.row(int(i)) for i in ids])


def scaled(source, target):
    scale = norm64(target) / norm64(source)
    y = (scale[:,None] * source).astype('f')
    np.testing.assert_allclose(norm64(y), norm64(target), rtol=1.e-6)
    return y


def inputs(c, table, measurement):
    path = F/(c+'.npz')
    assert hashfile(path) == measurement['sha']
    with np.load(path) as codes:
        snapped = table.rows(codes['full_id'])
        names = table.rows(codes['full_word'][1000:])
        cosine = codes['full_cosine']
    _, _, anchors, times, sets = signals(c)
    assert len(times)==measurement['entries'] and anchors==measurement['assigned']
    original = sets['full']
    n = len(times)
    direction = scaled(snapped, original)
    np.testing.assert_allclose(np.sum(direction.astype(float)*original, axis=1)/norm64(original)**2,
                               cosine, atol=4.e-6, rtol=0.)
    yield 'bare_token', prompt(True), snapped[:1000], None
    yield 'clock_token', prompt(False), snapped[:1000], None
    yield 'clock_scaled', prompt(False), direction[:1000], None
    q = basis(table.rows(measurement['words']))
    means = original[1000:]
    low = (means @ q) @ q.T
    high = means.astype(float) - low
    np.testing.assert_allclose(low+high, means, atol=1.e-12)
    np.testing.assert_allclose(high @ q, 0., atol=1.e-9)
    order = positions(c,n,'primary').tolist()
    text = interval_prompt([1]*n,False)
    if c in COMPLETE:
        prior = jread(FIRST/'design.json')['turns'][c+'/swapped']
    else:
        prior = jread(NEW/'prompts.json')[c]['primary']
        assert prior['order'] == order
    assert H(means[order].tobytes()) == prior['slots']
    for arm,v in zip(MEAN_ARMS,[snapped[1000:], direction[1000:], scaled(names,means),
                                 scaled(low,means), scaled(high,means)],strict=True):
        yield arm,text,v[order],order


def register():
    deps = [F/'design.sha256', NEW/'prompts.sha256', NEW/'grade-plan.sha256',
            PILOT/'inputs.sha256', FIRST/'inputs.sha256', F/'control.py', F/'review.py',
            ROOT/'docs/song-vocabulary.md']
    for p in deps:
        if p.suffix=='.sha256':
            check(p)
    assert not (NEW/'reference.json').exists()
    freeze(F/'protocol.sha256',deps)


def tensors():
    deps = [F/'measurements.sha256', F/'protocol.sha256']
    for p in deps:
        check(p)
    table = Table()
    measurements = jread(F/'measurements.json')
    plans = {}
    with Vocabulary() as tokenizer:
        @lru_cache(maxsize=256)
        def layout(raw):
            ids = tokenizer.toks(raw)
            return table.rows(ids), np.flatnonzero(ids==tokenizer.token(' @'))
        for c in clips():
            turns = {}
            for arm,text,z,order in inputs(c,table,measurements[c]):
                original, places = layout(text)
                x = original.copy()
                assert len(z) == len(places) and z.dtype==np.float32 and np.isfinite(z).all()
                x[places] = z
                limit = FULL_LIMIT if order is None else GROUP_LIMIT
                assert len(x)+limit < 4096
                turns[arm] = dict(sha=H(x.tobytes()), text=H(text), slots=H(z.tobytes()), n=len(x),
                                  limit=limit, order=order)
            assert tuple(turns) == ARMS
            assert turns['clock_token']['text'] == turns['clock_scaled']['text']
            assert len({turns[k]['text'] for k in MEAN_ARMS}) == 1
            plans[c] = turns
            print(c,len(plans)*len(ARMS))
    path = F/'prompts.json'
    save(path,plans,True)
    freeze(F/'prompts.sha256', [*deps,path])


def ask():
    check(F/'prompts.sha256')
    path = F/'responses.jsonl'
    old = saved(path)
    measurements = jread(F/'measurements.json')
    planned = jread(F/'prompts.json')
    table = Table()
    count = 0
    with Stream() as g, path.open('a',buffering=1) as out:
        assert dryrun(g) == jread(PILOT/'decoder-test.json')
        for c in clips():
            turns = planned.pop(c)
            for arm,text,z,order in inputs(c,table,measurements[c]):
                count += 1
                record = turns.pop(arm)
                if (c,arm) in old:
                    assert old.pop((c,arm))['sha'] == record['sha']
                    continue
                x = g.fill(text,z)
                assert H(x.tobytes())==record['sha'] and order==record['order']
                answer = g.decode(x,record['limit'])
                assert answer['sha']==record['sha']
                print(json.dumps(dict(clip=c,arm=arm,**answer),separators=(',',':'),allow_nan=False),file=out)
                print(count,'/',len(clips())*len(ARMS),c,arm,answer['generated'],g.report())
            assert not turns
    assert not planned and not old and len(saved(path))==count==816
    freeze(F/'responses.sha256',[F/'prompts.sha256',path])


def declare():
    check(F/'responses.sha256')
    results = {}
    observed = saved(F/'responses.jsonl')
    plans = jread(F/'prompts.json')
    for c, entries in plans.items():
        times = signals(c)[3]
        predictions = {}
        for arm, record in entries.items():
            answer = observed.pop((c,arm))
            assert answer['sha'] == record['sha']
            if arm in FRAME_ARMS:
                predictions[arm] = free_decision(answer)
            else:
                predictions[arm] = group_decision(answer,times,record['order'])
                predictions[arm+'_printed'] = group_decision(answer,times,list(range(len(times))))
        results[c] = predictions
    assert not observed
    p = F/'estimates.json'
    save(p,results,True)
    freeze(F/'estimates.sha256',[F/'responses.sha256',p])


if __name__ == '__main__':
    if 'register' in sys.argv:
        register()
    elif 'plan' in sys.argv:
        tensors()
    else:
        ask()
        declare()
