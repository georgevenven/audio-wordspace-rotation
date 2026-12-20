"""Causal comparison at the same acoustic positions, with different surroundings."""
from functools import lru_cache
import sys
import numpy as np
from common import ROOT, H, check, jread, save, hashfile, freeze
sys.path.insert(0, str(ROOT/'new_songs'))
from attend import (F as NEW, CACHE, LOWER, LOCATION, dataset, placement, read_channels,
                    Observer, sites, prompt, PROBE)
from questions import Vocabulary, gguf, MODEL
from observe import GROUPS

HERE = ROOT/'song_context'
STORE = CACHE/'held'
I = np.arange(1000)
K = 4


def groups_for(c):
    gen = np.random.default_rng(int(H('same-two-v1/'+c)[:16], 16))
    group = gen.permutation(I) % K
    orders = []
    for g in range(K):
        mutable = np.flatnonzero(group != g)
        take = I.copy()
        while True:
            take[mutable] = gen.permutation(mutable)
            if np.all(take[mutable] != mutable):
                break
        np.testing.assert_array_equal(np.sort(take), I)
        np.testing.assert_array_equal(take == I, group == g)
        orders.append(take)
    return group, orders


def pairs(group):
    i, j = np.tril_indices(len(I), -1)
    chosen = group[i] == group[j]
    assert chosen.sum() == 124500
    return i[chosen], j[chosen]


def arrangement():
    model = gguf.GGUFReader(str(ROOT/'models'/MODEL))
    tensor = next(v for v in model.tensors if v.name == 'token_embd.weight')
    @lru_cache(None)
    def row(i):
        return gguf.dequantize(tensor.data[i:i+1], tensor.tensor_type)[0]
    with Vocabulary() as vocab:
        tokens = vocab.toks(prompt(True))
        slots = np.flatnonzero(tokens == vocab.token(' @'))
        assert len(slots) == 1000 and np.all(np.diff(slots) == 1)
        return np.stack([row(int(i)) for i in tokens]), slots


def plan():
    deps = [NEW/'grade-plan.sha256', NEW/'prompts.sha256', PROBE/'plan.sha256']
    for p in deps:
        check(p)
    source = jread(NEW/'representations.json')
    planned = jread(NEW/'prompts.json')
    x, slots = arrangement()
    data = {}
    for c in dataset():
        v = placement(c, source, 'full')
        group, orders = groups_for(c)
        a, b = pairs(group)
        assert np.all(group[a] == group[b])
        checks = []
        for take in [I, *orders]:
            x[slots] = v[take]
            checks.append(H(x.tobytes()))
        assert checks[0] == planned[c]['bare']['sha'] and len(set(checks)) == 5
        data[c] = dict(inputs=checks, group=group.tolist(), pairs=len(a))
    assert len(data) == 90
    output = HERE/'inputs.json'
    save(output, data)
    freeze(HERE/'inputs.sha256', [*deps, output, HERE/'hold.py', HERE/'grade.py',
           ROOT/'docs/song-context.md', PROBE/'observation.so', NEW/'summaries.py'])
    print(len(data), 'songs', len(data)*5, 'prefills', sum(v['pairs'] for v in data.values()), 'pairs')


def extract(g, locations, groups, x, slots):
    logits, trace = g.observe(x, locations)
    result, diag = read_channels([t[:-1] for t in trace], slots, groups)
    basic = np.stack([t[-1,slots] for t in trace[:2]])
    peak = int(logits.argmax())
    p = float(1/np.exp(logits.astype(float)-logits.max()).sum())
    return result, basic, dict(worst=diag['max_relative'], first=peak, probability=p)


def run():
    for p in (HERE/'inputs.sha256', NEW/'attention.sha256'):
        check(p)
    STORE.mkdir(exist_ok=True, parents=True)
    source = jread(NEW/'representations.json')
    plans = jread(HERE/'inputs.json')
    old = jread(NEW/'attention.json')
    locations, groups = sites()
    locations = np.concatenate([locations, np.zeros((1,2), dtype=np.int32)])
    registry = HERE/'capture.json'
    done = jread(registry) if registry.exists() else {}
    with Observer() as g:
        raw = prompt(True)
        slots = g.arrangement(raw)[1]
        assert len(slots) == len(I) and np.all(np.diff(slots) == 1)
        for c in dataset():
            path = STORE/(c+'.npy')
            if c in done:
                assert hashfile(path) == done[c]['sha']
                continue
            v = placement(c, source, 'full')
            group, orders = groups_for(c)
            np.testing.assert_array_equal(group, plans[c]['group'])
            a, b = pairs(group)
            record = np.full((2,2,len(GROUPS),len(a)), np.nan, dtype='f')
            info = []
            base = None
            for k, take in enumerate([I, *orders]):
                x = g.fill(raw, v[take])
                assert H(x.tobytes()) == plans[c]['inputs'][k]
                values, first_layer, stats = extract(g, locations, groups, x, slots)
                if k == 0:
                    base = first_layer
                    earlier = old[c+'-full']
                    assert earlier['input_sha'] == plans[c]['inputs'][0]
                    assert stats['first'] == earlier['first']
                    assert abs(stats['probability'] - earlier['prob']) < .005
                    stored = LOCATION/(c+'-full.npy')
                    assert hashfile(stored) == earlier['sha']
                    diff = values['weights'][:,LOWER[0],LOWER[1]] - np.load(stored)
                    stats['replay'] = float(np.max(np.abs(diff)))
                    assert stats['replay'] < .0001
                    keep = np.ones(len(a), dtype=bool)
                else:
                    fixed = group == k-1
                    np.testing.assert_array_equal(x[slots[fixed]], v[fixed])
                    error = float(np.max(np.abs(base[:,fixed]-first_layer[:,fixed])))
                    stats['first_layer_error'] = error
                    assert error < .0001, error
                    keep = group[a] == k-1
                    assert np.all(fixed[b[keep]]) and np.all(fixed[a[keep]])
                for r, field in enumerate(('dots','weights')):
                    record[int(k>0),r][:,keep] = values[field][:,a[keep],b[keep]]
                info.append(stats)
                del values
            assert np.isfinite(record).all()
            tmp = path.with_suffix('.part')
            with tmp.open('wb') as out:
                np.save(out, record)
            tmp.replace(path)
            assert np.array_equal(np.load(path), record)
            done[c] = dict(sha=hashfile(path), info=info)
            save(registry, done)
            print(c, len(done), '/ 90', stats['first_layer_error'], info[0]['replay'], g.report())
    assert len(done) == 90
    freeze(HERE/'capture.sha256', [HERE/'inputs.sha256', NEW/'attention.sha256', registry])


if __name__ == '__main__':
    {'plan':plan, 'run':run}[sys.argv[1]]()
