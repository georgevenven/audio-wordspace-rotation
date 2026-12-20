"""Test removal of named channels, every single anchor and 255 label permutations."""
import csv
from concurrent.futures import ThreadPoolExecutor
import json
import re
import time
import numpy as np
from scipy.sparse import csr_matrix, diags

from build import HERE, CAT, TOTAL, PRIOR, ROOT, pooled
from walk import diffuse
from common import check, freeze, hashfile, jread, save
from check64 import MASKS, GROUPS, coefficients, bounds, frame


def partition(probs, cls, chosen, genus):
    expose = np.zeros(TOTAL, bool)
    expose[chosen] = True
    hot = (cls[:, None] == np.arange(4)).astype(float)
    def mass(group, adjust=False):
        selected = probs[:, group]
        result = selected @ hot[group]
        if adjust:
            total = selected.sum(axis=1, keepdims=True)
            result /= np.where(total > 0., total, 1)
        return result
    inputs = [probs @ hot, mass(~expose), mass(~expose, True), mass(~genus, True), mass(expose)]
    return np.stack(inputs, axis=1) > PRIOR


def compress(prob, cls, exposed, genus, truth):
    """Use the shortest binary truncation with certified answers under every mask."""
    projection = coefficients(cls, exposed, genus)
    nonempty = prob.sum(1) > 0
    levels = np.zeros(len(prob), np.uint8)
    tables = {}
    for b in [5, 8, 10, 12, 14, 15, 18, 20, 22, 24, 27, 30, 36, 44]:
        idx = np.flatnonzero(levels == 0)
        if not len(idx):
            break
        dtype = np.uint8 if b < 8 else np.uint16 if b < 16 else np.uint32 if b < 32 else np.uint64
        q = np.floor(prob[idx] * (2 ** b)).astype(dtype)
        hi, lo = bounds(q, np.full(len(idx), b), nonempty[idx], projection)
        assert not (hi & lo).any()
        passable = (hi ^ lo).all(axis=(1, 2))
        np.testing.assert_array_equal(hi[passable], truth[idx[passable]])
        if passable.any():
            tables[str(b)] = q[passable]
            levels[idx[passable]] = b
    if (levels == 0).any():
        raise ValueError('Uncertified rows')
    np.savez_compressed(HERE / 'posterior.npz', bits=levels, empty=~nonempty, genus=genus, **tables)
    print('Proof bit depths', {key: len(value) for key, value in tables.items()})


def setup():
    check(HERE / 'walk-results.sha256')
    check(HERE / 'graph.sha256')
    check(CAT / 'dictionary/answers.sha256')
    freeze(HERE / 'sixty-plan.sha256', [HERE / 'sixty.py', HERE / 'sixty_grade.py', HERE / 'check64.py',
        HERE / 'walk-results.sha256', HERE / 'graph.sha256', ROOT / 'docs/sixty-four.md',
        CAT / 'dictionary/answers.sha256', CAT / 'names.json'])
    freeze(HERE / 'sixty-revision.sha256', [HERE / 'sixty-plan.sha256', HERE / 'sixty_v2.py',
            HERE / 'score64.py', ROOT / 'docs/sixty-four-correction.md'])
    with np.load(HERE / 'walk_graph.npz', allow_pickle=False) as f:
        anchors = f['coverage'][:64]
        neighbors = f['neighbors'][:, :16]
        cos = f['cosine']
    words = jread(CAT / 'names.json')
    wanted = set(anchors)
    with (CAT / 'dictionary/answers.jsonl').open() as stream:
        evidence = {int(x['key']): x for x in map(json.loads, stream) if int(x['key']) in wanted}
    records = [dict(index=int(i), name=words[i], record=evidence[i]) for i in anchors]
    save(HERE / 'sixty_four.json', records)
    predicted, selected, covered = frame()
    assert np.array_equal(anchors, selected)
    with np.load(HERE / 'walk_dictionary.npz', allow_pickle=False) as f:
        p = jread(HERE / 'walk_design.json')['columns'].index(dict(n=64, method='walk', dictionary='coverage'))
        np.testing.assert_array_equal(predicted, f['assignment'][p])
    # Extract just the 64 forced-choice labels. Do not use any other name with this graph.
    hard = np.array([np.argmax(evidence[i]['logits'][:4]) for i in anchors])
    active = np.array([bool(re.fullmatch('[A-Z][a-z]+ [a-z]+', words[i])) for i in anchors])
    assert active.sum() == 63 and list(anchors[~active]) == [4271]
    hard[~active] = 4
    np.testing.assert_array_equal(predicted[anchors[active]], hard[active])
    rows = np.repeat(np.arange(TOTAL), 16)
    adj = csr_matrix((np.exp(12 * cos.ravel()), (rows, neighbors.ravel())), shape=(TOTAL, TOTAL))
    adj = adj + adj.T
    walk = diags(1 / np.array(adj.sum(1)).ravel()) @ adj
    np.testing.assert_array_equal(diffuse(walk, anchors, hard), predicted)
    print('Reproduced complete map from 64 labels. Covered', covered, 'channels')
    return words, anchors, predicted, hard, walk, p


def apply(probs, maps):
    return np.stack([probs @ (maps == k).astype(float).T > PRIOR[k] for k in range(4)], axis=2)


def run():
    begin = time.monotonic()
    words, anchors, predicted, hard, walk, p = setup()
    rng = np.random.default_rng(8188)
    slots = []
    moves = []
    for i, ix in enumerate(anchors):
        reduced = diffuse(walk, np.delete(anchors, i), np.delete(hard, i))
        slots.append(reduced)
        moves.append(int(np.sum(predicted != reduced)))
    print('Completed leave-one-out', time.monotonic() - begin)
    for i in range(255):
        changed = hard.copy()
        changed[hard != 4] = rng.permutation(hard[hard != 4])
        slots.append(diffuse(walk, anchors, changed))
    print('Completed 255 reassignments', time.monotonic() - begin)
    # Controls after completing the anonymous channels.
    registry = ROOT.parent / 'beans_gap/perch/groups.csv'
    assert hashfile(registry) == 'f7e5909095c338a4975457f2052bd7080328d7ee379aeedbf328059a4c6bf6ea'
    with registry.open() as stream:
        records = list(csv.DictReader(stream))
    assert [r['name'] for r in records] == words
    official = np.array([GROUPS.index(records[i]['group']) if records[i]['group'] in GROUPS else 4 for i in anchors])
    slots.append(diffuse(walk, anchors, official))
    info = jread(HERE / 'design.json')
    col = next(i for i, s in enumerate(info['specs']) if s['method'] == 'genus')
    with np.load(HERE / 'predictions.npz', allow_pickle=False) as f:
        slots.append(f['assignments'][col])
    family = {words[i].split()[0] for i in anchors}
    genus = np.array([w.split()[0] in family for w in words])
    assert genus[anchors].all()
    with ThreadPoolExecutor(max_workers=3) as pool:
        probs = np.stack(list(pool.map(pooled, info['stems'])))
    direct = partition(probs, predicted, anchors, genus)
    with np.load(HERE / 'walk_votes.npz', allow_pickle=False) as f:
        np.testing.assert_array_equal(direct[:, 0], f['yes'][:, p])
    compress(probs, predicted, anchors, genus, direct)
    top = np.array(info['max_channel'])
    np.testing.assert_array_equal(np.where(probs.max(1) > 0, probs.argmax(1), -1), top)
    single = (predicted[top, None] == np.arange(4)) & (top[:, None] >= 0)
    traces = np.concatenate([direct, single[:, None], apply(probs, np.stack(slots))], axis=1)
    assert traces.shape == (3733, 327, 4)
    exposure = dict(clips_with_revealed_max=int(np.isin(top, anchors).sum()),
                    removed_genus_count=int(genus.sum()), mean_revealed_mass=float(probs[:, anchors].sum(1).mean()),
                    changed_channels=moves, registry=official.tolist(), anchors=hard.tolist())
    fields = [*MASKS, 'top'] + [f'missing_{j}' for j in range(64)] + [f'shuffle_{j}' for j in range(255)] + ['registry64', 'genus_all']
    save(HERE / 'sixty_conditions.json', dict(**exposure, fields=fields))
    np.savez_compressed(HERE / 'sixty_answers.npz', flags=traces, mapping=predicted)
    freeze(HERE / 'sixty-predictions.sha256', [HERE / 'sixty_four.json', HERE / 'sixty_conditions.json',
            HERE / 'sixty_answers.npz', HERE / 'sixty-revision.sha256', HERE / 'posterior.npz'])
    print('All controls complete', time.monotonic() - begin)


if __name__ == '__main__':
    run()
