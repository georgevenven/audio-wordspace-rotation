"""Geometry over the Perch output weights. All test audio is processed after mapping."""
import re
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.sparse import csr_matrix, diags

from build import HERE, CAT, ROOT, PRIOR, TOTAL, OTHER, HEAD, unit, vectors, language, pooled, propagate
from common import freeze, check, hashfile, jread, save

SEEDS = range(65429, 65437)
BUDGETS = [64, 256, 1024, 4096]


def graph(bank):
    n = len(bank)
    names = np.empty((n, 48), dtype=np.int32)
    selected = np.empty((n, 16), dtype=np.float64)
    for i in range(0, n, 384):
        j = min(i + 384, n)
        similarity = bank[i:j] @ bank.T
        similarity[np.arange(j - i), np.arange(i, j)] = -np.inf
        idx = np.argpartition(-similarity, 47, axis=1)[:, :48]
        values = np.take_along_axis(similarity, idx, axis=1)
        order = np.lexsort((idx, -values), axis=1)
        names[i:j] = np.take_along_axis(idx, order, axis=1)
        selected[i:j] = np.take_along_axis(values, order[:, :16], axis=1)
    assert np.all(names != np.arange(n)[:, None])
    r = np.arange(n).repeat(16)
    c = names[:, :16].flatten()
    mat = csr_matrix((np.exp(12 * selected.ravel()), (r, c)), shape=(n, n))
    mat = mat + mat.T
    z = np.asarray(mat.sum(1)).ravel()
    walk = (diags(1. / z) @ mat).tocsr()
    np.testing.assert_allclose(walk.sum(1), 1., atol=1e-10)
    return names, selected, walk


def cover(neighbors, fallback, budget):
    n = len(neighbors)
    choices = np.column_stack([np.arange(n), neighbors])
    r = np.arange(n).repeat(choices.shape[1])
    c = choices.ravel()
    transpose = csr_matrix((np.ones(len(c)), (c, r)), shape=(n, n))
    gains = np.bincount(c, minlength=n)
    order = []
    reached = np.zeros(n, dtype=bool)
    while len(order) < budget and not reached.all():
        chosen = int(gains.argmax())
        indices = transpose.indices[transpose.indptr[chosen]:transpose.indptr[chosen + 1]]
        new = indices[~reached[indices]]
        assert len(new) == gains[chosen] > 0
        reached[new] = True
        order.append(chosen)
        np.add.at(gains, choices[new].ravel(), -1)
    chosen_set = set(order)
    extra = [i for i in fallback if i not in chosen_set] if len(order) < budget else []
    out = np.array(order + extra[:budget - len(order)])
    assert len(set(out)) == budget
    return out, len(order), int(reached.sum())


def diffuse(walk, indices, answers):
    valid = answers != OTHER
    seeds = indices[valid]
    response = np.eye(4)[answers[valid]]
    state = np.zeros((walk.shape[0], 4))
    state[seeds] = response
    for _ in range(24):
        state = .90 * (walk @ state)
        state[seeds] = response
    decision = state.argmax(1)
    decision[state.max(1) == 0] = OTHER
    assert np.array_equal(decision[seeds], answers[valid])
    return decision


def variants(bank, walk, indices, latin, logits, seed):
    # All linguistic inputs of this function belong to the revealed subset.
    assert len(indices) == len(latin) == len(logits)
    hard = logits.argmax(1)
    closed = np.where(latin, logits[:, :4].argmax(1), OTHER)
    scrambled = closed.copy()
    mask = scrambled != OTHER
    scrambled[mask] = np.random.default_rng(seed + 712).permutation(scrambled[mask])
    return dict(walk=diffuse(walk, indices, closed),
                original=diffuse(walk, indices, hard),
                nearest=propagate(bank, indices, closed, seed)['vote'],
                original_nearest=propagate(bank, indices, hard, seed)['vote'],
                shuffled=diffuse(walk, indices, scrambled))


def run():
    freeze(HERE / 'walk-plan.sha256', [HERE / p for p in ('walk.py', 'walk_grade.py', 'test_walk.py', 'grades.sha256',
                'plan.sha256')] + [ROOT / 'docs/channel-walk.md'])
    check(HERE / 'grades.sha256')
    check(HERE / 'plan.sha256')
    info = jread(HERE / 'design.json')
    assert hashfile(HEAD) == info['head_sha256']
    start = time.monotonic()
    bank = vectors()
    close, cos, walk = graph(bank)
    selected = {str(s): np.random.default_rng(s).permutation(TOTAL)[:max(BUDGETS)] for s in SEEDS}
    selection, greedy, reached = cover(close, selected[str(SEEDS.start)], max(BUDGETS))
    selected['coverage'] = selection
    np.savez_compressed(HERE / 'walk_graph.npz', neighbors=close, cosine=cos, **selected)
    freeze(HERE / 'graph.sha256', [HERE / 'walk-plan.sha256', HERE / 'walk_graph.npz'])
    print('Graph built', walk.nnz, 'edges', greedy, 'greedy channels,', reached, 'covered', flush=True)
    names = jread(CAT / 'names.json')
    logits = language()
    maps, tags = [], []
    for which, order in selected.items():
        for n in BUDGETS:
            anchors = order[:n]
            latin = np.array([bool(re.fullmatch('[A-Z][a-z]+ [a-z]+', names[i])) for i in anchors])
            seed = int(which) if which != 'coverage' else 87451
            for key, labels in variants(bank, walk, anchors, latin, logits[anchors], seed).items():
                maps.append(labels.astype(np.uint8))
                tags.append(dict(n=n, dictionary=which, method=key))
        print(which, round(time.monotonic() - start, 1), 'seconds', flush=True)
    # Append language-only full dictionary controls from the independent experiment.
    with np.load(HERE / 'predictions.npz', allow_pickle=False) as f:
        saved = f['assignments']
        earlier = f['yes']
    reference = []
    for i, record in enumerate(info['specs']):
        if record['n'] == TOTAL and record['method'] in ('genus', 'direct', 'closed'):
            reference.append(i)
            maps.append(saved[i])
            tags.append(dict(n=TOTAL, dictionary='full', method=record['method']))
    labels = np.stack(maps)
    assert labels.shape == (183, TOTAL) and len(reference) == 3
    np.savez_compressed(HERE / 'walk_dictionary.npz', assignment=labels)
    save(HERE / 'walk_design.json', dict(columns=tags, greedy_count=greedy, rows_reached=reached))
    freeze(HERE / 'walk-dictionary.sha256', [HERE / 'walk_design.json', HERE / 'walk_dictionary.npz',
                                             HERE / 'graph.sha256', HERE / 'predictions.sha256'])
    with ThreadPoolExecutor(max_workers=3) as executor:
        distribution = np.stack(list(executor.map(pooled, info['stems'])))
    masses = np.stack([distribution @ (labels == j).astype(float).T for j in range(4)], axis=2)
    asserted = masses > PRIOR
    np.testing.assert_array_equal(asserted[:, -3:], earlier[:, reference])
    np.savez_compressed(HERE / 'walk_votes.npz', yes=asserted)
    freeze(HERE / 'walk-votes.sha256', [HERE / 'walk-dictionary.sha256', HERE / 'walk_votes.npz'])
    print('All full dictionary controls independently reproduced.')


if __name__ == '__main__':
    run()
