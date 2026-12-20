"""Offline verification using only 64 Glimmer labels, graph edges and bounded posteriors."""
from pathlib import Path
import csv
import json
import re

import numpy as np
from scipy.sparse import csr_matrix, diags

HERE = Path(__file__).resolve().parent
GROUPS = ('Aves', 'Amphibia', 'Mammalia', 'Insecta')
LIMITS = np.array([1367553, 55051, 15389, 63366], dtype=float) / 1542778
MASKS = ('full', 'without', 'without_normalized', 'without_genus', 'only')
N = 14795


def frame():
    with np.load(HERE / 'walk_graph.npz', allow_pickle=False) as f:
        edges = f['neighbors']
        values = f['cosine']
        exposed = f['coverage'][:64]
    assert edges.shape == (N, 48) and values.shape == (N, 16)
    assert np.all(values[:, 1:] <= values[:, :-1]) and np.all(np.abs(values) <= 1.000001)
    assert not np.any(edges == np.arange(N)[:, None])
    assert np.all(np.diff(np.sort(edges, axis=1), axis=1) != 0)
    # Recompute the greedy prefix without the experiment's incremental counts.
    members = np.column_stack([np.arange(N), edges])
    active = np.ones(N, bool)
    for expected in exposed:
        best = np.bincount(members[active].ravel(), minlength=N).argmax()
        if best != expected:
            raise ValueError('Wrong channel acquisition order')
        active &= ~np.any(members == best, axis=1)
    files = json.loads((HERE / 'sixty_four.json').read_text())
    assert [r['index'] for r in files] == exposed.tolist()
    labels = []
    for r in files:
        assert r['record']['symbols'] == list('ABCDE')
        assert r['record']['key'] == str(r['index'])
        winner = int(np.argmax(r['record']['logits'][:4]))
        labels.append(winner if re.fullmatch('[A-Z][a-z]+ [a-z]+', r['name']) else 4)
    selected = np.array(labels)
    # Build the graph by inserting both directions for each selection.
    row, col = np.repeat(np.arange(N), 16), edges[:, :16].ravel()
    v = np.exp(12 * values.ravel())
    weights = csr_matrix((np.tile(v, 2), (np.r_[row, col], np.r_[col, row])), shape=(N, N))
    matrix = diags(1 / np.asarray(weights.sum(1)).ravel()) @ weights
    accepted = exposed[selected < 4]
    anchors = np.eye(4)[selected[selected < 4]]
    state = np.zeros((N, 4))
    for step in range(25):
        if step:
            state = (matrix @ state) * 0.9
        state[accepted] = anchors
    choice = np.argmax(state, axis=1)
    choice[state.max(axis=1) == 0.] = 4
    return choice, exposed, int(np.sum(~active))


def coefficients(mapping, exposed, genus):
    revealed = np.zeros(len(mapping), dtype=bool)
    revealed[exposed] = True
    if not np.all(genus[exposed]):
        raise ValueError('Diagnostic mask does not cover the 64 exposed channels')
    # Each column is a distinct combination of a group with an intervention.
    by_class = mapping[:, None] == np.arange(4)
    groups = [by_class, by_class & ~revealed[:, None], by_class & ~genus[:, None],
              by_class & revealed[:, None]]
    return np.column_stack([*groups, ~revealed, ~genus]).astype(float)


def bounds(code, levels, nonempty, projection):
    """Every omitted probability is nonnegative. Bound a decision in both directions."""
    factor = np.exp2(-levels.astype(float))
    total = code.sum(axis=1, dtype=np.float64) * factor
    assert ((0 <= total) & (total <= nonempty)).all()
    remaining = np.where(nonempty, 1 - total + 2e-12, 0.)[:, None]
    parts = (code.astype(float) @ projection) * factor[:, None]
    base = parts[:, 0:4]
    fewer, other = parts[:, 4:8], parts[:, 8:12]
    only = parts[:, 12:16]
    denom = parts[:, 16:18] + remaining
    safe = np.where(denom > 0, denom, 1)
    values = [base, fewer, fewer, other, only]
    normalizer = [1, 1, safe[:, 0:1], safe[:, 1:2], 1]
    lower = np.stack([a / d for a, d in zip(values, normalizer, strict=True)], axis=1)
    upper = np.stack([(a + remaining) / d for a, d in zip(values, normalizer, strict=True)], axis=1)
    return lower > LIMITS + 1.e-13, upper < LIMITS - 1.e-13


def inspect():
    mapping, exposed, covered = frame()
    with np.load(HERE / 'posterior.npz', allow_pickle=False) as f:
        empty = f['empty']
        levels = f['bits']
        genus = f['genus']
        n = len(levels)
        projection = coefficients(mapping, exposed, genus)
        conclusion = np.zeros((n, len(MASKS), 4), dtype=bool)
        for b in np.unique(levels):
            ix = np.flatnonzero(levels == b)
            values = f[str(b)]
            assert values.dtype.kind == 'u' and values.shape == (len(ix), N)
            yes, no = bounds(values, levels[ix], ~empty[ix], projection)
            if not np.all(yes ^ no):
                raise ValueError('The probability bounds are insufficient to certify a decision')
            conclusion[ix] = yes
    with (HERE / 'episodes.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4940 and len(set(r['id'] for r in rows)) == len(rows)
    assert len(set(r['audio'] for r in rows)) == n == 3733
    lookup = {s: i for i, s in enumerate(sorted(set(r['audio'] for r in rows)))}
    idx = [lookup[r['audio']] for r in rows]
    task = np.array([GROUPS.index(r['group']) for r in rows])
    truth = np.array([int(r['gold']) for r in rows])
    with np.load(HERE / 'sixty_results.npz', allow_pickle=False) as f:
        claimed = f['predictions']
        np.testing.assert_array_equal(mapping, f['map'])
    saved = json.loads((HERE / 'sixty_metrics.json').read_text())
    print('Verified 64 anchor choices covering', covered, 'classifier rows in one step.')
    print('Verified the complete channel map and', conclusion.size, 'bounded presence decisions.')
    for i, name in enumerate(MASKS):
        decision = conclusion[idx, i, task]
        np.testing.assert_array_equal(decision, claimed[:, i])
        acc = [float(np.mean(decision[task == k] == truth[task == k])) for k in range(4)]
        np.testing.assert_allclose(acc, saved['rates'][name]['by_group'], atol=1e-12, rtol=0)
        print(f'{name:24s} {np.mean(acc):.5f}  ' + ' '.join(f'{s:.4f}' for s in acc))
    perm = (claimed == truth[:, None])
    by_group = np.stack([perm[task == k].mean(0) for k in range(4)]).mean(0)
    np.testing.assert_allclose(by_group, saved['all_macro'], atol=1.e-12, rtol=0)
    print('Regraded', len(by_group), 'conditions on', len(rows), 'questions.')


if __name__ == '__main__':
    inspect()
