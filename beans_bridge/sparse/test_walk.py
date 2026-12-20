"""Verify neighborhood selection, graph edges, coverage and diffusion by brute force."""
from walk import graph, cover, diffuse, unit
import numpy as np


def test():
    rng = np.random.default_rng(78)
    a = unit(rng.normal(size=(144, 68)))
    close, values, walk = graph(a)
    sim = a @ a.T
    np.fill_diagonal(sim, -np.inf)
    ordered = np.argsort(-sim, axis=1)[:, :48]
    np.testing.assert_array_equal(close, ordered)
    expected = np.zeros_like(sim)
    for i, row in enumerate(ordered):
        for j in row[:16]:
            z = np.exp(12 * sim[i, j])
            expected[i, j] += z
            expected[j, i] += z
    expected /= expected.sum(1, keepdims=True)
    np.testing.assert_allclose(expected, walk.toarray())
    seed = rng.permutation(len(a))
    indices, greedy, total = cover(close, seed, 80)
    seen = set()
    for chosen in indices[:greedy]:
        sets = [{i for i, row in enumerate(ordered) if i == j or j in row} - seen for j in range(len(a))]
        assert np.argmax([len(v) for v in sets]) == chosen
        seen |= sets[chosen]
    assert len(seen) == total == len(a)
    assert list(indices[greedy:]) == [v for v in seed if v not in indices[:greedy]][:80-greedy]
    result = diffuse(walk, indices, np.arange(len(indices)) % 5)
    c = np.zeros((len(a), 4))
    for _ in range(24):
        for j, ix in enumerate(indices):
            if j % 5 < 4:
                c[ix] = np.eye(4)[j % 5]
        c = expected @ c * .90
    for j, ix in enumerate(indices):
        if j % 5 < 4:
            c[ix] = np.eye(4)[j % 5]
    np.testing.assert_array_equal(result, c.argmax(1))
    print('Verified explicit edge weights, coverage selection, ties and 24-step diffusion.')


if __name__ == '__main__':
    test()
