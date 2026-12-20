"""Check leave-one-out votes, tie handling, and intervention independence."""
import numpy as np
from build import winners, unit, propagate


def test():
    rng = np.random.default_rng(842)
    votes = np.array([[1, 2, 3, 2, 1], [1, 3, 2, 2, 2], [0, 2, 3, 3, 2]])
    np.testing.assert_array_equal(winners(votes), [1, 2, 2])
    x = unit(rng.normal(size=(181, 67)))
    for n in [1, 2, 3, 5, 6, 7, 32, 157]:
        idx = rng.permutation(len(x))[:n]
        y = rng.integers(0, 4, size=n)
        y[5::7] = 4
        z = propagate(x, idx, y, 12)
        for i, row in enumerate(x):
            candidates = [(int(j), int(g)) for j, g in zip(idx, y, strict=True) if g < 4]
            other = [(j, g) for j, g in candidates if j != i]
            use = sorted(other, key=lambda item: -row @ x[item[0]])[:5]
            labels = [g for j, g in use]
            expected = max(labels, key=labels.count, default=4)
            assert z['omit_self'][i] == expected
            own = dict(candidates).get(i)
            assert z['direct'][i] == (4 if own is None else own)
            assert z['vote'][i] == (expected if own is None else own)
            assert z['single'][i] == (labels[0] if own is None else own)
    print('Validated 1,448 synthetic rows, including missing groups and single-anchor cases.')


if __name__ == '__main__':
    test()
