"""Map k unit references and a query to their difference space without changing ranks."""

import numpy as np


class NoDirection(ValueError):
    """One or more required directions are undefined."""


def unit(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms < 1e-10):
        raise NoDirection('Cannot normalize a degenerate input')
    return x / norms


def project(x):
    """Output k+1 unit rows in the original coordinates. No query-reference scores."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or len(x) < 3:
        raise ValueError('Expected at least two references followed by a query')
    x = unit(x)
    directions = x[1:-1] - x[0]
    _, s, v = np.linalg.svd(directions, full_matrices=False)
    if len(s) != len(directions) or s[-1] <= 1e-6 * s[0]:
        raise NoDirection('Reference differences do not span k-1 dimensions')
    return unit((x @ v.T) @ v)


def check_order(source, transformed):
    """Numerical audit only, independent of project. Uses a QR decomposition."""
    x = unit(np.asarray(source, dtype=float))
    z = unit(np.asarray(transformed, dtype=float))
    assert len(z) == len(x)
    basis = np.linalg.qr((x[:-2] - x[-2]).T, mode='reduced')[0]
    coords = x @ basis
    residuals = x[:-1] - coords[:-1] @ basis.T
    b = residuals.mean(0)
    np.testing.assert_allclose(residuals - b, 0., atol=2e-9)
    radius = np.sqrt(1 - b @ b)
    qsize = np.linalg.norm(coords[-1])
    expected = (x[:-1] @ x[-1] - b @ x[-1]) / (radius * qsize)
    values = z[:-1] @ z[-1]
    discrepancy = float(np.max(np.abs(values - expected)))
    original = x[:-1] @ x[-1]
    same = np.array_equal(np.argsort(original), np.argsort(values))
    return dict(error=discrepancy, ordered=bool(same), radius=float(radius), query=float(qsize),
                gap=float(np.diff(np.sort(original)[-2:])[0]), before=int(original.argmax()),
                after=int(values.argmax()))


if __name__ == '__main__':
    rng = np.random.default_rng(121031)
    for k in (2, 3, 4, 8, 16):
        for _ in range(48):
            x = rng.normal(size=(k+1, 128)) + 2 * rng.normal(size=128)
            a = project(x)
            m = check_order(x, a)
            assert m['ordered'] and m['error'] < 1e-8
            shuffle = np.r_[rng.permutation(k), k]
            np.testing.assert_allclose(project(x[shuffle]), a[shuffle], atol=1e-10)
            np.testing.assert_allclose(project(x * rng.uniform(.1, 10, (k+1, 1))), a, atol=1e-10)
            double = x.copy()
            double[-1] = double[0]
            assert check_order(double, project(double))['after'] == 0
    for x in (np.eye(5), np.ones((5, 6)), np.zeros((3, 6))):
        try:
            project(x)
        except NoDirection:
            pass
        else:
            raise AssertionError('Degenerate input went undetected')
    print('240 random configurations plus order, scale, exact-match and abstention tests passed.')
