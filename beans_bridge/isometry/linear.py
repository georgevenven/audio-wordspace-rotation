"""An invertible-on-its-image acoustic interface. No query enters initialization."""
from hashlib import sha256

import numpy as np
from scipy.fft import dct, idct


def array(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('Pass a finite table, one item per row')
    return x


def unit(v):
    d = np.linalg.norm(v, axis=-1, keepdims=True)
    if (d < 1e-11).any():
        raise ValueError('Zero direction')
    return v / d


def axis(v):
    _, s, rows = np.linalg.svd(v, full_matrices=False)
    return rows[s > 1e-9 * s[0]]


def reflect(rows, mirrors):
    """Apply a sequence of Householder reflections to a batch."""
    x = rows.copy()
    for m in mirrors:
        x -= (2 * (x @ m))[:, None] * m[None, :]
    return x


def extension(source, target):
    """One ambient orthogonal operator taking every source axis to its target."""
    if source.shape != target.shape:
        raise ValueError('Frames have different sizes')
    mirrors = []
    for a, b in zip(source, target, strict=True):
        diff = reflect(a[None, :], mirrors)[0] - b
        length = np.linalg.norm(diff)
        if length > 1e-11:
            mirrors.append(diff / length)
    np.testing.assert_allclose(reflect(source, mirrors), target, atol=1e-9, rtol=0)
    return np.asarray(mirrors)


class FullMap:
    """Fit to reference vectors and arbitrary words, then reuse on any other row.

    Calling the instance applies an isometry into a larger space. The optional
    translation is the reference mean. Gain is a single scalar on every row.
    Inversion uses the opposite order of reflections and the inverse DCT.
    """
    def __init__(self, references, words, *, center=True, gain=1., seed=1000):
        ref, text = array(references), array(words)
        n, self.width = ref.shape
        k, self.ambient = text.shape
        if n != k or n < 2 or n > self.width or self.width > self.ambient:
            raise ValueError('Require n matching words, 2 <= n <= input width <= output width')
        if gain <= 0 or not np.isfinite(gain):
            raise ValueError('Gain must be strictly positive')
        self.gain = float(gain)
        rng = np.random.default_rng(8731355 + seed)
        self.where = rng.permutation(self.ambient)[:self.width]
        self.sign = rng.choice([-1., 1.], self.ambient)[:self.width]
        # Use only signal bytes for the correspondence. No label, query or position.
        identities = [sha256(np.asarray(x, dtype='<f8').tobytes()).digest() for x in ref]
        if len(set(identities)) != n:
            raise ValueError('Repeated support vectors')
        ref = ref[sorted(range(n),key=identities.__getitem__)]
        self.origin = ref.mean(axis=0) if center else np.zeros(self.width)
        target = text - text.mean(axis=0) if center else text
        source = ref - self.origin
        lab, native = axis(source), axis(target)
        if len(lab) > len(native) or len(lab) == 0:
            raise ValueError('Choose linearly independent target word directions')
        cross = (source @ lab.T).T @ (target @ native.T)
        u, _, vt = np.linalg.svd(cross, full_matrices=False)
        self.acoustic_axes = u.T @ lab
        self.native_axes = vt @ native
        self.mirrors = extension(self.pad(self.acoustic_axes), self.native_axes)

    def pad(self, x):
        y = np.zeros((len(x), self.ambient), dtype=float)
        y[:, self.where] = x * self.sign
        return dct(y, axis=-1, norm='ortho')

    def __call__(self, vectors, *, oriented=True):
        x = array(vectors)
        if x.shape[1] != self.width:
            raise ValueError('Incorrect audio width')
        v = self.pad(x - self.origin)
        if oriented:
            v = reflect(v, self.mirrors)
        return v * self.gain

    def inverse(self, slots, *, oriented=True):
        v = array(slots) / self.gain
        if v.shape[1] != self.ambient:
            raise ValueError('Incorrect language width')
        if oriented:
            v = reflect(v, self.mirrors[::-1])
        return idct(v, axis=-1, norm='ortho')[:, self.where] * self.sign + self.origin

    def state_id(self):
        t = sha256()
        for x in [self.where,self.sign,self.origin,self.mirrors,np.array([self.gain])]:
            t.update(x.tobytes())
        return t.hexdigest()
