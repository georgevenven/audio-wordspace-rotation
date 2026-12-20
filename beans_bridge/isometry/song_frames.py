"""Single-recording, label-free placement of a continuous acoustic frame sequence."""
import numpy as np
from scipy.fft import idct
from scipy.linalg import solve_triangular

if __package__:
    from .linear import FullMap, array, unit
else:
    from linear import FullMap, array, unit


def select_frames(frames, count):
    """Cover stable acoustic directions, starting with the most typical frame."""
    x = array(frames)
    if len(x) < 4 or not 2 <= count <= min(len(x), x.shape[1]):
        raise ValueError('Need at least four frames and 2..min(n_frames, width) targets')
    v = unit(x - x.mean(0))
    agreement = np.zeros(len(x))
    total = np.zeros(len(x))
    for lag in (1, 2):
        neighbors = np.sum(v[lag:] * v[:-lag], axis=1)
        agreement[lag:] += neighbors
        agreement[:-lag] += neighbors
        total[lag:] += 1
        total[:-lag] += 1
    stability = agreement / total
    available = stability >= np.quantile(stability, .25)
    if available.sum() < count:
        raise ValueError('There are too few stable positions for that many anchors')
    i = int(np.argmax(np.where(available, v @ v.mean(0), -np.inf)))
    cover = np.full(len(v), -1.)
    chosen = []
    for _ in range(count):
        chosen.append(i)
        available[i] = False
        cover = np.maximum(cover, v @ v[i])
        i = int(np.argmin(np.where(available, cover, np.inf)))
    return np.asarray(chosen)


def _apply(x, axes):
    """Apply the ordered reflectors with one small triangular system."""
    if not len(axes):
        return x.copy()
    lower = np.tril(2*(axes @ axes.T), k=-1) + np.eye(len(axes))
    coefficients = solve_triangular(lower, 2*(axes @ x.T), lower=True)
    return x - coefficients.T @ axes


class SongPlacement:
    """Choose the origin, orientation and gain once, then share them across every 5 ms row."""

    def __init__(self, frames, words, *, target_norm, seed=1000):
        x, w = array(frames), array(words)
        if not np.isfinite(target_norm) or target_norm <= 0:
            raise ValueError('Choose a positive median input-vector length')
        self.anchors = select_frames(x, len(w))
        mapping = FullMap(x[self.anchors], w, center=True, seed=seed)
        if len(mapping.native_axes) != len(w)-1:
            raise ValueError('The centered references do not span the expected directions')
        lengths = np.linalg.norm(x - mapping.origin, axis=1)
        typical = np.median(lengths)
        if typical <= 1.e-11:
            raise ValueError('Median centered frame length is zero')
        mapping.gain = float(target_norm) / float(typical)
        self.map = mapping

    def transform(self, frames, *, oriented=True):
        x = array(frames)
        m = self.map
        if x.shape[1] != m.width:
            raise ValueError('Unexpected audio width')
        base = m.pad(x-m.origin)
        y = _apply(base, m.mirrors) if oriented else base
        return (m.gain*y).astype(np.float32)

    def inverse(self, slots, *, oriented=True):
        m = self.map
        z = array(slots)/m.gain
        if z.shape[1] != m.ambient:
            raise ValueError('Unexpected language-model width')
        padded = _apply(z, m.mirrors[::-1]) if oriented else z
        return idct(padded, axis=-1, norm='ortho')[:, m.where]*m.sign + m.origin


def inject(input_vectors, token_ids, placeholder, slots, *, contiguous=True):
    """Fill only placeholder positions. Pass the returned matrix to the normal model prefill."""
    proposed = np.asarray(input_vectors)
    ids = np.asarray(token_ids)
    z = np.asarray(slots)
    if proposed.ndim != 2 or not np.issubdtype(proposed.dtype, np.floating):
        raise ValueError('Expected real-valued prompt embeddings')
    if ids.shape != (len(proposed),) or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError('Expected one integer ID per prompt row')
    where = np.flatnonzero(ids == placeholder)
    if not len(where) or z.shape != (len(where),proposed.shape[1]):
        raise ValueError('Require exactly one matching slot per placeholder')
    if contiguous and np.any(np.diff(where) != 1):
        raise ValueError('The bare stream requires consecutive placeholders')
    output = proposed.copy()
    output[where] = z
    if not np.isfinite(output).all():
        raise ValueError('Nonfinite or overflowing input')
    return output
