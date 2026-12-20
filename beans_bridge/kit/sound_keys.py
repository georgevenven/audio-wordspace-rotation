"""Put n reference sounds and one query in a frozen language model's input space.

The audio and input word vectors are supplied by the caller. NumPy only.
"""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np


def _vectors(x, name):
    a = np.asarray(x)
    if a.ndim != 2 or a.dtype.kind != 'f':
        raise ValueError(f'Expected {name} to be a matrix of floating-point values')
    a = np.ascontiguousarray(a, dtype=np.float32)
    if not np.isfinite(a).all() or not a.size:
        raise ValueError(f'Expected finite, nonempty {name}')
    return a


def _unit(x):
    length = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(length < 1e-8) or not np.isfinite(length).all():
        raise ValueError('A vector has no usable direction')
    return x / length


def _basis(centered):
    _, s, vt = np.linalg.svd(centered.astype(float), full_matrices=False)
    rank = len(centered) - 1
    if np.count_nonzero(s > s[0] * 1e-6) != rank:
        raise ValueError('The centered examples must span n - 1 dimensions')
    return vt[:rank]


@dataclass(frozen=True)
class KeySpace:
    origin: np.ndarray
    source: np.ndarray
    transform: np.ndarray
    target: np.ndarray
    references: np.ndarray
    scale: float
    normalized: bool

    def encode(self, queries):
        """Return one input vector per query. Queries never modify the mapping."""
        q = _vectors(queries, 'queries')
        if q.shape[1] != self.origin.size:
            raise ValueError('The encoder dimension changed')
        if not self.normalized:
            q = _unit(q)
        elif np.any(np.abs(np.linalg.norm(q, axis=1) - 1) > 1e-5):
            raise ValueError('Expected normalized queries')
        q = _unit(q - self.origin).astype(float)
        projected = (q @ self.source.T) @ self.source
        scaled = _unit(projected).astype(np.float32)
        placed = (scaled.astype(float) @ self.transform) @ self.target
        return placed.astype(np.float32) * self.scale

    def sequence(self, query):
        """Return the reference vectors in the original order followed by one query."""
        q = np.asarray(query)
        if q.ndim != 1:
            raise ValueError('Expected one query vector')
        return np.vstack([self.references, self.encode(q[None, :])])


def make_space(references, word_vectors, *, scale, ids=None, normalized=False):
    """Construct a reusable n-way reference frame. No query or label is required.

    references has shape (n, encoder dimension). word_vectors has shape
    (n, language model dimension). scale is the desired norm of each slot.
    ids optionally supplies one stable opaque string per reference. Set
    normalized=True only for codes already normalized to unit length.
    """
    x = _vectors(references, 'reference vectors')
    words = _vectors(word_vectors, 'word vectors').astype(float)
    n = len(x)
    if n < 2 or len(words) != n or min(x.shape[1], words.shape[1]) < n - 1:
        raise ValueError('Use n >= 2 paired vectors, each of width at least n - 1')
    scale = float(scale)
    if not 1e-8 <= scale <= 1e8:
        raise ValueError('Input norm is outside the supported range')
    if normalized:
        if np.any(np.abs(np.linalg.norm(x, axis=1) - 1) > 1e-5):
            raise ValueError('Expected normalized reference vectors')
    else:
        x = _unit(x)
    # Stable IDs also fix the summation order for the reference centroid.
    if ids is not None:
        keys = list(ids)
        if len(keys) != n or not all(isinstance(s, str) and s for s in keys) or len(set(keys)) != n:
            raise ValueError('Provide n distinct, nonempty string IDs')
        order = sorted(range(n), key=lambda i: sha256(keys[i].encode()).digest())
        origin = x[order].mean(axis=0)
    else:
        origin = x.mean(axis=0)
    centered = _unit(x - origin)
    if ids is None:
        order = sorted(range(n), key=lambda i: sha256(centered[i].tobytes()).digest())
    a = centered[order].astype(float)
    b = words - words.mean(axis=0)
    left, right = _basis(a), _basis(b)
    cross = (a @ left.T).T @ (b @ right.T)
    u, s, vt = np.linalg.svd(cross, full_matrices=False)
    if s[-1] <= 1e-6 * s[0]:
        raise ValueError('The orthogonal map is ill-conditioned')
    transform = left.T @ (u @ vt)
    slots = ((centered.astype(float) @ transform) @ right).astype(np.float32) * scale
    return KeySpace(origin, _basis(centered), transform, right, slots, scale, normalized)


def insert(prompt_embeddings, positions, slots):
    """Replace ordered placeholders in a copy of a single embedded prompt."""
    prompt = np.asarray(prompt_embeddings)
    values = _vectors(slots, 'input slots')
    idx = np.asarray(positions)
    if prompt.ndim != 2 or prompt.dtype.kind != 'f' or prompt.shape[1] != values.shape[1]:
        raise ValueError('Prompt and slot embedding dimensions must agree')
    if idx.shape != (len(values),) or idx.dtype.kind not in 'iu':
        raise ValueError('Provide one integer token offset per slot')
    if idx[0] < 0 or idx[-1] >= len(prompt) or np.any(idx[1:] <= idx[:-1]):
        raise ValueError('Offsets must be increasing and within the prompt')
    out = prompt.copy()
    out[idx] = values
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite prompt or slot after casting')
    return out
