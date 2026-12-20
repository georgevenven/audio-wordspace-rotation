"""Simple readouts that can only see the strings the language model would get."""
from collections import Counter
from math import sqrt

import numpy as np


def cosine(a, b):
    x, y = Counter(a), Counter(b)
    dot = sum(x[c] * y[c] for c in x)
    return dot / sqrt(sum(v*v for v in x.values()) * sum(v*v for v in y.values()))


def lcs(a, b):
    """Length of the longest common subsequence, normalized like F1."""
    # Bit-parallel dynamic programming, one bit for each symbol in b.
    flags = {}
    for i, c in enumerate(b):
        flags[c] = flags.get(c, 0) | (1 << i)
    bits = 0
    for c in a:
        x = bits | flags.get(c, 0)
        bits = x & ~(x - ((bits << 1) | 1))
    return 2 * bits.bit_count() / (len(a) + len(b))


def alphabet_scores(text, detect):
    parts = dict(line.split() for line in text.splitlines())
    s = {k: v.replace(".", "") for k, v in parts.items()}
    q = s.pop("Q")
    names = [k for k in s if k != "X"]
    scores = {}
    for fn in (cosine, lcs):
        values = []
        for k in names:
            threshold = max(fn(s[k], s[j]) for j in s if j != k) if detect else 0
            values.append(fn(s[k], q) - threshold)
        scores[fn.__name__] = np.array(values)
    scores["direction"] = np.array([lcs(s[k], q) - lcs(s[k][::-1], q) for k in names])
    return scores


def concordance(times):
    # +1 means consistently forward. Reversing the reference negates this.
    i, j = np.triu_indices(len(times), 1)
    return np.sign(times[j] - times[i]).mean() if len(i) else 0.


def trace_scores(text):
    header, *rows = text.splitlines()
    q, duration, active, query_positions, bar, low, high = header.split()
    assert q == "Q" and bar == "|" and int(active) <= int(duration)
    k = len(query_positions)
    size, extra = divmod(int(active), k)
    weights = (size + (np.arange(k) < extra)) / int(active)
    scores, directions = [], []
    for i, row in enumerate(rows):
        name, length, reverse, strength, positions = row.split()
        assert name == "ABCD"[i] and len(strength) == len(positions) == k
        v = np.array(list(strength), dtype=int)
        sim = int(low) + v * ((int(high) - int(low)) / 9)
        scores.append((np.dot(weights, sim) + int(reverse)) / 2000)
        directions.append(concordance(np.array(list(positions), dtype=int)))
    return np.array(scores), np.array(directions)


def decide(values, detect):
    if detect:
        return "".join("ABCD"[i] for i in np.flatnonzero(values > 1e-12)) or "-"
    return "ABCD"[values.argmax()]
