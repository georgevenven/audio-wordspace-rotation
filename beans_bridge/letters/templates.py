"""Glimmer prompt layouts for 4, 8 and 16 examples. No audio or decisions needed."""
from string import ascii_uppercase
from functools import lru_cache

import numpy as np

COUNTS = {4:'four', 8:'eight', 16:'sixteen'}
PATTERN = 'Remember the four key-value pairs. Then recognize the repeated key and write its value. There are only four different keys. Ignore small differences.'
INSTRUCTION = 'Classify the last item by matching it to one of the four examples.'
QUESTION = 'Give the label of the most similar example. Output exactly one of '
ORIGINAL = 'Look up the last key in this list. Keys may have slight noise. Complete the pattern with its value, one letter only.'


def reorder(n, shift):
    if n not in COUNTS:
        raise ValueError('Expected four, eight or sixteen alternatives')
    # Interleave distinct four-letter blocks, then apply the same cyclic substitution to all labels.
    stride = n // 4
    out = ''.join(ascii_uppercase[(4*b + i + shift) % n] for i in (1,3,0,2) for b in range(stride))
    assert sorted(out) == list(ascii_uppercase[:n])
    return out


def template(render, style, order):
    n = len(order)
    if sorted(order) != list(ascii_uppercase[:n]) or n not in COUNTS:
        raise ValueError('Each of the first n letters must occur exactly once')
    lines = '\n'.join(' @ ' + label for label in order) + '\n @'
    if style in ('memory','copy'):
        task = PATTERN.replace('four', COUNTS[n]) if style == 'memory' else ORIGINAL
        return render(task, prefix=lines), [' ' + s for s in order]
    if style != 'knn':
        raise ValueError(style)
    task = INSTRUCTION.replace('four', COUNTS[n])
    query = QUESTION + ', '.join(ascii_uppercase[:n]) + '.'
    return render(task + '\n' + lines + '\n' + query), list(order)


def placement(tokenizer, render, style, order):
    raw, labels = template(render, style, order)
    ids = tokenizer.toks(raw)
    where = np.flatnonzero(ids == tokenizer.token(' @'))
    assert len(where) == len(order)+1
    assert ids[where[:-1]+1].tolist() == [tokenizer.token(' '+s) for s in order]
    return raw, ids, where, [tokenizer.token(s) for s in labels]
