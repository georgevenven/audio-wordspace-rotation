"""Cross the name order with wording while holding the audio assembly fixed."""
import sys
import itertools
import functools
from collections import Counter

import numpy as np

from common import H, ROOT
from glimmer import render
from token_check import Vocabulary

sys.path.insert(0, str(ROOT / 'free'))
from read import arrange, trial, Reader
from carrier import make_prompt

HERE = ROOT / 'speak'
ALPHABET = 'ABCD'
PATTERN = {
    'copy': 'Look up the last key in this list. Keys may have slight noise. Complete the pattern with its value, one letter only.',
    'reuse': 'The final key repeats one of the previous four keys with a little noise. Copy its existing label. The answer must be one of A, B, C or D. Write only that letter.',
    'exact': 'Each key has a fixed label. When you see a key again, copy exactly the letter that followed it before, even if the key looks slightly different. Fill the last entry.',
    'nearest': 'In the last row of the table give the label of the closest matching earlier key. Reuse one of the four given labels. Answer with one letter only.',
    'same': 'Which of A, B, C or D came immediately after the last key earlier in the list? Copy that letter.',
    'memory': 'Remember the four key-value pairs. Then recognize the repeated key and write its value. There are only four different keys. Ignore small differences.'
}
QUESTION = {
    'find': ('Look up the last key in this list. Keys may have slight noise.', 'Which label goes with the last key? Answer with one letter only.'),
    'choose': ('Each example pairs a key with a label. The last key repeats one of them.', 'Which label belongs to the last key? Reply with A, B, C or D only.'),
    'recall': ('Recall the value associated with a noisy key.', 'Which letter followed the closest match to the last key? Output only that letter.'),
    'knn': ('Classify the last item by matching it to one of the four examples.', 'Give the label of the most similar example. Output exactly one of A, B, C, D.'),
    'finish': ('Complete the last line by repeating its earlier label.', 'Reply with only the missing letter.'),
    'direct': ('There are four different symbols. Each is paired with one letter. The last symbol has appeared before. Reply with just its letter.', '')
}
MIX = ('BDAC', 'CABD', 'DBCA', 'ACDB')
assert all(''.join(ALPHABET[(ALPHABET.index(c) + 1) % 4] for c in x) == MIX[(i+1) % 4]
           for i, x in enumerate(MIX))
STYLES = list(PATTERN) + list(QUESTION)
VIEWS = ('rigid', 'span', 'subspace', 'centered', 'translated', 'broken')
SEED = 1070419


@functools.lru_cache(maxsize=128)
def prompt(style, binding):
    assert sorted(binding) == list(ALPHABET)
    lines = '\n'.join(' @ ' + c for c in binding) + '\n @'
    if style in PATTERN:
        return render(PATTERN[style], prefix=lines), [' ' + c for c in binding]
    a, b = QUESTION[style]
    return render(a + '\n' + lines + ('\n' + b if b else '')), list(binding)


def layout(vocab, style, binding):
    raw, answers = prompt(style, binding)
    ids = vocab.toks(raw)
    loc = np.flatnonzero(ids == vocab.token(' @'))
    assert len(loc) == 5 and len(ids) < 512, (style, loc)
    assert [int(ids[i+1]) for i in loc[:4]] == [vocab.token(' '+c) for c in binding]
    keys = [vocab.token(t) for t in answers]
    return raw, ids, loc, keys


def inspect():
    assert prompt('copy', ALPHABET) == make_prompt('copy', 1)
    info = {}
    with Vocabulary() as v:
        for s in STYLES:
            raw, origin, pos, labels = layout(v, s, ALPHABET)
            for order in MIX:
                _, ids, loc, _ = layout(v, s, order)
                assert np.array_equal(loc, pos)
                assert set(np.flatnonzero(ids != origin)).issubset(set(pos[:4]+1))
            info[s] = dict(kind='pattern' if s in PATTERN else 'user', example=raw, tokens=len(origin),
                           positions=pos.tolist(), labels=labels)
    return info


def simulations():
    rng = np.random.default_rng(SEED)
    props = arrange.vocab()
    target = rng.permutation(np.arange(96) % 4)
    orders = rng.permutation(np.arange(96) % 4)
    for i, (n, order) in enumerate(zip(target, orders, strict=True)):
        x = rng.standard_normal((5, 384))
        x[4] += (1 if i % 2 else .08) * x[0]
        x -= x[:4].mean(axis=0)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        closest = int(np.argmax(x[:4] @ x[4]))
        x[[n, closest]] = x[[closest, n]]
        assert (x[:4] @ x[4]).argmax() == n
        basis = np.linalg.svd(x[:4], full_matrices=False)[2][:3]
        q = (x[4] @ basis.T) @ basis
        x[4] = q / np.linalg.norm(q)
        x = x.astype('f')
        frame = arrange.Carrier(x[:4], props[:4])
        values = frame.place(x).astype('f') * (5 * arrange.NATIVE)
        assert (values[:4] @ values[4]).argmax() == n
        yield i, MIX[order], values, int(n)


def animals():
    rng = np.random.default_rng(SEED + 31)
    counts = dict(crow=200, otter=200, unseen=200, zebra=40)
    orders = {k: list(rng.permutation(np.arange(n) % 4)) for k,n in counts.items()}
    for key, stream in itertools.groupby(trial(), key=lambda row:row[0][:2]):
        clips = {k[-1]:(v,rec) for k,v,rec in stream}
        g, i = key
        index = orders[g].pop()
        for a in ('subspace', 'rigid', 'broken', 'translated'):
            assert H(clips[a][0].tobytes()) == clips[a][1]['slot_sha']
        yield key, MIX[index], MIX[(index+1) % 4], clips
    assert not any(orders.values())


if __name__ == '__main__':
    print({k:s['tokens'] for k,s in inspect().items()})
    print('pilot', Counter(row[3] for row in simulations()))
    print('trials', Counter(row[1] for row in animals()))
