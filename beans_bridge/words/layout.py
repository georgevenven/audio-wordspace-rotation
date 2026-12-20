"""Counterfactual queries on the sphere of the actual word embeddings."""
import csv
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

from common import ROOT, H, check, freeze, jread, save
sys.path.insert(0, str(ROOT / 'speak'))
from experiment import existing, OpenReader, write
from prompt import arrange, prompt, Vocabulary, render, layout
from read import dataset, prepare, slots

F = ROOT / 'words'
FIRST = ('lake', 'salt', 'rope', 'tank')
SECOND = ('pen', 'wood', 'soap', 'moon')
WORDS = FIRST + SECOND
ARMS = ('rigid_other', 'subspace', 'span')
GAIN = 5 * arrange.NATIVE
SIZE = 8192
ISOLATE = render('Repeat the next word exactly. Output just that one word.\nWord: @')


def unit(x):
    x = np.asarray(x, dtype=float)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def three(words):
    return words, unit(words), unit(words - words.mean(0))


def sphere(words):
    t = np.arange(SIZE, dtype=float) + .5
    z = 1 - 2 * t / SIZE
    r = np.sqrt(1 - z*z)
    phase = t * np.pi * (3 - np.sqrt(5))
    grid = np.column_stack([r * np.cos(phase), r * np.sin(phase), z])
    _, s, vt = np.linalg.svd(words - words.mean(0), full_matrices=False)
    assert s[2] > 1 and s[-1] < 1.e-8
    return grid, vt[:3]


def margin(scores):
    top = np.partition(scores, -2, axis=1)[:, -2:]
    return scores.argmax(1), top[:, 1] - top[:, 0]


class Challenge:
    def __init__(self, native):
        self.words = native[:4].astype(float)
        self.grid, self.frame = sphere(self.words)
        self.criteria = three(self.words)
        top, gaps = zip(*[margin(self.grid @ (v @ self.frame.T).T) for v in self.criteria], strict=True)
        self.lex = top[0]
        self.agree = (top[0] == top[1]) & (top[0] == top[2])
        self.gap = np.min(gaps, axis=0)

    def probe(self, references):
        examples = unit(references)
        near, distance = margin(self.grid @ (examples @ self.frame.T).T)
        score = np.minimum(self.gap, distance)
        centers = {}
        for key in range(4):
            accepted = self.agree & (self.lex == key)
            for j in range(4):
                active = np.flatnonzero(accepted & (near == j))
                if active.size:
                    best = active[np.argmax(score[active])]
                    centers[key, j] = int(best)
        all_pairs = []
        for key in range(4):
            options = [v for (name, _), v in centers.items() if name == key]
            for a, b in itertools.combinations(options, 2):
                all_pairs.append((min(score[a], score[b]), a, b, key))
        if not all_pairs:
            return dict(missing=True), None
        limit, a, b, chosen = max(all_pairs)
        ids = [a, b]
        target = near[ids].tolist()
        assert target[0] != target[1]
        queries = (self.grid[ids] @ self.frame).astype('f') * GAIN
        actual = unit(queries)
        gaps = []
        for values in self.criteria:
            label, d = margin(actual @ values.T)
            assert label.tolist() == [chosen, chosen]
            gaps.append(d)
        identity, g = margin(actual @ examples.T)
        assert identity.tolist() == target
        gaps.append(g)
        actual_limit = float(np.min(gaps))
        assert actual_limit > 0 and abs(limit - actual_limit) < 1.e-5
        return dict(missing=False, word=chosen, grid=ids, target=target, margin=actual_limit,
                    margins=np.asarray(gaps).tolist(), digest=H(queries.tobytes())), queries


def input_cases():
    native = arrange.vocab()
    assert native.shape == (8, 6656)
    original = existing(ROOT / 'orient/beans.jsonl')
    responses = existing(ROOT / 'speak/outputs.jsonl')
    for group, uid, _, raw in dataset():
        k = (group, uid)
        projected = prepare(raw, 'span')
        holder = arrange.Carrier(projected[:4], native[:4])
        inputs = dict(arrange.package(projected, holder, native, 'beans'))
        inputs['span'] = slots(projected, 100)
        base = unit(inputs['rigid'])
        worst = 0.
        for key in ('rigid', *ARMS):
            v = inputs[key]
            if key == 'span':
                prev = responses[(*k, key)]
            else:
                prev = original[(*k, key)]
            assert H(v.tobytes()) == prev['slot_sha']
            v = unit(v)
            worst = max(worst, float(np.max(np.abs(v @ v.T - base @ base.T))))
        assert worst < 1.e-6
        binding = responses[(*k, 'pattern')]['order']
        assert binding == responses[(*k, 'user')]['order']
        yield k, binding, inputs, worst


def plan():
    check(ROOT / 'speak/endings.sha256')
    check(ROOT / 'speak/scores.sha256')
    check(ROOT / 'orient/beans.sha256')
    with Vocabulary() as vocab:
        for w in WORDS:
            vocab.token(' ' + w)
            vocab.token(w)
        assert np.count_nonzero(vocab.toks(ISOLATE) == vocab.token(' @')) == 1
        for binding in ('ACDB', 'BDAC', 'CABD', 'DBCA'):
            for role in ('memory', 'knn'):
                text, _ = prompt(role, binding)
                assert not any(re.search(r'\b' + word + r'\b', text, re.I) for word in WORDS)
                layout(vocab, role, binding)
        assert not any(re.search(r'\b' + word + r'\b', ISOLATE, re.I) for word in WORDS)
    probe = Challenge(arrange.vocab())
    result = {}
    for k, binding, inputs, error in input_cases():
        pair, _ = probe.probe(inputs['rigid'][:4])
        payload = {tag: H(inputs[tag].tobytes()) for tag in ('rigid', *ARMS)}
        assert k[1] not in result
        result[k[1]] = dict(domain=k[0], binding=binding, hashes=payload, pair=pair, max_gram_change=error)
    assert len(result) == 640
    margins = [v['pair']['margin'] for v in result.values() if not v['pair']['missing']]
    print('Prepared', len(margins), 'pairs. Margins', np.quantile(margins, [0,.25,.5,.75,1]),
          'above 0.05', sum(a >= .05 for a in margins), 'max cosine change',
          max(v['max_gram_change'] for v in result.values()))
    save(F / 'design.json', result, True)
    freeze(F / 'geometry.sha256', [F / 'design.json', Path(__file__), *[ROOT / p for p in
            ('speak/endings.sha256', 'speak/scores.sha256', 'speak/experiment.py', 'speak/prompt.py',
             'docs/word-test.md', 'orient/beans.sha256', 'orient/arrange.py', 'orient/keys.npy',
             'free/read.py', 'induction/codes.sha256', 'bridge/vectors.py', 'tools/vectors.cpp')]])


if __name__ == '__main__':
    plan()
