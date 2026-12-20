"""Question-independent continuous messages from a language-derived dictionary."""
import hashlib
import itertools
from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.special import expit, logit

from common import ROOT, D, LABELS, H, Path, check, freeze, rank, jread, save
from glimmer import render

HOME = ROOT / 'taxa'
PRIOR = np.array([1367553, 55051, 15389, 63366]) / 1542778
SCALE = 5.131447792053223
FAMILIES = ('birds', 'amphibians', 'mammals', 'insects')
SETS = (('bird', 'frog', 'mammalian', 'insect'), ('eagle', 'frog', 'dog', 'bee'))
LETTERS = 'ABCD'
REPLIES = ('No', 'Yes')
EPISODE = ('four', 'moved', 'one')
TRUTH_TABLE = ((1, 0), (0, 1), (1, 1), (0, 0))


def configurations():
    for n in (4, 1):
        for words, intro, beta in itertools.product(range(2), range(2), (1, 3)):
            for gain in ((1, 3) if n == 1 else (1,)):
                yield f'{n}-{words}-{intro}-{beta}-{gain}'


def question_bank():
    by_clip = defaultdict(lambda: defaultdict(list))
    questions = {}
    seen = set()
    for i, name in enumerate(LABELS):
        for r in jread(D / (name + '.json')):
            phrase = r['question'].replace('<Audio><AudioHere></Audio>', '').strip()
            assert questions.setdefault(i, phrase) == phrase
            assert r['id'] not in seen and len(r['paths']) == 1
            seen.add(r['id'])
            by_clip[Path(r['paths'][0]).stem][i].append(r['id'])
    assert len(seen) == 4940 and len(by_clip) == 3733
    return questions, by_clip


def pair(stem, groups):
    # Pair and routing key are fixed by waveform identity before loading audio.
    chosen = sorted(groups, key=lambda i: rank('group-order', stem + str(i)))[:2]
    permutation = ''.join(sorted(LETTERS, key=lambda c: rank('group-letters', stem + c)))
    return tuple(chosen), permutation


def command(task, binding):
    a, b = [FAMILIES[i] for i in task]
    variations = [a + ' only', b + ' only', 'both groups', 'neither group']
    choices = sorted(f'{letter}) {meaning}' for letter, meaning in zip(binding, variations, strict=True))
    return ('Considering only ' + a + ' and ' + b + ', which of these two groups are audible? '
            'Reply with just the corresponding letter.\n' + '\n'.join(choices))


def intro(config):
    n, words, long, _, _ = map(int, config.split('-'))
    tags = SETS[words]
    head = 'These are animal sound tags detected in one recording. Multiple groups can be present. Ignore none.'
    if long:
        meaning = ', '.join(f'{w} means {taxon}' for w, taxon in zip(tags, FAMILIES, strict=True))
        head += ' Use the following code. ' + meaning + '. A missing group is silent.'
    return head + '\nDetected tags' + ' @' * n + '\n'


def token_record(vocab, config, question, symbols):
    text = render(intro(config) + question)
    ids = vocab.toks(text)
    positions = np.flatnonzero(ids == vocab.token(' @'))
    assert len(positions) == int(config[0])
    keys = [vocab.token(s) for s in symbols]
    assert len(set(keys)) == len(keys)
    return ids, positions, keys, H(text)


def make_signal(mass, config, vectors, moved=False):
    n, vocab, _, beta, gain = map(int, config.split('-'))
    rel = logit(np.clip(mass, 1e-10, 1 - 1e-10)) - logit(PRIOR)
    weights = expit(beta * rel)
    tags = vectors[vocab, :4].astype(float)
    none = vectors[vocab, 4].astype(float)
    assert tags.shape == (4, 6656)
    if moved:
        tags = np.roll(tags, -1, axis=0)
    if n == 4:
        raw = weights[:, None] * tags + (1 - weights[:, None]) * none
        identity = hashlib.sha256(np.asarray(mass, dtype='<f8').tobytes()).digest()
        order = sorted(range(4), key=lambda k: identity[k * 8:(k + 1) * 8])
        return raw[order].astype('f')
    value = weights @ tags + np.prod(1 - weights) * none
    norm = np.linalg.norm(value)
    assert not moved and n == 1 and norm > 1e-6
    return (value * SCALE * gain / norm).astype('f')[None]


def pilots():
    for pattern in itertools.product(range(2), repeat=4):
        for strength in (.95, .70):
            relative = np.where(pattern, strength, 1 - strength)
            fabricated = expit(logit(PRIOR) + logit(relative))
            assert np.max(abs(expit(logit(fabricated) - logit(PRIOR)) - relative)) < 1.e-12
            yield ''.join(map(str, pattern)) + '-' + str(strength), fabricated, pattern


def make_codebook():
    from token_check import Vocabulary
    from vectors import gguf, MODEL
    questions, groups = question_bank()
    with Vocabulary() as vocab:
        ids = [[vocab.token(' ' + t) for t in tokens + ('none',)] for tokens in SETS]
        for config in configurations():
            for question in questions.values():
                token_record(vocab, config, question, REPLIES)
        check = set()
        for stem, index in groups.items():
            if len(index) >= 2:
                chosen, binding = pair(stem, index)
                for key in [binding, shifted(binding)]:
                    check.add((chosen, key))
        for inp, key in check:
            token_record(vocab, '4-0-1-1-1', command(inp, key), LETTERS)
    print('Tokenized', len(check), 'routing prompts and all individual questions.')
    reader = gguf.GGUFReader(str(ROOT / 'models' / MODEL))
    native = next(t for t in reader.tensors if t.name == 'token_embd.weight')
    rows = np.array([[gguf.dequantize(native.data[k:k+1], native.tensor_type)[0] for k in batch] for batch in ids])
    assert rows.shape == (2, 5, 6656)
    for config in configurations():
        for _, mass, _ in pilots():
            actual = make_signal(mass, config, rows)
            assert np.isfinite(actual).all() and len(actual) == int(config[0])
    np.save(HOME / 'tags.npy', rows, allow_pickle=False)
    return rows


def shifted(order):
    return ''.join(LETTERS[(LETTERS.index(t) + 1) % 4] for t in order)


def schedule(pick, vectors):
    questions, groups = question_bank()
    values = jread(HOME / 'probabilities.json')
    assert values.keys() == groups.keys()
    for stem in sorted(groups):
        by_task = groups[stem]
        reprs = {name: make_signal(values[stem], pick['one' if name == 'one' else 'four'], vectors,
                                   name == 'moved') for name in EPISODE}
        assert not np.array_equal(reprs['moved'], reprs['four'])
        for t in sorted(by_task):
            for uid in by_task[t]:
                for name in EPISODE:
                    config = pick['one'] if name == 'one' else pick['four']
                    yield (uid, name), config, questions[t], REPLIES, reprs[name], name == 'four'
        if len(by_task) >= 2:
            chosen, original = pair(stem, by_task)
            for method, binding in [('route', original), ('shift', shifted(original))]:
                yield (stem, method), pick['four'], command(chosen, binding), LETTERS, reprs['four'], False


def build():
    from concurrent.futures import ThreadPoolExecutor
    import sys
    sys.path.insert(0, str(ROOT / 'sparse'))
    from build import pooled
    check(ROOT / 'sparse/predictions.sha256')
    check(ROOT / 'catalog/vector-locked.sha256')
    row = jread(ROOT / 'sparse/design.json')
    idx = next(i for i, k in enumerate(row['specs']) if k['method'] == 'genus')
    with np.load(ROOT / 'sparse/predictions.npz', allow_pickle=False) as z:
        code = z['assignments'][idx]
        hard = z['yes'][:, idx]
    matrix = np.eye(5, dtype=np.float64)[code, :4]
    def strength(k):
        return pooled(k) @ matrix
    with ThreadPoolExecutor(max_workers=3) as executor:
        posterior = np.stack(list(executor.map(strength, row['stems'])))
    assert posterior.shape == (3733, 4)
    np.testing.assert_array_equal(posterior > PRIOR, hard)
    values = dict(zip(row['stems'], posterior.tolist(), strict=True))
    save(HOME / 'probabilities.json', values, True)
    vectors = make_codebook()
    _, groups = question_bank()
    pairs = sum(len(r) >= 2 for r in groups.values())
    n = sum(1 for _ in schedule(dict(one='1-0-0-1-1', four='4-0-0-1-1'), vectors))
    assert n == 4940 * 3 + 2 * pairs
    print('Verified arithmetic on', len(values), 'recordings.', pairs, 'transfer recordings.', n, 'tests.')
    freeze(HOME / 'inputs.sha256', [HOME / 'tags.npy', HOME / 'probabilities.json', HOME / 'layout.py',
         ROOT / 'sparse/predictions.sha256', ROOT / 'sparse/build.py', ROOT / 'catalog/vector-locked.sha256',
         ROOT / 'docs/message.md', ROOT / 'bridge/token_check.py', ROOT / 'bridge/glimmer.py', ROOT / 'bridge/vectors.py',
         ROOT / 'tools/vectors.cpp', ROOT / 'sources/chat_template.jinja', ROOT / 'sources/model.json',
         *[D / (name + '.json') for name in LABELS]])


if __name__ == '__main__':
    build()
