"""Check the new NumPy implementation against both independent input ledgers."""
from collections import Counter
import csv
import json
import numpy as np
from common import ROOT, H, jread, save, check, freeze
from sound_keys import make_space

SCALE = 5 * 5.131447792053223
HERE = ROOT / 'kit'


def study():
    check(ROOT / 'orient/beans.sha256')
    with (ROOT / 'orient/beans.jsonl').open() as stream:
        expected = {v['key'][1]: v['slot_sha'] for v in map(json.loads, stream) if v['key'][2] == 'rigid'}
    with np.load(ROOT / 'induction/codes.npz', allow_pickle=False) as z:
        vectors = dict(zip(z['sources'], z['codes'], strict=True))
    words = np.load(ROOT / 'orient/keys.npy', allow_pickle=False)[:4]
    with (ROOT / 'proof/questions.csv').open() as f:
        for row in csv.DictReader(f):
            x = np.stack([vectors[row[k]] for k in 'ABCDQ'])
            yield 'recognition', row['item'], x, words, expected.pop(row['item'])
    assert not expected


def wider():
    check(ROOT / 'many/audit.sha256')
    audit = jread(ROOT / 'many/audit.json')['rows']
    with np.load(ROOT / 'many/features.npz', allow_pickle=False) as z:
        vectors = dict(zip(z['ids'], z['x'], strict=True))
    words = np.load(ROOT / 'many/words.npy', allow_pickle=False)
    for k, ids in jread(ROOT / 'many/input.json').items():
        n = len(ids) - 1
        record = audit.pop(k)
        assert not record['missing'] and record['n'] == n
        x = np.stack([vectors[i] for i in ids])
        yield f'species_{n}', k, x, words[:n], record['signals']['rigid']
    assert not audit


def compare():
    counts = Counter()
    for cases in (study(), wider()):
        for group, k, x, words, expected in cases:
            space = make_space(x[:-1], words, scale=SCALE, normalized=True)
            actual = space.sequence(x[-1])
            if H(actual.tobytes()) != expected:
                raise ValueError(f'Geometry mismatch in {group} {k}')
            counts[group] += 1
        print('Byte-identical reference frames and query', dict(counts))
    assert counts == dict(recognition=640, species_4=1046, species_8=1046, species_16=1046)
    save(HERE / 'matches.json', dict(sha256_matches=dict(counts), total=sum(counts.values())))
    files = ['orient/beans.sha256', 'induction/codes.sha256', 'orient/keys.npy', 'proof/questions.csv',
             'many/audit.sha256', 'many/words.npy', 'many/features.sha256', 'kit/sound_keys.py',
             'kit/test_sound_keys.py', 'kit/compare.py', 'kit/matches.json']
    freeze(HERE / 'checks.sha256', [ROOT / key for key in files])


if __name__ == '__main__':
    compare()
