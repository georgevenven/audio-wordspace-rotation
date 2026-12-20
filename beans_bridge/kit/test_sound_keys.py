"""Local tests with artificial inputs. No audio, language model or network."""
import unittest

import numpy as np

from sound_keys import insert, make_space


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class SoundKeys(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(319)
        self.refs = self.rng.normal(size=(4, 55))
        self.words = self.rng.normal(size=(4, 29))
        self.queries = self.rng.normal(size=(48, 55))

    def test_geometry(self):
        for count in [2, 4, 8, 16]:
            with self.subTest(count=count):
                x = self.rng.normal(size=(count, 55))
                words = self.rng.normal(size=(count, 29))
                space = make_space(x, words, scale=9.)
                r = unit(x)
                ref = unit(r - r.mean(0))
                q = unit(unit(self.queries) - r.mean(0))
                # The comparison is independent of the module's SVD implementation.
                proj = np.linalg.pinv(ref) @ ref
                gold = np.vstack([ref, unit(q @ proj)])
                keys = np.vstack([space.references, space.encode(self.queries)]) / 9
                np.testing.assert_allclose(keys @ keys.T, gold @ gold.T, atol=3e-6)
                np.testing.assert_array_equal((q @ ref.T).argmax(1), (keys[count:] @ keys[:count].T).argmax(1))
                np.testing.assert_allclose(space.encode(x), space.references, atol=3e-6)

    def test_reusable(self):
        ids = ['f1', 'f2', 'f3', 'f4']
        a = make_space(self.refs, self.words, scale=2., ids=ids)
        order = [2, 1, 3, 0]
        b = make_space(self.refs[order], self.words, scale=2., ids=[ids[i] for i in order])
        np.testing.assert_allclose(a.references[order], b.references, atol=1e-6)
        np.testing.assert_allclose(a.encode(self.queries), b.encode(self.queries), atol=1e-6)
        first = a.sequence(self.queries[0])
        second = a.sequence(self.queries[1])
        np.testing.assert_array_equal(first[:-1], second[:-1])
        np.testing.assert_allclose(first[-1], a.encode(self.queries)[0], atol=1e-6)
        self.assertFalse(np.allclose(first[-1], second[-1]))

    def test_rejection(self):
        for r, w in [(self.refs[[0, 1, 2, 0]], self.words), (self.refs, self.words[:2]),
                     (self.refs, self.words * 0.), (self.refs, self.words * np.nan),
                     (self.refs * 0., self.words), (self.refs.astype(int), self.words)]:
            with self.assertRaises(ValueError):
                make_space(r, w, scale=2.)
        with self.assertRaises(ValueError):
            make_space(self.refs, self.words, scale=2., ids=['a'] * 4)
        with self.assertRaises(ValueError):
            make_space(self.refs, self.words, scale=2., normalized=True)
        orthogonal = make_space(np.eye(5)[:4], self.words, scale=1.)
        with self.assertRaises(ValueError):
            orthogonal.sequence(np.eye(5)[4])
        with self.assertRaises(ValueError):
            orthogonal.sequence(np.ones(7))
        with self.assertRaises(ValueError):
            orthogonal.sequence(np.eye(5))

    def test_prompt(self):
        prompt = self.rng.normal(size=(19, 29)).astype(np.float32)
        original = prompt.copy()
        positions = [1, 5, 9, 13, 17]
        slots = make_space(self.refs, self.words, scale=1.).sequence(self.queries[0])
        replaced = insert(prompt, positions, slots)
        np.testing.assert_array_equal(replaced[positions], slots)
        np.testing.assert_array_equal(prompt, original)
        untouched = [i for i in range(len(prompt)) if i not in positions]
        np.testing.assert_array_equal(replaced[untouched], prompt[untouched])
        for bad in [positions[:-1], positions[::-1], [1, 5, 9, 13, 19], [-1, 5, 9, 13, 17],
                    [1, 1, 9, 13, 17], [1, 5, 9, 13, 17.0]]:
            with self.assertRaises(ValueError):
                insert(prompt, bad, slots)


if __name__ == '__main__':
    unittest.main()
