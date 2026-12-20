"""Small offline checks. Testing with --live also reproduces frozen logits on the original GPU."""

import unittest
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from raw_lookup import *


class Lookup(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(19).normal(size=(5, 205)).astype(np.float32)

    def test_geometry(self):
        a = prepare(self.x, 'centered')
        b = prepare(self.x, 'span')
        np.testing.assert_array_equal(a[:4], b[:4])
        self.assertAlmostEqual(np.linalg.norm(b[-1]), 1., places=6)
        np.testing.assert_array_equal((a[:4] @ a[-1]).argsort(), (b[:4] @ b[-1]).argsort())
        for v in [a, b]:
            words = slots(v, 100) / (BASE_NORM * CONFIG['gain'])
            self.assertEqual(words.shape, (5, DIM))
            np.testing.assert_allclose(words @ words.T, v @ v.T, atol=1.e-6)

    def test_rotation(self):
        permutation = [1, 2, 3, 0, 4]
        for m in MODES:
            a = prepare(self.x, m)
            b = prepare(self.x[permutation], m)
            np.testing.assert_allclose(a[permutation], b, atol=1.e-6)

    def test_failure_modes(self):
        for x in [self.x.T, self.x[:, :0], np.zeros((5, 18)), np.ones((5, DIM+1)),
                  np.full((5, 111), np.nan), np.array([['U']] * 5)]:
            with self.assertRaises(ValueError):
                prepare(x, 'independent')
        with self.assertRaises(ValueError):
            prepare(np.eye(5, 5, dtype=np.float32), 'span')

    def test_export(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'clip.npy'
            dest = Path(directory) / 'slots.npz'
            np.save(source, self.x)
            p = parser().parse_args(['--vectors', str(source), '--save-slots', str(dest)])
            result = run(p)
            self.assertEqual(result['source'], 'geometry only')
            with np.load(dest) as d:
                self.assertEqual(set(d.files), set(MODES))
                for k in d.files:
                    self.assertEqual(d[k].shape, (1, 5, DIM))
                    self.assertNotIn('answer', result[k])
            with self.assertRaises(FileExistsError):
                run(p)

    @unittest.skipUnless((HERE / 'examples.json').exists(), 'Example files have not been packaged.')
    def test_demo(self):
        for group in ['crow', 'otter', 'unseen', 'zebra']:
            p = parser().parse_args(['--example', group, '--passes', '3'])
            result = run(p)
            self.assertEqual(result['source'], 'replayed')
            for mode in MODES:
                self.assertAlmostEqual(sum(result[mode]['conditional_probabilities'].values()), 1.)
                self.assertEqual(len(set(result[mode]['full_input_sha256'])), 3)


def verify_live():
    from carrier import Reader
    with Reader() as model:
        for group in ['crow', 'otter', 'unseen', 'zebra']:
            raw, demo = load_inputs(parser().parse_args(['--example', group]))
            for mode in MODES:
                signal = prepare(raw, mode)
                frozen = replay(signal, demo, mode, SEEDS)
                actual = execute(signal, model, SEEDS)
                for seed, expected, computed in zip(SEEDS, frozen, actual, strict=True):
                    for key in ['input_sha', 'vector_sha', 'signal_sha', 'top']:
                        assert expected[key] == computed[key], (group, mode, seed, key)
                    np.testing.assert_allclose(computed['logits'], expected['logits'], rtol=0., atol=1.e-5)
            print('Verified all nine complete input tensors and selected logits for', group)


if __name__ == '__main__':
    if sys.argv[1:] == ['--live']:
        verify_live()
    else:
        unittest.main()

