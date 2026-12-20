"""Four reference vectors and a query, bound to A–D inside frozen Glimmer."""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.fft import dct

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'bridge'), str(ROOT / 'induction'), str(HERE)]

from span.geometry import change

DIM = 6656
# Empirical median over the public GGUF's native words, using seed 35188.
BASE_NORM = 5.131447792053223
CONFIG = dict(style='copy', repeats=1, gain=5., space='isometry')
SEEDS = (100, 101, 102)
MODES = ('independent', 'centered', 'span')
LETTERS = 'ABCD'


def unit(rows):
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if np.any(norms < 1.e-8) or not np.isfinite(norms).all():
        raise ValueError('All five inputs must retain a measurable, finite direction.')
    return rows / norms


def prepare(raw, mode):
    """Rows 0–3 are reference recordings. Row 4 is the query."""
    if raw.ndim != 2 or raw.shape[0] != 5 or not (1 <= raw.shape[1] <= DIM):
        raise ValueError('Use a floating-point array of shape (5, d), with 1 <= d <= 6656.')
    if raw.dtype.kind != 'f' or not np.isfinite(raw).all():
        raise ValueError('Expected finite floating-point values.')
    x = np.ascontiguousarray(raw, dtype=np.float32)
    # Preserve the bit pattern of inputs normalized by the original experiment.
    if np.any(abs(np.linalg.norm(x, axis=1) - 1) > 2.e-7):
        x = unit(x)
    if mode == 'independent':
        return x
    centered = unit(x - x[:4].mean(0))
    if mode == 'centered':
        return centered
    if mode != 'span':
        raise ValueError(mode)
    projected = change(centered, 'span')
    if np.linalg.norm(projected[-1]) < 0.999:
        raise ValueError('The query is perpendicular to all reference directions.')
    return projected


def slots(signal, seed):
    """Form the five replacement vectors. No tokenization or language model required."""
    d = signal.shape[1]
    rng = np.random.default_rng(8731355 + 10 * seed)
    perm = rng.permutation(DIM)
    signs = rng.choice(np.array([-1., 1.], np.float32), DIM)
    padded = np.zeros((5, DIM), np.float32)
    padded[:, perm[:d]] = signal * signs[:d]
    return dct(padded, norm='ortho', axis=-1) * (BASE_NORM * CONFIG['gain'])


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def decode(results):
    logits = np.array([r['logits'] for r in results], np.float64)
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p = (p / p.sum(axis=1, keepdims=True)).mean(0)
    return dict(answer=LETTERS[int(p.argmax())], conditional_probabilities=dict(zip(LETTERS, p.tolist())),
                votes=[r['top'] for r in results], full_input_sha256=[r['vector_sha'] for r in results])


def execute(signal, model, seeds):
    if not np.isclose(model.natural, BASE_NORM, atol=1.e-6, rtol=0):
        raise RuntimeError('Expected Glimmer 1.5 30B Q4_K native word norms.')
    # The model only sees its constant lookup prompt and the five injected vectors.
    return [model.call(signal, CONFIG, seed) for seed in seeds]


def replay(signal, demo, mode, seeds):
    records = [demo['reads'][mode][str(seed)] for seed in seeds]
    for record, seed in zip(records, seeds, strict=True):
        if digest(signal) != record['signal_sha'] or digest(slots(signal, seed)) != record['slot_sha']:
            raise ValueError('Stored prediction does not correspond to these input vectors.')
    return records


def load_inputs(args):
    if args.audio:
        from songcode import encode
        return encode(args.audio), None
    if args.vectors:
        return np.load(args.vectors, allow_pickle=False), None
    with np.load(HERE / 'examples.npz', allow_pickle=False) as f:
        x = f[args.example]
    demo = json.loads((HERE / 'examples.json').read_text())[args.example]
    return x, demo


def run(args):
    with contextlib.redirect_stdout(sys.stderr):
        raw, demo = load_inputs(args)
    modes = MODES if args.mode == 'all' else (args.mode,)
    inputs = {m: prepare(raw, m) for m in modes}
    seeds = SEEDS[:args.passes]
    reads = {}
    if args.live:
        from carrier import Reader
        with contextlib.redirect_stdout(sys.stderr), Reader() as model:
            for mode, v in inputs.items():
                reads[mode] = execute(v, model, seeds)
    elif demo:
        for mode, v in inputs.items():
            reads[mode] = replay(v, demo, mode, seeds)
    if args.save_slots:
        # The archive consists of replacement tensors, with no text or target labels.
        with args.save_slots.open('xb') as stream:
            np.savez(stream, **{m: np.stack([slots(v, s) for s in seeds]) for m, v in inputs.items()})
    output = {'source': 'live' if args.live else 'replayed' if demo else 'geometry only',
              'encoder_width': raw.shape[1], 'projection_seeds': list(seeds)}
    if demo:
        output['example_id'] = demo['id']
    for mode, v in inputs.items():
        info = dict(signal_sha256=digest(v))
        if mode in reads:
            info.update(decode(reads[mode]))
        # This arithmetic control is computed separately AFTER model inference.
        info['cosine_control'] = LETTERS[int((v[:4] @ v[-1]).argmax())]
        output[mode] = info
    return output


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--example', choices=['crow', 'otter', 'unseen', 'zebra'], default='crow')
    source.add_argument('--vectors', type=Path, help='Float .npy with five rows in A, B, C, D, query order')
    source.add_argument('--audio', nargs=5, type=Path, metavar=('A', 'B', 'C', 'D', 'QUERY'),
                        help='Local audio files to encode with the last SongMAE layer')
    p.add_argument('--mode', choices=(*MODES, 'all'), default='all')
    p.add_argument('--live', action='store_true', help='Evaluate the local Glimmer checkpoint')
    p.add_argument('--passes', type=int, choices=[1, 3], default=1)
    p.add_argument('--save-slots', type=Path, help='New NPZ file for five word-size vectors per pass')
    return p


if __name__ == '__main__':
    print(json.dumps(run(parser().parse_args()), indent=2, allow_nan=False))

