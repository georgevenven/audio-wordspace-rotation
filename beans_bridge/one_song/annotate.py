"""Run the local training-free five-second Glimmer experiment on one recording."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np

from common import ROOT, H, MODEL_REV, jread, save
sys.path[:0] = [str(ROOT / p) for p in ('new_songs', 'song_thirds', 'song_internal')]
from decisions import group_decision
from extract import COMPLETE, F as PILOT, FRAME, SOURCE, backend
from ask_song import prompt, LIMIT, Stream, Vocabulary, gguf, MODEL, dryrun
from evaluation import interpret
from listen import interval_prompt, LIMIT as GROUP_LIMIT
from rotation import WORDS, make
from parse_states import detect
from questions import positions
from ask import question as sequence_question
from events import profile, pool
from songmae_lab.spectra import load_spec, wav_to_logmel

KINDS = ('bare', 'clock', 'random', 'group', 'thirds')


def options():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--input', type=Path, help='Audio file or raw SongMAE dB mel .npy')
    source.add_argument('--example', choices=COMPLETE, help='Stored five-second development input')
    p.add_argument('--start-ms', type=int, default=0, help='Nonnegative multiple of 5')
    p.add_argument('--mode', choices=('live', 'replay', 'prepare'), default='live',
                   help='Generate on GPU, read verified saved replies, or check inputs only')
    p.add_argument('--views', nargs='+', choices=KINDS, default=['bare', 'clock', 'group'])
    p.add_argument('--out', required=True, type=Path, help='New directory for the report and time labels')
    a = p.parse_args()
    if a.start_ms < 0 or a.start_ms % 5 or (a.example and a.start_ms):
        p.error('Choose a start on the 5 ms grid. Examples start at 0.')
    if a.input and not a.input.is_file():
        p.error('Audio or spectrogram file is missing.')
    if a.mode == 'replay' and not a.example:
        p.error('Replay requires --example.')
    if len(set(a.views)) != len(a.views):
        p.error('Each view may be requested only once.')
    if a.out.exists():
        p.error('Choose a new --out directory. An existing path will never be overwritten.')
    return a


def read_spec(path, start_ms, config):
    if path.suffix.lower() != '.npy':
        import soundfile as sf
        info = sf.info(path)
        if info.frames * 1000 < (start_ms + 5_000) * info.samplerate:
            raise ValueError('The selected window needs five full seconds of audio.')
        return wav_to_logmel(path, config)
    arr = np.load(path, mmap_mode='r', allow_pickle=False)
    if arr.ndim != 2:
        raise ValueError('Expected a two-dimensional mel array.')
    if arr.shape[1] == 128:
        if arr.dtype != np.int8 and not np.issubdtype(arr.dtype, np.floating):
            raise ValueError('Use floating point dB values or SongMAE int8 plus .txt.')
        return load_spec(path)
    if arr.shape[0] == 128 and np.issubdtype(arr.dtype, np.floating):
        return np.asarray(arr, dtype=np.float32)
    raise ValueError('Expected 128 mel bins and unnormalized dB values.')


def load(a):
    if a.example:
        spec = np.load(SOURCE / 'cache' / (a.example+'.npy'), allow_pickle=False)
        with np.load(FRAME, allow_pickle=False) as store:
            frames = store[a.example]
        if H(frames.tobytes()) != jread(PILOT/'source.json')['clips'][a.example]['frame_sha']:
            raise ValueError('Example frame digest differs from the study.')
    else:
        encoder = backend()
        if encoder.config.audio_sr != encoder.config.audio_hop_size * 200:
            raise ValueError('This model does not have 5 ms frames.')
        array = read_spec(a.input, a.start_ms, encoder.config)
        start = a.start_ms // 5
        spec = np.ascontiguousarray(array[:, start:start+1000], dtype='f')
        if (spec.shape != (128, 1000) or not np.isfinite(spec).all()
                or np.max(np.ptp(spec, axis=1)) < 1.e-6):
            raise ValueError('Need a finite, nonconstant five-second window. No padding is applied.')
        frames = encoder.embed_spectrogram(spec, layers=(5,))[0]
        import torch
        torch.set_num_threads(1)
    if frames.shape != (1000, 1536) or not np.isfinite(frames).all():
        raise ValueError('Unexpected encoder output.')
    return spec, np.ascontiguousarray(frames)


def requests(views, slots, times, key):
    for view in views:
        if view in ('bare', 'clock', 'random'):
            signal = slots['random' if view == 'random' else 'full']
            yield view, prompt(view == 'bare'), signal, None
            continue
        if not times:
            yield view, None, None, []
            continue
        n = len(times)
        order = positions(key, n, 'primary').tolist()
        x = slots['full']
        if view == 'group':
            pieces = [x[a//5:b//5].astype(float).mean(0) for a,b in times]
            text = interval_prompt([1]*n, False)
            if key not in COMPLETE:
                text = text.replace('numbered from 1 in time order', 'numbered from 1 in random order')
            z = np.asarray(pieces, dtype='f')[order]
        else:
            text = sequence_question(n, False)
            z = (pool(times, 3) @ x).reshape(n, 3, -1).astype('f')[order].reshape(3*n, -1)
        yield view, text, z, order


def prepare(a, spec, frames):
    key = a.example or H(spec.tobytes())
    times = detect(spec) if {'group','thirds'} & set(a.views) else []
    data = gguf.GGUFReader(str(ROOT/'models'/MODEL))
    tensor = next(t for t in data.tensors if t.name == 'token_embd.weight')

    @lru_cache(None)
    def word(i):
        return gguf.dequantize(tensor.data[i:i+1], tensor.tensor_type)[0]

    prepared = {}
    with Vocabulary() as vocab:
        tokens = [vocab.token(' '+s) for s in WORDS]
        words = np.stack([word(int(i)) for i in tokens])
        slots, geometry = make(frames, words)
        for view, text, z, order in requests(a.views, slots, times, key):
            if text is None:
                prepared[view] = None
                continue
            ids = vocab.toks(text)
            keep = np.flatnonzero(ids == vocab.token(' @'))
            if len(keep) != len(z) or (view == 'bare' and not np.all(np.diff(keep) == 1)):
                raise ValueError(f'Tokenization mismatch in {view}.')
            limit = GROUP_LIMIT if order is not None else LIMIT
            if len(ids)+limit > 4096:
                raise ValueError(f'{view} exceeds the tested context size. No samples were dropped.')
            x = np.stack([word(int(i)) for i in ids])
            x[keep] = z
            if a.example and geometry['mapper'] != jread(PILOT/'rotations.json')[a.example]['mapper']:
                raise ValueError('The example rotation could not be reproduced.')
            prepared[view] = (x, limit, dict(view=view, sha=H(x.tobytes()), slots=len(z),
                                             order=order, token_positions=keep.tolist(), prompt=text))
    return geometry, times, prepared


def replay(clip, view, sha):
    folder, name, arm = {
        'bare': (PILOT, 'outputs', 'bare'), 'clock': (PILOT, 'outputs', 'full'),
        'random': (PILOT, 'outputs', 'random'),
        'group': (ROOT/'song_groups', 'outputs', 'swapped'),
        'thirds': (ROOT/'song_thirds', 'turns', 'ordered'),
    }[view]
    path = folder / (name+'.jsonl')
    if not (folder / (name+'.sha256')).is_file():
        raise ValueError(f'No sealed reply is available for {view} yet.')
    from common import check
    check(folder / (name+'.sha256'))
    with path.open() as handle:
        row, = [r for r in map(json.loads, handle) if r['clip']==clip and r['arm']==arm]
    if row['sha'] != sha:
        raise ValueError(f'{view} input bytes differ from saved response.')
    return row


def analyze(view, reply, times, order):
    if order is None:
        units, motif, bad = interpret(reply['answer'])
        return dict(units=units, motif=motif, bad=bad, ended=reply['ended'])
    return group_decision(reply, times, order)


def audacity(path, units, start):
    with path.open('x') as out:
        for a,b,code in units:
            print(f'{(start+a)/1000:.3f}\t{(start+b)/1000:.3f}\t{code}', file=out)


def main(a):
    from contextlib import nullcontext
    from threadpoolctl import threadpool_limits
    spec, frames = load(a)
    with threadpool_limits(limits=1, user_api='blas'):
        geometry, times, prepared = prepare(a, spec, frames)
    record = dict(mode=a.mode, source=a.example or a.input.name, window_start_ms=a.start_ms,
                  encoder=MODEL_REV, layer=6, generator=MODEL, frame_ms=5, words=WORDS,
                  spec_sha=H(spec.tobytes()), frame_sha=H(frames.tobytes()), geometry=geometry,
                  energy_ms=times, views={})
    a.out.mkdir(parents=True, exist_ok=False)
    if times:
        units = profile(frames.astype(float), times, 3)
        record['acoustic_ward'] = units
        audacity(a.out/'acoustic-ward.txt', units, a.start_ms)
    with (Stream() if a.mode=='live' else nullcontext()) as g:
        if g and dryrun(g) != jread(PILOT/'decoder-test.json'):
            raise ValueError('Decoder consistency check failed.')
        for view, item in prepared.items():
            if item is None:
                record['views'][view] = dict(skipped='No intervals passed the energy detector.')
                continue
            x, limit, details = item
            record['views'][view] = details
            if a.mode == 'prepare':
                print(view, details['slots'], 'audio positions', details['sha'])
                continue
            reply = g.decode(x, limit) if g else replay(a.example, view, details['sha'])
            if reply['sha'] != details['sha']:
                raise ValueError('Input changed between preparation and generation.')
            analysis = analyze(view, reply, times, details['order'])
            details.update(reply=reply, parsed=analysis)
            audacity(a.out/(view+'.txt'), analysis['units'], a.start_ms)
            print(view, len(analysis['units']), 'accepted rows,', len(analysis['bad']),
                  'format issues, stopped', reply['ended'])
            save(a.out/'experiment.json', record)
    save(a.out/'experiment.json', record)
    print(a.out/'experiment.json')


if __name__ == '__main__':
    args = options()
    try:
        main(args)
    except (OSError, ValueError) as problem:
        raise SystemExit(str(problem))
