"""Rebuild the Z1 placement from scratch. No model load or internet access."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import json

import numpy as np
from song_frames import SongPlacement, inject

HERE = Path(__file__).resolve().parent
X = HERE / 'inputs.npz'


def directions(x):
    x = x.astype(float)
    return x/np.linalg.norm(x, axis=1, keepdims=True)


def nearest(slots, words):
    return (directions(slots) @ directions(words).T).argmax(1)


def complete_table(path, slots, expected):
    """Optional full 202k search. A table of recent native input weights is required."""
    import gguf
    file = gguf.GGUFReader(str(path))
    tensor = next(t for t in file.tensors if t.name=='token_embd.weight')
    if tensor.data.shape[0] != 202048:
        raise ValueError('Use the same 30B Q4_K checkpoint as in the study')
    winners = np.full(len(slots),-1)
    best = np.full(len(slots),-np.inf)
    normalized = directions(slots).astype('f')
    for begin in range(0,202048,2048):
        raw = gguf.dequantize(tensor.data[begin:begin+2048],tensor.tensor_type)
        scores = normalized @ directions(raw).astype('f').T
        token = scores.argmax(1)
        top = scores[np.arange(len(scores)),token]
        update = top > best
        best[update] = top[update]
        winners[update] = token[update]+begin
    print('Full-table nearest IDs reproduced', int(sum(winners==expected)), '/',len(slots))
    print('Mean nearest cosine',round(float(best.mean()),6))


def demo(model=None):
    record = json.loads((HERE/'record.json').read_text())
    with np.load(X,allow_pickle=False) as f:
        audio = f['frames']
        words = f['words']
        stored = f['control_rows']
        expected = f['nearest']
    placement = SongPlacement(audio,words,target_norm=record['target_norm'])
    np.testing.assert_array_equal(placement.anchors,record['anchors'])
    y = placement.transform(audio)
    random = placement.transform(audio,oriented=False)
    recovered = placement.inverse(y)
    np.testing.assert_allclose(recovered,audio,rtol=0,atol=2.e-6)
    np.testing.assert_allclose(y[record['witnesses']],stored,rtol=0,atol=2.e-5)
    raw = directions(audio.astype(float)-placement.map.origin)
    errors = []
    for arm in [y,random]:
        u = directions(arm)
        errors.append(float(np.max(abs(u@u.T - raw@raw.T))))
    assert max(errors)<1.e-6
    keys = nearest(y,words)
    ids = np.array(record['word_ids'])[keys]
    np.testing.assert_array_equal(ids,expected)
    text = [record['words'][int(j)] for j in keys]
    print('Continuous sequence',audio.shape,'to',y.shape)
    print('Largest inverse error',float(abs(recovered-audio).max()))
    print('Largest pairwise cosine error',max(errors))
    print('All 24-name choices agree with the recorded full vocabulary check.')
    print('First 24 nearest names', ' '.join(text[:24]))
    print('Exact slot bytes on this system',sha256(y.tobytes()).hexdigest()==record['slots'])
    if model is not None:
        complete_table(model,y,expected)


def checks():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(128,32))
    words = rng.normal(size=(12,128))
    obj = SongPlacement(x, words, target_norm=4.)
    y = obj.transform(x)
    p = rng.permutation(len(x))
    np.testing.assert_allclose(obj.transform(x[p]), y[p], atol=2.e-6)
    np.testing.assert_allclose(obj.transform(x[:40]), y[:40], atol=2.e-6)
    np.testing.assert_allclose(obj.transform(x.mean(0)[None]),y.astype(float).mean(0)[None],atol=2.e-6)
    for a in (False, True):
        v = obj.transform(x, oriented=a)
        np.testing.assert_allclose(obj.inverse(v, oriented=a), x, atol=1.e-6)
    prompt = rng.normal(size=(len(y)+2,128)).astype('f')
    tokens = np.array([22]+[49]*len(y)+[0])
    filled = inject(prompt,tokens,49,y)
    np.testing.assert_array_equal(filled[1:-1],y)
    np.testing.assert_array_equal(filled[[0,-1]],prompt[[0,-1]])
    for invalid in (tokens[:-1], np.roll(tokens,3), np.zeros_like(tokens)):
        try:
            inject(prompt,invalid,49,y)
        except ValueError:
            continue
        raise RuntimeError('Failed to reject invalid prompt')
    for bad in (np.full_like(x,5.), np.full_like(x,np.nan)):
        try:
            SongPlacement(bad, words, target_norm=4.)
        except ValueError:
            continue
        raise RuntimeError('Failed to reject invalid frames')
    print('Tests passed for time order, reuse, inversion, injection and invalid inputs.')


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--gguf',type=Path,help='Optional local Muse Glimmer Q4_K weights')
    options=parser.parse_args()
    checks()
    demo(options.gguf)
