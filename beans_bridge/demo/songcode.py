"""Make five input vectors from audio with frozen SongMAE, without the decoder."""

from pathlib import Path
import gc

import numpy as np


def encode(paths):
    import torch
    from song import embed, load, setup, spec

    if len(paths) != 5 or not all(Path(p).is_file() for p in paths):
        raise ValueError('Supply five local audio files in A, B, C, D, query order.')
    network = setup()
    codes = []
    for path in paths:
        y, sr = load(path, cap=10)
        if not len(y) or not np.isfinite(y).all() or not np.any(y):
            raise ValueError('Need non-silent, finite input from ' + str(path))
        mel = spec(y, sr)
        if mel.shape[1] % 1000 == 1 and mel.shape[1] > 1:
            mel = mel[:, :-1]
        chunks = []
        for start in range(0, mel.shape[1], 1000):
            z = embed(network, mel[None, :, start:start+1000], decoder=False)[0]
            chunks.append(z.reshape(len(z), -1).astype('f2'))
        features = np.concatenate(chunks).astype('f')
        # 25 ms block averages and then a single vector. Preserve the experiment's FP16 cache rounding.
        ix = np.arange(0, len(features), 5)
        width = np.diff(np.append(ix, len(features)))
        blocks = np.add.reduceat(features, ix, axis=0) / width[:, None]
        codes.append(blocks.astype('f2').astype('f').mean(0))
    del network
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.stack(codes)

