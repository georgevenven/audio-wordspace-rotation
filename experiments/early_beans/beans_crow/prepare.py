"""Compute blind, per-question similarities. Never reads the answer key."""
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf

os.environ["HF_HUB_OFFLINE"] = "1"
from songmae_lab.model import SongMAEBackend

ROOT = Path(__file__).resolve().parent
MODEL = "georgeven/songmae-base-32x1"
REV = "d47970abb03ad01c575bd98ed21932283d00eaa0"


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def pool(y, frames):
    assert len(frames) == 601
    # Use the 600 frames inside the clip for exact 50 ms blocks.
    blocks = frames[:-1].reshape(60, 10, -1).mean(1)
    level = 10 * np.log10(np.mean(y.reshape(60, -1) ** 2, axis=1) + 1e-12)
    cutoff = max(level.max() - 18, (np.percentile(level, 20) + level.max()) / 2)
    loud = blocks[level >= cutoff]
    return unit(frames.mean(0)), unit(loud.mean(0)), unit(loud)


def embed(encoder, path):
    y, sr = sf.read(ROOT / "cache" / Path(path).name, dtype="float32")
    assert sr == 16000 and y.shape == (48000,)
    frames = encoder.embed_waveform(y, sr)[0]
    assert frames.shape == (601, 1536)
    return pool(y, frames)


def compare(q, ref):
    local = q[2] @ ref[2].T
    matched = (local.max(0).mean() + local.max(1).mean()) / 2
    return [q[0] @ ref[0], q[1] @ ref[1], matched]


def main():
    trials = json.loads((ROOT / "trials.json").read_text())
    clips = sorted({p for row in trials.values() for p in row})
    ref = Path.home() / ".cache/huggingface/hub/models--georgeven--songmae-base-32x1/refs/main"
    assert ref.read_text().strip() == REV
    encoder = SongMAEBackend(model_source=MODEL, layers=(5,))
    features = {path: embed(encoder, path) for path in clips}
    scores = np.array([[compare(features[q], features[p]) for p in refs]
                       for *refs, q in trials.values()])
    assert scores.shape == (200, 4, 3) and np.isfinite(scores).all()
    # Route every disagreement or tie at the precision shown to the models.
    shown = np.rint(scores * 1000).astype(int)
    best = shown.max(axis=1, keepdims=True)
    route = (shown == best).any(axis=2).sum(axis=1) > 1
    np.savez(ROOT / "blind.npz", ids=list(trials), scores=scores, shown=shown, route=route)
    lines = []
    for i, trial in enumerate(shown[route], 1):
        options = [" ".join(map(str, option)) for option in trial]
        lines.append(f"{i:02d} " + " | ".join(options))
    (ROOT / "batch.txt").write_text("\n".join(lines) + "\n")
    print(f"{len(clips)} clips, {sum(~route)} unanimous, {sum(route)} routed")


if __name__ == "__main__":
    main()
