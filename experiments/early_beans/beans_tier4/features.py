"""Frozen SongMAE and log-mel representations for the same capped audio."""
import json
import os
from pathlib import Path
import sys

import librosa
import numpy as np
import soundfile as sf

os.environ["HF_HUB_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "beans_crow"))
from prepare import MODEL, REV, SongMAEBackend


def pool(y, frames):
    # Whole clip plus nonoverlapping 50 ms means. Keep a final partial
    # block if at least half full, and always keep at least one block.
    count = max(1, (len(y) + 800) // 1600)
    samples = y[:count * 1600]
    values = frames[:min(10 * count, (len(samples) + 159) // 160)]
    samples_per_block = np.diff(np.r_[np.arange(0, len(samples), 1600), len(samples)])
    frames_per_block = np.diff(np.r_[np.arange(0, len(values), 10), len(values)])
    energy = np.add.reduceat(samples ** 2, np.arange(0, len(samples), 1600)) / samples_per_block
    level = 10 * np.log10(energy + 1e-12)
    blocks = np.add.reduceat(values, np.arange(0, len(values), 10), axis=0) / frames_per_block[:, None]
    assert len(level) == len(blocks) == count
    return frames.mean(0), blocks.astype(np.float32), level


def extract(model, path):
    with sf.SoundFile(path) as f:
        assert f.channels == 1
        y = f.read(10 * f.samplerate, dtype="float32")
        sr = f.samplerate
    if sr != 32000:
        y = librosa.resample(y, orig_sr=sr, target_sr=32000)
    assert 0 < len(y) <= 320000
    mel = librosa.feature.melspectrogram(y=y, sr=32000, n_fft=1024, hop_length=160,
                                        n_mels=128, fmin=20, fmax=16000, power=2.0)
    spec = librosa.power_to_db(mel, ref=np.max, top_db=None).astype(np.float32)
    # Avoid a one-frame final context at an exact 5 or 10 second boundary.
    if spec.shape[1] in (1001, 2001):
        spec = spec[:, :-1]
    frames = np.concatenate([model.embed_spectrogram(spec[:, i:i+1000])[0]
                             for i in range(0, spec.shape[1], 1000)])
    assert frames.shape == (spec.shape[1], 1536)
    whole, blocks, level = pool(y, frames)
    raw, bands, _ = pool(y, spec.T - spec.T.mean(1, keepdims=True))
    assert np.isfinite(frames).all() and np.isfinite(level).all()
    return dict(whole=whole, blocks=blocks, level=level, raw=raw, bands=bands,
                duration=len(y)/32000)


def main():
    trials = json.loads((ROOT / "trials.json").read_text())
    ref = Path.home() / ".cache/huggingface/hub/models--georgeven--songmae-base-32x1/refs/main"
    assert ref.read_text().strip() == REV
    model = SongMAEBackend(model_source=MODEL, layers=(5,))
    assert (model.config.audio_sr, model.config.audio_hop_size, model.frames) == (32000, 160, 1000)
    dest = ROOT / "features"
    dest.mkdir(exist_ok=True)
    for name, task in trials.items():
        clips = sorted({Path(p).name for paths in task.values() for p in paths})
        for i, filename in enumerate(clips, 1):
            out = dest / (Path(filename).stem + ".npz")
            if not out.exists():
                np.savez(out, **extract(model, ROOT / "cache" / filename))
            if i % 100 == 0 or i == len(clips):
                print(name, i, "of", len(clips), flush=True)


if __name__ == "__main__":
    main()
