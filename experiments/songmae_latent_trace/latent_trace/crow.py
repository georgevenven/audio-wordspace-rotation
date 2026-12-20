"""Recover time-resolved blocks for the original crow test without changing it."""
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
CROW = ROOT.parent / "beans_crow"
sys.path.insert(0, str(CROW))
from prepare import MODEL, SongMAEBackend


def main():
    folder = ROOT / "crow_features"
    folder.mkdir(exist_ok=True)
    encoder = SongMAEBackend(model_source=MODEL, layers=(5,))
    for path in sorted((CROW / "cache").glob("*.wav")):
        y, sr = sf.read(path, dtype="float32")
        assert sr == 16000 and y.shape == (48000,)
        frames = encoder.embed_waveform(y, sr)[0]
        blocks = frames[:-1].reshape(60, 10, -1).mean(1)
        level = 10 * np.log10(np.mean(y.reshape(60, -1)**2, axis=1) + 1e-12)
        np.savez(folder / (path.stem + ".npz"), blocks=blocks, level=level,
                 whole=frames.mean(0))
    assert len(list(folder.glob("*.npz"))) == 200
    print("Restored 200 crow feature sequences")


if __name__ == "__main__":
    main()
