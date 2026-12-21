"""Extract frozen HuBERT Base (layer 9, whole + two 60% halves) features for spoken digits.
Uses the EXACT compass/features.py recipe. Zero real human speech is used to compute prototypes.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "compass"))
from common import jread, save
import features as hubert

HERE = ROOT / "spoken_digits"
CACHE = HERE / "cache"
DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def main():
    use_cpu = "--cpu" in sys.argv or not torch.cuda.is_available()
    device = "cpu" if use_cpu else "cuda"
    torch.set_num_threads(12 if use_cpu else 2)
    hubert.STORE = CACHE
    assert hubert.hashfile(hubert.HUBERT) == hubert.MODEL_HASH
    model = hubert.wav2vec2_model(**hubert.HUBERT_BASE._params)
    model.load_state_dict(torch.load(hubert.HUBERT, map_location="cpu", weights_only=True), strict=True)
    model = model.eval().requires_grad_(False).to(device)

    @torch.inference_mode()
    def extract_name(name):
        by_length = hubert.defaultdict(list)
        with np.load(CACHE / (name + ".npz")) as f:
            for k in sorted(f.files):
                y = hubert.normalize(f[k])
                by_length[len(y)].append((k, y))
        bank = {}
        done = 0
        total = sum(len(v) for v in by_length.values())
        for n, items in sorted(by_length.items()):
            for i in range(0, len(items), 16):
                keys, batch = zip(*items[i : i + 16])
                inp = torch.as_tensor(np.stack(batch), device=device)
                v = model.extract_features(inp, num_layers=9)[0][-1]
                codes = hubert.pool(v.cpu().numpy())
                assert codes.shape == (len(keys), 2304)
                for k, z in zip(keys, codes, strict=True):
                    bank[k] = z
                done += len(keys)
        print(f"{name} encoded {len(bank)} waveforms on {device}", flush=True)
        return bank

    synth_feats = extract_name("synthetic")
    synth_meta = jread(HERE / "synthetic_meta.json")
    prototypes = hubert.unit(
        np.stack(
            [
                np.mean([synth_feats[k] for k in sorted(synth_feats) if synth_meta[k]["word"] == w], axis=0)
                for w in DIGITS
            ]
        )
    )

    human_feats = extract_name("human")
    human_keys = sorted(human_feats)
    signals = np.stack([human_feats[k] for k in human_keys])

    assert prototypes.shape == (10, 2304), prototypes.shape
    assert signals.shape == (len(human_keys), 2304), signals.shape
    assert np.isfinite(prototypes).all() and np.isfinite(signals).all()

    np.savez(
        HERE / "acoustics.npz",
        prototypes=prototypes.astype(np.float32),
        signals=signals.astype(np.float32),
        keys=np.asarray(human_keys),
    )

    # Quick diagnostic: synthetic-only nearest prototype accuracy on the 500 single-slot human clips
    single_plan = jread(HERE / "single_plan.json")
    idx_map = {k: i for i, k in enumerate(human_keys)}
    proto_c = hubert.unit(prototypes - prototypes.mean(0))
    sig_c = hubert.unit(signals - prototypes.mean(0))
    cos_all = sig_c @ proto_c.T
    single_correct = sum(
        int(np.argmax(cos_all[idx_map[item["key"]]])) == item["digit"] for item in single_plan
    )
    print(
        f"Saved spoken_digits/acoustics.npz | prototypes {prototypes.shape} | signals {signals.shape} | "
        f"10-way nearest synthetic prototype acc on 500 single clips: {single_correct}/500 ({100*single_correct/500:.2f}%)"
    )


if __name__ == "__main__":
    main()
