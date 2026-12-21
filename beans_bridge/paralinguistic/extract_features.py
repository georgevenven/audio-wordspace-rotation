"""Extract frozen HuBERT Base (all 12 transformer layers, mean + std pooling) for:
- Task 2A: Cross-word speaker matching (1,495 Speech Commands clips)
- Task 2B: Cross-speaker emotion matching (671 RAVDESS speech clips)
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "compass"))
import features as hubert

HERE = ROOT / "paralinguistic"
CACHE = HERE / "cache"


def normalize_clip(y, max_len=96000):
    """Trim leading/trailing silence and unit-std normalize (matching compass/features.py)."""
    y = y.astype(np.float32)
    y = y - y.mean()
    level = uniform_filter1d(y * y, 400)
    active = np.flatnonzero(level >= level.max() * 0.008)
    if len(active) > 0:
        y = y[max(0, active[0] - 640) : active[-1] + 640]
    if len(y) > max_len:
        start = (len(y) - max_len) // 2
        y = y[start : start + max_len]
    y = y / max(1e-7, float(y.std()))
    extra = (-len(y)) % 320
    return np.pad(y, (800 + extra // 2, 800 + extra - extra // 2))


@torch.inference_mode()
def extract_all_layers(model, npz_path, device="cuda", batch_size=16, bucket_step=3200):
    """Extract mean and std over time for all 12 HuBERT Base layers."""
    buckets = defaultdict(list)
    with np.load(npz_path) as f:
        for k in sorted(f.files):
            y = normalize_clip(f[k])
            b = ((len(y) + bucket_step - 1) // bucket_step) * bucket_step
            buckets[b].append((k, y))

    means = {}
    stds = {}
    total = sum(len(v) for v in buckets.values())
    done = 0
    for b_len, items in sorted(buckets.items()):
        for i in range(0, len(items), batch_size):
            batch = items[i : i + batch_size]
            keys = [k for k, _ in batch]
            lens = [len(y) for _, y in batch]
            max_l = max(lens)
            buf = np.zeros((len(batch), max_l), dtype=np.float32)
            for j, (_, y) in enumerate(batch):
                buf[j, : len(y)] = y
            inp = torch.as_tensor(buf, device=device)
            lengths = torch.as_tensor(lens, device=device, dtype=torch.int64)
            layers, out_lens = model.extract_features(inp, lengths=lengths, num_layers=12)
            # layers: list of 12 tensors of shape (B, T, 768)
            out_lens_np = out_lens.cpu().numpy()
            stacked = torch.stack(layers, dim=1).cpu().numpy()  # (B, 12, T, 768)
            for j, k in enumerate(keys):
                t = max(1, int(out_lens_np[j]))
                h = stacked[j, :, :t, :]  # (12, t, 768)
                means[k] = h.mean(axis=1).astype(np.float32)
                stds[k] = h.std(axis=1).astype(np.float32)
            done += len(batch)
            if done % 320 < batch_size or done == total:
                print(f"  {npz_path.name}: {done}/{total} on {device}", flush=True)

    keys_sorted = sorted(means)
    m_arr = np.stack([means[k] for k in keys_sorted])  # (N, 12, 768)
    s_arr = np.stack([stds[k] for k in keys_sorted])   # (N, 12, 768)
    assert np.isfinite(m_arr).all() and np.isfinite(s_arr).all()
    print(f"Extracted {npz_path.name}: {m_arr.shape} on {device}", flush=True)
    return keys_sorted, m_arr, s_arr


def main():
    use_cpu = "--cpu" in sys.argv or not torch.cuda.is_available()
    device = "cpu" if use_cpu else "cuda"
    torch.set_num_threads(12 if use_cpu else 2)
    assert hubert.hashfile(hubert.HUBERT) == hubert.MODEL_HASH
    model = hubert.wav2vec2_model(**hubert.HUBERT_BASE._params)
    model.load_state_dict(torch.load(hubert.HUBERT, map_location="cpu", weights_only=True), strict=True)
    model = model.eval().requires_grad_(False).to(device)

    spk_keys, spk_m, spk_s = extract_all_layers(model, CACHE / "speaker_clips.npz", device=device, batch_size=16)
    np.savez(
        HERE / "speaker_hubert.npz",
        keys=np.asarray(spk_keys),
        mean=spk_m,
        std=spk_s,
    )

    emo_keys, emo_m, emo_s = extract_all_layers(model, CACHE / "emotion_clips.npz", device=device, batch_size=8)
    np.savez(
        HERE / "emotion_hubert.npz",
        keys=np.asarray(emo_keys),
        mean=emo_m,
        std=emo_s,
    )
    print("Saved speaker_hubert.npz and emotion_hubert.npz successfully.")


if __name__ == "__main__":
    main()
