"""Quick 2-clip AudioLDM2 (with AudioLDM-s-full-v2 fallback) + Dasheng/SongMAE smoke test."""
import os
import sys
import time
import traceback
from pathlib import Path

BASE_DIR = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT_DIR = BASE_DIR / "beans_bridge" / "tta_alignment"
HF_CACHE = OUT_DIR / "_hf_cache"
os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, str(OUT_DIR / "_pkgs"))
sys.path.insert(1, str(BASE_DIR / "extra_pkgs"))
sys.path.insert(2, "/home/george-vengrovski/Documents/projects/songmae-song-lab")

import librosa
import numpy as np
import soundfile as sf
import torch


def try_audioldm2():
    from diffusers import AudioLDM2Pipeline
    t0 = time.time()
    pipe = AudioLDM2Pipeline.from_pretrained(
        "cvssp/audioldm2",
        torch_dtype=torch.float16,
    ).to("cuda")
    t1 = time.time()
    gen = torch.Generator("cuda").manual_seed(0)
    out = pipe(
        ["clear audio recording of dog", "sound of rooster"],
        num_inference_steps=30,
        audio_length_in_s=5.0,
        generator=gen,
    )
    audios = out.audios
    t2 = time.time()
    print(f"AudioLDM2 OK! load={t1-t0:.1f}s gen(2 clips)={t2-t1:.1f}s shapes={[a.shape for a in audios]} max_abs={[float(np.max(np.abs(a))) for a in audios]}")
    return "cvssp/audioldm2", audios


def try_audioldm1():
    from diffusers import AudioLDMPipeline
    t0 = time.time()
    pipe = AudioLDMPipeline.from_pretrained(
        "cvssp/audioldm-s-full-v2",
        torch_dtype=torch.float16,
    ).to("cuda")
    t1 = time.time()
    gen = torch.Generator("cuda").manual_seed(0)
    out = pipe(
        ["clear audio recording of dog", "sound of rooster"],
        num_inference_steps=30,
        audio_length_in_s=5.0,
        generator=gen,
    )
    audios = out.audios
    t2 = time.time()
    print(f"AudioLDM1 OK! load={t1-t0:.1f}s gen(2 clips)={t2-t1:.1f}s shapes={[a.shape for a in audios]} max_abs={[float(np.max(np.abs(a))) for a in audios]}")
    return "cvssp/audioldm-s-full-v2", audios


def main():
    model_id, audios = None, None
    try:
        model_id, audios = try_audioldm2()
    except Exception:
        print("AudioLDM2 failed with traceback:")
        traceback.print_exc()
        torch.cuda.empty_cache()
        print("\nFalling back to cvssp/audioldm-s-full-v2 ...")
        model_id, audios = try_audioldm1()

    # Encode with Dasheng (exact same pipeline as esc_embed.py!)
    import dasheng
    dash = dasheng.dasheng_base().eval().cuda()
    STEPS = 50
    vecs = []
    with torch.no_grad():
        for a in audios:
            y16 = np.asarray(a, dtype=np.float32)
            y16 = np.pad(y16, (0, max(0, 5 * 16000 - len(y16))))[: 5 * 16000]
            t = torch.from_numpy(y16).float().cuda()[None]
            d = dash(t)[0].float().cpu().numpy()
            step = np.minimum((np.arange(len(d)) * 0.04 / 0.1).astype(int), STEPS - 1)
            binned = np.stack([d[step == s].mean(0) for s in range(STEPS)]).astype(np.float16)
            v = binned.astype(np.float64).mean(axis=0)
            v /= np.linalg.norm(v) + 1e-12
            vecs.append(v)

    # Compare cosine similarity against real ESC-50 dog (0) and rooster (1) centroids
    z = np.load(BASE_DIR / "esc" / "feats.npz", allow_pickle=True)
    X = z["dasheng"].astype(np.float64).mean(axis=1)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    y = z["target"]
    classes = [str(c) for c in z["classes"]]
    cents = np.stack([X[y == c].mean(0) for c in range(50)])
    cents /= np.linalg.norm(cents, axis=1, keepdims=True) + 1e-12
    for name, v in zip(["dog", "rooster"], vecs):
        sims = cents @ v
        top5 = np.argsort(-sims)[:5]
        print(f"Smoke '{name}' top-5 real ESC-50 centroids:", [(classes[i], round(float(sims[i]), 3)) for i in top5])
    print("SMOKE_OK", model_id)


if __name__ == "__main__":
    main()
