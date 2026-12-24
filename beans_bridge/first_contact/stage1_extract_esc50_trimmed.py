"""Stage 1 Prep (ESC-50 Trimmed 0.1 s Dasheng Steps — ONLY run AFTER PROTOCOL.md is pushed!):
Loads raw ESC-50 WAVs in exact esc/feats.npz order, trims exact digital silence at start and end
(|y| > 1e-4), runs frozen Dasheng on the trimmed 16 kHz waveform, averages frames to 0.1 s steps,
and computes per-step RMS dB relative to the clip peak step.
Saves esc50_trimmed_dasheng_steps.npz (NOT committed to git).
"""
import gc
import sys
import time
from pathlib import Path

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT = BASE / "beans_bridge" / "first_contact"
ESC_AUDIO = Path("/home/george-vengrovski/Documents/data/zero_shot_tasks/esc50/ESC-50-master/audio")
sys.path.insert(0, str(OUT))
sys.path.insert(1, str(BASE / "extra_pkgs"))

import librosa
import numpy as np
import soundfile as sf
import torch

from fc_core import SR_16K, extract_dasheng_01s_steps


def main():
    t0 = time.time()
    out_npz = OUT / "esc50_trimmed_dasheng_steps.npz"
    if out_npz.exists():
        print(f"Already exists: {out_npz}", flush=True)
        return

    esc_meta = np.load(BASE / "esc" / "feats.npz", allow_pickle=True)
    files = [str(f) for f in esc_meta["files"]]
    target = np.asarray(esc_meta["target"], dtype=np.int64)
    fold = np.asarray(esc_meta["fold"], dtype=np.int64)
    classes = [str(c) for c in esc_meta["classes"]]
    N = len(files)
    assert N == 2000

    print(f"[Stage 1 ESC-50] Extracting digital-silence-trimmed 0.1 s Dasheng steps for {N} real ESC-50 clips...", flush=True)
    import dasheng
    dash = dasheng.dasheng_base().eval().cuda()

    vecs_pad = np.zeros((N, 50, 768), dtype=np.float16)
    db_pad = np.full((N, 50), -140.0, dtype=np.float32)
    lengths = np.zeros(N, dtype=np.int64)
    durs = np.zeros(N, dtype=np.float32)

    for i, fn in enumerate(files):
        wav_p = ESC_AUDIO / fn
        y, sr = sf.read(str(wav_p), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != SR_16K:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR_16K)
        sv, sdb, dur = extract_dasheng_01s_steps(y, dash, max_steps=50)
        T = len(sv)
        vecs_pad[i, :T] = sv.astype(np.float16)
        db_pad[i, :T] = sdb
        lengths[i] = T
        durs[i] = dur
        if (i + 1) % 400 == 0 or (i + 1) == N:
            print(f"  Encoded {i+1}/{N} ({time.time()-t0:.1f}s) | median steps so far={np.median(lengths[:i+1]):.0f}", flush=True)

    del dash
    gc.collect()
    torch.cuda.empty_cache()

    n_trimmed = int(np.sum(lengths < 50))
    np.savez_compressed(
        out_npz,
        step_vecs=vecs_pad,
        step_db=db_pad,
        lengths=lengths,
        trim_dur_s=durs,
        files=np.array(files),
        target=target,
        fold=fold,
        classes=np.array(classes),
    )
    print(f"[Stage 1 ESC-50] Saved {out_npz} ({out_npz.stat().st_size/1e6:.1f} MB) | trimmed (<5.0s): {n_trimmed}/{N} clips | median={np.median(lengths):.0f} steps | {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
