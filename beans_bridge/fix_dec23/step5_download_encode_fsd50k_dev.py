"""Step 5b (beans_bridge/fix_dec23): Download the locked FSD50K dev clips from Fhrozen/FSD50k
(clips/dev/{fn}.wav, 429-aware), encode with frozen Dasheng ONLY, IMMEDIATELY delete all raw WAVs,
and save fsd50k_dev_dasheng_feats.npz.
"""
import concurrent.futures
import gc
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT = BASE / "beans_bridge" / "fix_dec23"
AUDIO_DIR = OUT / "_tmp_fsd50k_dev_audio"
sys.path.insert(0, str(BASE / "extra_pkgs"))

import librosa
import numpy as np
import soundfile as sf
import torch

SR_16K = 16000
CLIP_S = 5.0
STEPS = 50


def download_dev_wav(fn):
    url = f"https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/main/clips/dev/{fn}.wav"
    out_p = AUDIO_DIR / f"{fn}.wav"
    if out_p.exists() and out_p.stat().st_size > 1000:
        return (fn, True)
    for attempt in range(14):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
            if len(data) > 1000:
                out_p.write_bytes(data)
                return (fn, True)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                ra = e.headers.get("Retry-After")
                wait_s = min(int(ra), 90) if (ra and ra.isdigit()) else min(30 * (attempt + 1), 90)
                time.sleep(wait_s)
            elif e.code == 404:
                return (fn, False)
            else:
                time.sleep(2 * (attempt + 1))
        except Exception:
            time.sleep(2 * (attempt + 1))
    return (fn, False)


def load_loudest_5s(path, target_sr=SR_16K):
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    target_len = int(CLIP_S * target_sr)
    if len(y) <= target_len:
        return np.pad(y, (0, target_len - len(y))).astype(np.float32)
    hop = target_sr // 2
    sq = y.astype(np.float64) ** 2
    cs = np.concatenate([[0.0], np.cumsum(sq)])
    starts = np.arange(0, len(y) - target_len + 1, hop)
    energies = cs[starts + target_len] - cs[starts]
    best_start = int(starts[int(np.argmax(energies))])
    return y[best_start : best_start + target_len].astype(np.float32)


@torch.no_grad()
def main():
    t0 = time.time()
    out_npz = OUT / "fsd50k_dev_dasheng_feats.npz"
    if out_npz.exists():
        print(f"Already exists: {out_npz}", flush=True)
        return

    locked = json.loads((OUT / "fsd50k_dev_groups_locked.json").read_text())
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    # Flatten clip list cleanly
    records = []
    raw_labels = []
    prompt_names = []
    for g in locked["groups"]:
        gid = g["group_id"]
        for c in g["classes"]:
            cid = len(raw_labels)
            raw_labels.append(c["raw_label"])
            prompt_names.append(c["prompt_name"])
            for fn in c["fnames"]:
                records.append((fn, cid, gid))

    all_fns = [r[0] for r in records]
    print(f"[Step 5b] Downloading {len(all_fns)} FSD50K dev WAVs from Fhrozen/FSD50k (max_workers=6, 429-aware)...", flush=True)

    ok_count = 0
    fail_fns = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for i, (fn, ok) in enumerate(ex.map(download_dev_wav, all_fns), 1):
            if ok:
                ok_count += 1
            else:
                fail_fns.append(fn)
            if i % 500 == 0 or i == len(all_fns):
                print(f"  Downloaded {i}/{len(all_fns)} (ok={ok_count}, fail={len(fail_fns)}, {time.time()-t0:.0f}s)", flush=True)

    assert len(fail_fns) == 0, f"Failed to download {len(fail_fns)} dev WAVs: {fail_fns[:10]}"

    print(f"[Step 5b] Encoding {len(records)} FSD50K dev clips with frozen Dasheng...", flush=True)
    import dasheng
    dash = dasheng.dasheng_base().eval().cuda()

    feats = np.zeros((len(records), 768), dtype=np.float32)
    fnames_out = []
    cids_out = np.zeros(len(records), dtype=np.int64)
    gids_out = np.zeros(len(records), dtype=np.int64)

    for i, (fn, cid, gid) in enumerate(records):
        y16 = load_loudest_5s(AUDIO_DIR / f"{fn}.wav", SR_16K)
        t = torch.from_numpy(y16).float().cuda()[None]
        d = dash(t)[0].float().cpu().numpy()
        step = np.minimum((np.arange(len(d)) * 0.04 / 0.1).astype(int), STEPS - 1)
        f50 = np.stack([d[step == s].mean(0) for s in range(STEPS)]).astype(np.float16)
        v = f50.astype(np.float64).mean(axis=0)
        feats[i] = (v / max(np.linalg.norm(v), 1e-12)).astype(np.float32)
        fnames_out.append(fn)
        cids_out[i] = cid
        gids_out[i] = gid
        if (i + 1) % 600 == 0 or (i + 1) == len(records):
            print(f"  Encoded {i+1}/{len(records)} ({time.time()-t0:.0f}s)", flush=True)

    del dash
    gc.collect()
    torch.cuda.empty_cache()

    np.savez_compressed(
        out_npz,
        dasheng=feats,
        fnames=np.array(fnames_out),
        class_id=cids_out,
        group_id=gids_out,
        raw_labels=np.array(raw_labels),
        prompt_names=np.array(prompt_names),
    )
    print(f"[Step 5b] Saved {out_npz} ({out_npz.stat().st_size/1e6:.1f} MB)", flush=True)

    # IMMEDIATELY delete all raw WAVs!
    shutil.rmtree(AUDIO_DIR, ignore_errors=True)
    print(f"[Step 5b] Deleted temporary raw WAV dir {AUDIO_DIR}. Done in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
