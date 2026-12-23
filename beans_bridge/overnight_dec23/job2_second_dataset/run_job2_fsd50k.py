"""Job 2b (overnight_dec23): Download locked FSD50K eval clips via fast HF CDN
(atom-in-the-universe/FSD50K test/0..20.tar, fallback Fhrozen/FSD50k), encode with
frozen Dasheng, SongMAE, and LAION-CLAP, extract Qwen2.5-7B prompt_ctx reps for the
90 locked FSD50K classes, delete all raw audio immediately, apply per-group concept
exclusions (lexical + Qwen semantic cosine, zero real audio in filter), and refit on CPU.
"""
import concurrent.futures
import gc
import json
import os
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT = BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset"
TMP = OUT / "_tmp"
AUDIO_DIR = TMP / "audio"
CLAP_CACHE = BASE / "beans_bridge" / "overnight_dec23" / "_clap_cache"
QWEN_CACHE = BASE / "beans_bridge" / "icl_alignment" / "_hf_cache"

sys.path.insert(0, str(BASE / "extra_pkgs"))
sys.path.insert(1, "/home/george-vengrovski/Documents/projects/songmae-song-lab")

import librosa
import numpy as np
import soundfile as sf
import torch

SEED = 20261223
SR_16K = 16000
SR_32K = 32000
SR_48K = 48000
CLIP_S = 5.0
STEPS = 50
READABLE_LAYERS = ["embed_tokens"] + [f"L{i}" for i in range(15)]


def l2_norm(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def bootstrap_ci(vals, n_boot=10000, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, dtype=np.float64)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(len(vals))), [float(lo), float(hi)]


def fit_procrustes(X_tr, Y_tr):
    mu_x = X_tr.mean(axis=0)
    mu_y = Y_tr.mean(axis=0)
    Xc = X_tr - mu_x
    Yc = Y_tr - mu_y
    U, S, Vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    R = U @ Vt
    scale = float(np.sum(S) / max(float(np.sum(Xc * Xc)), 1e-12))
    return mu_x, mu_y, R, scale


def download_and_extract_tar(tar_idx, wanted_set):
    url = f"https://huggingface.co/datasets/atom-in-the-universe/FSD50K/resolve/main/test/{tar_idx}.tar"
    tpath = TMP / f"test_{tar_idx}.tar"
    found = 0
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "python"})
        with urllib.request.urlopen(req, timeout=180) as r, open(tpath, "wb") as f:
            shutil.copyfileobj(r, f, length=1024 * 1024)
        with tarfile.open(tpath, "r") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                stem = Path(m.name).stem
                ext = Path(m.name).suffix.lower()
                if stem in wanted_set and ext in (".flac", ".wav"):
                    out_p = AUDIO_DIR / f"{stem}{ext}"
                    if not out_p.exists():
                        src = tf.extractfile(m)
                        if src is not None:
                            with open(out_p, "wb") as wf:
                                shutil.copyfileobj(src, wf)
                    found += 1
    finally:
        if tpath.exists():
            tpath.unlink()
    return tar_idx, found


def download_missing_wav(fn):
    url = f"https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/main/clips/eval/{fn}.wav"
    out_p = AUDIO_DIR / f"{fn}.wav"
    if out_p.exists() and out_p.stat().st_size > 1000:
        return True
    for attempt in range(12):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
            if len(data) > 1000:
                out_p.write_bytes(data)
                return True
        except urllib.error.HTTPError as e:
            if e.code == 429:
                ra = e.headers.get("Retry-After")
                wait_s = min(int(ra), 90) if (ra and ra.isdigit()) else min(30 * (attempt + 1), 90)
                time.sleep(wait_s)
            elif e.code == 404:
                return False
            else:
                time.sleep(2 * (attempt + 1))
        except Exception:
            time.sleep(2 * (attempt + 1))
    return False


def load_loudest_5s(path, target_sr):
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
def encode_dasheng_exact(wavs_16k, dash_model):
    out_vecs = np.zeros((len(wavs_16k), 768), dtype=np.float32)
    for i, y16 in enumerate(wavs_16k):
        t = torch.from_numpy(y16).float().cuda()[None]
        d = dash_model(t)[0].float().cpu().numpy()
        step = np.minimum((np.arange(len(d)) * 0.04 / 0.1).astype(int), STEPS - 1)
        f50 = np.stack([d[step == s].mean(0) for s in range(STEPS)]).astype(np.float16)
        v = f50.astype(np.float64).mean(axis=0)
        out_vecs[i] = (v / max(np.linalg.norm(v), 1e-12)).astype(np.float32)
        if (i + 1) % 500 == 0:
            print(f"    [Dasheng] {i+1}/{len(wavs_16k)}", flush=True)
    return out_vecs


@torch.no_grad()
def encode_songmae_exact(wavs_16k, backend):
    cfg = backend.config
    out_vecs = np.zeros((len(wavs_16k), backend.feature_dim), dtype=np.float32)
    for i, y16 in enumerate(wavs_16k):
        y32 = librosa.resample(y16, orig_sr=SR_16K, target_sr=SR_32K)
        y32 = np.pad(y32, (0, max(0, 5 * SR_32K - len(y32))))[: 5 * SR_32K]
        mel = librosa.feature.melspectrogram(
            y=y32, sr=cfg.audio_sr, n_fft=cfg.audio_fft, hop_length=cfg.audio_hop_size,
            power=2.0, n_mels=cfg.mels, fmin=20, fmax=cfg.audio_sr // 2,
        )
        spec = librosa.power_to_db(mel, ref=np.max, top_db=None).astype(np.float32)[:, :1000]
        f = backend.embed_spectrogram(spec, layers=(5,))[0]
        f50 = f.reshape(STEPS, 20, -1).mean(1).astype(np.float16)
        v = f50.astype(np.float64).mean(axis=0)
        out_vecs[i] = (v / max(np.linalg.norm(v), 1e-12)).astype(np.float32)
        if (i + 1) % 500 == 0:
            print(f"    [SongMAE] {i+1}/{len(wavs_16k)}", flush=True)
    return out_vecs


@torch.no_grad()
def extract_qwen_class_reps(class_prompt_names):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    repo = "Qwen/Qwen2.5-7B-Instruct"
    cache_dir = str(QWEN_CACHE / "hub")
    tok = AutoTokenizer.from_pretrained(repo, cache_dir=cache_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda", cache_dir=cache_dir, local_files_only=True).eval()
    E = model.get_input_embeddings().weight.detach().float().cpu().numpy()
    prefix = "You hear a single sound:"
    n_cls = len(class_prompt_names)
    D = E.shape[1]
    reps = np.zeros((16, n_cls, D), dtype=np.float32)
    for ci, name in enumerate(class_prompt_names):
        # Embed layer: mean over class name tokens with leading space
        c_ids = tok.encode(" " + name, add_special_tokens=False)
        reps[0, ci] = E[c_ids].mean(axis=0)
        full_text = f"{prefix} {name}"
        inp = tok(full_text, return_tensors="pt").to("cuda")
        out = model(**inp, output_hidden_states=True)
        # hidden_states[0] is embed, hidden_states[1..15] are outputs of layers 0..14
        for l_idx in range(15):
            reps[l_idx + 1, ci] = out.hidden_states[l_idx + 1][0, -1, :].float().cpu().numpy()
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return reps


@torch.no_grad()
def encode_clap_fsd50k(audio_paths, class_prompt_names):
    from transformers import ClapModel, ClapProcessor
    repo = "laion/larger_clap_general"
    CLAP_CACHE.mkdir(parents=True, exist_ok=True)
    cache_dir = str(CLAP_CACHE)
    print(f"  [CLAP] Loading {repo} into {cache_dir}...", flush=True)
    proc = ClapProcessor.from_pretrained(repo, cache_dir=cache_dir)
    model = ClapModel.from_pretrained(repo, cache_dir=cache_dir).cuda().eval()

    # Text embeddings for 90 FSD50K classes (average over 2 clean templates)
    t_embs = []
    for tmpl in ["The sound of {}", "A recording of {}"]:
        texts = [tmpl.format(n) for n in class_prompt_names]
        t_in = proc(text=texts, return_tensors="pt", padding=True).to("cuda")
        te = model.get_text_features(**t_in).float().cpu().numpy()
        t_embs.append(l2_norm(te))
    text_vecs = l2_norm(np.mean(t_embs, axis=0)).astype(np.float32)

    # Audio embeddings in batches of 32
    audio_vecs = np.zeros((len(audio_paths), text_vecs.shape[1]), dtype=np.float32)
    bs = 32
    for start in range(0, len(audio_paths), bs):
        batch_p = audio_paths[start : start + bs]
        wavs48 = [load_loudest_5s(p, SR_48K) for p in batch_p]
        a_in = proc(audios=wavs48, sampling_rate=SR_48K, return_tensors="pt", padding=True).to("cuda")
        ae = model.get_audio_features(**a_in).float().cpu().numpy()
        audio_vecs[start : start + bs] = l2_norm(ae).astype(np.float32)
        if (start + bs) % 640 == 0 or start + bs >= len(audio_paths):
            print(f"    [CLAP] {min(start+bs, len(audio_paths))}/{len(audio_paths)}", flush=True)

    del model, proc
    gc.collect()
    torch.cuda.empty_cache()
    return audio_vecs, text_vecs


def main():
    t0 = time.time()
    # Clean up aborted Zenodo partial file
    for zf in TMP.glob("FSD50K.eval_audio.*"):
        zf.unlink()
        print(f"Removed slow Zenodo partial {zf.name}", flush=True)

    locked = json.loads((OUT / "fsd50k_groups_locked.json").read_text())
    clip_records = []
    class_list = []
    for grp in locked["groups"]:
        gid = grp["group_id"]
        for rec in grp["classes"]:
            cid = len(class_list)
            class_list.append({
                "class_id": cid,
                "group_id": gid,
                "raw_label": rec["raw_label"],
                "prompt_name": rec["prompt_name"],
                "immediate_parent": rec["immediate_parent"],
                "n_clips": rec["n_clips"],
            })
            for fn in rec["fnames"]:
                clip_records.append((fn, cid, gid))

    wanted_set = {fn for fn, _, _ in clip_records}
    print(f"[Job 2b] Need {len(wanted_set)} locked FSD50K eval clips across {len(class_list)} classes.", flush=True)

    feats_path = OUT / "fsd50k_eval_feats.npz"
    qwen_reps_path = OUT / "qwen_fsd50k_reps.npz"
    clap_path = OUT / "fsd50k_clap_feats.npz"

    if not feats_path.exists() or not clap_path.exists():
        AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        # Remove any stray .flac files from earlier tar test
        for fl in AUDIO_DIR.glob("*.flac"):
            fl.unlink()
        existing = {p.stem: p for p in AUDIO_DIR.iterdir() if p.suffix.lower() == ".wav" and p.stat().st_size > 1000}
        missing = sorted(wanted_set - set(existing.keys()))
        if missing:
            print(f"[Job 2b] Downloading {len(missing)} remaining FSD50K eval WAVs from HF Fhrozen/FSD50k (6 threads, 429-aware)...", flush=True)
            t_dl = time.time()
            done_ok = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                for i, ok in enumerate(ex.map(download_missing_wav, missing), 1):
                    if ok:
                        done_ok += 1
                    if i % 100 == 0 or i == len(missing):
                        print(f"    [DL] {i}/{len(missing)} (ok={done_ok}, elapsed={time.time()-t_dl:.1f}s)", flush=True)
            existing = {p.stem: p for p in AUDIO_DIR.iterdir() if p.suffix.lower() == ".wav" and p.stat().st_size > 1000}

        # Keep only clips that exist & are readable
        valid_records = []
        audio_paths = []
        for fn, cid, gid in clip_records:
            if fn in existing:
                valid_records.append((fn, cid, gid))
                audio_paths.append(existing[fn])
        print(f"  Found {len(valid_records)}/{len(clip_records)} audio files.", flush=True)
        assert len(valid_records) >= 0.95 * len(clip_records), f"Too many missing clips: {len(valid_records)}/{len(clip_records)}"

        if not feats_path.exists():
            # Load 16kHz loudest 5s waveforms once
            print("  Loading 16 kHz loudest-5s waveforms...", flush=True)
            wavs_16k = []
            keep_idx = []
            for i, p in enumerate(audio_paths):
                try:
                    w = load_loudest_5s(p, SR_16K)
                    wavs_16k.append(w)
                    keep_idx.append(i)
                except Exception as e:
                    print(f"    [WARN] unreadable {p.name}: {e}", flush=True)
            valid_records = [valid_records[i] for i in keep_idx]
            audio_paths = [audio_paths[i] for i in keep_idx]
            print(f"  Loaded {len(wavs_16k)} readable waveforms.", flush=True)

            # Encode Dasheng
            print("  [GPU] Encoding Dasheng...", flush=True)
            import dasheng
            dash = dasheng.dasheng_base().eval().cuda()
            X_da = encode_dasheng_exact(wavs_16k, dash)
            del dash
            gc.collect()
            torch.cuda.empty_cache()

            # Encode SongMAE
            print("  [GPU] Encoding SongMAE...", flush=True)
            from songmae_lab.model import SongMAEBackend
            backend = SongMAEBackend(layers=(5,))
            X_sm = encode_songmae_exact(wavs_16k, backend)
            del backend
            gc.collect()
            torch.cuda.empty_cache()

            np.savez_compressed(
                feats_path,
                dasheng=X_da,
                songmae=X_sm,
                fnames=np.array([r[0] for r in valid_records]),
                class_id=np.array([r[1] for r in valid_records], dtype=np.int64),
                group_id=np.array([r[2] for r in valid_records], dtype=np.int64),
                raw_labels=np.array([c["raw_label"] for c in class_list]),
                prompt_names=np.array([c["prompt_name"] for c in class_list]),
            )
            print(f"  Saved {feats_path} ({feats_path.stat().st_size/1e6:.1f} MB)", flush=True)
            del wavs_16k
            gc.collect()
        else:
            print(f"  Reusing existing {feats_path}!", flush=True)

        if not clap_path.exists():
            clap_a, clap_t = encode_clap_fsd50k(audio_paths, [c["prompt_name"] for c in class_list])
            np.savez_compressed(
                clap_path,
                audio=clap_a,
                text=clap_t,
                fnames=np.array([r[0] for r in valid_records]),
                class_id=np.array([r[1] for r in valid_records], dtype=np.int64),
                group_id=np.array([r[2] for r in valid_records], dtype=np.int64),
                prompt_names=np.array([c["prompt_name"] for c in class_list]),
            )
            print(f"  Saved {clap_path} ({clap_path.stat().st_size/1e6:.1f} MB)", flush=True)

        # Immediately delete all raw audio files!
        shutil.rmtree(AUDIO_DIR, ignore_errors=True)
        print("  Deleted all raw FSD50K audio files cleanly.", flush=True)

    # Extract Qwen2.5-7B prompt_ctx reps for all 90 FSD50K classes
    if not qwen_reps_path.exists():
        print("  [GPU] Extracting Qwen2.5-7B prompt_ctx reps (Emb..L14) for 90 FSD50K classes...", flush=True)
        q_reps = extract_qwen_class_reps([c["prompt_name"] for c in class_list])
        np.savez_compressed(
            qwen_reps_path,
            prompt_ctx=q_reps,
            layer_names=np.array(READABLE_LAYERS),
            raw_labels=np.array([c["raw_label"] for c in class_list]),
            prompt_names=np.array([c["prompt_name"] for c in class_list]),
        )
        print(f"  Saved {qwen_reps_path}", flush=True)

    # Now compute per-group Qwen semantic cosine exclusions (matching ESC-50's <= 0.3335 cutoff!) + CPU Procrustes refit per group
    print("\n[Job 2b] Computing per-group semantic exclusions & CPU Procrustes evaluation on FSD50K...", flush=True)
    f_fsd = np.load(feats_path, allow_pickle=True)
    q_fsd = np.load(qwen_reps_path, allow_pickle=True)
    f300 = np.load(BASE / "beans_bridge" / "concept_scaling_tta" / "audioldm2_300concepts_feats.npz", allow_pickle=True)
    q300 = np.load(BASE / "beans_bridge" / "concept_scaling_tta" / "qwen_300concepts_reps.npz", allow_pickle=True)
    esc_real = np.load(BASE / "esc" / "feats.npz", allow_pickle=True)

    X300_da = l2_norm(np.array([f300["dasheng"][f300["concept_id"] == i].mean(axis=0) for i in range(300)], dtype=np.float64))
    X300_sm = l2_norm(np.array([f300["songmae"][f300["concept_id"] == i].mean(axis=0) for i in range(300)], dtype=np.float64))
    Y300_all = np.asarray(q300["prompt_ctx"], dtype=np.float64)[:16].transpose(1, 0, 2)  # (300, 16, D)
    Yfsd_all = np.asarray(q_fsd["prompt_ctx"], dtype=np.float64)[:16].transpose(1, 0, 2)  # (90, 16, D)
    concepts_300 = [str(c) for c in f300["concepts"]]

    X_fsd_da = l2_norm(np.asarray(f_fsd["dasheng"], dtype=np.float64))
    X_fsd_sm = l2_norm(np.asarray(f_fsd["songmae"], dtype=np.float64))
    y_fsd = np.asarray(f_fsd["class_id"], dtype=np.int64)
    g_fsd = np.asarray(f_fsd["group_id"], dtype=np.int64)
    fn_fsd = [str(x) for x in f_fsd["fnames"]]

    X_esc_da = l2_norm(np.asarray(esc_real["dasheng"], dtype=np.float64).mean(axis=1))
    X_esc_sm = l2_norm(np.asarray(esc_real["songmae"], dtype=np.float64).mean(axis=1))

    # Build final per-group clean training indices:
    # Start from lexical_kept_idx (from locked manifest), ALSO drop any concept whose centered Qwen L8 OR Embed cosine
    # to any of that group's 10 FSD50K classes exceeds 0.3335 (exact same threshold as ESC-50 Stage 3!)
    # Center Qwen L8 and Emb strictly on the 300 synthetic concepts (zero test leakage!)
    mu_q_emb = Y300_all[:, 0, :].mean(axis=0)
    mu_q_l8 = Y300_all[:, 9, :].mean(axis=0)  # index 9 = L8
    Y300_emb_c = l2_norm(Y300_all[:, 0, :] - mu_q_emb)
    Y300_l8_c = l2_norm(Y300_all[:, 9, :] - mu_q_l8)

    group_clean_masks = []
    for grp in locked["groups"]:
        gid = grp["group_id"]
        cids = list(range(gid * 10, (gid + 1) * 10))
        Ygrp_emb_c = l2_norm(Yfsd_all[cids, 0, :] - mu_q_emb)
        Ygrp_l8_c = l2_norm(Yfsd_all[cids, 9, :] - mu_q_l8)
        cos_emb = (Y300_emb_c @ Ygrp_emb_c.T).max(axis=1)
        cos_l8 = (Y300_l8_c @ Ygrp_l8_c.T).max(axis=1)
        max_cos = np.maximum(cos_emb, cos_l8)
        lex_kept = grp["lexical_kept_idx"]
        final_kept = [i for i in lex_kept if max_cos[i] <= 0.3335]
        cos_dropped = [{"idx": i, "concept": concepts_300[i], "max_qwen_cos": float(max_cos[i])} for i in lex_kept if max_cos[i] > 0.3335]
        group_clean_masks.append({
            "group_id": gid,
            "lexical_kept": len(lex_kept),
            "qwen_cos_dropped": len(cos_dropped),
            "final_kept": len(final_kept),
            "final_kept_idx": final_kept,
            "cos_dropped_records": cos_dropped,
        })
        print(f"  Group {gid}: lex_kept={len(lex_kept)}, qwen_cos_dropped={len(cos_dropped)}, final_kept={len(final_kept)}/300", flush=True)

    (OUT / "fsd50k_group_clean_masks.json").write_text(json.dumps(group_clean_masks, indent=2))

    # CPU Procrustes evaluation across all 9 groups (n=90 classes!) under Job 3's 3 centering modes:
    # (a) other_groups (same dataset, other 8 groups), (b) cross_dataset (ESC-50 unlabeled mean!), (c) synth_only
    # Use synthetic-CV selected layer from Job 1 (Dasheng clean163 -> L7; SongMAE clean163 -> L9) + embed_tokens
    summary = {"n_classes": 90, "n_groups": 9, "n_clips": len(y_fsd), "encoders": {}}
    for enc_name, X300, X_fsd, X_esc, L_sel in [
        ("dasheng", X300_da, X_fsd_da, X_esc_da, "L7"),
        ("songmae", X300_sm, X_fsd_sm, X_esc_sm, "L9"),
    ]:
        enc_out = {}
        mu_esc = X_esc.mean(axis=0)
        for L_name in [L_sel, "L9" if L_sel != "L9" else "L8", "embed_tokens"]:
            li = READABLE_LAYERS.index(L_name)
            enc_out[L_name] = {}
            for cmode in ["other_groups", "cross_dataset_esc50", "synth_only"]:
                acc10_cls = np.zeros(90, dtype=np.float64)
                pred_all = np.zeros(len(y_fsd), dtype=np.int64)
                pair_accs = []
                for gid in range(9):
                    kept = group_clean_masks[gid]["final_kept_idx"]
                    mu_x_s, mu_y_s, R, _ = fit_procrustes(X300[kept], Y300_all[kept, li, :])
                    tmask = g_fsd == gid
                    tidx = np.where(tmask)[0]
                    if cmode == "other_groups":
                        mu_r = X_fsd[~tmask].mean(axis=0)
                        Xc = X_fsd[tidx] - mu_r
                    elif cmode == "cross_dataset_esc50":
                        Xc = X_fsd[tidx] - mu_esc
                    else:
                        Xc = X_fsd[tidx] - mu_x_s
                    cids = list(range(gid * 10, (gid + 1) * 10))
                    Yc = Yfsd_all[cids, li, :] - mu_y_s
                    sims = l2_norm(Xc @ R) @ l2_norm(Yc).T
                    ploc = np.argmax(sims, axis=1)
                    pglob = np.array([cids[i] for i in ploc], dtype=np.int64)
                    pred_all[tidx] = pglob
                    yt = y_fsd[tidx]
                    for c in cids:
                        m = yt == c
                        acc10_cls[c] = float(np.mean(pglob[m] == c)) if np.any(m) else np.nan
                    # Same-parent pairs inside group
                    raw_to_local = {locked["groups"][gid]["classes"][k]["raw_label"]: k for k in range(10)}
                    for pr in locked["groups"][gid]["same_parent_pairs"]:
                        i0, i1 = raw_to_local[pr["c0"]], raw_to_local[pr["c1"]]
                        c0, c1 = cids[i0], cids[i1]
                        m0, m1 = yt == c0, yt == c1
                        ok0 = sims[m0, i0] > sims[m0, i1]
                        ok1 = sims[m1, i1] > sims[m1, i0]
                        pair_accs.append(float(0.5 * (np.mean(ok0) + np.mean(ok1))))

                m10, se10, ci10 = bootstrap_ci(acc10_cls)
                m2, se2, ci2 = bootstrap_ci(pair_accs) if pair_accs else (0.0, 0.0, [0.0, 0.0])
                enc_out[L_name][cmode] = {
                    "way10": {"mean": m10, "se": se10, "ci95": ci10, "n": 90, "per_class": acc10_cls.tolist()},
                    "way2_same_parent": {"mean": m2, "se": se2, "ci95": ci2, "n": len(pair_accs), "per_pair": pair_accs},
                }
                print(f"  {enc_name:7s} {L_name:12s} {cmode:20s} | 10w(n=90)={m10*100:5.2f}% CI{[round(x*100,1) for x in ci10]} | 2w_pair(n={len(pair_accs)})={m2*100:5.2f}% CI{[round(x*100,1) for x in ci2]}", flush=True)
                if enc_name == "dasheng" and L_name == L_sel and cmode == "cross_dataset_esc50":
                    rows = ["clip_idx,fname,group_id,true_class,true_name,pred_class,correct"]
                    for ci in range(len(y_fsd)):
                        tc = int(y_fsd[ci])
                        pc = int(pred_all[ci])
                        rows.append(f"{ci},{fn_fsd[ci]},{int(g_fsd[ci])},{tc},{class_list[tc]['prompt_name']},{pc},{int(pc==tc)}")
                    (OUT / "per_clip_fsd50k_cpu_dasheng_cross_dataset.csv").write_text("\n".join(rows) + "\n")

        summary["encoders"][enc_name] = enc_out

    summary["elapsed_sec"] = round(time.time() - t0, 2)
    (OUT / "job2_fsd50k_cpu_results.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[Job 2b] COMPLETE in {summary['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
