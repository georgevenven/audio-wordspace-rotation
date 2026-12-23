"""Step 1: Generate 300 synthetic ESC-50 clips + 24 synthetic wildlife clips with frozen AudioLDM2
(falling back cleanly to AudioLDM-s-full-v2 if needed), encode with frozen Dasheng & SongMAE
using 100% identical preprocessing to esc_embed.py, audit synthetic->real cosine fidelity,
encode 200 real BEANS-Next wildlife clips, and IMMEDIATELY delete AudioLDM from _hf_cache.
"""
import gc
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

BASE_DIR = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT_DIR = BASE_DIR / "beans_bridge" / "tta_alignment"
HF_CACHE = OUT_DIR / "_hf_cache"
WAV_ESC_DIR = OUT_DIR / "synth_wavs" / "esc50"
WAV_BIO_DIR = OUT_DIR / "synth_wavs" / "bio"

os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, str(OUT_DIR))
sys.path.insert(1, str(OUT_DIR / "_pkgs"))
sys.path.insert(2, str(BASE_DIR / "extra_pkgs"))
sys.path.insert(3, "/home/george-vengrovski/Documents/projects/songmae-song-lab")

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

from common_tta import (
    BIO_PROMPTS,
    BIO_TAXA,
    ESC50_BIO_CLASS_TO_TAXON,
    PROMPT_TEMPLATES,
    l2_norm,
    load_esc50_features,
    save_json,
)

STEPS = 50
SR_16K = 16000
SR_32K = 32000
CLIP_S = 5.0
NUM_STEPS = 50


def _audioldm2_generate_language_model_compat(self, inputs_embeds=None, max_new_tokens=8, **model_kwargs):
    """Exact transformers 4.57 compatible autoregressive hidden-state loop for AudioLDM2 GPT2Model.
    Avoids diffusers 0.36 bug (GPT2Model lacking _get_initial_cache_position & seq_length=shape[0]).
    """
    max_new_tokens = max_new_tokens if max_new_tokens is not None else self.language_model.config.max_new_tokens
    attn_mask = model_kwargs.get("attention_mask", None)
    for _ in range(max_new_tokens):
        out = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        next_h = out.hidden_states[-1][:, -1:, :]
        inputs_embeds = torch.cat([inputs_embeds, next_h], dim=1)
        if attn_mask is not None:
            ones = torch.ones((attn_mask.shape[0], 1), device=attn_mask.device, dtype=attn_mask.dtype)
            attn_mask = torch.cat([attn_mask, ones], dim=1)
    return inputs_embeds[:, -max_new_tokens:, :]


def load_tta_pipeline():
    """Load AudioLDM2 (primary, with transformers 4.57 GPT2 compat) and clean AudioLDM1 fallback."""
    import types
    from diffusers import AudioLDM2Pipeline, AudioLDMPipeline

    for repo, cls in [
        ("cvssp/audioldm2", AudioLDM2Pipeline),
        ("cvssp/audioldm-s-full-v2", AudioLDMPipeline),
    ]:
        try:
            t0 = time.time()
            print(f"[TTA] Loading {repo} in float16...", flush=True)
            pipe = cls.from_pretrained(repo, torch_dtype=torch.float16).to("cuda")
            pipe.set_progress_bar_config(disable=True)
            if repo == "cvssp/audioldm2":
                pipe.generate_language_model = types.MethodType(_audioldm2_generate_language_model_compat, pipe)
            # Quick 2-clip smoke test!
            gen = torch.Generator("cuda").manual_seed(0)
            out = pipe(
                ["clear audio recording of dog", "sound of rooster"],
                negative_prompt=["Low quality.", "Low quality."],
                num_inference_steps=NUM_STEPS,
                audio_length_in_s=CLIP_S,
                generator=gen,
            )
            audios = out.audios
            max_abs = [float(np.max(np.abs(a))) for a in audios]
            assert all(np.isfinite(a).all() and m > 1e-4 for a, m in zip(audios, max_abs)), (
                f"Degenerate smoke audio: max_abs={max_abs}"
            )
            print(
                f"[TTA] SMOKE OK for {repo}! load+2clips={time.time()-t0:.1f}s "
                f"shapes={[a.shape for a in audios]} max_abs={[round(m, 3) for m in max_abs]}",
                flush=True,
            )
            return repo, pipe
        except Exception:
            print(f"[TTA] Failed on {repo}:", flush=True)
            traceback.print_exc()
            torch.cuda.empty_cache()
    raise RuntimeError("Both AudioLDM2 and AudioLDM-s-full-v2 failed!")


def generate_batch(pipe, prompts, seeds, batch_size=6):
    """Generate a list of 5.0s 16kHz waveforms with deterministic per-clip seeds."""
    results = []
    for start in range(0, len(prompts), batch_size):
        sub_p = prompts[start : start + batch_size]
        sub_s = seeds[start : start + batch_size]
        gens = [torch.Generator("cuda").manual_seed(int(s)) for s in sub_s]
        neg = ["Low quality."] * len(sub_p)
        try:
            out = pipe(
                sub_p,
                negative_prompt=neg,
                num_inference_steps=NUM_STEPS,
                audio_length_in_s=CLIP_S,
                generator=gens,
            )
            batch_audios = list(out.audios)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            batch_audios = []
            for p, s in zip(sub_p, sub_s):
                out = pipe(
                    [p],
                    negative_prompt=["Low quality."],
                    num_inference_steps=NUM_STEPS,
                    audio_length_in_s=CLIP_S,
                    generator=torch.Generator("cuda").manual_seed(int(s)),
                )
                batch_audios.append(out.audios[0])
        for a in batch_audios:
            a = np.asarray(a, dtype=np.float32).reshape(-1)
            a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
            target_len = int(CLIP_S * SR_16K)
            if len(a) < target_len:
                a = np.pad(a, (0, target_len - len(a)))
            else:
                a = a[:target_len]
            results.append(a)
    return results


def save_wav16(path, audio_f32):
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio_f32, -1.0, 1.0)
    sf.write(str(path), clipped, SR_16K, subtype="PCM_16")


def load_wav16(path):
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR_16K:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR_16K)
    target_len = int(CLIP_S * SR_16K)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]
    return y.astype(np.float32)


def load_loudest_5s_wav16(path):
    """Load real field recording and extract the highest-RMS 5.0-second window at 16 kHz."""
    y, sr = librosa.load(str(path), sr=SR_16K, mono=True)
    target_len = int(CLIP_S * SR_16K)
    if len(y) <= target_len:
        y = np.pad(y, (0, target_len - len(y)))
        return y.astype(np.float32)
    # Sliding 5s RMS energy with 0.5s hop
    hop = SR_16K // 2
    sq = y.astype(np.float64) ** 2
    cs = np.concatenate([[0.0], np.cumsum(sq)])
    starts = np.arange(0, len(y) - target_len + 1, hop)
    energies = cs[starts + target_len] - cs[starts]
    best_start = int(starts[int(np.argmax(energies))])
    return y[best_start : best_start + target_len].astype(np.float32)


def select_beans_200():
    """Select 200 deterministic real BEANS-Next clips (50 exclusive positive clips per taxon)."""
    caches = [
        "beans_bridge/cache/audio",
        "beans_tier4/cache",
        "beans_crow/cache",
        "beans_alignment/cache",
        "beans_gap/four/cache",
        "beans_gap/full/cache",
        "beans_presence/transfer/cache",
        "beans_presence/cache",
    ]
    wav_map = {}
    for c in caches:
        p = BASE_DIR / c
        if p.exists():
            for w in p.rglob("*.wav"):
                wav_map.setdefault(w.name, w)

    task_to_taxon = {
        "bird-presence": 0,
        "amphibian-presence": 1,
        "insect-presence": 2,
        "mammal-presence": 3,
    }
    t = pq.read_table(
        str(BASE_DIR / "beans_crow/cache/metadata.parquet"),
        columns=["task", "id", "audio_paths", "messages"],
        filters=[("task", "in", list(task_to_taxon.keys()))],
    )
    rows = t.to_pylist()
    yes_by_taxon = {i: set() for i in range(4)}
    for r in rows:
        ans = str(r["messages"][-1]["content"]).strip().lower()
        fn = Path(r["audio_paths"][0]).name
        if fn in wav_map and ans.startswith("yes"):
            yes_by_taxon[task_to_taxon[r["task"]]].add(fn)

    rng = np.random.default_rng(20261223)
    chosen_paths = []
    chosen_labels = []
    for ti in range(4):
        others = set().union(*(yes_by_taxon[o] for o in range(4) if o != ti))
        excl = sorted(yes_by_taxon[ti] - others)
        assert len(excl) >= 50, f"Only {len(excl)} exclusive clips for taxon {BIO_TAXA[ti]}"
        pick = rng.choice(excl, size=50, replace=False)
        for fn in pick:
            chosen_paths.append(wav_map[fn])
            chosen_labels.append(ti)
    return chosen_paths, np.array(chosen_labels, dtype=np.int64)


@torch.no_grad()
def encode_dasheng_exact(wavs_16k, dash_model):
    """Exact same Dasheng 100ms-step binning + float16 cast + temporal mean + L2-norm as esc_embed.py."""
    frames_50 = np.zeros((len(wavs_16k), STEPS, 768), dtype=np.float16)
    for i, y16 in enumerate(wavs_16k):
        y16 = np.asarray(y16, dtype=np.float32)
        y16 = np.pad(y16, (0, max(0, 5 * SR_16K - len(y16))))[: 5 * SR_16K]
        t = torch.from_numpy(y16).float().cuda()[None]
        d = dash_model(t)[0].float().cpu().numpy()  # (frames, 768), 40ms/frame
        step = np.minimum((np.arange(len(d)) * 0.04 / 0.1).astype(int), STEPS - 1)
        frames_50[i] = np.stack([d[step == s].mean(0) for s in range(STEPS)]).astype(np.float16)
    clip_vecs = l2_norm(frames_50.astype(np.float64).mean(axis=1))
    return frames_50, clip_vecs


@torch.no_grad()
def encode_songmae_exact(wavs_16k, backend):
    """Exact same SongMAE layer-5 32kHz log-mel + 100ms binning + float16 + L2-norm as esc_embed.py."""
    cfg = backend.config
    frames_50 = np.zeros((len(wavs_16k), STEPS, backend.feature_dim), dtype=np.float16)
    for i, y16 in enumerate(wavs_16k):
        y32 = librosa.resample(np.asarray(y16, dtype=np.float32), orig_sr=SR_16K, target_sr=SR_32K)
        y32 = np.pad(y32, (0, max(0, 5 * SR_32K - len(y32))))[: 5 * SR_32K]
        mel = librosa.feature.melspectrogram(
            y=y32,
            sr=cfg.audio_sr,
            n_fft=cfg.audio_fft,
            hop_length=cfg.audio_hop_size,
            power=2.0,
            n_mels=cfg.mels,
            fmin=20,
            fmax=cfg.audio_sr // 2,
        )
        spec = librosa.power_to_db(mel, ref=np.max, top_db=None).astype(np.float32)[:, :1000]
        f = backend.embed_spectrogram(spec, layers=(5,))[0]
        frames_50[i] = f.reshape(STEPS, 20, -1).mean(1).astype(np.float16)
    clip_vecs = l2_norm(frames_50.astype(np.float64).mean(axis=1))
    return frames_50, clip_vecs


def audit_synth_vs_real(synth_clip_vecs, synth_y, real_clip_vecs, real_y, classes, enc_name):
    """Compute synthetic-to-real cosine similarity & 50-way nearest-synthetic-prototype zero-shot acc."""
    n_cls = len(classes)
    synth_protos = l2_norm(np.stack([synth_clip_vecs[synth_y == c].mean(axis=0) for c in range(n_cls)]))
    real_cents = l2_norm(np.stack([real_clip_vecs[real_y == c].mean(axis=0) for c in range(n_cls)]))

    cos_mat = synth_protos @ real_cents.T  # (50, 50)
    diag = np.diag(cos_mat)
    off_mask = ~np.eye(n_cls, dtype=bool)
    off_mean = float(cos_mat[off_mask].mean())
    diag_mean = float(diag.mean())

    # Prototype-to-centroid matching (out of 50 classes, how many match their own real centroid #1?)
    proto_match_top1 = float(np.mean(np.argmax(cos_mat, axis=1) == np.arange(n_cls)))
    proto_match_top5 = float(
        np.mean([c in np.argsort(-cos_mat[c])[:5] for c in range(n_cls)])
    )

    # 50-way nearest-synthetic-prototype zero-shot accuracy on ALL 2,000 real ESC-50 clips
    sims_real = real_clip_vecs @ synth_protos.T  # (2000, 50)
    pred_50 = np.argmax(sims_real, axis=1)
    acc_50_raw = float(np.mean(pred_50 == real_y))
    top5_50_raw = float(
        np.mean([real_y[i] in np.argsort(-sims_real[i])[:5] for i in range(len(real_y))])
    )

    # Mean-centered (removing domain shift between synth mean and real mean — purely unsupervised!)
    # Center synth protos by synth mean, center real clips by real mean (zero labels!)
    synth_protos_c = l2_norm(synth_protos - synth_protos.mean(axis=0, keepdims=True))
    real_c = l2_norm(real_clip_vecs - real_clip_vecs.mean(axis=0, keepdims=True))
    sims_c = real_c @ synth_protos_c.T
    acc_50_cen = float(np.mean(np.argmax(sims_c, axis=1) == real_y))

    # 5-way macro-category accuracy via nearest synthetic prototype
    macro_acc_raw = float(np.mean((pred_50 // 10) == (real_y // 10)))
    macro_acc_cen = float(np.mean((np.argmax(sims_c, axis=1) // 10) == (real_y // 10)))

    # Reference: 5-fold real-centroid nearest-prototype upper bound (in-domain)
    # (Leave-one-fold-out using real_y)
    # Also compute per-class fidelity
    per_class = []
    for c in range(n_cls):
        c_mask = real_y == c
        c_acc = float(np.mean(pred_50[c_mask] == c))
        c_acc_cen = float(np.mean(np.argmax(sims_c[c_mask], axis=1) == c))
        per_class.append(
            dict(
                class_id=c,
                class_name=classes[c],
                macro_id=c // 10,
                synth_real_cos=float(diag[c]),
                best_matched_real=classes[int(np.argmax(cos_mat[c]))],
                zs_50way_acc=c_acc,
                zs_50way_acc_centered=c_acc_cen,
            )
        )
    per_class_sorted = sorted(per_class, key=lambda x: x["synth_real_cos"], reverse=True)

    print(
        f"[AUDIT {enc_name}] diag_cos={diag_mean:.4f} (off={off_mean:.4f}, gap={diag_mean-off_mean:.4f}) | "
        f"proto_match@1={proto_match_top1:.3f} | "
        f"50-way real ZS acc: raw={acc_50_raw:.4f}, centered={acc_50_cen:.4f}, top5={top5_50_raw:.4f} | "
        f"5-way macro: raw={macro_acc_raw:.4f}, centered={macro_acc_cen:.4f}",
        flush=True,
    )
    return dict(
        encoder=enc_name,
        diag_cos_mean=diag_mean,
        off_diag_cos_mean=off_mean,
        cos_gap=diag_mean - off_mean,
        proto_to_centroid_top1=proto_match_top1,
        proto_to_centroid_top5=proto_match_top5,
        real_2000_50way_zs_raw=acc_50_raw,
        real_2000_50way_zs_centered=acc_50_cen,
        real_2000_50way_zs_top5=top5_50_raw,
        real_2000_5way_macro_raw=macro_acc_raw,
        real_2000_5way_macro_centered=macro_acc_cen,
        top10_best_classes=per_class_sorted[:10],
        bottom10_worst_classes=per_class_sorted[-10:],
        per_class=per_class,
    )


def main():
    t_start = time.time()
    esc = load_esc50_features()
    classes = esc["classes"]

    # 1. Generate synthetic WAVs (resume cleanly if any already exist)
    esc_wav_paths = []
    esc_prompts = []
    esc_seeds = []
    esc_labels = []
    for cid, cname in enumerate(classes):
        for tid, tmpl in enumerate(PROMPT_TEMPLATES):
            esc_wav_paths.append(WAV_ESC_DIR / f"c{cid:02d}_t{tid}.wav")
            esc_prompts.append(tmpl.format(cls=cname))
            esc_seeds.append(10000 + cid * 100 + tid)
            esc_labels.append(cid)

    bio_wav_paths = []
    bio_prompts = []
    bio_seeds = []
    bio_labels = []
    for tid, taxon in enumerate(BIO_TAXA):
        for pid, prompt in enumerate(BIO_PROMPTS[taxon]):
            bio_wav_paths.append(WAV_BIO_DIR / f"{taxon}_{pid}.wav")
            bio_prompts.append(prompt)
            bio_seeds.append(90000 + tid * 100 + pid)
            bio_labels.append(tid)

    all_need_gen = [
        (p, pr, sd)
        for p, pr, sd in zip(
            esc_wav_paths + bio_wav_paths,
            esc_prompts + bio_prompts,
            esc_seeds + bio_seeds,
        )
        if not p.exists()
    ]

    tta_repo = "cached"
    if all_need_gen:
        tta_repo, pipe = load_tta_pipeline()
        t_gen = time.time()
        print(f"[TTA] Generating {len(all_need_gen)} synthetic 5.0s clips ({tta_repo}, steps={NUM_STEPS})...", flush=True)
        for start in range(0, len(all_need_gen), 6):
            chunk = all_need_gen[start : start + 6]
            wavs = generate_batch(pipe, [x[1] for x in chunk], [x[2] for x in chunk], batch_size=6)
            for (path, _, _), wav in zip(chunk, wavs):
                save_wav16(path, wav)
            done = min(start + 6, len(all_need_gen))
            if done % 60 == 0 or done == len(all_need_gen):
                dt = time.time() - t_gen
                print(f"  Generated {done}/{len(all_need_gen)} clips ({dt:.1f}s, {dt/done:.2f}s/clip)", flush=True)
        del pipe
        gc.collect()
        torch.cuda.empty_cache()

    # Load all synthetic WAVs (round-tripped through 16kHz PCM16 so saved wavs == encoded wavs)
    esc_wavs = [load_wav16(p) for p in esc_wav_paths]
    bio_synth_wavs = [load_wav16(p) for p in bio_wav_paths]
    esc_labels = np.array(esc_labels, dtype=np.int64)
    bio_labels = np.array(bio_labels, dtype=np.int64)

    # Load 200 real BEANS-Next wildlife clips
    print("[BIO] Selecting & loading 200 real BEANS-Next clips (50/taxon)...", flush=True)
    beans_paths, beans_y = select_beans_200()
    beans_wavs = [load_loudest_5s_wav16(p) for p in beans_paths]

    # 2. Encode with frozen Dasheng (exact same pipeline as esc_embed.py)
    print("[ENC] Encoding 300 synth ESC-50 + 24 synth bio + 200 real BEANS clips with frozen Dasheng...", flush=True)
    import dasheng
    dash = dasheng.dasheng_base().eval().cuda()
    synth_dash_frames, synth_dash_vecs = encode_dasheng_exact(esc_wavs, dash)
    bio_synth_dash_frames, bio_synth_dash_vecs = encode_dasheng_exact(bio_synth_wavs, dash)
    beans_real_dash_frames, beans_real_dash_vecs = encode_dasheng_exact(beans_wavs, dash)
    del dash
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Encode 300 synth ESC-50 clips with frozen SongMAE (exact same pipeline as esc_embed.py)
    # Note: temporarily allow default HF cache for already-cached georgeven/songmae-base-32x1
    print("[ENC] Encoding 300 synth ESC-50 clips with frozen SongMAE...", flush=True)
    old_hf_home = os.environ.get("HF_HOME")
    os.environ["HF_HOME"] = str(Path.home() / ".cache" / "huggingface")
    os.environ["HF_HUB_OFFLINE"] = "1"
    from songmae_lab.model import SongMAEBackend
    backend = SongMAEBackend(layers=(5,))
    synth_song_frames, synth_song_vecs = encode_songmae_exact(esc_wavs, backend)
    del backend
    gc.collect()
    torch.cuda.empty_cache()
    if old_hf_home is not None:
        os.environ["HF_HOME"] = old_hf_home
    os.environ["HF_HUB_OFFLINE"] = "0"

    # 4. Save encoded features cleanly
    np.savez_compressed(
        OUT_DIR / "synth_features.npz",
        dasheng_frames=synth_dash_frames,
        dasheng=synth_dash_vecs.astype(np.float32),
        songmae_frames=synth_song_frames,
        songmae=synth_song_vecs.astype(np.float32),
        target=esc_labels,
        prompts=np.array(esc_prompts),
        classes=np.array(classes),
    )
    np.savez_compressed(
        OUT_DIR / "bio_features.npz",
        synth_dasheng=bio_synth_dash_vecs.astype(np.float32),
        synth_y=bio_labels,
        synth_prompts=np.array(bio_prompts),
        beans_real_dasheng=beans_real_dash_vecs.astype(np.float32),
        beans_real_y=beans_y,
        beans_real_files=np.array([p.name for p in beans_paths]),
        taxa=np.array(BIO_TAXA),
    )

    # 5. Synthetic-to-real fidelity audit
    dash_audit = audit_synth_vs_real(synth_dash_vecs, esc_labels, esc["dasheng"], esc["y"], classes, "dasheng")
    song_audit = audit_synth_vs_real(synth_song_vecs, esc_labels, esc["songmae"], esc["y"], classes, "songmae")

    # Bioacoustics synthetic-to-real prototype audit (both BEANS-Next 200 clips & ESC-50 4-taxon subset)
    bio_synth_protos = l2_norm(np.stack([bio_synth_dash_vecs[bio_labels == t].mean(axis=0) for t in range(4)]))
    beans_cents = l2_norm(np.stack([beans_real_dash_vecs[beans_y == t].mean(axis=0) for t in range(4)]))
    bio_cos_beans = bio_synth_protos @ beans_cents.T
    beans_zs_raw = float(np.mean(np.argmax(beans_real_dash_vecs @ bio_synth_protos.T, axis=1) == beans_y))
    beans_zs_cen = float(
        np.mean(
            np.argmax(
                l2_norm(beans_real_dash_vecs - beans_real_dash_vecs.mean(0, keepdims=True))
                @ l2_norm(bio_synth_protos - bio_synth_protos.mean(0, keepdims=True)).T,
                axis=1,
            )
            == beans_y
        )
    )

    # ESC-50 4-taxon wildlife cross-check
    esc_bio_idx = []
    esc_bio_y = []
    for cid, cname in enumerate(classes):
        if cname in ESC50_BIO_CLASS_TO_TAXON:
            idx = np.flatnonzero(esc["y"] == cid)
            esc_bio_idx.append(idx)
            esc_bio_y.append(np.full(len(idx), ESC50_BIO_CLASS_TO_TAXON[cname], dtype=np.int64))
    esc_bio_idx = np.concatenate(esc_bio_idx)
    esc_bio_y = np.concatenate(esc_bio_y)
    esc_bio_vecs = esc["dasheng"][esc_bio_idx]
    esc_bio_zs_raw = float(np.mean(np.argmax(esc_bio_vecs @ bio_synth_protos.T, axis=1) == esc_bio_y))
    esc_bio_zs_cen = float(
        np.mean(
            np.argmax(
                l2_norm(esc_bio_vecs - esc_bio_vecs.mean(0, keepdims=True))
                @ l2_norm(bio_synth_protos - bio_synth_protos.mean(0, keepdims=True)).T,
                axis=1,
            )
            == esc_bio_y
        )
    )
    print(
        f"[AUDIT BIO Dasheng] BEANS-Next 200 clips 4-way ZS: raw={beans_zs_raw:.4f}, cen={beans_zs_cen:.4f} | "
        f"ESC-50 animal subset ({len(esc_bio_y)} clips) 4-way ZS: raw={esc_bio_zs_raw:.4f}, cen={esc_bio_zs_cen:.4f}",
        flush=True,
    )

    audit = dict(
        tta_model=tta_repo,
        num_inference_steps=NUM_STEPS,
        clip_duration_s=CLIP_S,
        clips_per_class=len(PROMPT_TEMPLATES),
        total_esc50_synth_clips=int(len(esc_labels)),
        prompt_templates=PROMPT_TEMPLATES,
        dasheng=dash_audit,
        songmae=song_audit,
        bioacoustics=dict(
            taxa=BIO_TAXA,
            beans_n_clips=int(len(beans_y)),
            beans_synth_to_real_cos_diag=[float(bio_cos_beans[i, i]) for i in range(4)],
            beans_synth_to_real_cos_matrix=bio_cos_beans.tolist(),
            beans_4way_zs_raw=beans_zs_raw,
            beans_4way_zs_centered=beans_zs_cen,
            esc50_animal_n_clips=int(len(esc_bio_y)),
            esc50_animal_4way_zs_raw=esc_bio_zs_raw,
            esc50_animal_4way_zs_centered=esc_bio_zs_cen,
        ),
        elapsed_seconds=round(time.time() - t_start, 1),
    )
    save_json(OUT_DIR / "synth_real_audit.json", audit)

    # 6. IMMEDIATELY wipe AudioLDM from _hf_cache before Step 2 downloads Qwen2.5-7B!
    if HF_CACHE.exists():
        shutil.rmtree(HF_CACHE, ignore_errors=True)
        HF_CACHE.mkdir(parents=True, exist_ok=True)
    print(f"[STEP1 DONE] Deleted AudioLDM cache. Elapsed: {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
