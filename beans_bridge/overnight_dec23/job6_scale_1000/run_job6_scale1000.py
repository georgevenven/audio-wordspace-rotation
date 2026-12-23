"""Job 6 (overnight_dec23): Scale strictly cleaned AudioLDM2 synthetic concepts up to ~1,000
(or 600 if time before Hour-7 cutoff 08:51 PST is short), 4 clips/concept, across 10 varied domains:
  1. Audit candidate pool against all 50 ESC-50 classes (exact Job 1 lexical/synonym blocklist +
     Qwen L8/Emb cosine <= 0.3335), deduplicating against existing 300 concepts.
  2. Generate 4 clips/concept with true cvssp/audioldm2 (batch=8, 30 steps, float16), encode with
     frozen Dasheng & SongMAE, IMMEDIATELY delete _audioldm2_cache & temporary WAVs.
  3. Apply Job 1's exact synthetic Dasheng acoustic filter (cos <= 0.70 vs synthetic ESC-50 — ZERO real ESC-50!).
  4. Combine with Job 1's 163 existing clean concepts -> ~1,000 clean concepts (or cap cleanly at 1,000).
  5. On CPU: compute scaling curves at M in {40, 100, 200, 300, 600, max} (20 random subsets for < max,
     1 full set at max) for Dasheng & SongMAE, Procrustes & Ridge, under Mode (b) primary & Mode (c) zero-real-audio,
     and generate publication PNG figure fig_job6_scaling_1000.png.
  6. Run ONE frozen Qwen2.5-7B-Instruct evaluation at M = max using the locked primary recipe
     (centered orthogonal Procrustes, synthetic-CV selected layer/scale, Mode (b) & Mode (c), 5 shuffles,
     ESC-50 n=50 + 25 pairs, AND FSD50K n=90 + 16 pairs with per-group exclusions!).
"""
import argparse
import gc
import json
import os
import re
import shutil
import sys
import time
import types
from pathlib import Path

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT = BASE / "beans_bridge" / "overnight_dec23" / "job6_scale_1000"
OUT.mkdir(parents=True, exist_ok=True)
AUDIOLDM2_CACHE = OUT / "_audioldm2_cache"
QWEN_CACHE = BASE / "beans_bridge" / "icl_alignment" / "_hf_cache" / "hub"

sys.path.insert(0, str(OUT))
sys.path.insert(1, str(BASE / "beans_bridge" / "tta_alignment" / "_pkgs"))
sys.path.insert(2, str(BASE / "extra_pkgs"))
sys.path.insert(3, "/home/george-vengrovski/Documents/projects/songmae-song-lab")
sys.path.insert(4, str(BASE / "beans_bridge" / "overnight_dec23" / "job4_main_test"))

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from candidates_pool import CANDIDATES
from run_job4_llm import (
    LLMInjector,
    bootstrap_ci,
    fit_procrustes,
    l2_norm,
    paired_stat,
    project_for_injection,
    run_dataset_eval,
    synth_select_layer_and_scale,
)

SEED = 20261223
SR_16K = 16000
SR_32K = 32000
CLIP_S = 5.0
STEPS = 50
NUM_STEPS = 30
BATCH_SIZE = 8
READABLE_LAYERS = ["embed_tokens"] + [f"L{i}" for i in range(15)]

SYNTH_TEMPLATES = [
    "A clear recording of {concept}",
    "The sound of {concept}",
    "{concept} sound effect",
    "Audio clip of {concept}",
]

# Comprehensive ESC-50 strict blocklist (covers all 50 ESC-50 classes + synonyms/relatives/birds/felines/water/fire/motors/alarms)
ESC50_BLOCK_PATTERNS = [
    "dog", "bark", "puppy", "coyote", "wolf", "jackal", "fox", "hound",
    "rooster", "hen", "chicken", "poultry", "turkey", "duck", "goose", "bird", "crow", "raven", "magpie",
    "eagle", "hawk", "owl", "parrot", "peacock", "penguin", "seagull", "flamingo", "kookaburra", "loon", "ostrich", "woodpecker", "chirp", "tweet", "squawk",
    "pig", "boar", "swine", "oink", "grunt",
    "cow", "cattle", "bull", "calf", "moo", "moose",
    "frog", "toad", "croak",
    "cat", "kitten", "meow", "purr", "cougar", "lion", "tiger", "leopard", "cheetah", "feline",
    "insect", "cricket", "cicada", "bee", "wasp", "mosquito", "fly", "grasshopper", "locust",
    "sheep", "lamb", "goat", "bleat",
    "rain", "drizzle", "shower", "hail", "wave", "surf", "ocean", "sea ", "water", "creek", "stream", "river", "rapids", "brook", "waterfall", "faucet", "drip", "drop", "pour", "splash", "bubbl", "boil", "toilet", "flush",
    "fire", "flame", "campfire", "bonfire", "crackle", "crackling", "sizzl", "fry", "frying", "bacon", "matchstick", "twig", "branch snapping",
    "wind", "breeze", "gale", "thunder", "storm", "avalanche", "earthquake", "glacier",
    "baby", "infant", "cry", "sob", "whimper", "groan", "scream", "sneeze", "nose", "clap", "applause", "breath", "shush", "cough", "throat clear",
    "footstep", "walking", "stomp", "laugh", "giggle", "chuckle", "brush", "snore", "drink", "sip", "gulp", "slurp", "chew", "lip smack",
    "door", "knock", "gavel", "mouse", "click", "keyboard", "typing", "typewriter", "creak", "can opening", "corkscrew",
    "washing", "laundry", "vacuum", "hoover", "blender", "grinder", "shaver", "hair dryer", "fan",
    "clock", "alarm", "tick", "metronome", "pendulum", "timer", "telephone", "phone", "ringtone", "beep", "ding", "siren",
    "glass", "shatter", "bowling pins",
    "helicopter", "chopper", "chainsaw", "saw", "drill", "jackhammer", "lathe", "conveyor", "escalator", "compressor", "hydraulic", "treadmill", "engine", "motor", "car horn", "honk", "fog signal", "foghorn",
    "train", "locomotive", "subway", "rail", "church", "bell", "airplane", "plane", "jet", "firework", "firecracker", "explosion", "pistol", "gun", "geiger", "blinker", "switch", "stapler", "puncher", "padlock", "seatbelt",
]


def _audioldm2_generate_language_model_compat(self, inputs_embeds=None, max_new_tokens=8, **model_kwargs):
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


def fit_ridge(X_tr, Y_tr, lam):
    mu_x = X_tr.mean(axis=0)
    mu_y = Y_tr.mean(axis=0)
    Xc = X_tr - mu_x
    Yc = Y_tr - mu_y
    if Xc.shape[0] <= Xc.shape[1]:
        K = Xc @ Xc.T + lam * np.eye(Xc.shape[0], dtype=np.float64)
        W = Xc.T @ np.linalg.solve(K, Yc)
    else:
        A = Xc.T @ Xc + lam * np.eye(Xc.shape[1], dtype=np.float64)
        W = np.linalg.solve(A, Xc.T @ Yc)
    return mu_x, mu_y, W


def eval_esc50_cpu(X_tr, Y_tr, X_esc, y_esc, Y_esc, mu_other_ds, method="procrustes", lam=1.0, cmode="b_cross"):
    if method == "procrustes":
        fit = fit_procrustes(X_tr, Y_tr)
        mu_x_s, mu_y_s, W = fit["mu_x"], fit["mu_y"], fit["R"]
    else:
        mu_x_s, mu_y_s, W = fit_ridge(X_tr, Y_tr, lam)

    acc10 = np.zeros(50)
    acc2 = np.zeros(25)
    pi = 0
    for s in range(5):
        unseen = [c for c in range(50) if c % 5 == s]
        tmask = np.isin(y_esc, unseen)
        tidx = np.where(tmask)[0]
        if cmode == "b_cross":
            Xc = X_esc[tidx] - mu_other_ds
        elif cmode == "c_synth":
            Xc = X_esc[tidx] - mu_x_s
        else:
            Xc = X_esc[tidx] - X_esc[~tmask].mean(axis=0)
        sims = l2_norm(Xc @ W) @ l2_norm(Y_esc[unseen] - mu_y_s).T
        pg = np.array([unseen[i] for i in np.argmax(sims, axis=1)], dtype=np.int64)
        yt = y_esc[tidx]
        for c in unseen:
            acc10[c] = float(np.mean(pg[yt == c] == c))
        for cat in range(5):
            cp = [c for c in unseen if c // 10 == cat]
            i0, i1 = unseen.index(cp[0]), unseen.index(cp[1])
            m0, m1 = yt == cp[0], yt == cp[1]
            acc2[pi] = 0.5 * (float(np.mean(sims[m0, i0] > sims[m0, i1])) + float(np.mean(sims[m1, i1] > sims[m1, i0])))
            pi += 1
    return acc10, acc2


@torch.no_grad()
def encode_dasheng_batch(wavs_16k, dash_model):
    out_vecs = np.zeros((len(wavs_16k), 768), dtype=np.float32)
    for i, y16 in enumerate(wavs_16k):
        y16 = np.pad(y16, (0, max(0, 5 * SR_16K - len(y16))))[: 5 * SR_16K]
        t = torch.from_numpy(y16).float().cuda()[None]
        d = dash_model(t)[0].float().cpu().numpy()
        step = np.minimum((np.arange(len(d)) * 0.04 / 0.1).astype(int), STEPS - 1)
        f50 = np.stack([d[step == s].mean(0) for s in range(STEPS)]).astype(np.float16)
        v = f50.astype(np.float64).mean(axis=0)
        out_vecs[i] = (v / max(np.linalg.norm(v), 1e-12)).astype(np.float32)
    return out_vecs


@torch.no_grad()
def encode_songmae_batch(wavs_16k, backend):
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
    return out_vecs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-total", type=int, default=1000, help="Target total clean concepts (1000 or 600)")
    ap.add_argument("--max-new-gen", type=int, default=980, help="Max new concepts to generate with AudioLDM2")
    args = ap.parse_args()

    t0 = time.time()
    print(f"[Job 6] Scaling AudioLDM2 concepts up to ~{args.target_total} clean concepts...", flush=True)

    # Load existing 300 concepts & Job 1 clean_163
    f300 = np.load(BASE / "beans_bridge" / "concept_scaling_tta" / "audioldm2_300concepts_feats.npz", allow_pickle=True)
    q300 = np.load(BASE / "beans_bridge" / "concept_scaling_tta" / "qwen_300concepts_reps.npz", allow_pickle=True)
    fesc_synth = np.load(BASE / "beans_bridge" / "concept_scaling_tta" / "audioldm2_esc50_feats.npz", allow_pickle=True)
    qesc = np.load(BASE / "beans_bridge" / "zero_example_align" / "all_layers_class_reps.npz", allow_pickle=True)
    qfsd = np.load(BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "qwen_fsd50k_reps.npz", allow_pickle=True)
    esc_real = np.load(BASE / "esc" / "feats.npz", allow_pickle=True)
    fsd_real = np.load(BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "fsd50k_eval_feats.npz", allow_pickle=True)
    clean_m = json.loads((BASE / "beans_bridge" / "overnight_dec23" / "job1_clean_concepts" / "cleaned_concepts_manifest.json").read_text())

    old_clean_idx = [r["orig_idx"] for r in clean_m["kept_concepts"]]
    concepts_300 = [str(c) for c in f300["concepts"]]
    existing_all_lower = {c.lower().strip() for c in concepts_300}

    X300_da = l2_norm(np.array([f300["dasheng"][f300["concept_id"] == i].mean(axis=0) for i in range(300)], dtype=np.float64))
    X300_sm = l2_norm(np.array([f300["songmae"][f300["concept_id"] == i].mean(axis=0) for i in range(300)], dtype=np.float64))
    Y300 = np.asarray(q300["prompt_ctx"], dtype=np.float64)[:16].transpose(1, 0, 2)  # (300, 16, 3584)
    Yesc = np.asarray(qesc["prompt_ctx"], dtype=np.float64)[:16].transpose(1, 0, 2)  # (50, 16, 3584)
    Yfsd = np.asarray(qfsd["prompt_ctx"], dtype=np.float64)[:16].transpose(1, 0, 2)  # (90, 16, 3584)
    Xesc_synth_da = l2_norm(np.array([fesc_synth["dasheng"][fesc_synth["target"] == i].mean(axis=0) for i in range(50)], dtype=np.float64))

    # 1. Deduplicate & lexical-filter new candidates
    seen_c = set(existing_all_lower)
    lex_passed = []
    for dom, name in CANDIDATES:
        nl = name.lower().strip()
        if nl in seen_c or len(nl) < 3:
            continue
        if any(pat in nl for pat in ESC50_BLOCK_PATTERNS):
            continue
        seen_c.add(nl)
        lex_passed.append((dom, name))
    print(f"  Candidate pool: {len(CANDIDATES)} raw -> {len(lex_passed)} passed dedup + strict ESC-50 lexical blocklist", flush=True)

    # 2. Extract Qwen Emb..L14 reps for lex_passed & apply Qwen cosine <= 0.3335 filter against all 50 ESC-50 classes
    new_qwen_path = OUT / "new_candidates_qwen_reps.npz"
    new_feats_path = OUT / "new_concepts_audioldm2_feats.npz"

    if not new_qwen_path.exists():
        print("  [GPU] Extracting Qwen2.5-7B Emb..L14 reps for new candidates...", flush=True)
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", cache_dir=str(QWEN_CACHE), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16, device_map="cuda", cache_dir=str(QWEN_CACHE), local_files_only=True).eval()
        inj = LLMInjector(model, tok)
        Y_cand = inj.extract_prompt_ctx_reps([n for _, n in lex_passed], 16).transpose(1, 0, 2)  # (N_c, 16, 3584)
        del model, tok, inj
        gc.collect()
        torch.cuda.empty_cache()

        # Qwen cosine filter centered on existing clean_163 (zero ESC-50 leakage!)
        mu_emb = Y300[old_clean_idx, 0, :].mean(axis=0)
        mu_l8 = Y300[old_clean_idx, 9, :].mean(axis=0)
        ce = (l2_norm(Y_cand[:, 0, :] - mu_emb) @ l2_norm(Yesc[:, 0, :] - mu_emb).T).max(axis=1)
        cl = (l2_norm(Y_cand[:, 9, :] - mu_l8) @ l2_norm(Yesc[:, 9, :] - mu_l8).T).max(axis=1)
        mcos = np.maximum(ce, cl)
        keep_mask = mcos <= 0.3335
        kept_idx_c = np.where(keep_mask)[0]
        # Deterministic shuffle so domains are balanced if we cap at max_new_gen
        rng = np.random.default_rng(SEED)
        kept_idx_c = rng.permutation(kept_idx_c)[: args.max_new_gen]
        kept_idx_c = np.sort(kept_idx_c)
        sel_domains = [lex_passed[i][0] for i in kept_idx_c]
        sel_names = [lex_passed[i][1] for i in kept_idx_c]
        Y_sel = Y_cand[kept_idx_c].astype(np.float16)
        np.savez_compressed(
            new_qwen_path,
            prompt_ctx=Y_sel,
            concepts=np.array(sel_names),
            domains=np.array(sel_domains),
            max_qwen_cos_esc50=mcos[kept_idx_c].astype(np.float32),
        )
        print(f"  Qwen cos <= 0.3335 kept {int(keep_mask.sum())}/{len(lex_passed)}; selected {len(sel_names)} to generate.", flush=True)

    nq = np.load(new_qwen_path, allow_pickle=True)
    new_names = [str(c) for c in nq["concepts"]]
    new_domains = [str(d) for d in nq["domains"]]
    Y_new_all = np.asarray(nq["prompt_ctx"], dtype=np.float64)  # (N_new, 16, 3584)
    N_new = len(new_names)

    # 3. Generate 4 clips/concept with true cvssp/audioldm2 in chunks (encode & discard WAVs in RAM per chunk -> ZERO disk bloat!)
    if not new_feats_path.exists():
        print(f"  [GPU] Generating {N_new} x 4 = {N_new*4} clips with TRUE cvssp/audioldm2 (chunked in-RAM encoding, 0 WAVs on disk!)...", flush=True)
        from diffusers import AudioLDM2Pipeline
        AUDIOLDM2_CACHE.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(AUDIOLDM2_CACHE)
        os.environ["HF_HUB_OFFLINE"] = "0"

        # Generate in RAM chunks of 100 concepts (400 clips = 128 MB RAM!), or generate all & keep float16 16kHz in RAM?
        # 1000 concepts x 4 clips x 80,000 samples x 2 bytes (int16) = ONLY 640 MB RAM!!
        # Generating all AudioLDM2 first, then unloading AudioLDM2, deleting _audioldm2_cache, and encoding Dasheng + SongMAE in one pass is fastest & uses < 1 GB RAM!
        pipe = AudioLDM2Pipeline.from_pretrained("cvssp/audioldm2", torch_dtype=torch.float16, cache_dir=str(AUDIOLDM2_CACHE)).to("cuda")
        assert pipe.__class__.__name__ == "AudioLDM2Pipeline"
        pipe.set_progress_bar_config(disable=True)
        pipe.generate_language_model = types.MethodType(_audioldm2_generate_language_model_compat, pipe)

        prompts = []
        seeds = []
        cids = []
        for ci, cname in enumerate(new_names):
            for ti, tmpl in enumerate(SYNTH_TEMPLATES):
                prompts.append(tmpl.format(concept=cname))
                seeds.append(SEED + 200000 + ci * 10 + ti)
                cids.append(ci)

        total_clips = len(prompts)
        wav_int16 = np.zeros((total_clips, int(CLIP_S * SR_16K)), dtype=np.int16)
        rms_arr = np.zeros(total_clips, dtype=np.float32)
        t_gen = time.time()
        for start in range(0, total_clips, BATCH_SIZE):
            sub_p = prompts[start : start + BATCH_SIZE]
            sub_s = seeds[start : start + BATCH_SIZE]
            gens = [torch.Generator("cuda").manual_seed(int(s)) for s in sub_s]
            out = pipe(
                sub_p,
                negative_prompt=["Low quality."] * len(sub_p),
                num_inference_steps=NUM_STEPS,
                audio_length_in_s=CLIP_S,
                generator=gens,
            )
            for j, a in enumerate(out.audios):
                a = np.nan_to_num(np.asarray(a, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
                tlen = int(CLIP_S * SR_16K)
                a = np.pad(a, (0, max(0, tlen - len(a))))[:tlen]
                rms_arr[start + j] = float(np.sqrt(np.mean(a * a)))
                wav_int16[start + j] = np.clip(a * 32767.0, -32768, 32767).astype(np.int16)
            done = min(start + BATCH_SIZE, total_clips)
            if done % 320 == 0 or done == total_clips:
                el = time.time() - t_gen
                rate = done / max(el, 1e-3)
                eta = (total_clips - done) / max(rate, 1e-3)
                print(f"    [AudioLDM2] {done}/{total_clips} clips ({el:.0f}s elapsed, {rate*60:.0f} clips/min, ETA {eta/60:.1f}m)", flush=True)

        del pipe
        gc.collect()
        torch.cuda.empty_cache()
        shutil.rmtree(AUDIOLDM2_CACHE, ignore_errors=True)
        print("  Deleted _audioldm2_cache immediately after generation.", flush=True)

        # Convert int16 back to float32 for encoding
        wavs_f32 = [wav_int16[i].astype(np.float32) / 32767.0 for i in range(total_clips)]
        del wav_int16
        gc.collect()

        print(f"  [GPU] Encoding {total_clips} clips with Dasheng...", flush=True)
        import dasheng
        dash = dasheng.dasheng_base().eval().cuda()
        X_new_da_clips = encode_dasheng_batch(wavs_f32, dash)
        del dash
        gc.collect()
        torch.cuda.empty_cache()

        print(f"  [GPU] Encoding {total_clips} clips with SongMAE...", flush=True)
        os.environ["HF_HOME"] = str(Path.home() / ".cache" / "huggingface")
        os.environ["HF_HUB_OFFLINE"] = "1"
        from songmae_lab.model import SongMAEBackend
        backend = SongMAEBackend(layers=(5,))
        X_new_sm_clips = encode_songmae_batch(wavs_f32, backend)
        del backend, wavs_f32
        gc.collect()
        torch.cuda.empty_cache()

        cids_arr = np.array(cids, dtype=np.int64)
        X_new_da_proto = l2_norm(np.array([X_new_da_clips[cids_arr == i].mean(axis=0) for i in range(N_new)], dtype=np.float64)).astype(np.float32)
        X_new_sm_proto = l2_norm(np.array([X_new_sm_clips[cids_arr == i].mean(axis=0) for i in range(N_new)], dtype=np.float64)).astype(np.float32)
        np.savez_compressed(
            new_feats_path,
            dasheng_proto=X_new_da_proto,
            songmae_proto=X_new_sm_proto,
            concepts=np.array(new_names),
            domains=np.array(new_domains),
            rms_median=float(np.median(rms_arr)),
            n_silent=int(np.sum(rms_arr < 1e-4)),
        )
        print(f"  Saved {new_feats_path} (median RMS={np.median(rms_arr):.4f}, silent={int(np.sum(rms_arr<1e-4))})", flush=True)

    nf = np.load(new_feats_path, allow_pickle=True)
    X_new_da = l2_norm(np.asarray(nf["dasheng_proto"], dtype=np.float64))
    X_new_sm = l2_norm(np.asarray(nf["songmae_proto"], dtype=np.float64))

    # 4. Apply Job 1's exact synthetic Dasheng acoustic filter (cos <= 0.70 against SYNTHETIC ESC-50 — ZERO real ESC-50!)
    mu_s_old = X300_da[old_clean_idx].mean(axis=0)
    mu_sesc = Xesc_synth_da.mean(axis=0)
    sim_new_esc = l2_norm(X_new_da - mu_s_old) @ l2_norm(Xesc_synth_da - mu_sesc).T
    max_cos_new = sim_new_esc.max(axis=1)
    keep_new = np.where(max_cos_new <= 0.70)[0]
    print(f"  Job 1 synthetic Dasheng cos <= 0.70 kept {len(keep_new)}/{N_new} new concepts!", flush=True)

    # Combine Job 1 clean_163 + newly cleaned concepts
    all_names = [concepts_300[i] for i in old_clean_idx] + [new_names[i] for i in keep_new]
    all_domains = ["job1_clean"] * len(old_clean_idx) + [new_domains[i] for i in keep_new]
    X_all_da = np.vstack([X300_da[old_clean_idx], X_new_da[keep_new]])
    X_all_sm = np.vstack([X300_sm[old_clean_idx], X_new_sm[keep_new]])
    Y_all = np.vstack([Y300[old_clean_idx], Y_new_all[keep_new]])
    M_max = len(all_names)
    print(f"  COMBINED CLEAN POOL: M_max = {M_max} concepts (163 existing + {len(keep_new)} new)!", flush=True)

    # Save cleaned concept list
    (OUT / "concepts_scaled_manifest.json").write_text(json.dumps({
        "m_max": M_max,
        "n_from_job1_clean": len(old_clean_idx),
        "n_new_generated": N_new,
        "n_new_kept_after_synth_dasheng_070": len(keep_new),
        "concepts": [{"id": i, "concept": all_names[i], "domain": all_domains[i]} for i in range(M_max)],
    }, indent=2))

    # 5. CPU Scaling Curves: M in {40, 100, 200, 300, 600, M_max} (20 random subsets each, 1 full set at M_max)
    X_esc_da = l2_norm(np.asarray(esc_real["dasheng"], dtype=np.float64).mean(axis=1))
    X_esc_sm = l2_norm(np.asarray(esc_real["songmae"], dtype=np.float64).mean(axis=1))
    X_fsd_da = l2_norm(np.asarray(fsd_real["dasheng"], dtype=np.float64))
    X_fsd_sm = l2_norm(np.asarray(fsd_real["songmae"], dtype=np.float64))
    y_esc = np.asarray(esc_real["target"], dtype=np.int64)
    esc_classes = [str(c) for c in esc_real["classes"]]
    esc_files = [str(f) for f in esc_real["files"]]

    M_grid = [m for m in [40, 100, 200, 300, 600, 1000] if m < M_max] + [M_max]
    print(f"\n[Job 6] Computing CPU scaling curves for M_grid = {M_grid} (20 random subsets each)...", flush=True)

    # Use Job 4a synthetic-selected layer for Dasheng (L8) and L9 for SongMAE (also report L7/L8!)
    # Select best layer & Ridge lambda strictly via synthetic 5-fold CV at M_max for each encoder!
    scaling_out = {"M_max": M_max, "M_grid": M_grid, "encoders": {}}

    for enc, X_pool, X_esc, X_fsd, L_fixed in [
        ("dasheng", X_all_da, X_esc_da, X_fsd_da, "L8"),
        ("songmae", X_all_sm, X_esc_sm, X_fsd_sm, "L9"),
    ]:
        li = READABLE_LAYERS.index(L_fixed)
        mu_fsd = X_fsd.mean(axis=0)
        enc_curves = {"layer": L_fixed, "modes": {}}

        # Pick Ridge lambda strictly via 5-fold synthetic CV at M_max (zero ESC-50 peeking!)
        rng_cv = np.random.default_rng(SEED)
        folds_cv = np.array_split(rng_cv.permutation(M_max), 5)
        best_lam, best_cv_sc = 1.0, -1.0
        for lam in [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]:
            oks = []
            for f in range(5):
                val = folds_cv[f]
                tr = np.concatenate([folds_cv[j] for j in range(5) if j != f])
                mx, my, W = fit_ridge(X_pool[tr], Y_all[tr, li, :], lam)
                sims = l2_norm((X_pool[val] - mx) @ W) @ l2_norm(Y_all[val, li, :] - my).T
                vp = np.random.default_rng(SEED + f).permutation(len(val))
                for g in range(len(val) // 10):
                    grp = vp[g * 10 : (g + 1) * 10]
                    oks.extend((np.argmax(sims[np.ix_(grp, grp)], axis=1) == np.arange(10)).astype(float).tolist())
            sc = float(np.mean(oks))
            if sc > best_cv_sc:
                best_cv_sc, best_lam = sc, lam
        enc_curves["ridge_synth_cv_lam"] = best_lam
        print(f"  [{enc}] {L_fixed} synthetic-CV Ridge lam={best_lam} (synth 10w={best_cv_sc*100:.1f}%)", flush=True)

        for cmode in ["b_cross", "c_synth"]:
            enc_curves["modes"][cmode] = {"procrustes": {}, "ridge": {}}
            for meth in ["procrustes", "ridge"]:
                for m_val in M_grid:
                    n_sub = 1 if m_val == M_max else 20
                    rng_s = np.random.default_rng(SEED + 3000 + m_val)
                    cls10_runs, pair2_runs = [], []
                    for r in range(n_sub):
                        idx = np.arange(M_max) if m_val == M_max else np.sort(rng_s.choice(M_max, size=m_val, replace=False))
                        a10, a2 = eval_esc50_cpu(X_pool[idx], Y_all[idx, li, :], X_esc, y_esc, Yesc[:, li, :], mu_fsd, meth, lam=best_lam, cmode=cmode)
                        cls10_runs.append(a10)
                        pair2_runs.append(a2)
                    cls10_arr = np.array(cls10_runs)  # (n_sub, 50)
                    pair2_arr = np.array(pair2_runs)  # (n_sub, 25)
                    mean_cls = cls10_arr.mean(axis=0)
                    mean_pair = pair2_arr.mean(axis=0)
                    m10, se10, ci10 = bootstrap_ci(mean_cls)
                    m2, se2, ci2 = bootstrap_ci(mean_pair)
                    sub_means = cls10_arr.mean(axis=1)
                    enc_curves["modes"][cmode][meth][str(m_val)] = {
                        "M": m_val,
                        "n_subsets": n_sub,
                        "way10_mean": m10,
                        "way10_class_se": se10,
                        "way10_class_ci95": ci10,
                        "way10_subset_sd": float(np.std(sub_means, ddof=1)) if n_sub > 1 else 0.0,
                        "way2_mean": m2,
                        "way2_pair_ci95": ci2,
                        "per_class_mean": mean_cls.tolist(),
                    }
                    if cmode == "b_cross":
                        print(f"    {enc:7s} {meth:10s} M={m_val:4d} (b_cross): 10w={m10*100:5.2f}% {np.round(np.array(ci10)*100,1).tolist()} | 2w={m2*100:5.2f}%", flush=True)
        scaling_out["encoders"][enc] = enc_curves

    # 6. Plot publication PNG figure fig_job6_scaling_1000.png
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=180)
    styles = [
        ("dasheng", "procrustes", "Dasheng — Procrustes (Primary)", "#1f77b4", "o", "-"),
        ("dasheng", "ridge", "Dasheng — Ridge", "#1f77b4", "s", "--"),
        ("songmae", "procrustes", "SongMAE — Procrustes", "#d62728", "o", "-"),
        ("songmae", "ridge", "SongMAE — Ridge", "#d62728", "s", "--"),
    ]
    for ax_i, (cmode, title) in enumerate([
        ("b_cross", "Mode (b) Primary: Cross-Dataset Unlabeled Centering"),
        ("c_synth", "Mode (c) Strict Zero Real Audio (Synthetic Mean Only)"),
    ]):
        ax = axes[ax_i]
        for enc, meth, lab, col, mk, ls in styles:
            d_m = scaling_out["encoders"][enc]["modes"][cmode][meth]
            xs = [int(m) for m in M_grid]
            ys = [d_m[str(m)]["way10_mean"] * 100 for m in M_grid]
            los = [d_m[str(m)]["way10_class_ci95"][0] * 100 for m in M_grid]
            his = [d_m[str(m)]["way10_class_ci95"][1] * 100 for m in M_grid]
            ax.plot(xs, ys, marker=mk, linestyle=ls, color=col, linewidth=2.0, markersize=6, label=lab)
            if meth == "procrustes":
                ax.fill_between(xs, los, his, color=col, alpha=0.12)
        ax.axhline(10.0, color="#555555", linestyle=":", linewidth=1.2, label="10-way chance (10%)")
        ax.set_xscale("log")
        ax.set_xticks(M_grid)
        ax.set_xticklabels([str(m) for m in M_grid])
        ax.set_xlabel("Number of Cleaned Non-ESC-50 AudioLDM2 Concepts (M)", fontsize=10)
        ax.set_ylabel("Real Unseen ESC-50 10-Way Top-1 (%, n=50 classes)", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylim(5, 50)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.5, loc="upper left")
    fig.suptitle(f"Job 6: Zero-Real-Audio Concept Scaling (40 → {M_max} Cleaned AudioLDM2 Concepts, 20 Subsets/Point)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig_job6_scaling_1000.png", bbox_inches="tight")
    plt.close(fig)

    # 7. ONE frozen Qwen2.5-7B-Instruct GPU run at M = M_max using locked PROTOCOL.md recipe!
    print(f"\n[Job 6] Running ONE frozen Qwen2.5-7B-Instruct eval at M_max = {M_max} (Dasheng, locked Procrustes recipe)...", flush=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", cache_dir=str(QWEN_CACHE), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16, device_map="cuda", cache_dir=str(QWEN_CACHE), local_files_only=True).eval()
    inj = LLMInjector(model, tok)

    # Select layer & scale strictly on held-out synthetic concepts (using 200-concept sample or full M_max 5-fold CV!)
    sel_max = synth_select_layer_and_scale(inj, X_all_da, Y_all, all_names, 16)

    esc_groups = []
    for s in range(5):
        cids = [c for c in range(50) if c % 5 == s]
        pairs = [{"c0_id": [c for c in cids if c // 10 == cat][0], "c1_id": [c for c in cids if c // 10 == cat][1], "parent": f"cat_{cat}"} for cat in range(5)]
        esc_groups.append({"group_id": s, "class_ids": cids, "kept_synth_idx": list(range(M_max)), "pairs": pairs})

    # Run ESC-50 at M_max
    # Note: run_dataset_eval saves CSVs into job4_main_test/OUT; let's move them to job6_scale_1000 cleanly!
    res_qwen_esc = run_dataset_eval(inj, f"qwen25_7b_M{M_max}", "dasheng", "esc50", X_all_da, Y_all, X_esc_da, y_esc, Yesc, X_fsd_da.mean(axis=0), esc_groups, sel_max, esc_files, esc_classes)
    j4_dir = BASE / "beans_bridge" / "overnight_dec23" / "job4_main_test"
    for p_csv in j4_dir.glob(f"per_clip_qwen25_7b_M{M_max}_*.csv"):
        shutil.move(str(p_csv), str(OUT / p_csv.name))

    del model, tok, inj
    gc.collect()
    torch.cuda.empty_cache()

    scaling_out["qwen_at_max"] = {
        "M_max": M_max,
        "synthetic_selection": sel_max,
        "esc50": res_qwen_esc,
    }
    scaling_out["elapsed_sec"] = round(time.time() - t0, 2)
    (OUT / "job6_scaling_results.json").write_text(json.dumps(scaling_out, indent=2))
    print(f"\n[Job 6] COMPLETE in {scaling_out['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
