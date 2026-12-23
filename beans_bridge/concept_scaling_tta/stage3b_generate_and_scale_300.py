"""Stage 3B (GPU AudioLDM2 + Dasheng/SongMAE Encoding + Disk Cleanup + CPU Scaling 40->100->200->300):
1. Loads audited 300 non-ESC-50 concepts & Qwen Emb..L14 reps from Stage 3A.
2. Loads TRUE cvssp/audioldm2 from _audioldm2_cache (float16 CUDA), benchmarks 1 batch, generates
   300 concepts x 4 diverse prompts = 1,200 clips (5.0s, 30 steps, batch=8), verifying non-silent RMS.
3. Encodes all 1,200 clips with frozen Dasheng & SongMAE (exact esc_embed.py preprocessing), saves
   audioldm2_300concepts_feats.npz.
4. IMMEDIATELY deletes _audioldm2_cache AND temporary WAVs, verifying free disk space!
5. Runs strictly zero-peeking CPU scaling (M = 40, 100, 200, 300 synthetic concepts -> real ESC-50):
   - Inner 5-fold CV strictly among the M synthetic concepts selects lambda* and nested readable L* (Emb..L14).
   - Evaluates Ridge & Procrustes on nested L*, L8/L10, and embed_tokens with leakage-free separate centering:
       * Canonical 5 rotating 40/10 splits (10-way, 5-way, 2-way): test split s centered by mean(X_real[other_40_classes])
       * 50-way ESC-50: test fold f centered by mean(X_real[fold != f])
   - Runs 25-shuffle concept control at M = 300 and paired Wilcoxon tests (n=50 classes / n=25 pairs).
   - Saves stage3_synth300_scaling.json.
"""
import gc
import json
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

BASE_DIR = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT_DIR = BASE_DIR / "beans_bridge" / "concept_scaling_tta"
AUDIOLDM2_CACHE = OUT_DIR / "_audioldm2_cache"
TMP_WAV_DIR = OUT_DIR / "_tmp_wavs_300"

os.environ["HF_HOME"] = str(AUDIOLDM2_CACHE)
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, str(OUT_DIR))
sys.path.insert(1, str(BASE_DIR / "beans_bridge" / "tta_alignment" / "_pkgs"))
sys.path.insert(2, str(BASE_DIR / "extra_pkgs"))
sys.path.insert(3, "/home/george-vengrovski/Documents/projects/songmae-song-lab")

import librosa
import numpy as np
import soundfile as sf
import torch

from common_scaling import (
    LAMBDAS,
    READABLE_INDICES,
    decompose_10way_scores,
    l2_norm,
    load_esc50,
    load_esc_qwen_reps,
    make_5_splits,
    paired_wilcoxon,
    save_json,
    summarize_decomp,
    unit_stats,
    wilcoxon_vs_const,
)

REPO_ID = "cvssp/audioldm2"
SR_16K = 16000
SR_32K = 32000
CLIP_S = 5.0
STEPS = 50
NUM_STEPS = 30
BATCH_SIZE = 8

SYNTH_TEMPLATES = [
    "A clear recording of {concept}",
    "The sound of {concept}",
    "{concept} sound effect",
    "Audio clip of {concept}",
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


def load_true_audioldm2():
    from diffusers import AudioLDM2Pipeline

    t0 = time.time()
    print(f"[Stage 3B] Loading {REPO_ID} in float16 from {AUDIOLDM2_CACHE}...", flush=True)
    pipe = AudioLDM2Pipeline.from_pretrained(REPO_ID, torch_dtype=torch.float16).to("cuda")
    assert pipe.__class__.__name__ == "AudioLDM2Pipeline", f"Wrong pipeline: {pipe.__class__.__name__}"
    pipe.set_progress_bar_config(disable=True)
    pipe.generate_language_model = types.MethodType(_audioldm2_generate_language_model_compat, pipe)
    print(f"[Stage 3B] Loaded {pipe.__class__.__name__} in {time.time()-t0:.1f}s", flush=True)
    return pipe


def generate_batch(pipe, prompts, seeds, num_steps=NUM_STEPS):
    gens = [torch.Generator("cuda").manual_seed(int(s)) for s in seeds]
    neg = ["Low quality."] * len(prompts)
    try:
        out = pipe(
            prompts,
            negative_prompt=neg,
            num_inference_steps=num_steps,
            audio_length_in_s=CLIP_S,
            generator=gens,
        )
        batch_audios = list(out.audios)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        batch_audios = []
        for p, s in zip(prompts, seeds):
            out = pipe(
                [p],
                negative_prompt=["Low quality."],
                num_inference_steps=num_steps,
                audio_length_in_s=CLIP_S,
                generator=torch.Generator("cuda").manual_seed(int(s)),
            )
            batch_audios.append(out.audios[0])
    target_len = int(CLIP_S * SR_16K)
    clean = []
    for a in batch_audios:
        a = np.asarray(a, dtype=np.float32).reshape(-1)
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
        if len(a) < target_len:
            a = np.pad(a, (0, target_len - len(a)))
        else:
            a = a[:target_len]
        clean.append(a)
    return clean


def save_wav16(path, audio_f32):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(audio_f32, -1.0, 1.0), SR_16K, subtype="PCM_16")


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


@torch.no_grad()
def encode_dasheng_exact(wavs_16k, dash_model):
    frames_50 = np.zeros((len(wavs_16k), STEPS, 768), dtype=np.float16)
    for i, y16 in enumerate(wavs_16k):
        y16 = np.asarray(y16, dtype=np.float32)
        y16 = np.pad(y16, (0, max(0, 5 * SR_16K - len(y16))))[: 5 * SR_16K]
        t = torch.from_numpy(y16).float().cuda()[None]
        d = dash_model(t)[0].float().cpu().numpy()
        step = np.minimum((np.arange(len(d)) * 0.04 / 0.1).astype(int), STEPS - 1)
        frames_50[i] = np.stack([d[step == s].mean(0) for s in range(STEPS)]).astype(np.float16)
    return l2_norm(frames_50.astype(np.float64).mean(axis=1))


@torch.no_grad()
def encode_songmae_exact(wavs_16k, backend):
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
    return l2_norm(frames_50.astype(np.float64).mean(axis=1))


class FastSVDFit:
    """Caches SVD of centered X_tr for rapid multi-layer, multi-lambda Ridge & Procrustes."""

    def __init__(self, X_tr):
        self.mu_x = X_tr.mean(axis=0)
        self.Xc = X_tr - self.mu_x
        U, s, Vt = np.linalg.svd(self.Xc, full_matrices=False)
        self.U = U
        self.s = s
        self.Vt = Vt
        self.Xc_norm2 = float(np.sum(self.Xc ** 2))

    def prep_eval(self, X_val_c):
        Xv_V = X_val_c @ self.Vt.T
        M_val = {lam: Xv_V * (self.s / (self.s ** 2 + lam))[None, :] for lam in LAMBDAS}
        return Xv_V, M_val

    def ridge_preds_c(self, M_val, Y_tr, lam):
        mu_y = Y_tr.mean(axis=0)
        Yc = Y_tr - mu_y
        return mu_y, M_val[lam] @ (self.U.T @ Yc)

    def proc_preds_c(self, Xv_V, Y_tr):
        mu_y = Y_tr.mean(axis=0)
        Yc = Y_tr - mu_y
        S_mat = self.s[:, None] * (self.U.T @ Yc)
        A, sig, Bt = np.linalg.svd(S_mat, full_matrices=False)
        rk = int(np.sum(sig > 1e-9 * sig[0])) if len(sig) > 0 and sig[0] > 0 else 0
        if rk == 0:
            return mu_y, np.zeros((Xv_V.shape[0], Y_tr.shape[1]), dtype=np.float64)
        scale = float(np.sum(sig[:rk]) / max(self.Xc_norm2, 1e-12))
        return mu_y, (Xv_V @ A[:, :rk]) @ Bt[:rk, :] * scale


def eval_subset_synth_to_real(
    X_synth,
    cid_synth,
    synth_reps_p16,
    esc_reps_p16,
    X_real_split_c,
    X_real_fold_c,
    y_real,
    splits,
    chosen_cids,
    fixed_li,
    rng,
    shuffle_targets=False,
):
    """Strictly inside chosen_cids (size M):
      1. 5-fold concept-wise inner CV among the M synthetic concepts selects best lambda*(l) and best layer L* in Emb..L14.
         (ZERO peeking at real ESC-50!)
      2. Fit on all M synthetic concepts -> evaluate on REAL ESC-50 using leakage-free centered X_real_split_c (10-way/5-way/2-way)
         and X_real_fold_c (50-way).
    """
    M = len(chosen_cids)
    chosen_arr = np.array(chosen_cids, dtype=np.int64)
    if shuffle_targets:
        target_map = {int(c): int(t) for c, t in zip(chosen_arr, rng.permutation(chosen_arr))}
    else:
        target_map = {int(c): int(c) for c in chosen_arr}

    # Partition M concepts into 5 inner folds
    perm_c = rng.permutation(chosen_arr)
    fold_cids = [perm_c[f::5] for f in range(5)]

    # Precompute inner SVDs
    inner_data = []
    for f in range(5):
        vc = fold_cids[f]
        tc = np.setdiff1d(chosen_arr, vc)
        tr_m = np.isin(cid_synth, tc)
        va_m = np.isin(cid_synth, vc)
        X_tr, c_tr = X_synth[tr_m], cid_synth[tr_m]
        X_va, c_va = X_synth[va_m], cid_synth[va_m]
        fit = FastSVDFit(X_tr)
        Xv_V, M_val = fit.prep_eval(X_va - fit.mu_x)
        # Map training and validation concept IDs through target_map
        y_tr_t = np.array([target_map[int(c)] for c in c_tr], dtype=np.int64)
        vc_t = np.array([target_map[int(c)] for c in vc], dtype=np.int64)
        c2l = {int(c): i for i, c in enumerate(vc)}
        true_l = np.array([c2l[int(c)] for c in c_va], dtype=np.int64)
        inner_data.append((fit, Xv_V, M_val, y_tr_t, vc_t, true_l))

    # Inner 5-fold CV strictly on synthetic concepts across Emb..L14
    inner_r_acc = np.zeros(len(READABLE_INDICES), dtype=np.float64)
    inner_r_marg = np.zeros(len(READABLE_INDICES), dtype=np.float64)
    inner_p_acc = np.zeros(len(READABLE_INDICES), dtype=np.float64)
    inner_p_marg = np.zeros(len(READABLE_INDICES), dtype=np.float64)
    best_lam = np.zeros(len(READABLE_INDICES), dtype=np.float64)

    for li in READABLE_INDICES:
        sv = synth_reps_p16[li]
        lam_acc = {lam: [] for lam in LAMBDAS}
        lam_marg = {lam: [] for lam in LAMBDAS}
        p_acc, p_marg = [], []
        for fit, Xv_V, M_val, y_tr_t, vc_t, true_l in inner_data:
            Y_tr = sv[y_tr_t]
            cand = sv[vc_t]
            K_val = len(vc_t)
            # Procrustes
            mu_yp, Yh_p = fit.proc_preds_c(Xv_V, Y_tr)
            sc_p = l2_norm(Yh_p) @ l2_norm(cand - mu_yp[None, :]).T
            p_acc.append(float(np.mean(np.argmax(sc_p, axis=1) == true_l)))
            t_s = sc_p[np.arange(len(sc_p)), true_l]
            o_s = (sc_p.sum(axis=1) - t_s) / max(K_val - 1, 1)
            p_marg.append(float(np.mean(t_s - o_s)))
            # Ridge
            for lam in LAMBDAS:
                mu_yr, Yh_r = fit.ridge_preds_c(M_val, Y_tr, lam)
                sc_r = l2_norm(Yh_r) @ l2_norm(cand - mu_yr[None, :]).T
                lam_acc[lam].append(float(np.mean(np.argmax(sc_r, axis=1) == true_l)))
                t_s = sc_r[np.arange(len(sc_r)), true_l]
                o_s = (sc_r.sum(axis=1) - t_s) / max(K_val - 1, 1)
                lam_marg[lam].append(float(np.mean(t_s - o_s)))
        # Select lambda maximizing held-out synthetic fold Top-1 (+ small margin tie-break)
        bl = max(LAMBDAS, key=lambda l: (float(np.mean(lam_acc[l])) + 0.05 * float(np.mean(lam_marg[l]))))
        best_lam[li] = bl
        inner_r_acc[li] = float(np.mean(lam_acc[bl]))
        inner_r_marg[li] = float(np.mean(lam_marg[bl]))
        inner_p_acc[li] = float(np.mean(p_acc))
        inner_p_marg[li] = float(np.mean(p_marg))

    r_nested_li = int(np.argmax(inner_r_acc + 0.05 * inner_r_marg))
    p_nested_li = int(np.argmax(inner_p_acc + 0.05 * inner_p_marg))

    # Outer fit on ALL M synthetic concepts
    all_m = np.isin(cid_synth, chosen_arr)
    X_all = X_synth[all_m]
    y_all_t = np.array([target_map[int(c)] for c in cid_synth[all_m]], dtype=np.int64)
    ofit = FastSVDFit(X_all)

    # Precompute projections for leakage-free centered real ESC-50:
    # 1) Split-centered (for 10-way / 5-way / 2-way on canonical 5 splits)
    Xv_V_split, M_split = ofit.prep_eval(X_real_split_c)
    # 2) Fold-centered (for 50-way on all 2,000 clips)
    Xv_V_fold, M_fold = ofit.prep_eval(X_real_fold_c)

    def eval_layer_on_real(li, method):
        sv = synth_reps_p16[li]
        ev = esc_reps_p16[li]
        Y_tr = sv[y_all_t]
        if method == "ridge":
            lam = float(best_lam[li])
            mu_y, Yh_sp = ofit.ridge_preds_c(M_split, Y_tr, lam)
            _, Yh_fd = ofit.ridge_preds_c(M_fold, Y_tr, lam)
        else:
            mu_y, Yh_sp = ofit.proc_preds_c(Xv_V_split, Y_tr)
            _, Yh_fd = ofit.proc_preds_c(Xv_V_fold, Y_tr)

        ev_c = l2_norm(ev - mu_y[None, :])
        # 10-way scores per split
        sc_10 = np.zeros((2000, 10), dtype=np.float64)
        Yh_sp_u = l2_norm(Yh_sp)
        for sp in splits:
            idx = sp["unseen_idx"]
            cand = ev_c[sp["unseen_classes"]]
            sc_10[idx] = Yh_sp_u[idx] @ cand.T
        dec = decompose_10way_scores(sc_10, y_real, splits)

        # 50-way scores fold-centered
        sc_50 = l2_norm(Yh_fd) @ ev_c.T
        pred_50 = np.argmax(sc_50, axis=1)
        acc50_cls = np.array([float(np.mean(pred_50[y_real == c] == c)) for c in range(50)], dtype=np.float64)
        top5_50 = float(np.mean([y_real[i] in np.argsort(-sc_50[i])[:5] for i in range(2000)]))
        dec["acc50_cls"] = acc50_cls
        dec["top5_50way"] = top5_50
        return dec

    arms = dict(
        ridge_nested_read=eval_layer_on_real(r_nested_li, "ridge"),
        proc_nested_read=eval_layer_on_real(p_nested_li, "procrustes"),
        ridge_fixed=eval_layer_on_real(fixed_li, "ridge"),
        proc_fixed=eval_layer_on_real(fixed_li, "procrustes"),
        ridge_embed=eval_layer_on_real(0, "ridge"),
        proc_embed=eval_layer_on_real(0, "procrustes"),
    )
    meta = dict(
        r_nested_li=r_nested_li,
        r_nested_lam=float(best_lam[r_nested_li]),
        r_nested_inner_acc=float(inner_r_acc[r_nested_li]),
        r_nested_inner_marg=float(inner_r_marg[r_nested_li]),
        p_nested_li=p_nested_li,
        p_nested_inner_acc=float(inner_p_acc[p_nested_li]),
        p_nested_inner_marg=float(inner_p_marg[p_nested_li]),
        r_fixed_lam=float(best_lam[fixed_li]),
        r_embed_lam=float(best_lam[0]),
        inner_r_acc_all16=inner_r_acc.tolist(),
        inner_r_marg_all16=inner_r_marg.tolist(),
        best_lam_all16=best_lam.tolist(),
    )
    return arms, meta, eval_layer_on_real


def aggregate_synth_subsets(decomp_list, layer_hist=None):
    R = len(decomp_list)
    acc10_mat = np.stack([d["acc10_cls"] for d in decomp_list], axis=0)
    cat5p_mat = np.stack([d["cat5_pred_cls"] for d in decomp_list], axis=0)
    cat5s_mat = np.stack([d["cat5_sum_cls"] for d in decomp_list], axis=0)
    acc2p_mat = np.stack([d["acc2_pair"] for d in decomp_list], axis=0)
    acc50_mat = np.stack([d["acc50_cls"] for d in decomp_list], axis=0)

    cls10_bar = acc10_mat.mean(axis=0)
    cls5p_bar = cat5p_mat.mean(axis=0)
    cls5s_bar = cat5s_mat.mean(axis=0)
    pair2_bar = acc2p_mat.mean(axis=0)
    cls50_bar = acc50_mat.mean(axis=0)

    s10 = unit_stats(cls10_bar, seed=11)
    s5p = unit_stats(cls5p_bar, seed=22)
    s5s = unit_stats(cls5s_bar, seed=33)
    s2p = unit_stats(pair2_bar, seed=44)
    s50 = unit_stats(cls50_bar, seed=55)

    s10["subset_sd"] = float(np.std(acc10_mat.mean(axis=1), ddof=1)) if R > 1 else 0.0
    s5p["subset_sd"] = float(np.std(cat5p_mat.mean(axis=1), ddof=1)) if R > 1 else 0.0
    s2p["subset_sd"] = float(np.std(acc2p_mat.mean(axis=1), ddof=1)) if R > 1 else 0.0
    s50["subset_sd"] = float(np.std(acc50_mat.mean(axis=1), ddof=1)) if R > 1 else 0.0

    s10["p_vs_10"] = wilcoxon_vs_const(cls10_bar, 0.1)
    s5p["p_vs_20"] = wilcoxon_vs_const(cls5p_bar, 0.2)
    s2p["p_vs_50"] = wilcoxon_vs_const(pair2_bar, 0.5)
    s50["p_vs_02"] = wilcoxon_vs_const(cls50_bar, 0.02)

    out = dict(
        n_subsets=R,
        top1_10way=s10,
        cat5_from_pred=s5p,
        cat5_from_catsum=s5s,
        way2_n25=s2p,
        top1_50way=s50,
        top5_50way=float(np.mean([d["top5_50way"] for d in decomp_list])),
        top3_10way=float(np.mean([d["top3_10way"] for d in decomp_list])),
        mean_rank_10way=float(np.mean([d["mean_rank_10way"] for d in decomp_list])),
        _cls10_bar=cls10_bar,
        _cls5p_bar=cls5p_bar,
        _pair2_bar=pair2_bar,
        _cls50_bar=cls50_bar,
    )
    if layer_hist is not None:
        out["selected_layer_counts"] = layer_hist
    return out


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    audit_meta = json.loads((OUT_DIR / "concepts_300_audited.json").read_text())
    concepts_300 = [x["concept"] for x in audit_meta["concepts_300"]]
    assert len(concepts_300) == 300

    feats_path = OUT_DIR / "audioldm2_300concepts_feats.npz"
    if feats_path.exists():
        print(f"[Stage 3B] Found cached {feats_path}, skipping generation...", flush=True)
        z = np.load(feats_path, allow_pickle=True)
        synth_dash = z["dasheng"].astype(np.float64)
        synth_song = z["songmae"].astype(np.float64)
        synth_cid = z["concept_id"].astype(np.int64)
        rms_arr = z["rms"].astype(np.float64)
    else:
        wav_paths, prompts, seeds, cids = [], [], [], []
        for cid, cname in enumerate(concepts_300):
            for tid, tmpl in enumerate(SYNTH_TEMPLATES):
                wav_paths.append(TMP_WAV_DIR / f"c{cid:03d}_t{tid}.wav")
                prompts.append(tmpl.format(concept=cname))
                seeds.append(300000 + cid * 100 + tid)
                cids.append(cid)

        need = [(p, pr, sd) for p, pr, sd in zip(wav_paths, prompts, seeds) if not p.exists()]
        if need:
            pipe = load_true_audioldm2()
            t_gen = time.time()
            print(
                f"[Stage 3B] Generating {len(need)} clips (300 concepts x 4 templates, steps={NUM_STEPS}, batch={BATCH_SIZE})...",
                flush=True,
            )
            for b_idx, start in enumerate(range(0, len(need), BATCH_SIZE)):
                tb = time.time()
                chunk = need[start : start + BATCH_SIZE]
                wavs = generate_batch(pipe, [x[1] for x in chunk], [x[2] for x in chunk], num_steps=NUM_STEPS)
                for (path, prompt, seed), wav in zip(chunk, wavs):
                    rms = float(np.sqrt(np.mean(wav ** 2)))
                    retry = 0
                    while (not np.isfinite(wav).all() or rms < 1e-4) and retry < 3:
                        retry += 1
                        wav = generate_batch(pipe, [prompt], [seed + retry * 99991], num_steps=NUM_STEPS)[0]
                        rms = float(np.sqrt(np.mean(wav ** 2)))
                    assert np.isfinite(wav).all() and rms >= 1e-4, f"Silent clip for {prompt}: rms={rms}"
                    save_wav16(path, wav)
                done = min(start + BATCH_SIZE, len(need))
                if b_idx == 0:
                    bt = time.time() - tb
                    est_min = (bt / len(chunk)) * len(need) / 60.0
                    print(
                        f"  [Benchmark] Batch 1 ({len(chunk)} clips) took {bt:.2f}s ({bt/len(chunk):.2f}s/clip) "
                        f"-> projected total {est_min:.1f} min",
                        flush=True,
                    )
                elif done % 120 == 0 or done == len(need):
                    dt = time.time() - t_gen
                    print(f"  Generated {done}/{len(need)} clips ({dt:.1f}s, {dt/done:.2f}s/clip)", flush=True)
            del pipe
            gc.collect()
            torch.cuda.empty_cache()

        # Load and audit RMS
        wavs_all = [load_wav16(p) for p in wav_paths]
        rms_arr = np.array([float(np.sqrt(np.mean(w ** 2))) for w in wavs_all], dtype=np.float64)
        max_arr = np.array([float(np.max(np.abs(w))) for w in wavs_all], dtype=np.float64)
        assert int(np.sum(rms_arr < 1e-4)) == 0, "Found silent clips!"
        print(
            f"[Stage 3B] RMS audit (1200 clips): min={rms_arr.min():.5f}, median={np.median(rms_arr):.4f}, max={rms_arr.max():.4f}",
            flush=True,
        )
        synth_cid = np.array(cids, dtype=np.int64)

        # Encode with frozen Dasheng
        print("[Stage 3B] Encoding 1,200 clips with frozen Dasheng...", flush=True)
        import dasheng
        dash = dasheng.dasheng_base().eval().cuda()
        synth_dash = encode_dasheng_exact(wavs_all, dash)
        del dash
        gc.collect()
        torch.cuda.empty_cache()

        # Encode with frozen SongMAE (offline from default HF cache)
        print("[Stage 3B] Encoding 1,200 clips with frozen SongMAE...", flush=True)
        os.environ["HF_HOME"] = str(Path.home() / ".cache" / "huggingface")
        os.environ["HF_HUB_OFFLINE"] = "1"
        from songmae_lab.model import SongMAEBackend
        backend = SongMAEBackend(layers=(5,))
        synth_song = encode_songmae_exact(wavs_all, backend)
        del backend
        gc.collect()
        torch.cuda.empty_cache()

        np.savez_compressed(
            feats_path,
            dasheng=synth_dash.astype(np.float32),
            songmae=synth_song.astype(np.float32),
            concept_id=synth_cid,
            concepts=np.array(concepts_300),
            prompts=np.array(prompts),
            rms=rms_arr.astype(np.float32),
            max_abs=max_arr.astype(np.float32),
        )
        assert feats_path.exists() and synth_dash.shape == (1200, 768) and synth_song.shape == (1200, 1536)
        print(f"[Stage 3B] Saved {feats_path} ({feats_path.stat().st_size/1e6:.2f} MB)", flush=True)

    # IMMEDIATELY delete _audioldm2_cache and raw temporary WAVs!
    for d in [TMP_WAV_DIR, AUDIOLDM2_CACHE]:
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
            print(f"[Disk Hygiene] Deleted {d}", flush=True)
    df_out = subprocess.check_output(["df", "-h", "."], text=True).strip()
    print(f"[Disk Hygiene] df -h .:\n{df_out}\n", flush=True)

    # ==========================================================================
    # CPU Scaling Analysis: M in {40, 100, 200, 300} Synthetic Concepts -> Real ESC-50
    # ==========================================================================
    X_real_dict, y_real, fold_real, _, esc_classes = load_esc50()
    splits = make_5_splits(y_real)
    esc_reps_29, _, layer_names = load_esc_qwen_reps()
    q300 = np.load(OUT_DIR / "qwen_300concepts_reps.npz", allow_pickle=True)
    synth_reps_16 = q300["prompt_ctx"].astype(np.float64)
    read_names = [layer_names[i] for i in READABLE_INDICES]

    # Joint orthonormal basis per layer (exact speedup across 300 synth + 50 ESC-50 vectors)
    synth_p16, esc_p16 = [], []
    for li in READABLE_INDICES:
        su = l2_norm(synth_reps_16[li])
        eu = l2_norm(esc_reps_29[li])
        comb = np.vstack([su, eu])
        _, sy, vty = np.linalg.svd(comb, full_matrices=False)
        rk = int(np.sum(sy > 1e-12 * sy[0]))
        Q = vty[:rk].T
        synth_p16.append(su @ Q)
        esc_p16.append(eu @ Q)

    FIXED_LI = dict(dasheng=read_names.index("L8"), songmae=read_names.index("L10"))
    M_GRID = [(40, 25), (100, 25), (200, 25), (300, 1)]
    ARMS = ["ridge_nested_read", "proc_nested_read", "ridge_fixed", "proc_fixed", "ridge_embed", "proc_embed"]

    results = dict(
        description="Stage 3: AudioLDM2 300 Non-ESC-50 Audited Concepts -> Real Unseen ESC-50 Scaling (M=40,100,200,300)",
        tta_model=REPO_ID,
        n_concepts_total=300,
        clips_per_concept=4,
        total_synth_clips=1200,
        num_inference_steps=NUM_STEPS,
        audio_rms_stats=dict(min=float(rms_arr.min()), median=float(np.median(rms_arr)), max=float(rms_arr.max())),
        fixed_layers=dict(dasheng="L8", songmae="L10"),
        readable_pool=read_names,
        encoders={},
    )

    for enc_name, X_synth in [("dasheng", synth_dash), ("songmae", synth_song)]:
        t_enc = time.time()
        X_real = X_real_dict[enc_name]
        fixed_li = FIXED_LI[enc_name]
        print(f"\n[Stage 3B CPU] === {enc_name.upper()} (fixed layer={read_names[fixed_li]}) ===", flush=True)

        # Precompute strictly leakage-free centered real ESC-50 matrices:
        # 1) Split-centered: for clip in split s unseen, subtract mean(X_real[other_40_classes])
        X_real_split_c = np.zeros_like(X_real)
        for sp in splits:
            mu_other40 = X_real[sp["seen_idx"]].mean(axis=0)
            X_real_split_c[sp["unseen_idx"]] = X_real[sp["unseen_idx"]] - mu_other40
        # 2) Fold-centered: for clip in fold f, subtract mean(X_real[fold != f])
        X_real_fold_c = np.zeros_like(X_real)
        for f in sorted(np.unique(fold_real)):
            te_m = fold_real == f
            mu_other_folds = X_real[~te_m].mean(axis=0)
            X_real_fold_c[te_m] = X_real[te_m] - mu_other_folds

        enc_out = dict(by_M={}, m300_layer_curve={}, m300_shuffled_25={}, paired_scaling_tests={})
        cached_bars = {}

        for M, n_sub in M_GRID:
            tm = time.time()
            decomps_by_arm = {a: [] for a in ARMS}
            r_lhist, p_lhist = {}, {}
            inner_accs_r, inner_margs_r = [], []
            m300_meta = None
            m300_eval_fn = None

            for r in range(n_sub):
                rng = np.random.default_rng(500000 + (0 if enc_name == "dasheng" else 50000) + M * 100 + r)
                if M == 300:
                    chosen = np.arange(300, dtype=np.int64)
                else:
                    chosen = np.sort(rng.choice(300, size=M, replace=False))
                arms_r, meta_r, eval_fn = eval_subset_synth_to_real(
                    X_synth, synth_cid, synth_p16, esc_p16, X_real_split_c, X_real_fold_c,
                    y_real, splits, chosen, fixed_li, rng, shuffle_targets=False
                )
                for a in ARMS:
                    decomps_by_arm[a].append(arms_r[a])
                rn = read_names[meta_r["r_nested_li"]]
                pn = read_names[meta_r["p_nested_li"]]
                r_lhist[rn] = r_lhist.get(rn, 0) + 1
                p_lhist[pn] = p_lhist.get(pn, 0) + 1
                inner_accs_r.append(meta_r["r_nested_inner_acc"])
                inner_margs_r.append(meta_r["r_nested_inner_marg"])
                if M == 300:
                    m300_meta = meta_r
                    m300_eval_fn = eval_fn

            m_key = f"M{M}"
            m_entry = dict(
                M=M,
                n_synth_clips=M * 4,
                n_subsets=n_sub,
                inner_synth_cv_acc_mean=float(np.mean(inner_accs_r)),
                inner_synth_cv_marg_mean=float(np.mean(inner_margs_r)),
                arms={},
            )
            for a in ARMS:
                lh = r_lhist if a == "ridge_nested_read" else (p_lhist if a == "proc_nested_read" else None)
                agg = aggregate_synth_subsets(decomps_by_arm[a], lh)
                cached_bars[(m_key, a)] = (
                    agg.pop("_cls10_bar"),
                    agg.pop("_cls5p_bar"),
                    agg.pop("_pair2_bar"),
                    agg.pop("_cls50_bar"),
                )
                m_entry["arms"][a] = agg

            if M == 300:
                m_entry["m300_selected"] = dict(
                    ridge_nested_layer=read_names[m300_meta["r_nested_li"]],
                    ridge_nested_li=m300_meta["r_nested_li"],
                    ridge_nested_lam=m300_meta["r_nested_lam"],
                    ridge_nested_inner_acc=m300_meta["r_nested_inner_acc"],
                    ridge_nested_inner_marg=m300_meta["r_nested_inner_marg"],
                    proc_nested_layer=read_names[m300_meta["p_nested_li"]],
                    proc_nested_li=m300_meta["p_nested_li"],
                    ridge_fixed_lam=m300_meta["r_fixed_lam"],
                    ridge_embed_lam=m300_meta["r_embed_lam"],
                )
                # Full Emb..L14 layer curve at M=300 (strictly diagnostic; nested selection never peeks at this!)
                for li in READABLE_INDICES:
                    dec_l = m300_eval_fn(li, "ridge")
                    enc_out["m300_layer_curve"][read_names[li]] = dict(
                        inner_synth_cv_acc=float(m300_meta["inner_r_acc_all16"][li]),
                        inner_synth_cv_marg=float(m300_meta["inner_r_marg_all16"][li]),
                        best_lam=float(m300_meta["best_lam_all16"][li]),
                        real_10way=float(dec_l["acc10_cls"].mean()),
                        real_5way=float(dec_l["cat5_pred_cls"].mean()),
                        real_2way=float(dec_l["acc2_pair"].mean()),
                        real_50way=float(dec_l["acc50_cls"].mean()),
                    )

            enc_out["by_M"][m_key] = m_entry
            rn = m_entry["arms"]["ridge_nested_read"]
            rf = m_entry["arms"]["ridge_fixed"]
            re = m_entry["arms"]["ridge_embed"]
            pn = m_entry["arms"]["proc_nested_read"]
            print(
                f"  {m_key:4s} ({time.time()-tm:4.1f}s) | "
                f"Ridge-Nested: 10w={rn['top1_10way']['mean']*100:5.2f}±{rn['top1_10way']['se']*100:4.2f}% (sd={rn['top1_10way']['subset_sd']*100:4.2f}) "
                f"5w={rn['cat5_from_pred']['mean']*100:5.2f}% 2w={rn['way2_n25']['mean']*100:5.2f}% (p50={rn['way2_n25']['p_vs_50']:.3g}) "
                f"50w={rn['top1_50way']['mean']*100:5.2f}% | "
                f"Ridge-{read_names[fixed_li]}={rf['top1_10way']['mean']*100:5.2f}% | "
                f"Ridge-Emb={re['top1_10way']['mean']*100:5.2f}% | "
                f"Proc-Nested={pn['top1_10way']['mean']*100:5.2f}%",
                flush=True,
            )

        # 25-shuffle concept control at M = 300
        ts = time.time()
        shuf_decomps = {a: [] for a in ["ridge_nested_read", "ridge_fixed", "ridge_embed", "proc_nested_read"]}
        all_300 = np.arange(300, dtype=np.int64)
        for k in range(25):
            rng = np.random.default_rng(900000 + (0 if enc_name == "dasheng" else 50000) + k)
            arms_s, _, _ = eval_subset_synth_to_real(
                X_synth, synth_cid, synth_p16, esc_p16, X_real_split_c, X_real_fold_c,
                y_real, splits, all_300, fixed_li, rng, shuffle_targets=True
            )
            for a in shuf_decomps:
                shuf_decomps[a].append(arms_s[a])

        for a, dlist in shuf_decomps.items():
            agg_s = aggregate_synth_subsets(dlist)
            s10_bar = agg_s.pop("_cls10_bar")
            s5_bar = agg_s.pop("_cls5p_bar")
            s2_bar = agg_s.pop("_pair2_bar")
            s50_bar = agg_s.pop("_cls50_bar")
            r10_bar, r5_bar, r2_bar, r50_bar = cached_bars[("M300", a)]
            agg_s["p_M300_vs_shuf_10way_n50"] = paired_wilcoxon(r10_bar, s10_bar)
            agg_s["p_M300_vs_shuf_5way_n50"] = paired_wilcoxon(r5_bar, s5_bar)
            agg_s["p_M300_vs_shuf_2way_n25"] = paired_wilcoxon(r2_bar, s2_bar)
            agg_s["p_M300_vs_shuf_50way_n50"] = paired_wilcoxon(r50_bar, s50_bar)
            enc_out["m300_shuffled_25"][a] = agg_s
        sh_rn = enc_out["m300_shuffled_25"]["ridge_nested_read"]
        print(
            f"  [M300 SHUF 25x] ({time.time()-ts:.1f}s) Ridge-Nested null: "
            f"10w={sh_rn['top1_10way']['mean']*100:.2f}% (p={sh_rn['p_M300_vs_shuf_10way_n50']:.2e}) | "
            f"5w={sh_rn['cat5_from_pred']['mean']*100:.2f}% (p={sh_rn['p_M300_vs_shuf_5way_n50']:.2e}) | "
            f"2w={sh_rn['way2_n25']['mean']*100:.2f}% (p={sh_rn['p_M300_vs_shuf_2way_n25']:.2e}) | "
            f"50w={sh_rn['top1_50way']['mean']*100:.2f}% (p={sh_rn['p_M300_vs_shuf_50way_n50']:.2e})",
            flush=True,
        )

        # Paired scaling tests across M = 40 -> 100 -> 200 -> 300
        for a in ["ridge_nested_read", "ridge_fixed", "ridge_embed", "proc_nested_read"]:
            pt = {}
            for m_hi, m_lo in [("M100", "M40"), ("M200", "M100"), ("M300", "M200"), ("M300", "M40")]:
                hi10, _, hi2, hi50 = cached_bars[(m_hi, a)]
                lo10, _, lo2, lo50 = cached_bars[(m_lo, a)]
                pt[f"{m_hi}_vs_{m_lo}"] = dict(
                    delta_10way=float(np.mean(hi10 - lo10)),
                    p_10way_n50=paired_wilcoxon(hi10, lo10),
                    delta_2way=float(np.mean(hi2 - lo2)),
                    p_2way_n25=paired_wilcoxon(hi2, lo2),
                    delta_50way=float(np.mean(hi50 - lo50)),
                    p_50way_n50=paired_wilcoxon(hi50, lo50),
                )
            enc_out["paired_scaling_tests"][a] = pt

        print(f"  [{enc_name}] Paired scaling tests (Ridge-Nested):", flush=True)
        for k, v in enc_out["paired_scaling_tests"]["ridge_nested_read"].items():
            print(
                f"    {k:14s}: Δ10w={v['delta_10way']*100:+6.2f} pts (p={v['p_10way_n50']:.3e}) | "
                f"Δ2w={v['delta_2way']*100:+6.2f} pts (p={v['p_2way_n25']:.3e}) | "
                f"Δ50w={v['delta_50way']*100:+6.2f} pts (p={v['p_50way_n50']:.3e})",
                flush=True,
            )

        # Print M=300 selected layer & inner CV summary
        ms = enc_out["by_M"]["M300"]["m300_selected"]
        print(
            f"  [{enc_name}] M=300 strictly synthetic-CV selected: "
            f"Ridge L*={ms['ridge_nested_layer']} (lam={ms['ridge_nested_lam']}, inner_acc={ms['ridge_nested_inner_acc']*100:.2f}%, marg={ms['ridge_nested_inner_marg']:.4f}) | "
            f"Proc L*={ms['proc_nested_layer']}",
            flush=True,
        )

        results["encoders"][enc_name] = enc_out
        print(f"[{enc_name}] Finished Stage 3B CPU in {time.time()-t_enc:.1f}s", flush=True)

    results["elapsed_seconds"] = round(time.time() - t0, 1)
    save_json(OUT_DIR / "stage3_synth300_scaling.json", results)
    print(f"\n[Stage 3B DONE] Saved {OUT_DIR / 'stage3_synth300_scaling.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
