"""Stage 2 (GPU AudioLDM2 + CPU Leakage-Free Audit — NO Qwen GPU run yet!):
1. Loads TRUE cvssp/audioldm2 in float16 on CUDA (strict assertion: AudioLDM2Pipeline, NO fallback to AudioLDM1!).
2. Generates 50 ESC-50 classes x 6 diverse prompts = 300 clips (5.0s, 40 steps), verifying non-silent RMS on every clip.
3. Encodes all 300 clips with frozen Dasheng & SongMAE (100% identical preprocessing to esc_embed.py), saves
   audioldm2_esc50_feats.npz, and immediately deletes temporary raw WAVs (keeps _audioldm2_cache for Stage 3).
4. Runs Leakage-Free CPU Audits:
   (A) 50-Way Synthetic->Real Zero-Shot Audit on all 2,000 real ESC-50 clips (Raw vs Leakage-Free Fold-Centered),
       side-by-side with AudioLDM1 (re-evaluated under identical leakage-free fold centering) & real 5-fold ceiling.
   (B) Canonical 5 Rotating 40/10 Unseen-Class CPU Lookup (0 real training audio!), fitting Ridge & Procrustes
       strictly on the 40 seen classes' AudioLDM2 audio with leakage-free separate centering (mu_real_unlabeled =
       mean(X_real[seen_40_classes]), ZERO unseen clips in centering), on embed_tokens, nested Emb..L14, L8/L10, L14,
       plus 100-shuffle nulls and n=50 / n=25 SE, 95% CI, and Wilcoxon p-values.
"""
import gc
import os
import shutil
import sys
import time
import types
from pathlib import Path

BASE_DIR = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT_DIR = BASE_DIR / "beans_bridge" / "concept_scaling_tta"
AUDIOLDM2_CACHE = OUT_DIR / "_audioldm2_cache"
TMP_WAV_DIR = OUT_DIR / "_tmp_wavs_esc50"

# Set HuggingFace cache for AudioLDM2 BEFORE importing diffusers/transformers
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
NUM_STEPS = 40
BATCH_SIZE = 6

PROMPT_TEMPLATES = [
    "clear audio recording of {cls}",
    "sound of {cls}",
    "{cls} sound effect",
    "realistic field recording of {cls}",
    "close-up sound of {cls}",
    "ambient audio of {cls}",
]


def _audioldm2_generate_language_model_compat(self, inputs_embeds=None, max_new_tokens=8, **model_kwargs):
    """Exact transformers 4.57 compatible autoregressive hidden-state loop for AudioLDM2 GPT2Model."""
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
    """Strictly load cvssp/audioldm2 (AudioLDM2Pipeline) in float16 on CUDA. NO fallback allowed."""
    from diffusers import AudioLDM2Pipeline

    t0 = time.time()
    AUDIOLDM2_CACHE.mkdir(parents=True, exist_ok=True)
    print(f"[AudioLDM2] Loading {REPO_ID} in float16 into {AUDIOLDM2_CACHE}...", flush=True)
    pipe = AudioLDM2Pipeline.from_pretrained(REPO_ID, torch_dtype=torch.float16).to("cuda")
    assert pipe.__class__.__name__ == "AudioLDM2Pipeline", f"Wrong pipeline: {pipe.__class__.__name__}"
    pipe.set_progress_bar_config(disable=True)
    pipe.generate_language_model = types.MethodType(_audioldm2_generate_language_model_compat, pipe)

    # 2-clip smoke test
    gens = [torch.Generator("cuda").manual_seed(0), torch.Generator("cuda").manual_seed(1)]
    out = pipe(
        ["clear audio recording of dog", "sound of rooster"],
        negative_prompt=["Low quality.", "Low quality."],
        num_inference_steps=NUM_STEPS,
        audio_length_in_s=CLIP_S,
        generator=gens,
    )
    audios = [np.asarray(a, dtype=np.float32).reshape(-1) for a in out.audios]
    rms_vals = [float(np.sqrt(np.mean(a ** 2))) for a in audios]
    max_vals = [float(np.max(np.abs(a))) for a in audios]
    assert all(np.isfinite(a).all() and r > 1e-4 for a, r in zip(audios, rms_vals)), (
        f"AudioLDM2 smoke test degenerate! rms={rms_vals}, max={max_vals}"
    )
    print(
        f"[AudioLDM2] VERIFIED {pipe.__class__.__name__} ({REPO_ID}) in {time.time()-t0:.1f}s | "
        f"smoke rms={[round(r, 4) for r in rms_vals]}, max={[round(m, 4) for m in max_vals]}",
        flush=True,
    )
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
    """Exact same Dasheng 100ms-step binning + float16 cast + temporal mean + L2-norm as esc_embed.py."""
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
    return l2_norm(frames_50.astype(np.float64).mean(axis=1))


def audit_50way_leakage_free(synth_vecs, synth_y, real_vecs, real_y, real_fold, classes, tag):
    """50-Way Synthetic->Real Zero-Shot Audit on ALL 2,000 real ESC-50 clips:
    - Raw
    - Leakage-free fold centering: synth protos centered by mu_synth; each test fold f in 1..5
      centered strictly by mean(X_real[fold != f]) (1,600 unlabeled real clips outside fold f!)
    """
    n_cls = len(classes)
    synth_protos = l2_norm(np.stack([synth_vecs[synth_y == c].mean(axis=0) for c in range(n_cls)]))
    real_cents = l2_norm(np.stack([real_vecs[real_y == c].mean(axis=0) for c in range(n_cls)]))

    cos_mat = synth_protos @ real_cents.T
    diag = np.diag(cos_mat)
    off_mask = ~np.eye(n_cls, dtype=bool)
    diag_mean = float(diag.mean())
    off_mean = float(cos_mat[off_mask].mean())
    proto_match_top1 = float(np.mean(np.argmax(cos_mat, axis=1) == np.arange(n_cls)))
    proto_match_top5 = float(np.mean([c in np.argsort(-cos_mat[c])[:5] for c in range(n_cls)]))

    # Raw 50-way
    sims_raw = real_vecs @ synth_protos.T
    pred_raw = np.argmax(sims_raw, axis=1)
    top1_raw_cls = np.array([float(np.mean(pred_raw[real_y == c] == c)) for c in range(n_cls)])
    top5_raw = float(np.mean([real_y[i] in np.argsort(-sims_raw[i])[:5] for i in range(len(real_y))]))
    macro_raw_cls = np.array([float(np.mean((pred_raw[real_y == c] // 10) == (c // 10))) for c in range(n_cls)])

    # Leakage-free separate fold centering
    mu_synth = synth_protos.mean(axis=0, keepdims=True)
    synth_protos_c = l2_norm(synth_protos - mu_synth)
    sims_lf = np.zeros_like(sims_raw)
    for f in sorted(np.unique(real_fold)):
        te_m = real_fold == f
        tr_m = ~te_m
        mu_real_tr = real_vecs[tr_m].mean(axis=0, keepdims=True)
        real_te_c = l2_norm(real_vecs[te_m] - mu_real_tr)
        sims_lf[te_m] = real_te_c @ synth_protos_c.T

    pred_lf = np.argmax(sims_lf, axis=1)
    top1_lf_cls = np.array([float(np.mean(pred_lf[real_y == c] == c)) for c in range(n_cls)])
    top5_lf = float(np.mean([real_y[i] in np.argsort(-sims_lf[i])[:5] for i in range(len(real_y))]))
    macro_lf_cls = np.array([float(np.mean((pred_lf[real_y == c] // 10) == (c // 10))) for c in range(n_cls)])

    per_class = []
    for c in range(n_cls):
        per_class.append(
            dict(
                class_id=c,
                class_name=classes[c],
                synth_real_cos=float(diag[c]),
                best_matched_real=classes[int(np.argmax(cos_mat[c]))],
                zs_50way_raw=float(top1_raw_cls[c]),
                zs_50way_lf_centered=float(top1_lf_cls[c]),
            )
        )
    per_class_sorted = sorted(per_class, key=lambda x: x["zs_50way_lf_centered"], reverse=True)

    s_raw = unit_stats(top1_raw_cls, seed=11)
    s_lf = unit_stats(top1_lf_cls, seed=22)
    m_raw = unit_stats(macro_raw_cls, seed=33)
    m_lf = unit_stats(macro_lf_cls, seed=44)

    print(
        f"[50-WAY AUDIT {tag:22s}] diag_cos={diag_mean:.4f} (gap={diag_mean-off_mean:.4f}) proto@1={proto_match_top1*100:4.1f}% | "
        f"50w raw={s_raw['mean']*100:5.2f}±{s_raw['se']*100:4.2f}% (top5={top5_raw*100:4.1f}%) | "
        f"50w LF-cen={s_lf['mean']*100:5.2f}±{s_lf['se']*100:4.2f}% (top5={top5_lf*100:4.1f}%) | "
        f"5w macro LF-cen={m_lf['mean']*100:5.2f}%",
        flush=True,
    )
    return dict(
        tag=tag,
        diag_cos_mean=diag_mean,
        off_diag_cos_mean=off_mean,
        cos_gap=diag_mean - off_mean,
        proto_to_centroid_top1=proto_match_top1,
        proto_to_centroid_top5=proto_match_top5,
        raw_50way_top1=s_raw,
        raw_50way_top5=top5_raw,
        raw_5way_macro=m_raw,
        lf_centered_50way_top1=s_lf,
        lf_centered_50way_top5=top5_lf,
        lf_centered_5way_macro=m_lf,
        top10_classes=per_class_sorted[:10],
        bottom10_classes=per_class_sorted[-10:],
        _top1_lf_cls=top1_lf_cls,
    )


def audit_real_5fold_ceiling(real_vecs, real_y, real_fold):
    """5-fold cross-validated real-centroid nearest-prototype ceiling (raw & fold-centered)."""
    n_cls = 50
    pred_raw = np.zeros(len(real_y), dtype=np.int64)
    pred_cen = np.zeros(len(real_y), dtype=np.int64)
    for f in sorted(np.unique(real_fold)):
        te_m = real_fold == f
        tr_m = ~te_m
        cents = l2_norm(np.stack([real_vecs[tr_m & (real_y == c)].mean(axis=0) for c in range(n_cls)]))
        pred_raw[te_m] = np.argmax(real_vecs[te_m] @ cents.T, axis=1)
        mu_tr = real_vecs[tr_m].mean(axis=0, keepdims=True)
        cents_c = l2_norm(cents - mu_tr)
        te_c = l2_norm(real_vecs[te_m] - mu_tr)
        pred_cen[te_m] = np.argmax(te_c @ cents_c.T, axis=1)
    raw_cls = np.array([float(np.mean(pred_raw[real_y == c] == c)) for c in range(n_cls)])
    cen_cls = np.array([float(np.mean(pred_cen[real_y == c] == c)) for c in range(n_cls)])
    return dict(raw_50way_top1=unit_stats(raw_cls, seed=11), centered_50way_top1=unit_stats(cen_cls, seed=22))


class SeparateCenteredLinearFold:
    """Linear fold supporting separate centering of training (synthetic) and validation/test (real or synthetic) audio."""

    def __init__(self, X_tr, y_tr, X_val, y_val, val_classes, mu_val=None):
        self.mu_x = X_tr.mean(axis=0)
        self.Xc = X_tr - self.mu_x
        self.mu_val = self.mu_x if mu_val is None else mu_val
        self.Xc_val = X_val - self.mu_val
        self.y_tr = y_tr
        self.y_val = y_val
        self.val_classes = np.array(val_classes, dtype=np.int64)
        c2l = {int(c): i for i, c in enumerate(val_classes)}
        self.true_local = np.array([c2l[int(c)] for c in y_val], dtype=np.int64)

        U, s, Vt = np.linalg.svd(self.Xc, full_matrices=False)
        self.U = U
        self.s = s
        self.Vt = Vt
        self.Xc_norm2 = float(np.sum(self.Xc ** 2))
        self.Xv_V = self.Xc_val @ Vt.T
        self.M_val = {lam: self.Xv_V * (s / (s ** 2 + lam))[None, :] for lam in LAMBDAS}

    def ridge_preds_c(self, Y_tr, lam):
        mu_y = Y_tr.mean(axis=0)
        Yc = Y_tr - mu_y
        return mu_y, self.M_val[lam] @ (self.U.T @ Yc)

    def proc_preds_c(self, Y_tr):
        mu_y = Y_tr.mean(axis=0)
        Yc = Y_tr - mu_y
        S_mat = self.s[:, None] * (self.U.T @ Yc)
        A, sig, Bt = np.linalg.svd(S_mat, full_matrices=False)
        rk = int(np.sum(sig > 1e-9 * sig[0])) if len(sig) > 0 and sig[0] > 0 else 0
        if rk == 0:
            return mu_y, np.zeros((self.Xc_val.shape[0], Y_tr.shape[1]), dtype=np.float64)
        scale = float(np.sum(sig[:rk]) / max(self.Xc_norm2, 1e-12))
        return mu_y, (self.Xv_V @ A[:, :rk]) @ Bt[:rk, :] * scale


def audit_40_10_unseen_synth_to_real(
    X_synth, y_synth, X_real, y_real, splits, tv_proj_16, layer_names, fixed_li, enc_name, use_prototypes=False
):
    """Canonical 5 Rotating 40/10 Unseen-Class CPU Lookup (ZERO real training audio!).
    - Inner 4-fold CV strictly among the 40 seen classes' AudioLDM2 audio selects lambda*(s, l) and nested readable L*(s).
    - Outer evaluation tests on the 10 UNSEEN real ESC-50 classes with leakage-free separate centering:
        mu_real_unlabeled = mean(X_real[seen_40_classes])  (ZERO unseen clips in centering!)
    - Also runs 100-shuffle null and raw-centering comparison.
    """
    if use_prototypes:
        X_s = l2_norm(np.stack([X_synth[y_synth == c].mean(axis=0) for c in range(50)]))
        y_s = np.arange(50, dtype=np.int64)
    else:
        X_s = X_synth
        y_s = y_synth

    # Build inner (synth->synth strictly among 40 seen) and outer (synth_seen -> real_unseen) folds
    inner_folds_all = []
    outer_folds_lf = []
    outer_folds_raw = []
    for sp in splits:
        sp_in = []
        for f in range(4):
            vc = sp["inner_folds"][f]
            tc = [c for c in sp["seen_classes"] if c not in vc]
            i_tr = np.flatnonzero(np.isin(y_s, tc))
            i_va = np.flatnonzero(np.isin(y_s, vc))
            sp_in.append(SeparateCenteredLinearFold(X_s[i_tr], y_s[i_tr], X_s[i_va], y_s[i_va], vc, mu_val=None))
        inner_folds_all.append(sp_in)

        s_tr = np.flatnonzero(np.isin(y_s, sp["seen_classes"]))
        mu_real_unlabeled = X_real[sp["seen_idx"]].mean(axis=0)  # 1,600 real clips from the 40 OTHER classes!
        outer_folds_lf.append(
            SeparateCenteredLinearFold(
                X_s[s_tr], y_s[s_tr], X_real[sp["unseen_idx"]], y_real[sp["unseen_idx"]],
                sp["unseen_classes"], mu_val=mu_real_unlabeled
            )
        )
        outer_folds_raw.append(
            SeparateCenteredLinearFold(
                X_s[s_tr], y_s[s_tr], X_real[sp["unseen_idx"]], y_real[sp["unseen_idx"]],
                sp["unseen_classes"], mu_val=None
            )
        )

    # Inner 4-fold CV strictly on synthetic seen classes across Emb..L14
    inner_r = np.zeros((5, len(READABLE_INDICES)), dtype=np.float64)
    inner_p = np.zeros((5, len(READABLE_INDICES)), dtype=np.float64)
    best_lam = np.zeros((5, len(READABLE_INDICES)), dtype=np.float64)

    for li in READABLE_INDICES:
        tv_p = tv_proj_16[li]
        for s in range(5):
            lam_sc = {lam: [] for lam in LAMBDAS}
            proc_sc = []
            for ifold in inner_folds_all[s]:
                Y_tr = tv_p[ifold.y_tr]
                cand = tv_p[ifold.val_classes]
                mu_yp, Yh_p = ifold.proc_preds_c(Y_tr)
                sc_p = l2_norm(Yh_p) @ l2_norm(cand - mu_yp[None, :]).T
                proc_sc.append(float(np.mean(np.argmax(sc_p, axis=1) == ifold.true_local)))
                for lam in LAMBDAS:
                    mu_yr, Yh_r = ifold.ridge_preds_c(Y_tr, lam)
                    sc_r = l2_norm(Yh_r) @ l2_norm(cand - mu_yr[None, :]).T
                    lam_sc[lam].append(float(np.mean(np.argmax(sc_r, axis=1) == ifold.true_local)))
            m_lam = {lam: float(np.mean(lam_sc[lam])) for lam in LAMBDAS}
            bl = max(LAMBDAS, key=lambda l: m_lam[l])
            best_lam[s, li] = bl
            inner_r[s, li] = m_lam[bl]
            inner_p[s, li] = float(np.mean(proc_sc))

    r_nested_list = [int(np.argmax(inner_r[s])) for s in range(5)]
    p_nested_list = [int(np.argmax(inner_p[s])) for s in range(5)]
    L14_li = layer_names.index("L14")

    def run_eval(outer_folds, li_list, method, shuf_rng=None):
        sc2000 = np.zeros((2000, 10), dtype=np.float64)
        for s, sp in enumerate(splits):
            ofold = outer_folds[s]
            li = li_list[s]
            tv_p = tv_proj_16[li]
            if shuf_rng is not None:
                seen_arr = np.array(sp["seen_classes"], dtype=np.int64)
                shuf = shuf_rng.permutation(seen_arr)
                cmap = {int(o): int(f) for o, f in zip(seen_arr, shuf)}
                y_fit = np.array([cmap[int(c)] for c in ofold.y_tr], dtype=np.int64)
            else:
                y_fit = ofold.y_tr
            Y_tr = tv_p[y_fit]
            cand = tv_p[ofold.val_classes]
            if method == "ridge":
                mu_y, Yh = ofold.ridge_preds_c(Y_tr, float(best_lam[s, li]))
            else:
                mu_y, Yh = ofold.proc_preds_c(Y_tr)
            sc2000[sp["unseen_idx"]] = l2_norm(Yh) @ l2_norm(cand - mu_y[None, :]).T
        return sc2000

    arm_specs = [
        ("ridge_nested_read_lf_cen", outer_folds_lf, r_nested_list, "ridge"),
        ("proc_nested_read_lf_cen", outer_folds_lf, p_nested_list, "procrustes"),
        (f"ridge_{layer_names[fixed_li]}_lf_cen", outer_folds_lf, [fixed_li] * 5, "ridge"),
        (f"proc_{layer_names[fixed_li]}_lf_cen", outer_folds_lf, [fixed_li] * 5, "procrustes"),
        ("ridge_embed_lf_cen", outer_folds_lf, [0] * 5, "ridge"),
        ("proc_embed_lf_cen", outer_folds_lf, [0] * 5, "procrustes"),
        ("ridge_L14_lf_cen", outer_folds_lf, [L14_li] * 5, "ridge"),
        ("ridge_nested_read_raw_cen", outer_folds_raw, r_nested_list, "ridge"),
        (f"ridge_{layer_names[fixed_li]}_raw_cen", outer_folds_raw, [fixed_li] * 5, "ridge"),
    ]

    arms_out = {}
    arm_decomps = {}
    for aname, ofolds, li_list, meth in arm_specs:
        sc = run_eval(ofolds, li_list, meth)
        dec = decompose_10way_scores(sc, y_real, splits)
        arm_decomps[aname] = dec
        summ = summarize_decomp(dec)
        summ["layers_by_split"] = [layer_names[i] for i in li_list]
        summ["lams_by_split"] = [float(best_lam[s, li_list[s]]) if meth == "ridge" else None for s in range(5)]
        arms_out[aname] = summ

    # 100-shuffle null for primary arms
    nulls_out = {}
    for aname, ofolds, li_list, meth in [
        ("ridge_nested_read_lf_cen", outer_folds_lf, r_nested_list, "ridge"),
        (f"ridge_{layer_names[fixed_li]}_lf_cen", outer_folds_lf, [fixed_li] * 5, "ridge"),
        ("ridge_embed_lf_cen", outer_folds_lf, [0] * 5, "ridge"),
        ("proc_nested_read_lf_cen", outer_folds_lf, p_nested_list, "procrustes"),
    ]:
        rng = np.random.default_rng(77000 + hash((enc_name, aname, use_prototypes)) % 10000)
        n_shuf = 100
        m10 = np.zeros((n_shuf, 50), dtype=np.float64)
        m5 = np.zeros((n_shuf, 50), dtype=np.float64)
        m2 = np.zeros((n_shuf, 25), dtype=np.float64)
        for k in range(n_shuf):
            sc_s = run_eval(ofolds, li_list, meth, shuf_rng=rng)
            d_s = decompose_10way_scores(sc_s, y_real, splits)
            m10[k] = d_s["acc10_cls"]
            m5[k] = d_s["cat5_pred_cls"]
            m2[k] = d_s["acc2_pair"]
        null10_cls = m10.mean(axis=0)
        null5_cls = m5.mean(axis=0)
        null2_pair = m2.mean(axis=0)
        dec_real = arm_decomps[aname]
        nulls_out[aname] = dict(
            n_shuffles=n_shuf,
            top1_10way_mean=float(m10.mean()),
            top1_10way_sd=float(m10.mean(axis=1).std(ddof=1)),
            cat5_pred_mean=float(m5.mean()),
            way2_n25_mean=float(m2.mean()),
            way2_n25_sd=float(m2.mean(axis=1).std(ddof=1)),
            p_real_vs_shuf_10way_n50=paired_wilcoxon(dec_real["acc10_cls"], null10_cls),
            p_real_vs_shuf_5way_n50=paired_wilcoxon(dec_real["cat5_pred_cls"], null5_cls),
            p_real_vs_shuf_2way_n25=paired_wilcoxon(dec_real["acc2_pair"], null2_pair),
        )
        # Attach p vs shuf directly onto arm summary for convenience
        arms_out[aname]["p_vs_shuf_10way_n50"] = nulls_out[aname]["p_real_vs_shuf_10way_n50"]
        arms_out[aname]["p_vs_shuf_2way_n25"] = nulls_out[aname]["p_real_vs_shuf_2way_n25"]

    mode_str = "PROTOTYPES (40)" if use_prototypes else "CLIPS (240)"
    print(f"  [{enc_name:7s} {mode_str}] 40/10 Unseen Synth->Real CPU Lookup (0 real training audio!):", flush=True)
    for aname in [
        "ridge_nested_read_lf_cen",
        f"ridge_{layer_names[fixed_li]}_lf_cen",
        "ridge_embed_lf_cen",
        "ridge_L14_lf_cen",
        "proc_nested_read_lf_cen",
        "ridge_nested_read_raw_cen",
    ]:
        a = arms_out[aname]
        psh = a.get("p_vs_shuf_10way_n50", None)
        psh_str = f" p_shuf={psh:.2e}" if psh is not None else ""
        print(
            f"    {aname:28s} | 10w={a['top1_10way']['mean']*100:5.2f}±{a['top1_10way']['se']*100:4.2f}%{psh_str} | "
            f"5w={a['cat5_from_pred']['mean']*100:5.2f}% | "
            f"2w={a['way2_n25']['mean']*100:5.2f}±{a['way2_n25']['se']*100:4.2f}% (p50={a['way2_n25']['p_vs_50']:.3g}) | "
            f"layers={a['layers_by_split']}",
            flush=True,
        )

    return dict(
        fit_mode="prototypes_40" if use_prototypes else "clips_240",
        arms=arms_out,
        null_100_shuffles=nulls_out,
    )


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X_real_dict, y_real, fold_real, files_real, classes = load_esc50()
    splits = make_5_splits(y_real)
    reps_29, _, layer_names = load_esc_qwen_reps()

    feats_path = OUT_DIR / "audioldm2_esc50_feats.npz"
    if feats_path.exists():
        print(f"[Stage 2] Found existing {feats_path}, loading cached features...", flush=True)
        z = np.load(feats_path, allow_pickle=True)
        synth_dash = z["dasheng"].astype(np.float64)
        synth_song = z["songmae"].astype(np.float64)
        synth_y = z["target"].astype(np.int64)
        rms_arr = z["rms"].astype(np.float64)
        max_arr = z["max_abs"].astype(np.float64)
    else:
        # 1. Generate 300 AudioLDM2 ESC-50 clips
        wav_paths, prompts, seeds, labels = [], [], [], []
        for cid, cname in enumerate(classes):
            for tid, tmpl in enumerate(PROMPT_TEMPLATES):
                wav_paths.append(TMP_WAV_DIR / f"c{cid:02d}_t{tid}.wav")
                prompts.append(tmpl.format(cls=cname))
                seeds.append(20000 + cid * 100 + tid)
                labels.append(cid)

        need = [(p, pr, sd) for p, pr, sd in zip(wav_paths, prompts, seeds) if not p.exists()]
        if need:
            pipe = load_true_audioldm2()
            t_gen = time.time()
            print(f"[Stage 2] Generating {len(need)} ESC-50 clips with {REPO_ID} (steps={NUM_STEPS}, batch={BATCH_SIZE})...", flush=True)
            for start in range(0, len(need), BATCH_SIZE):
                chunk = need[start : start + BATCH_SIZE]
                wavs = generate_batch(pipe, [x[1] for x in chunk], [x[2] for x in chunk], num_steps=NUM_STEPS)
                for (path, prompt, seed), wav in zip(chunk, wavs):
                    rms = float(np.sqrt(np.mean(wav ** 2)))
                    retry = 0
                    while (not np.isfinite(wav).all() or rms < 1e-4) and retry < 3:
                        retry += 1
                        wav = generate_batch(pipe, [prompt], [seed + retry * 77777], num_steps=NUM_STEPS)[0]
                        rms = float(np.sqrt(np.mean(wav ** 2)))
                    assert np.isfinite(wav).all() and rms >= 1e-4, f"Silent/NaN clip for {prompt}: rms={rms}"
                    save_wav16(path, wav)
                done = min(start + BATCH_SIZE, len(need))
                if done % 60 == 0 or done == len(need):
                    dt = time.time() - t_gen
                    print(f"  Generated {done}/{len(need)} clips ({dt:.1f}s, {dt/done:.2f}s/clip)", flush=True)
            del pipe
            gc.collect()
            torch.cuda.empty_cache()

        # Load & verify non-silent RMS on every clip
        esc_wavs = [load_wav16(p) for p in wav_paths]
        rms_arr = np.array([float(np.sqrt(np.mean(w ** 2))) for w in esc_wavs], dtype=np.float64)
        max_arr = np.array([float(np.max(np.abs(w))) for w in esc_wavs], dtype=np.float64)
        n_silent = int(np.sum(rms_arr < 1e-4))
        print(
            f"[Stage 2] Audio RMS audit (300 clips): min={rms_arr.min():.5f}, median={np.median(rms_arr):.4f}, "
            f"max={rms_arr.max():.4f}, silent(<1e-4)={n_silent}",
            flush=True,
        )
        assert n_silent == 0, f"Found {n_silent} silent clips!"
        synth_y = np.array(labels, dtype=np.int64)

        # 2. Encode with frozen Dasheng
        print("[Stage 2] Encoding 300 AudioLDM2 ESC-50 clips with frozen Dasheng...", flush=True)
        import dasheng
        dash = dasheng.dasheng_base().eval().cuda()
        synth_dash = encode_dasheng_exact(esc_wavs, dash)
        del dash
        gc.collect()
        torch.cuda.empty_cache()

        # 3. Encode with frozen SongMAE (using already-cached HF model!)
        print("[Stage 2] Encoding 300 AudioLDM2 ESC-50 clips with frozen SongMAE...", flush=True)
        os.environ["HF_HOME"] = str(Path.home() / ".cache" / "huggingface")
        os.environ["HF_HUB_OFFLINE"] = "1"
        from songmae_lab.model import SongMAEBackend
        backend = SongMAEBackend(layers=(5,))
        synth_song = encode_songmae_exact(esc_wavs, backend)
        del backend
        gc.collect()
        torch.cuda.empty_cache()

        # Save encoded features & delete raw temporary WAVs!
        np.savez_compressed(
            feats_path,
            dasheng=synth_dash.astype(np.float32),
            songmae=synth_song.astype(np.float32),
            target=synth_y,
            prompts=np.array(prompts),
            classes=np.array(classes),
            rms=rms_arr.astype(np.float32),
            max_abs=max_arr.astype(np.float32),
        )
        assert feats_path.exists() and synth_dash.shape == (300, 768) and synth_song.shape == (300, 1536)
        if TMP_WAV_DIR.exists():
            shutil.rmtree(TMP_WAV_DIR, ignore_errors=True)
        print(f"[Stage 2] Saved {feats_path} ({feats_path.stat().st_size/1e6:.2f} MB) and deleted temporary WAVs.", flush=True)

    # 4. Leakage-Free CPU Audits
    print("\n[Stage 2] === AUDIT 1: 50-Way Synthetic->Real Zero-Shot (2,000 real ESC-50 clips) ===", flush=True)
    # Also load AudioLDM1 features for 100% apples-to-apples fold-centered comparison!
    ldm1_path = BASE_DIR / "beans_bridge" / "tta_alignment" / "synth_features.npz"
    z1 = np.load(ldm1_path, allow_pickle=True)
    ldm1_dash = z1["dasheng"].astype(np.float64)
    ldm1_song = z1["songmae"].astype(np.float64)
    ldm1_y = z1["target"].astype(np.int64)

    audit_50 = {}
    for enc_name, s2_v, s1_v in [
        ("dasheng", synth_dash, ldm1_dash),
        ("songmae", synth_song, ldm1_song),
    ]:
        rv = X_real_dict[enc_name]
        a2 = audit_50way_leakage_free(s2_v, synth_y, rv, y_real, fold_real, classes, f"AudioLDM2-{enc_name}")
        a1 = audit_50way_leakage_free(s1_v, ldm1_y, rv, y_real, fold_real, classes, f"AudioLDM1-{enc_name}")
        ceil = audit_real_5fold_ceiling(rv, y_real, fold_real)
        p_2vs1 = paired_wilcoxon(a2.pop("_top1_lf_cls"), a1.pop("_top1_lf_cls"))
        print(
            f"  [{enc_name}] Real 5-fold centroid ceiling: raw={ceil['raw_50way_top1']['mean']*100:.2f}%, "
            f"centered={ceil['centered_50way_top1']['mean']*100:.2f}% | "
            f"AudioLDM2 vs AudioLDM1 (LF-cen, n=50): Δ={(a2['lf_centered_50way_top1']['mean']-a1['lf_centered_50way_top1']['mean'])*100:+.2f} pts (p={p_2vs1:.3e})",
            flush=True,
        )
        audit_50[enc_name] = dict(
            audioldm2=a2,
            audioldm1_recomputed_lf=a1,
            real_5fold_ceiling=ceil,
            audioldm2_vs_audioldm1_delta_lf=float(a2["lf_centered_50way_top1"]["mean"] - a1["lf_centered_50way_top1"]["mean"]),
            audioldm2_vs_audioldm1_p_wilcoxon_n50=p_2vs1,
        )

    print("\n[Stage 2] === AUDIT 2: Canonical 5 Rotating 40/10 Unseen-Class CPU Lookup (0 real training audio!) ===", flush=True)
    tv_proj_16 = []
    for li in READABLE_INDICES:
        tv_unit = l2_norm(reps_29[li])
        _, sy, vty = np.linalg.svd(tv_unit, full_matrices=False)
        rk = int(np.sum(sy > 1e-12 * sy[0]))
        tv_proj_16.append(tv_unit @ vty[:rk].T)

    FIXED_LI = dict(dasheng=layer_names.index("L8"), songmae=layer_names.index("L10"))
    audit_40_10 = {}
    for enc_name, s2_v, s1_v in [
        ("dasheng", synth_dash, ldm1_dash),
        ("songmae", synth_song, ldm1_song),
    ]:
        rv = X_real_dict[enc_name]
        fli = FIXED_LI[enc_name]
        audit_40_10[enc_name] = dict(
            audioldm2_clips_240=audit_40_10_unseen_synth_to_real(
                s2_v, synth_y, rv, y_real, splits, tv_proj_16, layer_names, fli, enc_name, use_prototypes=False
            ),
            audioldm2_prototypes_40=audit_40_10_unseen_synth_to_real(
                s2_v, synth_y, rv, y_real, splits, tv_proj_16, layer_names, fli, enc_name, use_prototypes=True
            ),
            audioldm1_clips_240=audit_40_10_unseen_synth_to_real(
                s1_v, ldm1_y, rv, y_real, splits, tv_proj_16, layer_names, fli, f"{enc_name}_ldm1", use_prototypes=False
            ),
        )

    out = dict(
        tta_model=REPO_ID,
        pipeline_class="AudioLDM2Pipeline",
        num_inference_steps=NUM_STEPS,
        clip_duration_s=CLIP_S,
        clips_per_class=len(PROMPT_TEMPLATES),
        total_clips=300,
        prompt_templates=PROMPT_TEMPLATES,
        audio_rms_stats=dict(
            min=float(rms_arr.min()),
            p10=float(np.percentile(rms_arr, 10)),
            median=float(np.median(rms_arr)),
            max=float(rms_arr.max()),
            n_silent_lt_1e4=int(np.sum(rms_arr < 1e-4)),
        ),
        audit_50way_zs=audit_50,
        audit_40_10_unseen_cpu=audit_40_10,
        elapsed_seconds=round(time.time() - t0, 1),
    )
    save_json(OUT_DIR / "stage2_audioldm2_esc50_audit.json", out)
    print(f"\n[Stage 2 DONE] Saved {OUT_DIR / 'stage2_audioldm2_esc50_audit.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
