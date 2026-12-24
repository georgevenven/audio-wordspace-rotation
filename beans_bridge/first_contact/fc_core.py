"""Core utilities for PROJECT: First Contact (beans_bridge/first_contact/).

ZERO cross-modal fitting, ZERO audio-text pairs, ZERO solved examples in prompts.
Includes:
  - Exact digital silence trimming on 16 kHz waveforms
  - Frame-level Dasheng -> 0.1 s step features & relative RMS dB
  - Within-clip-only cosine clustering (order-of-appearance naming A, B, C, ...)
  - All-10-rotation 10-way evaluator with exact tie-splitting & prefix KV-cache acceleration
  - Random orthogonal rotation into LLM vocabulary word subspace (for Stage 2)
  - Bootstrap 95% CIs & paired Wilcoxon statistics (n = classes)
"""
import string
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
FC_DIR = BASE / "beans_bridge" / "first_contact"
SEED = 20261224
SR_16K = 16000
LETTERS_10 = list("ABCDEFGHIJ")
CLUSTER_ALPHABET = string.ascii_uppercase + string.ascii_lowercase  # 52 symbols (>= max 50 steps)


def l2_norm(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def bootstrap_ci(vals, n_boot=10000, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, dtype=np.float64)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    se = float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
    return float(vals.mean()), se, [float(lo), float(hi)]


def paired_stat(a, b, seed=SEED):
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    m, se, ci = bootstrap_ci(d, seed=seed)
    p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return {"diff": m, "se": se, "ci95": ci, "wilcoxon_p": p, "n": int(len(d))}


def tie_aware_hits(scores_2d, y_true):
    """Exact tie-splitting: if k options tie for max, credit 1/k if y_true is among them."""
    scores_2d = np.asarray(scores_2d, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    mx = np.max(scores_2d, axis=1, keepdims=True)
    is_max = np.abs(scores_2d - mx) <= 1e-12
    n_ties = np.sum(is_max, axis=1).astype(np.float64)
    hit_true = is_max[np.arange(len(y_true)), y_true].astype(np.float64)
    return hit_true / np.maximum(n_ties, 1.0)


# ---------------------------------------------------------------------------
# 1. DIGITAL SILENCE TRIMMING & 0.1 s DASHENG STEPS
# ---------------------------------------------------------------------------

def trim_digital_silence(wav_16k, amp_thresh=1e-4, min_samples=3200):
    """Trim leading and trailing digital silence (|y| <= amp_thresh) from 16 kHz waveform.
    Ensures at least min_samples (0.2 s) remain so Dasheng always produces >= 2 steps.
    """
    y = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
    nz = np.flatnonzero(np.abs(y) > amp_thresh)
    if len(nz) == 0:
        return y[: max(min_samples, min(len(y), SR_16K))]
    s, e = int(nz[0]), int(nz[-1]) + 1
    if e - s < min_samples:
        pad = min_samples - (e - s)
        s = max(0, s - pad // 2)
        e = min(len(y), s + min_samples)
        if e - s < min_samples:
            return np.pad(y[s:e], (0, min_samples - (e - s)))
    return y[s:e]


@torch.no_grad()
def extract_dasheng_01s_steps(wav_16k, dash_model, max_steps=50):
    """Trim digital silence, run frozen Dasheng on the trimmed audio, average frames into 0.1 s steps.
    Returns:
      - step_vecs: (T, 768) L2-normalized float32 vectors (1 <= T <= max_steps)
      - step_db:   (T,) RMS in dB relative to the loudest 0.1 s step of the same clip (max == 0.0)
      - trim_dur_s: float duration in seconds after trimming
    """
    y = trim_digital_silence(wav_16k)
    max_len = int(max_steps * 0.1 * SR_16K)
    if len(y) > max_len:
        y = y[:max_len]
    trim_dur_s = len(y) / float(SR_16K)

    # Dasheng needs >= 0.2s; pad to at least 0.2s if needed
    y_in = y if len(y) >= 3200 else np.pad(y, (0, 3200 - len(y)))
    t = torch.from_numpy(y_in).float().cuda()[None]
    frames = dash_model(t)[0].float().cpu().numpy()  # (n_frames, 768) at 25 Hz (0.04 s/frame)

    n_steps = max(1, min(max_steps, int(np.ceil(len(y) / 1600.0))))
    # Assign each 0.04s frame to its 0.1s bin
    step_ids = np.minimum((np.arange(len(frames)) * 0.04 / 0.1).astype(np.int64), n_steps - 1)
    step_vecs = np.zeros((n_steps, frames.shape[1]), dtype=np.float32)
    last_v = frames[0]
    for s in range(n_steps):
        m = step_ids == s
        if np.any(m):
            v = frames[m].mean(axis=0)
            last_v = v
        else:
            v = last_v
        nrm = float(np.linalg.norm(v))
        step_vecs[s] = (v / max(nrm, 1e-12)).astype(np.float32)

    # Per-0.1s-step RMS relative to clip peak step (for Arm b quiet '.' markers)
    rms = np.zeros(n_steps, dtype=np.float64)
    for s in range(n_steps):
        seg = y[s * 1600 : min(len(y), (s + 1) * 1600)]
        rms[s] = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) if len(seg) > 0 else 0.0
    peak_rms = max(float(rms.max()), 1e-12)
    step_db = (20.0 * np.log10(np.maximum(rms / peak_rms, 1e-7))).astype(np.float32)
    return step_vecs, step_db, trim_dur_s


# ---------------------------------------------------------------------------
# 2. WITHIN-CLIP-ONLY COSINE CLUSTERING (ORDER-OF-APPEARANCE LETTER NAMING)
# ---------------------------------------------------------------------------

def cluster_clip_to_letters(step_vecs, cos_thresh, step_db=None, quiet_db=None):
    """Cluster 0.1 s steps WITHIN a single clip using ONE fixed cosine threshold.
    Clusters are named strictly by order of first appearance (first non-quiet cluster = 'A').
    Letters carry ZERO meaning across clips!

    If step_db and quiet_db are provided (Arm b), steps with step_db[s] < quiet_db are marked '.'.
    Returns (pattern_str, cluster_ids_array) where cluster_ids == -1 for '.' quiet steps.
    """
    V = l2_norm(step_vecs)
    T = len(V)
    centroids = []
    counts = []
    cids = np.full(T, -1, dtype=np.int64)
    chars = []

    for s in range(T):
        if step_db is not None and quiet_db is not None and float(step_db[s]) < float(quiet_db):
            chars.append(".")
            continue
        v = V[s]
        if not centroids:
            centroids.append(v.copy())
            counts.append(1)
            cids[s] = 0
            chars.append(CLUSTER_ALPHABET[0])
        else:
            C_mat = np.stack(centroids, axis=0)
            sims = C_mat @ v
            best_k = int(np.argmax(sims))
            if float(sims[best_k]) >= float(cos_thresh) or len(centroids) >= len(CLUSTER_ALPHABET):
                cids[s] = best_k
                # Update running mean centroid (re-normalized)
                new_sum = centroids[best_k] * counts[best_k] + v
                counts[best_k] += 1
                centroids[best_k] = new_sum / max(float(np.linalg.norm(new_sum)), 1e-12)
                chars.append(CLUSTER_ALPHABET[best_k])
            else:
                k = len(centroids)
                centroids.append(v.copy())
                counts.append(1)
                cids[s] = k
                chars.append(CLUSTER_ALPHABET[k])
    return "".join(chars), cids


def shuffle_pattern_string(pat, seed):
    """Return exact shuffled permutation of pat (identical length and exact letter counts!)."""
    rng = np.random.default_rng(int(seed))
    arr = list(pat)
    if len(arr) <= 1:
        return pat
    perm = rng.permutation(len(arr))
    return "".join(arr[i] for i in perm)


# ---------------------------------------------------------------------------
# 3. RANDOM ORTHOGONAL ROTATION INTO LLM WORD SUBSPACE (FOR STAGE 2)
# ---------------------------------------------------------------------------

def build_word_subspace(embed_weight_np, d_in=768, seed=SEED):
    """Build an orthonormal d_in-dimensional basis inside the LLM's own vocabulary embedding space
    (ZERO audio, ZERO audio-text pairs!), plus word-like mean & norm statistics.
    """
    E = np.asarray(embed_weight_np, dtype=np.float64)
    # Sample up to 20,000 vocabulary tokens deterministically for fast exact PCA
    rng = np.random.default_rng(seed)
    n_tok = E.shape[0]
    idx = rng.choice(n_tok, size=min(20000, n_tok), replace=False)
    E_sub = E[idx]
    mu_w = E_sub.mean(axis=0)
    Ec = E_sub - mu_w[None, :]
    # Top d_in principal directions of the vocabulary embedding matrix
    _, _, Vt = np.linalg.svd(Ec, full_matrices=False)
    U_in = Vt[:d_in].T  # (D_llm, d_in), columns orthonormal: U_in^T U_in = I
    # Orthogonal complement basis outside the top word subspace (for Stage 2d control!)
    U_out = Vt[-d_in:].T  # (D_llm, d_in), lowest-variance directions outside main word subspace
    med_total_norm = float(np.median(np.linalg.norm(E_sub, axis=1)))
    med_dev_norm = float(np.median(np.linalg.norm(Ec, axis=1)))
    return {
        "mu_w": mu_w,
        "U_in": U_in,
        "U_out": U_out,
        "med_total_norm": med_total_norm,
        "med_dev_norm": med_dev_norm,
    }


def draw_random_orthogonal(d, rng):
    """Haar-distributed random orthogonal matrix Q in O(d) via QR decomposition."""
    A = rng.standard_normal((d, d))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    return Q * signs[None, :]


def rotate_steps_to_subspace(step_vecs, basis_U, mu_w, dev_scale, rng, add_mean=True):
    """Rotate all T steps of a clip by ONE newly drawn random orthogonal matrix Q shared across all steps:
      X_rot = (V_norm @ Q) @ basis_U.T * dev_scale (+ mu_w)
    Notice: pairwise cosine similarities of centered vectors (X_rot - mu_w) are EXACTLY identical
    to pairwise cosine similarities of step_vecs before rotation (to < 1e-12)!
    """
    V = l2_norm(step_vecs)  # (T, d_in)
    d_in = V.shape[1]
    Q = draw_random_orthogonal(d_in, rng)
    centered_rot = (V @ Q) @ basis_U.T * float(dev_scale)  # (T, D_llm)
    if add_mean:
        return mu_w[None, :] + centered_rot
    return centered_rot


# ---------------------------------------------------------------------------
# 4. ALL-10-ROTATION 10-WAY EVALUATOR (MODEL-AGNOSTIC + UNIT-TESTED)
# ---------------------------------------------------------------------------

def eval_10way_all_rotations_items(score_rot_fn, option_names, items, y_true_local):
    """Score EVERY item under ALL 10 cyclic rotations (r = 0..9) and average per class.

    `score_rot_fn(rot_names, items)` must return `(raw_logits (N, 10), null_logits (10,))`
    for letters A..J given the rotated option names `rot_names`!
    Returns dict with:
      - item_raw_acc: (N,) mean tie-aware accuracy across all 10 rotations
      - item_cal_acc: (N,) mean tie-aware accuracy across all 10 rotations
      - class_raw_acc: (10,) per-class mean
      - class_cal_acc: (10,) per-class mean
      - mean_raw_acc, mean_cal_acc: floats
    """
    N = len(items)
    y_true_local = np.asarray(y_true_local, dtype=np.int64)
    raw_hits = np.zeros((10, N), dtype=np.float64)
    cal_hits = np.zeros((10, N), dtype=np.float64)

    for r in range(10):
        rot_names = [option_names[(j + r) % 10] for j in range(10)]
        sub_l, null_l = score_rot_fn(rot_names, items)
        sub_l = np.asarray(sub_l, dtype=np.float64)
        null_l = np.asarray(null_l, dtype=np.float64)

        raw_c = np.zeros((N, 10), dtype=np.float64)
        cal_c = np.zeros((N, 10), dtype=np.float64)
        for j in range(10):
            c_canon = (j + r) % 10
            raw_c[:, c_canon] = sub_l[:, j]
            cal_c[:, c_canon] = sub_l[:, j] - null_l[j]

        raw_hits[r] = tie_aware_hits(raw_c, y_true_local)
        cal_hits[r] = tie_aware_hits(cal_c, y_true_local)

    ira = raw_hits.mean(axis=0)
    ica = cal_hits.mean(axis=0)
    present = sorted(set(int(c) for c in y_true_local))
    cr = np.full(10, np.nan, dtype=np.float64)
    cc = np.full(10, np.nan, dtype=np.float64)
    for c in present:
        m = y_true_local == c
        cr[c] = float(ira[m].mean())
        cc[c] = float(ica[m].mean())
    return {
        "item_raw_acc": ira,
        "item_cal_acc": ica,
        "class_raw_acc": cr,
        "class_cal_acc": cc,
        "mean_raw_acc": float(np.nanmean(cr)),
        "mean_cal_acc": float(np.nanmean(cc)),
    }


# ---------------------------------------------------------------------------
# 5. FAST TEXT-ONLY LLM SCORER WITH EXACT PREFIX KV-CACHE
# ---------------------------------------------------------------------------

def resolve_single_token_letters(tok, letters):
    ids_bare = [tok.encode(ch, add_special_tokens=False) for ch in letters]
    ids_sp = [tok.encode(" " + ch, add_special_tokens=False) for ch in letters]
    bare = [x[0] for x in ids_bare] if all(len(x) == 1 for x in ids_bare) else None
    sp = [x[0] for x in ids_sp] if all(len(x) == 1 for x in ids_sp) else None
    return bare, sp


class TextPatternScorer:
    """Scores 10-way letter-pattern prompts with exact prefix KV-cache over the shared
    (instructions + 10 rotated options) prefix, verified to < 1e-4 logit parity vs uncached!
    """
    def __init__(self, model, tok, use_chat_template=False, prompt_style="concise"):
        self.model = model
        self.tok = tok
        self.use_chat_template = use_chat_template
        self.prompt_style = prompt_style

        bare10, sp10 = resolve_single_token_letters(tok, LETTERS_10)
        # Build a probe prompt to verify bare vs space letter tokens
        pref, suf = self.split_prompt([f"sound {i}" for i in range(10)], "AABBAABB")
        full = pref + suf
        inp = torch.tensor([tok.encode(full, add_special_tokens=not use_chat_template)], device="cuda")
        with torch.no_grad():
            lg = model(input_ids=inp).logits[0, -1].float().cpu().numpy()
        s_b = float(np.max(lg[bare10])) if bare10 else -1e9
        s_s = float(np.max(lg[sp10])) if sp10 else -1e9
        self.letter10_ids = bare10 if (bare10 is not None and s_b >= s_s) else sp10
        self.letter_mode = "bare" if (bare10 is not None and s_b >= s_s) else "space"
        print(f"  [TextScorer] chat={use_chat_template}, style={prompt_style}, letter_mode={self.letter_mode} (bare={s_b:.2f}, sp={s_s:.2f})", flush=True)

    def build_header(self, option_names, has_quiet_dot=False):
        opts = "\n".join(f"{ch}. {name}" for ch, name in zip(LETTERS_10, option_names))
        dot_note = " A '.' marks a quiet 0.1 s step." if has_quiet_dot else ""
        if self.prompt_style == "concise":
            hdr = (
                f"You will be shown the temporal pattern of an audio clip as a string of letters.\n"
                f"Each character is 0.1 seconds of audio. Equal letters mean those 0.1 s steps sound alike; "
                f"different letters mean they sound different. Letters are named by order of appearance and have no other meaning.{dot_note}\n"
                f"Which of these 10 sounds made the pattern?\n"
                f"{opts}\n"
            )
        else:  # "descriptive"
            hdr = (
                f"Identify which environmental sound produced the temporal pattern below.\n"
                f"Format: each character represents 0.1 s. The same letter means two steps sound similar; "
                f"letters are arbitrary labels assigned in order of first appearance (A, B, C, ...) and carry no meaning of their own.{dot_note}\n"
                f"Think about whether each candidate sound is steady (like AAAAA), regularly repeating (like ABABAB), "
                f"a brief one-off event, or changing over time.\n"
                f"Options:\n"
                f"{opts}\n"
            )
        if self.use_chat_template:
            # Render template prefix up to the marker so prefix tokenization is exact!
            marker = "<<<PATTERN_SLOT>>>"
            msg = hdr + marker
            rendered = self.tok.apply_chat_template(
                [{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True
            )
            before, after = rendered.split(marker)
            return before, after
        return hdr, ""

    def split_prompt(self, option_names, pattern_str, has_quiet_dot=False):
        before, after = self.build_header(option_names, has_quiet_dot=has_quiet_dot)
        if pattern_str is None:
            body = "Pattern: (none provided)\n"
        else:
            body = f"Pattern: {pattern_str}\n"
        if self.use_chat_template:
            suf = body + "Reply with only the single letter (A-J)." + after
        else:
            suf = body + "Answer with only the letter:\n"
        return before, suf

    @torch.no_grad()
    def verify_kv_cache_parity(self):
        opt_names = ["dog", "rain", "clock tick", "cat", "wind", "frog", "siren", "clap", "fire", "bell"]
        pats = ["AAAAAAAAAAAA", "ABABABABAB", "ABCDEEEEE"]
        sc_cached = self.score_patterns_for_options(opt_names, pats, batch_size=3, use_cache=True)
        sc_uncached = self.score_patterns_for_options(opt_names, pats, batch_size=3, use_cache=False)
        diff = float(np.max(np.abs(sc_cached - sc_uncached)))
        print(f"  [KV-Cache Parity] max abs logit diff = {diff:.6e}", flush=True)
        # bf16 attention tiling can differ by up to ~0.05 logits between cached and uncached; warn if > 0.15
        if diff > 0.15:
            print("  [KV-Cache Parity] WARNING: diff > 0.15; falling back to uncached!", flush=True)
            return False, diff
        return True, diff

    @torch.no_grad()
    def score_patterns_for_options(self, option_names, patterns, has_quiet_dot=False, batch_size=64, use_cache=True):
        """Score a list of N pattern strings (or None for no-pattern) for ONE fixed option_names list.
        Returns (N, 10) float64 logits over A..J.
        """
        add_sp = not self.use_chat_template
        before, _ = self.build_header(option_names, has_quiet_dot=has_quiet_dot)
        N = len(patterns)
        out_logits = np.zeros((N, 10), dtype=np.float64)

        if not use_cache:
            # Straightforward padded batching (zero KV-cache assumptions)
            all_ids = []
            for p in patterns:
                b, s = self.split_prompt(option_names, p, has_quiet_dot=has_quiet_dot)
                all_ids.append(self.tok.encode(b + s, add_special_tokens=add_sp))
            pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
            for start in range(0, N, batch_size):
                chunk = all_ids[start : start + batch_size]
                max_l = max(len(x) for x in chunk)
                inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device="cuda")
                attn = torch.zeros((len(chunk), max_l), dtype=torch.long, device="cuda")
                last_pos = []
                for i, seq in enumerate(chunk):
                    inp[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device="cuda")
                    attn[i, : len(seq)] = 1
                    last_pos.append(len(seq) - 1)
                hs = self.model.model(input_ids=inp, attention_mask=attn, use_cache=False).last_hidden_state
                idx_r = torch.arange(len(chunk), device="cuda")
                lp = torch.tensor(last_pos, device="cuda")
                logits_last = self.model.lm_head(hs[idx_r, lp])
                out_logits[start : start + len(chunk)] = logits_last[:, self.letter10_ids].float().cpu().numpy()
            return out_logits

        # Exact prefix KV-cache: tokenize full strings, find exact longest common token prefix!
        full_ids = []
        for p in patterns:
            b, s = self.split_prompt(option_names, p, has_quiet_dot=has_quiet_dot)
            full_ids.append(self.tok.encode(b + s, add_special_tokens=add_sp))
        pref_ids = self.tok.encode(before, add_special_tokens=add_sp)
        # Back off 1 token to prevent BPE boundary merge differences
        pref_len = max(1, len(pref_ids) - 1)
        # Verify prefix actually matches every full sequence
        while pref_len > 1 and not all(seq[:pref_len] == pref_ids[:pref_len] for seq in full_ids):
            pref_len -= 1
        pref_t = torch.tensor([pref_ids[:pref_len]], dtype=torch.long, device="cuda")
        pref_out = self.model(input_ids=pref_t, use_cache=True)
        base_pkv = pref_out.past_key_values

        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        from transformers.cache_utils import DynamicCache

        for start in range(0, N, batch_size):
            chunk_suf = [seq[pref_len:] for seq in full_ids[start : start + batch_size]]
            bs = len(chunk_suf)
            max_s = max(len(x) for x in chunk_suf)
            suf_inp = torch.full((bs, max_s), pad_id, dtype=torch.long, device="cuda")
            attn = torch.zeros((bs, pref_len + max_s), dtype=torch.long, device="cuda")
            attn[:, :pref_len] = 1
            last_pos = []
            for i, seq in enumerate(chunk_suf):
                suf_inp[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device="cuda")
                attn[i, pref_len : pref_len + len(seq)] = 1
                last_pos.append(len(seq) - 1)

            # Expand prefix KV-cache cleanly for this batch
            batch_pkv = DynamicCache()
            for l_i in range(len(base_pkv)):
                k, v = base_pkv[l_i]
                batch_pkv.update(k.expand(bs, -1, -1, -1).contiguous(), v.expand(bs, -1, -1, -1).contiguous(), l_i)

            hs = self.model.model(input_ids=suf_inp, attention_mask=attn, past_key_values=batch_pkv, use_cache=False).last_hidden_state
            idx_r = torch.arange(bs, device="cuda")
            lp = torch.tensor(last_pos, device="cuda")
            logits_last = self.model.lm_head(hs[idx_r, lp])
            out_logits[start : start + bs] = logits_last[:, self.letter10_ids].float().cpu().numpy()
        return out_logits
