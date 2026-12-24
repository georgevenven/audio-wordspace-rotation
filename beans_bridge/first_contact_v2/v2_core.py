"""Core utilities for beans_bridge/first_contact_v2/ (EXPLORATORY):
  - TEST A: Rhythm in Words (fixed acoustic-envelope + self-similarity rules -> plain English sentence,
    reading check on sentences, forward 10-way, reverse name-to-rhythm CPU matching)
  - TEST B: Relations from Raw Vectors (per-trial random orthogonal rotation into word subspace U_in,
    Same/Different & Odd-One-Out of 4 across the 5-step similarity ladder, options 1..4 & signals W/X/Y/Z)
"""
import re
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
V2_DIR = BASE / "beans_bridge" / "first_contact_v2"
SEED = 20261225
LETTERS_10 = list("ABCDEFGHIJ")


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
    scores_2d = np.asarray(scores_2d, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    mx = np.max(scores_2d, axis=1, keepdims=True)
    is_max = np.abs(scores_2d - mx) <= 1e-12
    n_ties = np.sum(is_max, axis=1).astype(np.float64)
    hit_true = is_max[np.arange(len(y_true)), y_true].astype(np.float64)
    return hit_true / np.maximum(n_ties, 1.0)


# ===========================================================================
# TEST A: RHYTHM IN WORDS — FIXED RULES (ZERO CLASS INFORMATION!)
# ===========================================================================

def extract_rhythm_fields(step_vecs, step_db, quiet_db=-20.0, onset_nov_thresh=0.35, steady_cos_thresh=0.78):
    """Turn ONE clip's trimmed 0.1 s Dasheng steps + step RMS dB into fixed, class-free rhythm fields:
      - duration_s: trimmed active duration in seconds (0.1 * T)
      - n_events: number of distinct acoustic events (contiguous loud segments separated by quiet gaps;
                  or if continuous with no gaps, count of novelty bursts if changing, else 1)
      - event_dur_s: median event duration in seconds
      - gap_dur_s: median silent gap duration in seconds (0.0 if no gaps)
      - regularity_score: 0 (not pulsed / irregular), 1 (somewhat regular), 2 (very regular)
      - steadiness_score: 0 (strongly changing), 1 (moderately varying), 2 (steady)
      - pattern_type: one of {"steady", "regularly repeating", "irregular bursts", "one-off", "changing continuous"}
    """
    V = l2_norm(step_vecs)
    db = np.asarray(step_db, dtype=np.float64)
    T = len(V)
    dur_s = round(T * 0.1, 1)

    # Within-clip self-similarity matrix (rotation-invariant!)
    S = V @ V.T
    iu = np.triu_indices(T, k=1)
    mean_sim = float(S[iu].mean()) if len(iu[0]) > 0 else 1.0
    nov = (1.0 - np.diag(S, k=1)) if T > 1 else np.array([0.0])

    # Active vs quiet mask
    active = db >= float(quiet_db)
    if not np.any(active):
        active[:] = True

    # Segment contiguous active events & gaps between them
    ev_starts, ev_ends = [], []
    in_ev = False
    for t in range(T):
        if active[t] and not in_ev:
            ev_starts.append(t)
            in_ev = True
        elif not active[t] and in_ev:
            ev_ends.append(t)
            in_ev = False
    if in_ev:
        ev_ends.append(T)

    ev_durs = [(e - s) * 0.1 for s, e in zip(ev_starts, ev_ends)]
    gaps = [(ev_starts[k + 1] - ev_ends[k]) * 0.1 for k in range(len(ev_starts) - 1)]
    has_gaps = len(gaps) > 0

    # Periodicity via SSM lag autocorrelation (lags 2..min(20, T//2))
    lag_corrs = [float(np.diag(S, k=k).mean()) for k in range(2, min(21, max(3, T // 2 + 1))) if T > k]
    if len(lag_corrs) >= 3:
        per_peak = float(max(lag_corrs) - min(lag_corrs))
        per_period_s = round((int(np.argmax(lag_corrs)) + 2) * 0.1, 1)
    else:
        per_peak = 0.0
        per_period_s = 0.0

    # If no silent gaps, only check for acoustic novelty bursts on LONG continuous clips (>= 2.0 s)!
    if not has_gaps:
        ev0_dur = ev_durs[0] if ev_durs else dur_s
        peaks = []
        if ev0_dur >= 2.0:
            for t in range(len(nov)):
                if active[t] and active[t + 1] and nov[t] >= float(onset_nov_thresh):
                    if not peaks or (t - peaks[-1]) >= 2:
                        peaks.append(t)
        if len(peaks) >= 2 and mean_sim < float(steady_cos_thresh):
            n_events = len(peaks) + 1
            iois = np.diff(peaks) * 0.1
            ev_dur_s = round(float(np.median(iois)), 1)
            gap_dur_s = 0.0
            ioi_cv = float(np.std(iois) / max(np.mean(iois), 1e-6)) if len(iois) >= 2 else 1.0
        else:
            n_events = 1
            ev_dur_s = round(ev0_dur, 1)
            gap_dur_s = 0.0
            ioi_cv = 1.0
    else:
        n_events = len(ev_starts)
        ev_dur_s = round(float(np.median(ev_durs)), 1)
        gap_dur_s = round(float(np.median(gaps)), 1)
        if n_events >= 3:
            iois = np.diff(ev_starts) * 0.1
            ioi_cv = float(np.std(iois) / max(np.mean(iois), 1e-6))
        elif n_events == 2:
            ioi_cv = 0.6
        else:
            ioi_cv = 1.0

    # Steadiness (0=strongly changing, 1=moderately varying, 2=steady)
    if mean_sim >= float(steady_cos_thresh):
        steadiness_score = 2
        steadiness_txt = "steady (almost unchanging)"
    elif mean_sim >= float(steady_cos_thresh) - 0.16:
        steadiness_score = 1
        steadiness_txt = "moderately varying"
    else:
        steadiness_score = 0
        steadiness_txt = "strongly changing"

    # Regularity (0=irregular/not pulsed, 1=somewhat regular, 2=very regular)
    if n_events >= 3 and (ioi_cv <= 0.30 or per_peak >= 0.18):
        regularity_score = 2
        regularity_txt = "very regular"
    elif (n_events >= 3 and ioi_cv <= 0.55) or (n_events >= 2 and per_peak >= 0.12):
        regularity_score = 1
        regularity_txt = "somewhat regular"
    elif n_events >= 2:
        regularity_score = 0
        regularity_txt = "irregular"
    else:
        regularity_score = 0
        regularity_txt = "not pulsed (single continuous or one-off sound)"

    # Pattern type classification (plain English)
    if n_events == 1:
        if dur_s <= 2.2 or ev_dur_s <= 1.8:
            pattern_type = "one-off"
        elif steadiness_score == 2:
            pattern_type = "steady"
        else:
            pattern_type = "changing continuous"
    else:
        if regularity_score >= 1 and n_events >= 3:
            pattern_type = "regularly repeating"
        elif n_events == 2 and dur_s <= 2.2:
            pattern_type = "one-off"
        else:
            pattern_type = "irregular bursts"

    return {
        "duration_s": float(dur_s),
        "n_events": int(n_events),
        "event_dur_s": float(ev_dur_s),
        "gap_dur_s": float(gap_dur_s),
        "has_gaps": bool(has_gaps),
        "regularity_score": int(regularity_score),
        "regularity_txt": regularity_txt,
        "steadiness_score": int(steadiness_score),
        "steadiness_txt": steadiness_txt,
        "pattern_type": pattern_type,
        "mean_sim": round(mean_sim, 4),
        "per_peak": round(per_peak, 4),
    }


def rhythm_fields_to_sentence(f):
    """Render fixed rhythm fields into a clean plain-English sentence (ZERO class information!)."""
    gap_part = f"separated by quiet gaps of about {f['gap_dur_s']:.1f} s" if f["has_gaps"] else "with no quiet gaps"
    if f["n_events"] == 1:
        ev_part = f"There is 1 event lasting about {f['event_dur_s']:.1f} s {gap_part}."
    else:
        ev_part = f"There are {f['n_events']} separate events, each lasting about {f['event_dur_s']:.1f} s, {gap_part}."
    return (
        f"Active clip duration: {f['duration_s']:.1f} s. "
        f"Overall temporal pattern: {f['pattern_type']}. "
        f"{ev_part} "
        f"Timing regularity: {f['regularity_txt']}. "
        f"Acoustic texture over time: {f['steadiness_txt']}."
    )


def fields_to_numeric_vec(f):
    """6-D numeric vector used identically for measured clips AND LLM reverse-predicted sound profiles!"""
    pt_map = {
        "steady": [1.0, 0.0, 0.0],
        "regularly repeating": [0.0, 1.0, 0.0],
        "one-off": [0.0, 0.0, 1.0],
        "irregular bursts": [0.0, 0.5, 0.5],
        "changing continuous": [0.6, 0.0, 0.0],
    }
    pt = pt_map.get(f["pattern_type"], [0.33, 0.33, 0.33])
    return np.array(
        [
            np.log1p(float(f["n_events"])),
            float(min(f["event_dur_s"], 5.0)) / 5.0,
            float(min(f["gap_dur_s"], 4.0)) / 4.0,
            float(f["regularity_score"]) / 2.0,
            float(f["steadiness_score"]) / 2.0,
            float(min(f["duration_s"], 5.0)) / 5.0,
        ]
        + pt,
        dtype=np.float64,
    )


def parse_llm_reverse_profile(text):
    """Parse an LLM's structured rhythm profile for a sound NAME into the exact same fields dict."""
    tl = text.lower()
    def _num(pat, default):
        m = re.search(pat, tl)
        if not m:
            return default
        try:
            return float(m.group(1))
        except Exception:
            return default

    n_ev = max(1.0, min(50.0, _num(r"events[^0-9]{0,20}([0-9]+(?:\.[0-9]+)?)", 2.0)))
    ev_d = max(0.1, min(5.0, _num(r"event_duration[^0-9]{0,20}([0-9]+(?:\.[0-9]+)?)", 1.0)))
    gap_d = max(0.0, min(4.0, _num(r"gap_duration[^0-9]{0,20}([0-9]+(?:\.[0-9]+)?)", 0.2)))
    dur_s = max(0.2, min(5.0, _num(r"active_duration[^0-9]{0,20}([0-9]+(?:\.[0-9]+)?)", 4.0)))

    if "very regular" in tl:
        reg = 2
    elif "somewhat regular" in tl:
        reg = 1
    else:
        reg = 0

    if "steady" in tl.split("steadiness")[-1][:40] if "steadiness" in tl else ("almost unchanging" in tl):
        st = 2
    elif "moderately" in tl:
        st = 1
    else:
        st = 0

    pt_line = tl.split("pattern_type")[-1][:50] if "pattern_type" in tl else tl[:80]
    if "regularly repeating" in pt_line:
        pt = "regularly repeating"
    elif "one-off" in pt_line or "one off" in pt_line:
        pt = "one-off"
    elif "irregular" in pt_line:
        pt = "irregular bursts"
    elif "changing" in pt_line:
        pt = "changing continuous"
    else:
        pt = "steady"

    return {
        "duration_s": dur_s,
        "n_events": n_ev,
        "event_dur_s": ev_d,
        "gap_dur_s": gap_d,
        "regularity_score": reg,
        "steadiness_score": st,
        "pattern_type": pt,
    }


# ===========================================================================
# TEST B: RELATIONS FROM RAW VECTORS (WORD SUBSPACE + RANDOM ROTATIONS)
# ===========================================================================

def build_word_subspace_v2(embed_weight_np, d_in=768, seed=SEED):
    """Build orthonormal word subspace U_in and outside-subspace U_out strictly from LLM vocabulary."""
    E = np.asarray(embed_weight_np, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.choice(E.shape[0], size=min(20000, E.shape[0]), replace=False)
    E_sub = E[idx]
    mu_w = E_sub.mean(axis=0)
    Ec = E_sub - mu_w[None, :]
    _, _, Vt = np.linalg.svd(Ec, full_matrices=False)
    U_in = Vt[:d_in].T   # (D_llm, d_in)
    U_out = Vt[-d_in:].T  # (D_llm, d_in)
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
    A = rng.standard_normal((d, d))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    return Q * signs[None, :]


def rotate_trial_vectors(vecs_k, sub, rng, mode="in_subspace", scale_mult=1.0):
    """Draw ONE new Haar-random orthogonal Q for this trial, apply to all K clip vectors in the trial!
      - mode == 'in_subspace':  mu_w + (V_norm @ Q) @ U_in.T * (med_dev_norm * scale_mult)
      - mode == 'outside_subspace': (V_norm @ Q) @ U_out.T * (med_dev_norm * scale_mult)  (no mu_w, outside word span!)
    Preserves exact pairwise cosine similarities of centered vectors to < 1e-12!
    """
    V = l2_norm(vecs_k)
    Q = draw_random_orthogonal(V.shape[1], rng)
    dev_scale = sub["med_dev_norm"] * float(scale_mult)
    if mode == "in_subspace":
        return sub["mu_w"][None, :] + (V @ Q) @ sub["U_in"].T * dev_scale
    elif mode == "outside_subspace":
        return (V @ Q) @ sub["U_out"].T * dev_scale
    raise ValueError(mode)


def add_calibrated_noise(v, target_cos=0.85, rng=None):
    """Return unit vector v_noisy such that cos(v, v_noisy) == target_cos (exact!)."""
    v = l2_norm(v)
    z = rng.standard_normal(v.shape)
    # Orthogonal component
    z = z - np.dot(z, v) * v
    z = z / max(float(np.linalg.norm(z)), 1e-12)
    alpha = float(target_cos)
    beta = float(np.sqrt(max(0.0, 1.0 - alpha * alpha)))
    return l2_norm(alpha * v + beta * z)
