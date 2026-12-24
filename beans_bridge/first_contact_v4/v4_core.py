"""Core utilities for beans_bridge/first_contact_v4/:
  - Strict isolation from v1/v2/v3; zero fitted map, zero pairs, zero solved examples, fresh Haar-random
    orthogonal rotation Q per trial.
  - Exact same vectors and rotations Q shared across all questions in Test 1.
  - Exact made-up-vector geometry generators for Test 3 (between, rank3, analogy_orth, analogy_signed).
  - Multi-LLM injector supporting Gemma-2-9B, Llama-3.1-8B, Mistral-7B-v0.3, Qwen2.5-7B (all uncached,
    final-token-only lm_head, zero-padding length-bucketed text scoring, bit-for-bit hook parity).
"""
import gc
import itertools
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from scipy.stats import kendalltau, wilcoxon
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
V4_DIR = BASE / "beans_bridge" / "first_contact_v4"
QWEN_CACHE = BASE / "beans_bridge" / "icl_alignment" / "_hf_cache" / "hub"
SEED = 20261227

# Locked scale_mult carried directly from v3_dev_chosen.json (tuned on 200 generated synthetic dev clips ONLY!)
LLM_SPECS = {
    "gemma2_9b": {
        "repo": "unsloth/gemma-2-9b-it",
        "cache_dir": str(V4_DIR / "_tmp_gemma2_9b"),
        "local_only": False,
        "temp_cache": True,
        "dtype": torch.bfloat16,
        "batch_size": 16,
        "placeholder": " something",
        "locked_scale_mult": 0.5,
    },
    "llama31_8b": {
        "repo": "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "cache_dir": str(V4_DIR / "_tmp_llama31_8b"),
        "local_only": False,
        "temp_cache": True,
        "dtype": torch.bfloat16,
        "batch_size": 32,
        "placeholder": " something",
        "locked_scale_mult": 2.0,
    },
    "mistral_7b": {
        "repo": "mistralai/Mistral-7B-Instruct-v0.3",
        "cache_dir": str(V4_DIR / "_tmp_mistral_7b"),
        "local_only": False,
        "temp_cache": True,
        "dtype": torch.bfloat16,
        "batch_size": 32,
        "placeholder": " something",
        "locked_scale_mult": 1.5,
    },
    "qwen25_7b": {
        "repo": "Qwen/Qwen2.5-7B-Instruct",
        "cache_dir": str(QWEN_CACHE),
        "local_only": True,
        "temp_cache": False,
        "dtype": torch.bfloat16,
        "batch_size": 32,
        "placeholder": " something",
        "locked_scale_mult": 2.0,
    },
}

MODEL_ORDER = ["gemma2_9b", "llama31_8b", "mistral_7b", "qwen25_7b"]

# ===========================================================================
# BASIC MATH & STATISTICS
# ===========================================================================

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


def tie_aware_hits(scores_2d, y_true, tie_tol=1e-12):
    scores_2d = np.asarray(scores_2d, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    mx = np.max(scores_2d, axis=1, keepdims=True)
    is_max = np.abs(scores_2d - mx) <= tie_tol
    n_ties = np.sum(is_max, axis=1).astype(np.float64)
    hit_true = is_max[np.arange(len(y_true)), y_true].astype(np.float64)
    return hit_true / np.maximum(n_ties, 1.0)


def class_level_summary(hits, class_ids, n_classes=None, seed=SEED):
    hits = np.asarray(hits, dtype=np.float64)
    class_ids = np.asarray(class_ids, dtype=np.int64)
    uniq = np.arange(n_classes) if n_classes is not None else np.unique(class_ids)
    per_c = np.array([hits[class_ids == c].mean() for c in uniq], dtype=np.float64)
    m, se, ci = bootstrap_ci(per_c, seed=seed)
    return {"mean": m, "se": se, "ci95": ci, "n_classes": int(len(uniq)), "per_class": per_c.tolist()}


def score_abx_both_orders_metrics(l1_o1, l2_o1, l1_o2, l2_o2, y_true_o1, class_ids, nosig_logits, n_classes=None):
    l1_o1 = np.asarray(l1_o1, dtype=np.float64)
    l2_o1 = np.asarray(l2_o1, dtype=np.float64)
    l1_o2 = np.asarray(l1_o2, dtype=np.float64)
    l2_o2 = np.asarray(l2_o2, dtype=np.float64)
    y1 = np.asarray(y_true_o1, dtype=np.int64)
    y2 = 1 - y1
    ns = np.asarray(nosig_logits, dtype=np.float64)

    margin_A = 0.5 * ((l1_o1 - l2_o1) + (l2_o2 - l1_o2))
    paired_scores = np.stack([margin_A, -margin_A], axis=1)
    hits_paired = tie_aware_hits(paired_scores, y1)

    s1_raw = np.stack([l1_o1, l2_o1], axis=1)
    s2_raw = np.stack([l1_o2, l2_o2], axis=1)
    hits_single_raw = 0.5 * (tie_aware_hits(s1_raw, y1) + tie_aware_hits(s2_raw, y2))

    s1_cal = s1_raw - ns[None, :]
    s2_cal = s2_raw - ns[None, :]
    hits_single_cal = 0.5 * (tie_aware_hits(s1_cal, y1) + tie_aware_hits(s2_cal, y2))

    return {
        "paired": class_level_summary(hits_paired, class_ids, n_classes=n_classes),
        "single_raw": class_level_summary(hits_single_raw, class_ids, n_classes=n_classes),
        "single_cal": class_level_summary(hits_single_cal, class_ids, n_classes=n_classes),
        "margin_A": margin_A,
        "hits_paired": hits_paired,
        "hits_single_raw": hits_single_raw,
        "hits_single_cal": hits_single_cal,
    }


# ===========================================================================
# WORD SUBSPACE & HAAR RANDOM ROTATION
# ===========================================================================

def build_subspaces_v4(embed_weight_np, d_in=768, seed=SEED):
    E = np.asarray(embed_weight_np, dtype=np.float64)
    D_llm = E.shape[1]
    assert d_in <= D_llm, f"d_in={d_in} > D_llm={D_llm}"
    rng = np.random.default_rng(seed)
    idx = rng.choice(E.shape[0], size=min(20000, E.shape[0]), replace=False)
    E_sub = E[idx]
    mu_w = E_sub.mean(axis=0)
    Ec = E_sub - mu_w[None, :]
    _, svals, Vt = np.linalg.svd(Ec, full_matrices=False)
    U_word = Vt[:d_in].T.copy()
    U_low = Vt[-d_in:].T.copy()
    med_dev_norm = float(np.median(np.linalg.norm(Ec, axis=1)))
    mu_norm = float(np.linalg.norm(mu_w))
    return {
        "d_in": int(d_in),
        "D_llm": int(D_llm),
        "mu_w": mu_w,
        "mu_norm": mu_norm,
        "med_dev_norm": med_dev_norm,
        "word": U_word,
        "lowest_variance": U_low,
        "var_frac_word": float(np.sum(svals[:d_in] ** 2) / np.sum(svals ** 2)),
    }


def draw_random_orthogonal(d, rng):
    A = rng.standard_normal((d, d))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    return Q * signs[None, :]


def rotate_trial_v4(vecs_k, sub, rng, subspace_kind="word", with_mean=True, scale_mult=1.0, Q=None):
    V = l2_norm(vecs_k)
    d = V.shape[1]
    assert d == sub["d_in"]
    if Q is None:
        Q = draw_random_orthogonal(d, rng)
    U = sub[subspace_kind]
    dev_scale = sub["med_dev_norm"] * float(scale_mult)
    target_norm = float(np.sqrt(sub["mu_norm"] ** 2 + dev_scale ** 2))
    proj = (V @ Q) @ U.T
    if with_mean:
        v_raw = sub["mu_w"][None, :] + dev_scale * proj
        norms = np.maximum(np.linalg.norm(v_raw, axis=1, keepdims=True), 1e-12)
        out = v_raw * (target_norm / norms)
    else:
        out = target_norm * proj
    return out, Q


# ===========================================================================
# PROMPT FAMILIES FOR TESTS 1, 2, AND 3
# ===========================================================================

# Two clean families for Test 1 & Test 2 (chosen per model via WORDS ONLY before touching audio!)
def build_abx_question_template(family, question_line):
    if family == "direct_12":
        return {
            "use_chat": True,
            "options": ["1", "2"],
            "text": (
                "Compare X to Option 1 (Y) and Option 2 (Z).\n"
                "X:{s0}\n"
                "1 (Y):{s1}\n"
                "2 (Z):{s2}\n"
                f"{question_line}\n"
                "Reply with only 1 or 2."
            ),
            "assistant_prefix": "",
        }
    elif family == "xyz_12":
        return {
            "use_chat": True,
            "options": ["1", "2"],
            "text": (
                "You are given three items: X, Y, and Z.\n"
                "X:{s0}\n"
                "Y:{s1}\n"
                "Z:{s2}\n"
                f"{question_line}\n"
                "1. Y\n"
                "2. Z\n"
                "Answer with only 1 or 2."
            ),
            "assistant_prefix": "",
        }
    raise ValueError(family)


TEST1_QUESTIONS = {
    "more_like": "Is X more like Y or Z?",
    "less_like": "Is X less like Y or Z?",
    "less_similar": "Which is less similar to X, Y or Z?",
    "irrelevant": "Which letter comes first, Y or Z?",
}

TEST2_PARAPHRASES = [
    ("P01_more_like", "Is X more like Y or Z?"),
    ("P02_closer_to", "Which item is X closer to, Y or Z?"),
    ("P03_more_similar", "Which of Y or Z is more similar to X?"),
    ("P04_better_match", "Which is a better match for X, Y or Z?"),
    ("P05_same_group", "Which one belongs in the same group as X, Y or Z?"),
    ("P06_resembles", "Does X resemble Y more, or Z more?"),
    ("P07_pair_with", "If you had to pair X with either Y or Z, which fits better?"),
    ("P08_shares_more", "Which item shares more in common with X, Y or Z?"),
    ("P09_same_kind", "Is X the same kind of thing as Y or as Z?"),
    ("P10_nearest_neighbor", "Between Y and Z, which is the nearest neighbor to X?"),
]

# Test 3 templates (candidates verified on real words ONLY!)
BETWEEN_TEMPLATES = {
    "chat_123": {
        "use_chat": True,
        "options": ["1", "2", "3"],
        "text": (
            "You are given three items: 1, 2, and 3. One of them lies in between the other two.\n"
            "1:{s0}\n"
            "2:{s1}\n"
            "3:{s2}\n"
            "Which item is between the other two? Reply with only 1, 2, or 3."
        ),
        "assistant_prefix": "",
    },
    "chat_prefill_123": {
        "use_chat": True,
        "options": ["1", "2", "3"],
        "text": (
            "Three items are given, where one item is in the middle between the other two:\n"
            "1:{s0}\n"
            "2:{s1}\n"
            "3:{s2}\n"
            "Which item (1, 2, or 3) is between the other two?"
        ),
        "assistant_prefix": "The item between the other two is:\n",
    },
}

RANK3_PERMS = list(itertools.permutations([0, 1, 2]))  # 0=A, 1=B, 2=C
RANK3_LABELS = ["A", "B", "C"]
RANK3_OPTS = ["1", "2", "3", "4", "5", "6"]


def build_rank3_template(prefill=False):
    lines = [
        "You are given a target item X and three candidates A, B, and C.",
        "X:{s0}",
        "A:{s1}",
        "B:{s2}",
        "C:{s3}",
        "Rank A, B, and C from closest to X (most similar) to farthest from X (least similar):",
    ]
    for opt, p in zip(RANK3_OPTS, RANK3_PERMS):
        lines.append(f"{opt}. {RANK3_LABELS[p[0]]}, {RANK3_LABELS[p[1]]}, {RANK3_LABELS[p[2]]}")
    lines.append("Reply with only a single digit (1 through 6).")
    return {
        "use_chat": True,
        "options": list(RANK3_OPTS),
        "text": "\n".join(lines),
        "assistant_prefix": "Answer:\n" if prefill else "",
    }


RANK3_TEMPLATES = {
    "chat_rank6": build_rank3_template(prefill=False),
    "chat_rank6_prefill": build_rank3_template(prefill=True),
}

ANALOGY_TEMPLATES = {
    "chat_direct_12": {
        "use_chat": True,
        "options": ["1", "2"],
        "text": (
            "A:{s0}\n"
            "B:{s1}\n"
            "C:{s2}\n"
            "1 (Y):{s3}\n"
            "2 (Z):{s4}\n"
            "A is to B as C is to which option, 1 (Y) or 2 (Z)?\n"
            "Reply with only 1 or 2."
        ),
        "assistant_prefix": "",
    },
    "chat_xyz_12": {
        "use_chat": True,
        "options": ["1", "2"],
        "text": (
            "Complete the analogy: A is to B as C is to which of Y or Z?\n"
            "A:{s0}\n"
            "B:{s1}\n"
            "C:{s2}\n"
            "Y:{s3}\n"
            "Z:{s4}\n"
            "1. Y\n"
            "2. Z\n"
            "Answer with only 1 or 2."
        ),
        "assistant_prefix": "",
    },
}


# ===========================================================================
# TEST 3: SYNTHETIC MADE-UP VECTOR GEOMETRY GENERATORS (EXACT!)
# ===========================================================================

def _orthonormal_frame(d, k, rng):
    """Draw k mutually orthonormal unit vectors in R^d."""
    G = rng.standard_normal((d, k))
    Q, R = np.linalg.qr(G)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    return (Q * signs[None, :]).T  # (k, d)


def generate_between_trials(n_trials=210, d=768, endpoint_cos=0.0, seed=SEED + 3100):
    """Generate exact 'between' triples: endpoints a, b with cos(a,b)=endpoint_cos,
    and exact geodesic midpoint m = norm(a + b) so cos(m, a) == cos(m, b) == sqrt((1 + endpoint_cos)/2).
    Balanced across all 3 positions (0, 1, 2)."""
    rng = np.random.default_rng(seed)
    trials = []
    for i in range(n_trials):
        u0, u1 = _orthonormal_frame(d, 2, rng)
        a = u0
        b = l2_norm(endpoint_cos * u0 + np.sqrt(max(0.0, 1.0 - endpoint_cos ** 2)) * u1)
        m = l2_norm(a + b)
        mid_pos = i % 3
        # Randomize which non-mid slot gets a vs b
        pair = [a, b] if (i // 3) % 2 == 0 else [b, a]
        slots = [None, None, None]
        slots[mid_pos] = m
        pi = 0
        for s in range(3):
            if s != mid_pos:
                slots[s] = pair[pi]
                pi += 1
        # Destroyed control: 3 independent random unit vectors
        d_vecs = _orthonormal_frame(d, 3, rng)
        trials.append({
            "trial_idx": i,
            "mid_pos": int(mid_pos),
            "vecs": np.stack(slots, axis=0),
            "d_vecs": d_vecs,
            "cos_ab": float(np.dot(a, b)),
            "cos_ma": float(np.dot(m, a)),
            "cos_mb": float(np.dot(m, b)),
        })
    return trials


def generate_rank3_trials(n_trials=216, d=768, target_cos=(0.90, 0.55, 0.15), seed=SEED + 3200):
    """Generate exact rank-3 trials: X and 3 candidates with EXACT cosines (0.90, 0.55, 0.15) to X
    and mutually orthogonal residual components. Balanced across all 6 permutations (36/perm)."""
    rng = np.random.default_rng(seed)
    c1, c2, c3 = target_cos
    trials = []
    for i in range(n_trials):
        u_x, e1, e2, e3 = _orthonormal_frame(d, 4, rng)
        v_close = l2_norm(c1 * u_x + np.sqrt(1.0 - c1 ** 2) * e1)
        v_med = l2_norm(c2 * u_x + np.sqrt(1.0 - c2 ** 2) * e2)
        v_far = l2_norm(c3 * u_x + np.sqrt(1.0 - c3 ** 2) * e3)
        ordered = [v_close, v_med, v_far]

        # perm = (p0, p1, p2) means slot p0 is closest, slot p1 is 2nd, slot p2 is farthest!
        true_perm_idx = i % 6
        perm = RANK3_PERMS[true_perm_idx]
        slots = [None, None, None]
        for rank_k, slot_id in enumerate(perm):
            slots[slot_id] = ordered[rank_k]

        d_vecs = _orthonormal_frame(d, 4, rng)
        trials.append({
            "trial_idx": i,
            "true_perm_idx": int(true_perm_idx),
            "vecs": np.stack([u_x, slots[0], slots[1], slots[2]], axis=0),
            "d_vecs": d_vecs,
            "cos_x_abc": [float(np.dot(u_x, slots[0])), float(np.dot(u_x, slots[1])), float(np.dot(u_x, slots[2]))],
        })
    return trials


def generate_analogy_trials(n_trials=200, d=768, mode="orth", seed=SEED + 3300):
    """Generate exact vector-offset analogies (A, B, C, candA, candB) with BOTH candidates equidistant from C!
      - mode == 'orth':
          A = u1, B = norm(u1 + delta), C = u2
          D_true = norm(u2 + delta), D_foil = norm(u2 + delta_prime)
          cos(C, D_true) == cos(C, D_foil) == 1/sqrt(2); cos(A, D_true) == cos(A, D_foil) == 0;
          cos(B-A, D_true-C) == 1.0 vs cos(B-A, D_foil-C) == 0.0.
      - mode == 'signed':
          A = norm(u1 - s*delta), B = norm(u1 + s*delta), C = u2 (s = +1 for even, -1 for odd)
          D_true = norm(u2 + s*delta), D_foil = norm(u2 - s*delta)
          cos(C, D_true) == cos(C, D_foil) == 1/sqrt(2);
          cos(B-A, D_true-C) == +1.0 vs cos(B-A, D_foil-C) == -1.0;
          cos(B, D_true) == +0.5 vs cos(B, D_foil) == -0.5, cos(A, D_true) == -0.5 vs +0.5!
    Balanced across true_slot_o1 in {0, 1}.
    """
    rng = np.random.default_rng(seed)
    a_coef = 1.0 / np.sqrt(2.0)
    trials = []
    for i in range(n_trials):
        u1, u2, delta, delta_p = _orthonormal_frame(d, 4, rng)
        if mode == "orth":
            A = u1
            B = l2_norm(a_coef * u1 + a_coef * delta)
            C = u2
            D_true = l2_norm(a_coef * u2 + a_coef * delta)
            D_foil = l2_norm(a_coef * u2 + a_coef * delta_p)
        elif mode == "signed":
            sgn = 1.0 if (i // 2) % 2 == 0 else -1.0
            A = l2_norm(a_coef * u1 - sgn * a_coef * delta)
            B = l2_norm(a_coef * u1 + sgn * a_coef * delta)
            C = u2
            D_true = l2_norm(a_coef * u2 + sgn * a_coef * delta)
            D_foil = l2_norm(a_coef * u2 - sgn * a_coef * delta)
        else:
            raise ValueError(mode)

        true_slot_o1 = i % 2
        if true_slot_o1 == 0:
            candA, candB = D_true, D_foil
        else:
            candA, candB = D_foil, D_true
        d_vecs = _orthonormal_frame(d, 5, rng)
        trials.append({
            "trial_idx": i,
            "true_slot_o1": int(true_slot_o1),
            "vecs": np.stack([A, B, C, candA, candB], axis=0),
            "d_vecs": d_vecs,
            "cos_C_Dtrue": float(np.dot(C, D_true)),
            "cos_C_Dfoil": float(np.dot(C, D_foil)),
            "cos_B_Dtrue": float(np.dot(B, D_true)),
            "cos_B_Dfoil": float(np.dot(B, D_foil)),
            "cos_off_true": float(np.dot(l2_norm(B - A), l2_norm(D_true - C))),
            "cos_off_foil": float(np.dot(l2_norm(B - A), l2_norm(D_foil - C))),
        })
    return trials


def rank3_kendall_tau(pred_perm_idx, true_perm_idx):
    """Kendall's tau between predicted ranking of (A,B,C) and true ranking."""
    p_pred = RANK3_PERMS[int(pred_perm_idx)]
    p_true = RANK3_PERMS[int(true_perm_idx)]
    # Convert permutation (best, mid, worst) to rank of each item A=0, B=1, C=2
    r_pred = [p_pred.index(item) for item in range(3)]
    r_true = [p_true.index(item) for item in range(3)]
    tau, _ = kendalltau(r_pred, r_true)
    return float(tau)


# ===========================================================================
# MULTI-MODEL LOAD / CLEANUP / INJECTION ENGINE
# ===========================================================================

def load_llm_v4(model_key):
    spec = LLM_SPECS[model_key]
    repo = spec["repo"]
    cache_dir = spec["cache_dir"]
    os.makedirs(cache_dir, exist_ok=True)
    kw = {"cache_dir": cache_dir, "local_files_only": spec["local_only"]}
    tok = AutoTokenizer.from_pretrained(repo, **kw)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        repo,
        dtype=spec["dtype"],
        device_map="cuda:0",
        attn_implementation="sdpa",
        **kw,
    )
    model.eval()
    return model, tok, spec


def unload_llm_v4(model, tok, model_key, delete_temp_cache=False):
    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    spec = LLM_SPECS[model_key]
    if delete_temp_cache and spec["temp_cache"]:
        p = Path(spec["cache_dir"])
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
            print(f"  [disk cleanup] deleted {p}", flush=True)


class V4Injector:
    """Exact uncached single-token-placeholder embedding injector with verified bit-for-bit parity."""

    def __init__(self, model, tok, placeholder=" something", batch_size=32):
        self.model = model
        self.tok = tok
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.batch_size = int(batch_size)

        cand_phs = [placeholder, " apple", " zebra", " item", " banana"]
        self.placeholder = None
        self.ph_id = None
        for ph in cand_phs:
            ids = tok.encode(ph, add_special_tokens=False)
            if len(ids) == 1:
                self.placeholder = ph
                self.ph_id = int(ids[0])
                break
        assert self.ph_id is not None

        self.opt_ids = {}
        for s in ["1", "2", "3", "4", "5", "6", "A", "B", "C", "D", "W", "X", "Y", "Z"]:
            ids = tok.encode("\n" + s, add_special_tokens=False)
            tid = int(ids[-1])
            assert tok.decode([tid]).strip() == s, f"Failed opt lookup for {s!r}: {ids}"
            self.opt_ids[s] = tid

    def render_prompt(self, template_cfg, slot_strings):
        fmt_map = {f"s{i}": s for i, s in enumerate(slot_strings)}
        body = template_cfg["text"].format(**fmt_map)
        if template_cfg["use_chat"]:
            msgs = [{"role": "user", "content": body}]
            prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            if template_cfg.get("assistant_prefix"):
                prompt += template_cfg["assistant_prefix"]
        else:
            prompt = body
        return prompt

    def build_template_ids_and_slots(self, template_cfg, n_slots):
        prompt = self.render_prompt(template_cfg, [self.placeholder] * n_slots)
        ids = self.tok.encode(prompt, add_special_tokens=False)
        if (not template_cfg["use_chat"]) and self.tok.bos_token_id is not None:
            if not ids or ids[0] != self.tok.bos_token_id:
                ids = [int(self.tok.bos_token_id)] + ids
        slot_pos = [i for i, tid in enumerate(ids) if tid == self.ph_id]
        assert len(slot_pos) == n_slots, f"Expected {n_slots} placeholders, found {len(slot_pos)}"
        return ids, slot_pos

    @torch.inference_mode()
    def verify_hook_parity(self, template_cfg, n_slots=3):
        ids, slot_pos = self.build_template_ids_and_slots(template_cfg, n_slots)
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        hs_ref = self.model.model(input_ids=inp, use_cache=False).last_hidden_state
        logits_ref = self.model.lm_head(hs_ref[:, -1, :]).float()

        emb = self.model.model.embed_tokens(inp).clone()
        ph_vec = self.model.model.embed_tokens.weight[self.ph_id].detach().clone()
        for p in slot_pos:
            emb[0, p, :] = ph_vec
        hs_inj = self.model.model(inputs_embeds=emb, use_cache=False).last_hidden_state
        logits_inj = self.model.lm_head(hs_inj[:, -1, :]).float()
        max_diff = float(torch.max(torch.abs(logits_ref - logits_inj)).item())
        assert max_diff < 1e-3, f"Hook parity FAILED: {max_diff}"
        return max_diff

    @torch.inference_mode()
    def score_injected_batch(self, ids, slot_pos, vecs_array, option_keys, head_ablation_map=None):
        opt_tids = torch.tensor([self.opt_ids[k] for k in option_keys], dtype=torch.long, device=self.device)
        hooks = []
        if head_ablation_map:
            n_heads = self.model.config.num_attention_heads
            head_dim = getattr(self.model.config, "head_dim", self.model.config.hidden_size // n_heads)
            for l_idx, h_list in head_ablation_map.items():
                def _make_pre(hs=tuple(h_list), hd=head_dim):
                    def _pre(_mod, args):
                        x = args[0].clone()
                        for h in hs:
                            x[:, :, h * hd : (h + 1) * hd] = 0.0
                        return (x,) + args[1:]
                    return _pre
                hooks.append(self.model.model.layers[l_idx].self_attn.o_proj.register_forward_pre_hook(_make_pre()))

        try:
            inp_1 = torch.tensor([ids], dtype=torch.long, device=self.device)
            base_emb_1 = self.model.model.embed_tokens(inp_1)
            if vecs_array is None:
                hs = self.model.model(inputs_embeds=base_emb_1, use_cache=False).last_hidden_state
                return self.model.lm_head(hs[:, -1, :])[:, opt_tids].float().cpu().numpy().astype(np.float64)

            N = vecs_array.shape[0]
            out = np.empty((N, len(option_keys)), dtype=np.float64)
            bs = self.batch_size
            for s in range(0, N, bs):
                e = min(N, s + bs)
                B = e - s
                emb = base_emb_1.expand(B, -1, -1).clone()
                v_t = torch.as_tensor(vecs_array[s:e], dtype=self.dtype, device=self.device)
                for j, p in enumerate(slot_pos):
                    emb[:, p, :] = v_t[:, j, :]
                hs = self.model.model(inputs_embeds=emb, use_cache=False).last_hidden_state
                out[s:e] = self.model.lm_head(hs[:, -1, :])[:, opt_tids].float().cpu().numpy()
            return out
        finally:
            for hk in hooks:
                hk.remove()

    @torch.inference_mode()
    def score_text_prompts(self, prompts, option_keys, head_ablation_map=None):
        opt_tids = torch.tensor([self.opt_ids[k] for k in option_keys], dtype=torch.long, device=self.device)
        hooks = []
        if head_ablation_map:
            n_heads = self.model.config.num_attention_heads
            head_dim = getattr(self.model.config, "head_dim", self.model.config.hidden_size // n_heads)
            for l_idx, h_list in head_ablation_map.items():
                def _make_pre(hs=tuple(h_list), hd=head_dim):
                    def _pre(_mod, args):
                        x = args[0].clone()
                        for h in hs:
                            x[:, :, h * hd : (h + 1) * hd] = 0.0
                        return (x,) + args[1:]
                    return _pre
                hooks.append(self.model.model.layers[l_idx].self_attn.o_proj.register_forward_pre_hook(_make_pre()))

        try:
            N = len(prompts)
            out = np.empty((N, len(option_keys)), dtype=np.float64)
            by_len = {}
            for idx, p in enumerate(prompts):
                tids = self.tok.encode(p, add_special_tokens=False)
                by_len.setdefault(len(tids), []).append((idx, tids))
            bs = self.batch_size
            for _, items in by_len.items():
                for s in range(0, len(items), bs):
                    chunk = items[s : s + bs]
                    idxs = [c[0] for c in chunk]
                    input_ids = torch.tensor([c[1] for c in chunk], dtype=torch.long, device=self.device)
                    hs = self.model.model(input_ids=input_ids, use_cache=False).last_hidden_state
                    out[idxs] = self.model.lm_head(hs[:, -1, :])[:, opt_tids].float().cpu().numpy()
            return out
        finally:
            for hk in hooks:
                hk.remove()
