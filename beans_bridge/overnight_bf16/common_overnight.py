"""Shared data loaders, exact ICRL baselines (arXiv:2509.17552), and utilities
for the Overnight PyTorch bf16 Suite (Runs 1, 2, 3, and 4).

Strictly read-only with respect to all sealed files in beans_bridge/.
"""
import csv
import hashlib
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

OVERNIGHT_DIR = Path(__file__).resolve().parent
ROOT = OVERNIGHT_DIR.parent
MULTIMODEL_DIR = ROOT / "multimodel"
HF_CACHE = OVERNIGHT_DIR / "_hf_cache"

sys.path.insert(0, str(MULTIMODEL_DIR))
from data_loader import (  # noqa: E402
    MIX,
    PRIMARY_WORDS,
    SECOND_WORDS,
    align_refs_procrustes,
    boot_means,
    build_episode_arms,
    contradiction_pair_bound,
    directions,
    load_beans_episodes,
    load_subvoronoi_pairs,
    load_vision_episodes,
    lowdin_orthonormalize,
    orth_to,
    project_to_ref_span,
    summarize_metric,
    summarize_paired_contrast,
    unit64,
)

DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
SUMS = [str(i) for i in range(19)]
CMPS = ["First", "Second", "Equal"]

# Canonical nested order for Speech Commands v0.02 capacity curve (V = 4, 10, 20, 35)
CAPACITY_WORDS_35 = [
    # V=4 (matches Battery 6)
    "up", "right", "down", "left",
    # V=10 (+6 core commands)
    "yes", "no", "go", "stop", "on", "off",
    # V=20 (+10 spoken digits)
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    # V=35 (+15 remaining Speech Commands v0.02 classes)
    "bed", "bird", "cat", "dog", "happy", "house", "tree", "wow",
    "backward", "follow", "forward", "learn", "visual", "marvin", "sheila",
]


def wipe_hf_cache():
    """Remove all downloaded weights from the dedicated overnight HF cache."""
    if HF_CACHE.exists():
        shutil.rmtree(HF_CACHE, ignore_errors=True)
    HF_CACHE.mkdir(parents=True, exist_ok=True)


def load_beans_with_raw():
    """Load exact 600 non-zebra BEANS-Next pooled episodes WITH raw 5632-dim embeddings + unique bank."""
    pooled_eps, song_eps = load_beans_episodes()
    with np.load(ROOT / "induction/codes.npz") as f:
        codes = dict(zip(f["sources"], f["codes"], strict=True))

    unique_stems = sorted({s for ep in pooled_eps for s in ep["stems"]})
    bank = np.stack([codes[s].astype(np.float64) for s in unique_stems])  # (N_bank, 5632)
    for ep in pooled_eps:
        ep["raw5"] = np.stack([codes[s].astype(np.float64) for s in ep["stems"]])  # (5, 5632)
    return pooled_eps, song_eps, bank


def load_vision_with_raw():
    """Load exact 200 CIFAR-10 DINOv2 episodes WITH raw 384-dim embeddings + full bank."""
    plan = json.loads((ROOT / "vision_rotation/plan.json").read_text())
    d = np.load(ROOT / "vision_rotation/embeddings.npz")
    x_all, orig_idx = d["x"].astype(np.float64), d["idx"]
    orig_to_pos = {int(v): i for i, v in enumerate(orig_idx)}

    episodes = []
    used_pos = set()
    for ep in plan["episodes"]:
        ref_pos = [orig_to_pos[i] for i in ep["ref_orig_idx"]]
        q_pos = orig_to_pos[ep["q_orig_idx"]]
        used_pos.update(ref_pos)
        used_pos.add(q_pos)
        raw5 = x_all[ref_pos + [q_pos]]
        _, coords3, _ = project_to_ref_span(raw5)
        nearest = int(np.argmax(coords3[:4] @ coords3[4]))
        assert nearest == int(ep["nearest"])
        episodes.append(
            dict(
                id=ep["id"],
                order=ep["order"],
                truth=int(ep["truth"]),
                nearest=nearest,
                group=ep["id"],
                coords3=coords3,
                raw5=raw5,
            )
        )
    bank = x_all[sorted(used_pos)]  # (N_bank, 384)
    assert len(episodes) == 200
    assert abs(np.mean([e["nearest"] == e["truth"] for e in episodes]) - 0.8550) < 1e-9
    return episodes, bank


def load_esc50_balanced(n_per_encoder=600, seed=20261221):
    """Load exact n=600 balanced ESC-50 episodes for SongMAE (1536d) and Dasheng (768d).

    Uses the exact same 600 stratified episode IDs across both encoders, balanced across
    truth slot (0..3), cyclic order (BDAC/CABD/DBCA/ACDB), and distractor stratum (family/random).
    """
    with np.load(ROOT / "replica/vectors.npz", allow_pickle=False) as f:
        vec_bank = {k: f[k].astype(np.float64) for k in ("songmae", "dasheng")}
    trials = json.loads((ROOT / "replica/trials.json").read_text())
    truth_meta = json.loads((ROOT / "replica/truth.json").read_text())

    by_series = {"songmae": {}, "dasheng": {}}
    with (ROOT / "direct/esc-paired.csv").open() as f:
        for row in csv.DictReader(f):
            if row["series"] in by_series:
                by_series[row["series"]][row["id"]] = row

    # Stratify deterministically over (truth, order, distractors): 4 * 4 * 2 = 32 strata
    # 600 / 32 = 18.75 -> pick 19 from first 24 strata, 18 from last 8 strata = 600 exactly
    strata = defaultdict(list)
    for eid in sorted(by_series["songmae"].keys()):
        r = by_series["songmae"][eid]
        key = (int(r["truth"]), r["order"], truth_meta[eid]["distractors"])
        strata[key].append(eid)

    rng = np.random.default_rng(seed)
    chosen_ids = []
    sorted_keys = sorted(strata.keys())
    assert len(sorted_keys) == 32
    for idx, sk in enumerate(sorted_keys):
        cands = sorted(strata[sk])
        rng.shuffle(cands)
        need = 19 if idx < 24 else 18
        assert len(cands) >= need, (sk, len(cands), need)
        chosen_ids.extend(cands[:need])
    chosen_ids.sort()
    assert len(chosen_ids) == n_per_encoder

    out = {}
    for enc in ("songmae", "dasheng"):
        eps = []
        used_idx = set()
        for eid in chosen_ids:
            row = by_series[enc][eid]
            t_idx = trials[eid]
            used_idx.update(t_idx)
            raw5 = vec_bank[enc][t_idx]  # (5, D_enc)
            _, coords3, _ = project_to_ref_span(raw5)
            nearest = int(np.argmax(coords3[:4] @ coords3[4]))
            assert nearest == int(row["nearest"]), (enc, eid, nearest, row["nearest"])
            eps.append(
                dict(
                    id=eid,
                    series=enc,
                    domain="esc",
                    order=row["order"],
                    group=row["group"],
                    truth=int(row["truth"]),
                    nearest=nearest,
                    distractors=truth_meta[eid]["distractors"],
                    coords3=coords3,
                    raw5=raw5,
                )
            )
        bank = vec_bank[enc][sorted(used_idx)]
        out[enc] = (eps, bank)
    return out


def sample_native_token_pool(E_cpu, n_pool=4096, seed=35188):
    """Sample a deterministic pool of native non-zero LLM token embeddings."""
    V, D = E_cpu.shape
    row_norms = np.linalg.norm(E_cpu, axis=1)
    lo = min(1024, V // 10)
    hi = max(lo + 4096, int(V * 0.90))
    cand_ids = np.flatnonzero(row_norms[lo:hi] > 1e-6) + lo
    rng = np.random.default_rng(seed)
    ids = rng.choice(cand_ids, size=min(n_pool, len(cand_ids)), replace=False)
    return E_cpu[ids].astype(np.float64)


class ICRLProjectors:
    """Exact training-free ICRL baselines matching ztlmememe/LLMxFM_ICRL (arXiv:2509.17552).

    Fits strictly unsupervised statistics on the source feature bank H_bank (zero labels!)
    and native LLM token pool E_pool.
    """

    def __init__(self, H_bank, E_pool, d_model, median_native_norm, seed=20250917):
        H_bank = np.asarray(H_bank, dtype=np.float64)
        E_pool = np.asarray(E_pool, dtype=np.float64)
        N_bank, d_in = H_bank.shape
        self.d_in = d_in
        self.d_model = d_model
        self.median_native_norm = float(median_native_norm)

        rng = np.random.default_rng(seed)

        # Target native token statistics (scalar & coordinatewise)
        self.mu_B = E_pool.mean(axis=0)  # (d_model,)
        self.sig_B = E_pool.std(axis=0) + 1e-6  # (d_model,)
        self.scalar_mu_B = float(E_pool.mean())
        self.scalar_sig_B = float(E_pool.std()) + 1e-8

        # 1. icrl_zeropad stats
        # Zero-pad (or slice first d_model dims if d_in > d_model) and standardize mean/var to match native tokens
        Z_bank = self._raw_zeropad(H_bank)
        self.zp_mu = float(Z_bank.mean())
        self.zp_sig = float(Z_bank.std()) + 1e-8

        # 2. icrl_randproj: P ~ N(0, 1/d_in), scaled to match native median norm
        self.P = rng.normal(0.0, 1.0 / np.sqrt(d_in), size=(d_in, d_model))
        A_bank = H_bank @ self.P  # (N_bank, d_model)
        self.rp_mean_norm = float(np.median(np.linalg.norm(A_bank, axis=1))) + 1e-8

        # 3. icrl_ot_embed: exact coordinatewise affine moment matching on H @ P -> E_pool
        self.mu_A = A_bank.mean(axis=0)
        self.sig_A = A_bank.std(axis=0) + 1e-6
        self.ot_scale = self.sig_B / self.sig_A
        self.ot_shift = self.mu_B - self.ot_scale * self.mu_A

        # 4. icrl_ot_pca: unsupervised PCA on H_bank (top r PCs) -> random Gaussian lift -> OT coordinatewise affine
        self.h_mean = H_bank.mean(axis=0)
        H_c = H_bank - self.h_mean
        r = min(64, d_in, N_bank - 1)
        # Compact SVD via Gram or direct SVD
        if N_bank < d_in:
            u, s, vt = np.linalg.svd(H_c, full_matrices=False)
            self.pca_V = vt[:r].T  # (d_in, r)
        else:
            cov = (H_c.T @ H_c) / max(1, N_bank - 1)
            evals, evecs = np.linalg.eigh(cov)
            self.pca_V = evecs[:, -r:][:, ::-1]  # (d_in, r)
        self.P_pca = rng.normal(0.0, 1.0 / np.sqrt(r), size=(r, d_model))
        A_pca = (H_c @ self.pca_V) @ self.P_pca  # (N_bank, d_model)
        self.mu_Ap = A_pca.mean(axis=0)
        self.sig_Ap = A_pca.std(axis=0) + 1e-6
        self.ot_pca_scale = self.sig_B / self.sig_Ap
        self.ot_pca_shift = self.mu_B - self.ot_pca_scale * self.mu_Ap

    def _raw_zeropad(self, X):
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        if self.d_in <= self.d_model:
            out = np.zeros((n, self.d_model), dtype=np.float64)
            out[:, : self.d_in] = X
            return out
        return X[:, : self.d_model].copy()

    def transform_all(self, raw5):
        """Return dict of (5, d_model) float32 embeddings for all 4 ICRL baselines."""
        raw5 = np.asarray(raw5, dtype=np.float64)
        # 1. icrl_zeropad
        zp = self._raw_zeropad(raw5)
        zp = (zp - self.zp_mu) / self.zp_sig * self.scalar_sig_B + self.scalar_mu_B

        # 2. icrl_randproj
        proj = raw5 @ self.P
        rp = proj * (self.median_native_norm / self.rp_mean_norm)

        # 3. icrl_ot_embed: T(x)_j = (sig_B,j / sig_A,j) x_j + (mu_B,j - s_j mu_A,j)
        ot_emb = proj * self.ot_scale[None, :] + self.ot_shift[None, :]

        # 4. icrl_ot_pca
        pca_proj = ((raw5 - self.h_mean[None, :]) @ self.pca_V) @ self.P_pca
        ot_pca = pca_proj * self.ot_pca_scale[None, :] + self.ot_pca_shift[None, :]

        return {
            "icrl_zeropad": zp.astype(np.float32),
            "icrl_randproj": rp.astype(np.float32),
            "icrl_ot_embed": ot_emb.astype(np.float32),
            "icrl_ot_pca": ot_pca.astype(np.float32),
        }


def polar_frame(a):
    """Closed-form rank-(K-1) polar Procrustes frame (exact match to spoken_digits/align_and_audit.py)."""
    a = np.asarray(a, dtype=np.float64)
    origin = a.mean(axis=0)
    c = a - origin
    u, s, vt = np.linalg.svd(c, full_matrices=False)
    assert s[-2] > s[0] * 1e-7 and s[-1] < 1e-7 * s[0], f"Unexpected singular values: {s}"
    f = u[:, :-1] @ vt[:-1]
    assert np.allclose(f @ f.T, np.eye(len(c)) - 1.0 / len(c), atol=1e-7)
    radius = float(np.linalg.norm(c, axis=-1).mean())
    cond = float(s[0] / s[-2])
    return origin, f, radius, cond


def polar_embed_words(x, prototypes, word_embs):
    """Map acoustic features x from prototype simplex into LLM word embedding simplex (zero human training)."""
    mean_a, f_a, _, cond_a = polar_frame(prototypes)
    mean_b, f_b, r_b, cond_b = polar_frame(word_embs)
    signals = (np.asarray(x, dtype=np.float64) - mean_a) @ f_a.T
    signed = unit64(signals)
    projected = signed @ f_b
    assert np.allclose(projected @ f_b.T, signed, atol=1e-7)
    assert np.allclose(np.linalg.norm(projected, axis=-1), 1.0, atol=1e-7)
    return (mean_b + r_b * projected).astype(np.float32), signals, dict(
        word_radius=r_b, cond_proto=cond_a, cond_words=cond_b
    )
