"""Shared data, splits, rotations, controls, and metrics for the 50-Way K-Shot ESC-50 Benchmark.

Strictly read-only with respect to all sealed files in beans_bridge/ and esc/.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

ESC_DIR = Path(__file__).resolve().parent
BRIDGE_ROOT = ESC_DIR.parent
REPO_ROOT = BRIDGE_ROOT.parent
FEATS_PATH = REPO_ROOT / "esc" / "feats.npz"

FOLDS = [1, 2, 3, 4, 5]
SEEDS = [0, 1, 2]
K_LIST = [1, 2, 4, 8, 16]
N_CLASSES = 50

# 64 candidate clean, short, distinct, non-acoustic English words for 50 class labels.
# Every model selects the first 50 that encode as a single token with leading space (" " + w)
# and excludes them completely from the anchor word pool.
CANDIDATE_CLASS_LABELS = [
    "amber", "anchor", "apple", "apron", "arrow", "atlas", "badge", "baker",
    "bamboo", "banner", "barrel", "basket", "beacon", "berry", "bison", "blanket",
    "blossom", "boulder", "branch", "bread", "brick", "bridge", "bronze", "bucket",
    "butter", "button", "cabin", "cable", "cactus", "camel", "candle", "cannon",
    "canvas", "canyon", "carpet", "carrot", "castle", "cedar", "celery", "chalk",
    "cherry", "chisel", "cider", "citrus", "clover", "cobalt", "coffee", "collar",
    "comet", "compass", "copper", "coral", "cotton", "cradle", "crayon", "crown",
    "crystal", "curtain", "dagger", "daisy", "desert", "diamond", "donkey", "drawer",
]


def unit64(x):
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(n < 1e-12):
        raise ValueError("zero-length vector")
    return x / n


def hash_bytes(arr):
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float64).tobytes()).digest()


def load_esc50_features():
    """Load frozen ESC-50 Dasheng (768d) and SongMAE (1536d) clip features.

    Mean-pools over the 50 temporal frames (axis=1) and L2-normalizes each clip.
    """
    with np.load(FEATS_PATH, allow_pickle=False) as d:
        dasheng_raw = d["dasheng"].astype(np.float64).mean(axis=1)  # (2000, 768)
        songmae_raw = d["songmae"].astype(np.float64).mean(axis=1)  # (2000, 1536)
        target = d["target"].astype(np.int64)  # (2000,) in 0..49
        fold = d["fold"].astype(np.int64)  # (2000,) in 1..5
        classes = [str(c) for c in d["classes"].tolist()]
    dasheng = unit64(dasheng_raw)
    songmae = unit64(songmae_raw)
    assert dasheng.shape == (2000, 768)
    assert songmae.shape == (2000, 1536)
    assert len(np.unique(target)) == N_CLASSES and target.min() == 0 and target.max() == 49
    assert set(np.unique(fold).tolist()) == {1, 2, 3, 4, 5}
    return dict(
        dasheng=dasheng,
        songmae=songmae,
        target=target,
        fold=fold,
        classes=classes,
    )


def make_split(target, fold_arr, fold_id, seed, K):
    """Deterministic zero-leakage split for (fold_id, seed, K).

    - Test set: exact 400 clips with fold == fold_id.
    - Train pool: exact 1,600 clips with fold != fold_id (32 per class).
    - Nested K-shot sampling: for each class, permute the 32 train clips using (fold_id, seed)
      and take the first K clips.
    - Interleaved presentation order: shuffle the 50*K demonstrations randomly.
    - Balanced scrambled_extra_labels control (for K >= 2): keeps the k=0 clip of every class
      with its true label, and assigns a derangement (no fixed points) across the remaining
      50*(K-1) labels so class counts stay exactly K per class while all extra demos carry wrong labels.
    """
    test_idx = np.flatnonzero(fold_arr == fold_id)
    train_idx = np.flatnonzero(fold_arr != fold_id)
    assert len(test_idx) == 400 and len(train_idx) == 1600
    assert len(set(test_idx.tolist()).intersection(set(train_idx.tolist()))) == 0

    rng_pool = np.random.default_rng(10000 * fold_id + 100 * seed + 42)
    sup_idx = []
    sup_y = []
    is_anchor_shot = []
    for c in range(N_CLASSES):
        c_train = train_idx[target[train_idx] == c]
        assert len(c_train) == 32, (fold_id, c, len(c_train))
        perm = rng_pool.permutation(c_train)
        chosen = perm[:K]
        sup_idx.extend(chosen.tolist())
        sup_y.extend([c] * K)
        is_anchor_shot.extend([True] + [False] * (K - 1))

    sup_idx = np.array(sup_idx, dtype=np.int64)
    sup_y = np.array(sup_y, dtype=np.int64)
    is_anchor_shot = np.array(is_anchor_shot, dtype=bool)

    # Interleave demonstrations randomly (never grouped by class)
    rng_order = np.random.default_rng(20000 * fold_id + 1000 * seed + K)
    order = rng_order.permutation(len(sup_idx))
    sup_idx = sup_idx[order]
    sup_y = sup_y[order]
    is_anchor_shot = is_anchor_shot[order]

    # Build balanced scrambled_extra_labels (exact derangement on extra 50*(K-1) demos)
    sup_y_scrambled = sup_y.copy()
    if K >= 2:
        extra_pos = np.flatnonzero(~is_anchor_shot)
        extra_labels = sup_y[extra_pos].copy()
        rng_scr = np.random.default_rng(30000 * fold_id + 1000 * seed + K)
        # Cyclic class shift + random permutation until zero fixed points
        for attempt in range(100):
            cand = rng_scr.permutation(extra_labels)
            fixed = np.flatnonzero(cand == extra_labels)
            if len(fixed) == 0:
                break
            # Fix any remaining collisions via pairwise swaps with non-colliding entries
            for fpos in fixed:
                for swap_pos in range(len(cand)):
                    if cand[swap_pos] != extra_labels[fpos] and cand[fpos] != extra_labels[swap_pos]:
                        cand[fpos], cand[swap_pos] = cand[swap_pos], cand[fpos]
                        break
            if np.all(cand != extra_labels):
                break
        assert np.all(cand != extra_labels), "Failed to construct derangement"
        sup_y_scrambled[extra_pos] = cand
        # Verify exact class balance preserved (K occurrences of every class)
        counts = np.bincount(sup_y_scrambled, minlength=N_CLASSES)
        assert np.all(counts == K), counts
        assert np.all(sup_y_scrambled[is_anchor_shot] == sup_y[is_anchor_shot])
        assert np.all(sup_y_scrambled[~is_anchor_shot] != sup_y[~is_anchor_shot])

    return dict(
        fold=int(fold_id),
        seed=int(seed),
        K=int(K),
        sup_idx=sup_idx,
        sup_y=sup_y,
        sup_y_scrambled=sup_y_scrambled,
        is_anchor_shot=is_anchor_shot,
        test_idx=test_idx,
        test_y=target[test_idx].copy(),
    )


def farthest_point_sampling(S, M):
    """Deterministic unlabeled farthest-point sampling (ZERO class labels, ZERO query!).

    Starts from the point with smallest SHA-256 hash, then iteratively selects the point
    with minimum maximum cosine similarity to the already-selected set.
    """
    N = len(S)
    M = min(M, N)
    hashes = [hash_bytes(S[i]) for i in range(N)]
    first = int(min(range(N), key=hashes.__getitem__))
    selected = [first]
    max_sim = S @ S[first]  # (N,)
    max_sim[first] = np.inf
    for _ in range(1, M):
        nxt = int(np.argmin(max_sim))
        selected.append(nxt)
        sims = S @ S[nxt]
        max_sim = np.maximum(max_sim, sims)
        for s in selected:
            max_sim[s] = np.inf
    return np.array(selected, dtype=np.int64)


def precompute_lexical_basis(anchor_embs):
    """Precompute orthonormal right singular vectors of centered anchor_embs ONCE per model.

    Uses CUDA float64 SVD if available (< 0.2s), falling back to NumPy float64 SVD.
    Returns Vt_lex of shape (rank, D) in float64.
    """
    W_c = np.asarray(anchor_embs, dtype=np.float64)
    W_c = W_c - W_c.mean(axis=0, keepdims=True)
    try:
        import torch
        if torch.cuda.is_available():
            t = torch.from_numpy(W_c).to(device="cuda", dtype=torch.float64)
            _, s, vh = torch.linalg.svd(t, full_matrices=False)
            keep = int((s > 1e-7 * s[0]).sum().item())
            out = vh[:keep].cpu().numpy()
            del t, s, vh
            return out
    except Exception:
        pass
    _, s, vt = np.linalg.svd(W_c, full_matrices=False)
    keep = int(np.sum(s > 1e-7 * s[0]))
    return vt[:keep]


def _svd_f64(mat):
    """Fast float64 compact SVD on GPU if available, else NumPy."""
    try:
        import torch
        if torch.cuda.is_available():
            t = torch.from_numpy(np.ascontiguousarray(mat, dtype=np.float64)).to(device="cuda", dtype=torch.float64)
            u, s, vh = torch.linalg.svd(t, full_matrices=False)
            res = (u.cpu().numpy(), s.cpu().numpy(), vh.cpu().numpy())
            del t, u, s, vh
            return res
    except Exception:
        pass
    return np.linalg.svd(mat, full_matrices=False)


def _qr_f64(mat):
    """Fast float64 reduced QR on GPU if available, else NumPy."""
    try:
        import torch
        if torch.cuda.is_available():
            t = torch.from_numpy(np.ascontiguousarray(mat, dtype=np.float64)).to(device="cuda", dtype=torch.float64)
            q, r = torch.linalg.qr(t, mode="reduced")
            res = (q.cpu().numpy(), r.cpu().numpy())
            del t, q, r
            return res
    except Exception:
        pass
    return np.linalg.qr(mat)


def _complete_isometry_to_lexical(S_fit, W_fit, Vt_lex):
    """Fit exact isometric Procrustes Q in R^{d x D} with Q Q^T = I_d.

    - Maximizes tr(S_fit @ Q @ W_fit^T) on the r-dimensional span of S_fit (exact closed-form SVD).
    - When r = rank(S_fit) < d (e.g. K < 16 or diverse_anchors M=64), completes the remaining (d - r)
      orthogonal dimensions of Q using the top-(d - r) principal directions of the unlabeled anchor
      word basis Vt_lex perpendicular to the matched r-dim lexical subspace!
    - Guarantees:
      1. Exact isometry: ||Q Q^T - I_d||_max < 1e-12 -> preserves ALL pairwise cosines (< 1e-6 in f32).
      2. Identical to raw Procrustes on span(S_fit) (every fitted anchor maps identically!).
      3. Zero dead nullspace for out-of-span components of test queries.
      4. Uses ZERO class labels and ZERO test query information!
    """
    S_fit = np.asarray(S_fit, dtype=np.float64)
    W_fit = np.asarray(W_fit, dtype=np.float64)
    N_fit, d = S_fit.shape
    D = W_fit.shape[1]
    assert d <= D, (d, D)

    Wc = W_fit - W_fit.mean(axis=0, keepdims=True)
    M = S_fit.T @ Wc  # (d, D)
    U, s, Vt = _svd_f64(M)  # U: (d, d), s: (d,), Vt: (d, D)
    r = int(np.sum(s > 1e-7 * max(s[0], 1e-12)))

    if r == d:
        Q = U @ Vt  # (d, D)
    else:
        U_match = U[:, :r]  # (d, r)
        V_match = Vt[:r, :]  # (r, D)
        U_null = U[:, r:]  # (d, d - r)
        need = d - r

        # Project top (d + 64) precomputed lexical basis vectors perp V_match (fast!)
        k_take = min(len(Vt_lex), d + 64)
        B = Vt_lex[:k_take]  # (k_take, D)
        B_perp = B - (B @ V_match.T) @ V_match  # (k_take, D)
        _, sp, Vp_t = _svd_f64(B_perp)
        assert len(sp) >= need and sp[need - 1] > 1e-7 * sp[0], (len(sp), need, sp[:5])
        V_lex_rem = Vp_t[:need, :]
        V_lex_rem = V_lex_rem - (V_lex_rem @ V_match.T) @ V_match
        q_rem, _ = _qr_f64(V_lex_rem.T)  # (D, need)
        V_null = q_rem.T  # (need, D)

        Q = U_match @ V_match + U_null @ V_null  # (d, D)

    err_orth = float(np.max(np.abs(Q @ Q.T - np.eye(d))))
    assert err_orth < 1e-10, f"Isometry check failed: {err_orth}"
    return Q, r, err_orth


def build_all_transforms(X_sup, X_test, anchor_embs, E_pool, target_norm, seed_key, M_diverse=64, Vt_lex=None):
    """Build all 4 rotated/projected embedding sets (ZERO class labels, ZERO test leakage!).

    Args:
      X_sup: (N, d) unit-normalized support features (float64)
      X_test: (400, d) unit-normalized test features (float64)
      anchor_embs: (N_pool, D) float64 native embeddings of arbitrary anchor words (disjoint from class labels)
      E_pool: (4096, D) float64 native token embedding pool for ICRL OT-Embed
      target_norm: scalar norm for isometric conditions (1x or 5x median native norm)
      seed_key: string for deterministic random_rotation and ICRL projection
      M_diverse: number of diverse unlabeled anchors for our_diverse_anchors (default 64)
      Vt_lex: optional precomputed lexical basis from precompute_lexical_basis(anchor_embs)

    Returns dict mapping condition -> (sup_emb_f32 (N, D), test_emb_f32 (400, D), audit_dict).
    """
    X_sup = np.asarray(X_sup, dtype=np.float64)
    X_test = np.asarray(X_test, dtype=np.float64)
    anchor_embs = np.asarray(anchor_embs, dtype=np.float64)
    E_pool = np.asarray(E_pool, dtype=np.float64)
    if Vt_lex is None:
        Vt_lex = precompute_lexical_basis(anchor_embs)
    N, d = X_sup.shape
    D = anchor_embs.shape[1]
    assert len(anchor_embs) >= N, (len(anchor_embs), N)

    # Support-only mean centering (ZERO test info!)
    mu_sup = X_sup.mean(axis=0, keepdims=True)
    S = unit64(X_sup - mu_sup)
    T = unit64(X_test - mu_sup)

    # Reference pairwise cosine matrix (on first 64 support + first 64 test for fast exact audit)
    ref_sample = np.vstack([S[: min(N, 64)], T[:64]])
    ref_gram = ref_sample @ ref_sample.T

    def verify_isometry(sup_e, test_e, name):
        norms_s = np.linalg.norm(sup_e.astype(np.float64), axis=1)
        norms_t = np.linalg.norm(test_e.astype(np.float64), axis=1)
        max_norm_err = float(max(np.max(np.abs(norms_s - target_norm)), np.max(np.abs(norms_t - target_norm))))
        assert max_norm_err < 1e-3 * max(1.0, target_norm), (name, max_norm_err)
        samp = np.vstack([sup_e[: min(N, 64)], test_e[:64]]).astype(np.float64)
        samp_u = unit64(samp)
        cos_err = float(np.max(np.abs(samp_u @ samp_u.T - ref_gram)))
        assert cos_err < 1e-5, (name, cos_err)
        return dict(max_cos_err=cos_err, max_norm_err=max_norm_err)

    out = {}

    # 1. our_per_ref: every reference recording gets a distinct hash-assigned arbitrary anchor word
    hashes = [hash_bytes(X_sup[i]) for i in range(N)]
    order_hash = sorted(range(N), key=hashes.__getitem__)
    S_ordered = S[order_hash]
    W_per_ref = anchor_embs[:N]
    Q_per_ref, r_per_ref, orth_err_1 = _complete_isometry_to_lexical(S_ordered, W_per_ref, Vt_lex)
    sup_1 = (S @ Q_per_ref * target_norm).astype(np.float32)
    test_1 = (T @ Q_per_ref * target_norm).astype(np.float32)
    aud_1 = verify_isometry(sup_1, test_1, "our_per_ref")
    aud_1.update(procrustes_rank=r_per_ref, q_orth_err=orth_err_1)
    out["our_per_ref"] = (sup_1, test_1, aud_1)

    # 2. our_diverse_anchors: M diverse unlabeled anchors via farthest-point sampling
    M_use = min(M_diverse, N)
    div_idx = farthest_point_sampling(S, M_use)
    div_hashes = [hash_bytes(X_sup[i]) for i in div_idx]
    div_order = [div_idx[j] for j in sorted(range(M_use), key=div_hashes.__getitem__)]
    S_div = S[div_order]
    W_div = anchor_embs[:M_use]
    Q_div, r_div, orth_err_2 = _complete_isometry_to_lexical(S_div, W_div, Vt_lex)
    sup_2 = (S @ Q_div * target_norm).astype(np.float32)
    test_2 = (T @ Q_div * target_norm).astype(np.float32)
    aud_2 = verify_isometry(sup_2, test_2, "our_diverse_anchors")
    aud_2.update(M_diverse=M_use, procrustes_rank=r_div, q_orth_err=orth_err_2)
    out["our_diverse_anchors"] = (sup_2, test_2, aud_2)

    # 3. random_rotation: isotropic orthogonal random rotation in R^{d x D}
    digest = hashlib.sha256(f"rand_rot:{seed_key}".encode()).digest()
    rng_r = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    G = rng_r.standard_normal((D, d))
    q_mat, r_mat = _qr_f64(G)
    q_mat = q_mat * np.sign(np.diag(r_mat))[None, :]
    Q_rand = q_mat.T  # (d, D)
    sup_3 = (S @ Q_rand * target_norm).astype(np.float32)
    test_3 = (T @ Q_rand * target_norm).astype(np.float32)
    aud_3 = verify_isometry(sup_3, test_3, "random_rotation")
    out["random_rotation"] = (sup_3, test_3, aud_3)

    # 4. icrl_ot_embed: exact ICRL coordinatewise affine moment matching (arXiv:2509.17552)
    # Fit strictly on X_sup (support bank, zero test leakage!) and E_pool
    digest_icrl = hashlib.sha256(f"icrl_ot:{seed_key}".encode()).digest()
    rng_i = np.random.default_rng(int.from_bytes(digest_icrl[:8], "little"))
    P = rng_i.normal(0.0, 1.0 / np.sqrt(d), size=(d, D))
    A_sup = X_sup @ P  # (N, D)
    A_test = X_test @ P  # (400, D)
    mu_A = A_sup.mean(axis=0, keepdims=True)
    sig_A = A_sup.std(axis=0, keepdims=True) + 1e-6
    mu_B = E_pool.mean(axis=0, keepdims=True)
    sig_B = E_pool.std(axis=0, keepdims=True) + 1e-6
    scale_ot = sig_B / sig_A
    shift_ot = mu_B - scale_ot * mu_A
    sup_4 = (A_sup * scale_ot + shift_ot).astype(np.float32)
    test_4 = (A_test * scale_ot + shift_ot).astype(np.float32)
    aud_4 = dict(
        sup_norm_median=float(np.median(np.linalg.norm(sup_4, axis=1))),
        test_norm_median=float(np.median(np.linalg.norm(test_4, axis=1))),
    )
    out["icrl_ot_embed"] = (sup_4, test_4, aud_4)

    return out


def compute_50way_metrics(logits_50, full_top1_ids, lse_all, label_token_ids, test_y, n_bins=15):
    """Compute full probabilistic, accuracy, calibration, and unrestricted metrics.

    Args:
      logits_50: (N_test, 50) float64 logits on the 50 valid class tokens
      full_top1_ids: (N_test,) int64 unrestricted argmax token ID over full vocab
      lse_all: (N_test,) float64 logsumexp over full vocab
      label_token_ids: (50,) int64 token IDs of the 50 class labels
      test_y: (N_test,) int64 true class in 0..49
    """
    logits_50 = np.asarray(logits_50, dtype=np.float64)
    test_y = np.asarray(test_y, dtype=np.int64)
    label_token_ids = np.asarray(label_token_ids, dtype=np.int64)
    full_top1_ids = np.asarray(full_top1_ids, dtype=np.int64)
    lse_all = np.asarray(lse_all, dtype=np.float64)
    N = len(test_y)

    lse_50 = logsumexp(logits_50, axis=1)  # (N,)
    log_probs = logits_50 - lse_50[:, None]  # (N, 50)
    probs = np.exp(log_probs)  # (N, 50)

    pred_cond = np.argmax(logits_50, axis=1)  # (N,)
    top1_cond = float(np.mean(pred_cond == test_y))

    # Top-5 accuracy
    top5_idx = np.argpartition(-logits_50, kth=4, axis=1)[:, :5]
    top5_hit = np.any(top5_idx == test_y[:, None], axis=1)
    top5_acc = float(np.mean(top5_hit))

    # Unrestricted full-vocab Top-1 accuracy & % valid class probability mass
    true_tok_ids = label_token_ids[test_y]
    top1_unrestricted = float(np.mean(full_top1_ids == true_tok_ids))
    valid_top1_rate = float(np.mean(np.isin(full_top1_ids, label_token_ids)))
    valid_mass = np.exp(np.clip(lse_50 - lse_all, -80.0, 0.0))
    mean_valid_mass = float(np.mean(valid_mass))

    # Mean true-class probability & Cross-entropy loss (NLL)
    p_true = probs[np.arange(N), test_y]
    mean_p_true = float(np.mean(p_true))
    nll = float(np.mean(-log_probs[np.arange(N), test_y]))

    # 15-bin Expected Calibration Error (ECE)
    conf = np.max(probs, axis=1)
    correct = (pred_cond == test_y).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / N) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))

    return dict(
        top1_cond=top1_cond,
        top1_unrestricted=top1_unrestricted,
        valid_top1_rate=valid_top1_rate,
        valid_mass=mean_valid_mass,
        top5=top5_acc,
        mean_p_true=mean_p_true,
        nll=nll,
        ece15=float(ece),
        pred_cond=pred_cond.astype(np.int16).tolist(),
    )


def compute_ece_from_probs(probs, test_y, n_bins=15):
    probs = np.asarray(probs, dtype=np.float64)
    test_y = np.asarray(test_y, dtype=np.int64)
    N = len(test_y)
    pred = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1)
    correct = (pred == test_y).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        mask = (conf >= lo) & (conf <= hi) if b == n_bins - 1 else (conf >= lo) & (conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / N) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def compute_disagreement_stats(pred_llm, pred_1nn, pred_cent, pred_lr, test_y):
    """1-NN vs. Statistical Classifier (Centroid / LogReg) transition diagnostic."""
    pred_llm = np.asarray(pred_llm, dtype=np.int64)
    pred_1nn = np.asarray(pred_1nn, dtype=np.int64)
    pred_cent = np.asarray(pred_cent, dtype=np.int64)
    pred_lr = np.asarray(pred_lr, dtype=np.int64)
    test_y = np.asarray(test_y, dtype=np.int64)

    agree_1nn = float(np.mean(pred_llm == pred_1nn))
    agree_cent = float(np.mean(pred_llm == pred_cent))
    agree_lr = float(np.mean(pred_llm == pred_lr))

    cent_ok = pred_cent == test_y
    nn_ok = pred_1nn == test_y

    # Subset A: Centroid RIGHT & 1-NN WRONG
    mask_a = cent_ok & (~nn_ok)
    n_a = int(np.sum(mask_a))
    a_agree_cent = float(np.mean(pred_llm[mask_a] == pred_cent[mask_a])) if n_a > 0 else None
    a_agree_1nn = float(np.mean(pred_llm[mask_a] == pred_1nn[mask_a])) if n_a > 0 else None
    a_llm_right = float(np.mean(pred_llm[mask_a] == test_y[mask_a])) if n_a > 0 else None

    # Subset B: 1-NN RIGHT & Centroid WRONG
    mask_b = nn_ok & (~cent_ok)
    n_b = int(np.sum(mask_b))
    b_agree_1nn = float(np.mean(pred_llm[mask_b] == pred_1nn[mask_b])) if n_b > 0 else None
    b_agree_cent = float(np.mean(pred_llm[mask_b] == pred_cent[mask_b])) if n_b > 0 else None
    b_llm_right = float(np.mean(pred_llm[mask_b] == test_y[mask_b])) if n_b > 0 else None

    # Also Subset C: LogReg RIGHT & 1-NN WRONG
    lr_ok = pred_lr == test_y
    mask_c = lr_ok & (~nn_ok)
    n_c = int(np.sum(mask_c))
    c_agree_lr = float(np.mean(pred_llm[mask_c] == pred_lr[mask_c])) if n_c > 0 else None
    c_agree_1nn = float(np.mean(pred_llm[mask_c] == pred_1nn[mask_c])) if n_c > 0 else None

    return dict(
        n_total=len(test_y),
        agree_1nn=agree_1nn,
        agree_centroid=agree_cent,
        agree_logreg=agree_lr,
        subset_A_cent_right_1nn_wrong=dict(
            n=n_a, agree_centroid=a_agree_cent, agree_1nn=a_agree_1nn, llm_right=a_llm_right
        ),
        subset_B_1nn_right_cent_wrong=dict(
            n=n_b, agree_1nn=b_agree_1nn, agree_centroid=b_agree_cent, llm_right=b_llm_right
        ),
        subset_C_lr_right_1nn_wrong=dict(
            n=n_c, agree_logreg=c_agree_lr, agree_1nn=c_agree_1nn
        ),
    )
