"""Core data, splits, fixed global rotations, and fitted-map baselines for ICL alignment."""
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.fft import dct

BASE_DIR = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
FEATS_PATH = BASE_DIR / "esc" / "feats.npz"
OUT_DIR = BASE_DIR / "beans_bridge" / "icl_alignment"

N_LIST = [0, 40, 200, 400]
SEMANTIC_BRIDGE_NAMES = [
    "sheep",
    "thunderstorm",
    "rooster",
    "laughing",
    "helicopter",
    "church bells",
    "frog",
    "pouring water",
    "siren",
    "chainsaw",
]


def load_esc50_encoder(encoder="dasheng"):
    """Load ESC-50 encoder embeddings ('dasheng' -> 768-D, 'songmae' -> 1536-D),
    mean-pooled over time and L2-normalized.
    """
    z = np.load(FEATS_PATH, allow_pickle=True)
    raw = z[encoder].astype(np.float64).mean(axis=1)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    X = raw / np.maximum(norms, 1e-12)
    y = z["target"].astype(np.int64)
    classes = [str(c).replace("_", " ") for c in z["classes"]]
    assert X.shape[0] == 2000 and len(classes) == 50
    return X, y, classes


def load_esc50_dasheng():
    """Load ESC-50 Dasheng embeddings (mean-pooled over time, L2-normalized)."""
    return load_esc50_encoder("dasheng")


def make_splits(y, classes):
    """Build 5 canonical rotating 40-seen / 10-unseen stratified disjoint splits
    (unseen_classes = {c : c % 5 == split_id}, partitioning all 50 ESC-50 classes with
    exactly 2 classes from each of the 5 coarse ESC-50 categories per split),
    plus the 6th Semantic-Bridge split (reported separately).
    """
    n_classes = len(classes)
    assert n_classes == 50

    splits = []
    for s in range(5):
        unseen_cls = [c for c in range(n_classes) if c % 5 == s]
        seen_cls = [c for c in range(n_classes) if c % 5 != s]
        assert len(unseen_cls) == 10 and len(seen_cls) == 40
        splits.append(
            dict(
                split_id=f"split_{s}",
                split_seed=s,
                is_random_cv=True,
                seen_classes=seen_cls,
                unseen_classes=unseen_cls,
            )
        )

    bridge_unseen = sorted(classes.index(name) for name in SEMANTIC_BRIDGE_NAMES)
    bridge_seen = sorted(c for c in range(n_classes) if c not in bridge_unseen)
    splits.append(
        dict(
            split_id="semantic_bridge",
            split_seed=5,
            is_random_cv=False,
            seen_classes=bridge_seen,
            unseen_classes=bridge_unseen,
        )
    )

    # For each split, assign deterministic nested demo pools, held-out seen queries,
    # unseen queries, shuffled seen-class name derangement, and MCQ letter ordering.
    for sp in splits:
        seed = 10000 + sp["split_seed"] * 97
        rng = np.random.default_rng(seed)
        seen_set = set(sp["seen_classes"])
        unseen_set = set(sp["unseen_classes"])

        # Per seen class: shuffle its 40 clips -> first 10 are nested demo pool (k=1,5,10),
        # next 10 are held-out seen-class matching test clips (disjoint!).
        per_class_demo_pool = {}
        heldout_seen_idx = []
        for c in sp["seen_classes"]:
            c_idx = np.flatnonzero(y == c)
            c_perm = rng.permutation(c_idx)
            per_class_demo_pool[c] = c_perm[:10]
            heldout_seen_idx.append(c_perm[10:20])
        sp["heldout_seen_idx"] = np.concatenate(heldout_seen_idx)
        assert len(sp["heldout_seen_idx"]) == 400

        # Nested demonstrations for N in [0, 40, 200, 400], shuffled randomly in prompt order
        demos_by_n = {}
        for N in N_LIST:
            k = N // 40
            if k == 0:
                demos_by_n[N] = np.array([], dtype=np.int64)
            else:
                chosen = np.concatenate([per_class_demo_pool[c][:k] for c in sp["seen_classes"]])
                order = rng.permutation(len(chosen))
                demos_by_n[N] = chosen[order]
        sp["demos_by_n"] = demos_by_n

        # All 400 unseen clips (in deterministic shuffled order, balanced 40 per unseen class)
        unseen_all = np.flatnonzero(np.isin(y, sp["unseen_classes"]))
        sp["unseen_idx"] = rng.permutation(unseen_all)
        assert len(sp["unseen_idx"]) == 400

        # Balanced 200-clip subset of unseen clips (20 per unseen class) for hidden-state analysis
        unseen_200 = []
        for c in sp["unseen_classes"]:
            c_idx = np.flatnonzero(y == c)
            unseen_200.append(rng.permutation(c_idx)[:20])
        sp["unseen_idx_200"] = rng.permutation(np.concatenate(unseen_200))
        assert len(sp["unseen_idx_200"]) == 200

        # All 1,600 seen clips (for unlabeled FPS reference selection)
        sp["all_seen_idx"] = np.flatnonzero(np.isin(y, sp["seen_classes"]))
        assert len(sp["all_seen_idx"]) == 1600

        # Strict derangement of the 40 seen class IDs for the shuffled-names control
        seen_arr = np.array(sp["seen_classes"], dtype=np.int64)
        while True:
            shuf = rng.permutation(seen_arr)
            if not np.any(shuf == seen_arr):
                break
        sp["shuffled_class_map"] = {int(orig): int(fake) for orig, fake in zip(seen_arr, shuf)}

        # Randomized mapping of 10 unseen classes to letters A..J (cancels letter bias across splits)
        sp["unseen_mcq_order"] = [int(c) for c in rng.permutation(sp["unseen_classes"])]

        # Sanity: zero overlap between seen and unseen clips or classes
        assert seen_set.isdisjoint(unseen_set)
        assert set(sp["demos_by_n"][400]).isdisjoint(set(sp["heldout_seen_idx"]))
        assert set(sp["all_seen_idx"]).isdisjoint(set(sp["unseen_idx"]))

    return splits


def select_fps_unlabeled(X_seen, k=64):
    """Deterministic farthest-point sampling on unlabeled seen clips (zero labels)."""
    # Start from the clip farthest from the global unlabeled mean (purely geometric, deterministic)
    mean_v = X_seen.mean(axis=0, keepdims=True)
    d0 = np.linalg.norm(X_seen - mean_v, axis=1)
    first = int(np.argmax(d0))
    selected = [first]
    min_dists = np.linalg.norm(X_seen - X_seen[first : first + 1], axis=1)
    for _ in range(1, k):
        nxt = int(np.argmax(min_dists))
        selected.append(nxt)
        d_new = np.linalg.norm(X_seen - X_seen[nxt : nxt + 1], axis=1)
        min_dists = np.minimum(min_dists, d_new)
    return np.array(selected, dtype=np.int64)


def _axis(v):
    _, s, rows = np.linalg.svd(v, full_matrices=False)
    return rows[s > 1e-9 * s[0]]


def _reflect(rows, mirrors):
    x = rows.copy()
    for m in mirrors:
        x -= (2.0 * (x @ m))[:, None] * m[None, :]
    return x


def _extension(source, target):
    mirrors = []
    for a, b in zip(source, target, strict=True):
        diff = _reflect(a[None, :], mirrors)[0] - b
        length = np.linalg.norm(diff)
        if length > 1e-11:
            mirrors.append(diff / length)
    np.testing.assert_allclose(_reflect(source, mirrors), target, atol=1e-8, rtol=0)
    return np.asarray(mirrors, dtype=np.float64)


class FixedVocabRotation:
    """Closed-form orthogonal Procrustes isometry from 64 unlabeled FPS clips to 64 arbitrary words.

    Identical mathematical construction to beans_bridge/isometry/linear.py FullMap:
    pairs the 64 unlabeled clips to 64 arbitrary English words purely by SHA-256 byte hash.
    """

    def __init__(self, ref_clips, word_embs, gain, seed=1000):
        ref = np.asarray(ref_clips, dtype=np.float64)
        text = np.asarray(word_embs, dtype=np.float64)
        n, self.width = ref.shape
        k, self.ambient = text.shape
        assert n == k and 2 <= n <= self.width <= self.ambient
        self.gain = float(gain)

        rng = np.random.default_rng(8731355 + seed)
        self.where = rng.permutation(self.ambient)[: self.width]
        self.sign = rng.choice([-1.0, 1.0], self.ambient)[: self.width]

        # Hash-based pairing using only audio vector bytes (zero label, zero semantic pairing)
        identities = [sha256(np.asarray(x, dtype="<f8").tobytes()).digest() for x in ref]
        assert len(set(identities)) == n, "Duplicate reference vectors"
        ref = ref[sorted(range(n), key=identities.__getitem__)]

        self.origin = ref.mean(axis=0)
        source = ref - self.origin
        target = text - text.mean(axis=0)
        lab, native = _axis(source), _axis(target)
        assert len(lab) <= len(native) and len(lab) > 0
        cross = (source @ lab.T).T @ (target @ native.T)
        u, _, vt = np.linalg.svd(cross, full_matrices=False)
        self.acoustic_axes = u.T @ lab
        self.native_axes = vt @ native
        self.mirrors = _extension(self._pad(self.acoustic_axes), self.native_axes)

    def _pad(self, x):
        y = np.zeros((len(x), self.ambient), dtype=np.float64)
        y[:, self.where] = x * self.sign
        return dct(y, axis=-1, norm="ortho")

    def __call__(self, vectors):
        x = np.asarray(vectors, dtype=np.float64)
        v = self._pad(x - self.origin)
        v = _reflect(v, self.mirrors)
        return v * self.gain


class FixedRandomRotation:
    """Single fixed Haar-random orthogonal isometry from the exact same origin and gain."""

    def __init__(self, origin, in_dim, out_dim, gain, seed=2000):
        self.origin = np.asarray(origin, dtype=np.float64)
        self.gain = float(gain)
        rng = np.random.default_rng(994123 + seed)
        G = rng.standard_normal((out_dim, in_dim))
        Q, R = np.linalg.qr(G, mode="reduced")
        # Mezzadri sign correction for exact Haar distribution
        signs = np.sign(np.diag(R))
        signs[signs == 0] = 1.0
        self.Q = Q * signs[None, :]  # (out_dim, in_dim), Q^T Q = I

    def __call__(self, vectors):
        x = np.asarray(vectors, dtype=np.float64)
        return ((x - self.origin) @ self.Q.T) * self.gain


def build_split_rotations(X, split, anchor_embs_64, median_native_norm, scale=1.0):
    """Build fixed_vocab_rot and fixed_random_rot for one split using unlabeled seen clips only."""
    X_seen = X[split["all_seen_idx"]]
    fps_local = select_fps_unlabeled(X_seen, k=64)
    ref_64 = X_seen[fps_local]
    origin = ref_64.mean(axis=0)
    # Match median mapped norm on unlabeled seen clips to scale * median_native_norm
    med_centered_norm = float(np.median(np.linalg.norm(X_seen - origin, axis=1)))
    gain = float(scale * median_native_norm / max(med_centered_norm, 1e-12))

    seed = split["split_seed"]
    vocab_rot = FixedVocabRotation(ref_64, anchor_embs_64, gain=gain, seed=1000 + seed)
    rand_rot = FixedRandomRotation(origin, X.shape[1], anchor_embs_64.shape[1], gain=gain, seed=2000 + seed)

    # Verify exact pairwise cosine and norm preservation (< 1e-10 << 1e-6)
    probe = X[split["unseen_idx"][:64]]
    v_voc = vocab_rot(probe)
    v_rnd = rand_rot(probe)
    n_voc = np.linalg.norm(v_voc, axis=1)
    n_rnd = np.linalg.norm(v_rnd, axis=1)
    max_norm_diff = float(np.max(np.abs(n_voc - n_rnd)))
    c_voc = (v_voc / n_voc[:, None]) @ (v_voc / n_voc[:, None]).T
    c_rnd = (v_rnd / n_rnd[:, None]) @ (v_rnd / n_rnd[:, None]).T
    max_cos_diff = float(np.max(np.abs(c_voc - c_rnd)))
    assert max_norm_diff < 1e-9, f"Norm mismatch: {max_norm_diff}"
    assert max_cos_diff < 1e-9, f"Cosine mismatch: {max_cos_diff}"

    return vocab_rot, rand_rot, dict(
        gain=gain,
        med_centered_norm=med_centered_norm,
        max_norm_diff=max_norm_diff,
        max_cos_diff=max_cos_diff,
    )


# ---------------------------------------------------------------------------
# Fitted-Map Baselines (Procrustes & Ridge with Leave-One-Seen-Class-Out CV)
# ---------------------------------------------------------------------------


def _l2_norm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def fit_procrustes(X_train, Y_train, mu_x_override=None, mu_y_override=None):
    """Centered orthogonal Procrustes with optimal isotropic scale: X (N, dx) -> Y (N, dy).
    Optional leakage-free mu_x_override (e.g., mean of unlabeled seen-pool clips outside test fold).
    """
    mu_x = X_train.mean(axis=0) if mu_x_override is None else np.asarray(mu_x_override, dtype=np.float64)
    mu_y = Y_train.mean(axis=0) if mu_y_override is None else np.asarray(mu_y_override, dtype=np.float64)
    Xc = X_train - mu_x
    Yc = Y_train - mu_y
    u, s, vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    scale = float(np.sum(s) / max(np.sum(Xc**2), 1e-12))
    W = (u @ vt) * scale  # (dx, dy), orthogonal up to single scalar scale
    return mu_x, mu_y, W


def apply_linear_map(X, mu_x, mu_y, W):
    return (X - mu_x) @ W + mu_y


def _solve_ridge(X_train, Y_train, lam, mu_x_override=None, mu_y_override=None):
    """Closed-form Ridge regression with intercept using dual/primal trick."""
    mu_x = X_train.mean(axis=0) if mu_x_override is None else np.asarray(mu_x_override, dtype=np.float64)
    mu_y = Y_train.mean(axis=0) if mu_y_override is None else np.asarray(mu_y_override, dtype=np.float64)
    Xc = X_train - mu_x
    Yc = Y_train - mu_y
    n, d = Xc.shape
    if n <= d:
        K = Xc @ Xc.T
        K[np.diag_indices(n)] += lam
        alpha = np.linalg.solve(K, Yc)
        W = Xc.T @ alpha
    else:
        A = Xc.T @ Xc
        A[np.diag_indices(d)] += lam
        W = np.linalg.solve(A, Xc.T @ Yc)
    return mu_x, mu_y, W


def fit_ridge_loco_cv(
    X_train,
    y_train,
    seen_classes,
    class_text_vecs,
    lambdas=(0.1, 1.0, 10.0, 100.0),
    mu_x_override=None,
):
    """Select lambda by leave-one-seen-class-out (40-fold) CV on the 40 seen classes ONLY.
    ZERO peeking at unseen classes! Uses exact orthonormal subspace projection of the 40
    seen-class target vectors for 50x speedup (mathematically identical to full 3584-D solve).
    """
    seen_arr = np.array(seen_classes, dtype=np.int64)
    tv_unit = _l2_norm(class_text_vecs)
    seen_text_unit = tv_unit[seen_arr]  # (40, D)
    class_to_pos = {int(c): i for i, c in enumerate(seen_arr)}

    _, s_y, vt_y = np.linalg.svd(seen_text_unit, full_matrices=False)
    r = int(np.sum(s_y > 1e-10 * s_y[0]))
    Q_y = vt_y[:r].T  # (D, r)
    seen_proj = seen_text_unit @ Q_y  # (40, r)
    y_train_pos = np.array([class_to_pos[int(c)] for c in y_train], dtype=np.int64)
    Y_train_proj = seen_proj[y_train_pos]  # (N, r)

    best_lam = lambdas[0]
    best_score = -1e9
    cv_details = {}

    for lam in lambdas:
        margins = []
        hits = []
        for pos in range(len(seen_arr)):
            val_mask = y_train_pos == pos
            tr_mask = ~val_mask
            mu_x, mu_y_p, W_p = _solve_ridge(
                X_train[tr_mask], Y_train_proj[tr_mask], lam, mu_x_override=mu_x_override
            )
            Y_hat_c = _l2_norm((X_train[val_mask] - mu_x) @ W_p)
            cand_c = _l2_norm(seen_proj - mu_y_p[None, :])
            sims = Y_hat_c @ cand_c.T  # (k, 40)
            true_sim = sims[:, pos]
            other_sim = (sims.sum(axis=1) - true_sim) / (len(seen_arr) - 1)
            margins.append(float(np.mean(true_sim - other_sim)))
            hits.append(float(np.mean(np.argmax(sims, axis=1) == pos)))
        mean_acc = float(np.mean(hits))
        mean_margin = float(np.mean(margins))
        score = mean_acc + 0.01 * mean_margin
        cv_details[str(lam)] = dict(loco_40way_acc=mean_acc, loco_margin=mean_margin)
        if score > best_score:
            best_score = score
            best_lam = lam

    mu_x, mu_y, W = _solve_ridge(X_train, tv_unit[y_train], best_lam, mu_x_override=mu_x_override)
    return mu_x, mu_y, W, float(best_lam), cv_details


def eval_10way_scores(score_matrix, true_local_idx):
    """Evaluate 10-way classification metrics from an (M, 10) higher-is-better score matrix."""
    M, C = score_matrix.shape
    assert C == 10
    order = np.argsort(-score_matrix, axis=1)
    top1 = float(np.mean(order[:, 0] == true_local_idx))
    top3 = float(np.mean(np.any(order[:, :3] == true_local_idx[:, None], axis=1)))
    top5 = float(np.mean(np.any(order[:, :5] == true_local_idx[:, None], axis=1)))
    ranks = np.array([int(np.flatnonzero(order[i] == true_local_idx[i])[0]) + 1 for i in range(M)])
    mean_rank = float(np.mean(ranks))

    # Mean margin: score(true) - mean(score(other 9))
    true_s = score_matrix[np.arange(M), true_local_idx]
    other_s = (score_matrix.sum(axis=1) - true_s) / (C - 1)
    margin = float(np.mean(true_s - other_s))

    # Prior-calibrated (balanced column-centered) top-1 accuracy
    centered = score_matrix - score_matrix.mean(axis=0, keepdims=True)
    cal_top1 = float(np.mean(np.argmax(centered, axis=1) == true_local_idx))

    preds = order[:, 0]
    counts = np.bincount(preds, minlength=C)
    max_pred_share = float(counts.max() / M)

    return dict(
        top1=top1,
        top3=top3,
        top5=top5,
        mean_rank=mean_rank,
        margin=margin,
        cal_top1=cal_top1,
        max_pred_share=max_pred_share,
        n_queries=int(M),
    )


def eval_linear_10way(X_test, y_test, unseen_classes, class_text_vecs, mu_x, mu_y, W):
    """Evaluate a fitted linear map on 10-way unseen-class cosine retrieval.
    Uses seen-training-mean-centered cosine (zero leakage) as primary metric and also reports
    uncentered cosine.
    """
    unseen_arr = np.array(unseen_classes, dtype=np.int64)
    unseen_text_unit = _l2_norm(class_text_vecs[unseen_arr])  # (10, D)
    c2l = {int(c): i for i, c in enumerate(unseen_arr)}
    true_local = np.array([c2l[int(c)] for c in y_test], dtype=np.int64)

    # Seen-mean-centered cosine (removes global anisotropy cone using ONLY seen mu_y)
    Y_hat_c = _l2_norm((X_test - mu_x) @ W)
    unseen_c = _l2_norm(unseen_text_unit - mu_y[None, :])
    m_cen = eval_10way_scores(Y_hat_c @ unseen_c.T, true_local)

    # Raw uncentered cosine
    Y_hat_raw = _l2_norm((X_test - mu_x) @ W + mu_y[None, :])
    m_raw = eval_10way_scores(Y_hat_raw @ unseen_text_unit.T, true_local)

    out = dict(m_cen)
    out["raw_top1"] = m_raw["top1"]
    out["raw_top3"] = m_raw["top3"]
    out["raw_top5"] = m_raw["top5"]
    out["raw_mean_rank"] = m_raw["mean_rank"]
    return out
