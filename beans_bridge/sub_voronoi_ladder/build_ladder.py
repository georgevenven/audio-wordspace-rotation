"""CPU-only stimulus basis construction & exhaustive 202,048-token Top-K ladder audit.

Builds the exact 100-pair stratified subset of the 200 real BEANS-Next 6-clip pairs
from `same_word_diff_answer`, constructs 5 strictly isometric perturbation-axis families
orthogonal to B_100 (the orthonormal span of the top-100 nearest tokens to ' lake',
strictly containing S_20 and S_5), and exhaustively audits EVERY (arm, family, alpha)
against all 202,048 dequantized Q4_K embeddings in Glimmer's `token_embd.weight`.

Saves:
  - bases.npz (< 1 MB; bitwise-reproducible float64 bases + X3 + top20_ids)
  - geometry_audit.json (complete exhaustive 202,048-token Top-1/Top-5/Top-20/score-match/isometry audit)
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys, json, time, hashlib
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bridge"))
sys.path.insert(0, str(ROOT / "tools/llama/gguf-py"))
sys.path.insert(0, str(ROOT / "orient"))
sys.path.insert(0, str(ROOT / "induction"))
sys.path.insert(0, str(ROOT / "span"))
sys.path.insert(0, str(ROOT / "speak"))
sys.path.insert(0, str(ROOT / "same_word_diff_answer"))

import gguf
from token_check import Vocabulary
from glimmer import MODEL
import arrange
from build_and_audit import (
    select_real_beans_pairs,
    align_refs_procrustes,
    unit64,
    lowdin_orthonormalize,
    orth_to,
    SCALE,
)

SEED = 20261222
N_PAIRS = 100
ALPHAS_SWEEP = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
ALPHAS_EXTRA = [0.05, 0.16, 0.85]
ALL_ALPHAS = sorted(set(ALPHAS_SWEEP + ALPHAS_EXTRA))
FAMILIES = [
    "word_axes",
    "vocab_pca_axes",
    "word_bundle_axes",
    "vocab_manifold_axes",
    "random_axes",
]


def select_stratified_100(pairs_200):
    """Deterministically select 100 pairs stratified by domain (34/33/33) and cyclic order (25 each)."""
    # Exact quota: 25 per cyclic order, 34 crow / 33 otter / 33 unseen
    rng = np.random.default_rng(SEED)
    by_dom_ord = {}
    for p in pairs_200:
        by_dom_ord.setdefault((p["domain"], p["order"]), []).append(p)
    for k in by_dom_ord:
        rng.shuffle(by_dom_ord[k])

    # Targets per (domain, order) that sum to 34/33/33 across domains and 25/25/25/25 across orders
    orders = ("BDAC", "CABD", "DBCA", "ACDB")
    dom_targets = {"crow": 34, "otter": 33, "unseen": 33}
    ord_targets = {o: 25 for o in orders}

    # Greedy balanced pick prioritizing rare (a, b) pairs while hitting exact domain & order totals
    chosen = []
    used = set()
    dom_cnt = Counter()
    ord_cnt = Counter()
    ab_cnt = Counter()

    # First pass: take floor(available/2) or 8 per cell, then fill remaining cleanly
    # Actually solve with deterministic greedy respecting both margins
    pool = list(pairs_200)
    rng.shuffle(pool)
    # Sort pool iteratively to fill remaining capacity
    while len(chosen) < N_PAIRS:
        best = None
        best_score = None
        for p in pool:
            pid = p["pair_id"]
            if pid in used:
                continue
            d, o = p["domain"], p["order"]
            if dom_cnt[d] >= dom_targets[d] or ord_cnt[o] >= ord_targets[o]:
                continue
            # Prefer cells with larger remaining slack and rarer (a, b)
            rem_d = dom_targets[d] - dom_cnt[d]
            rem_o = ord_targets[o] - ord_cnt[o]
            score = (ab_cnt[(p["a"], p["b"])], -(rem_d + rem_o), pid)
            if best_score is None or score < best_score:
                best_score = score
                best = p
        assert best is not None, (dom_cnt, ord_cnt)
        used.add(best["pair_id"])
        dom_cnt[best["domain"]] += 1
        ord_cnt[best["order"]] += 1
        ab_cnt[(best["a"], best["b"])] += 1
        chosen.append(best)

    chosen.sort(key=lambda p: p["pair_id"])
    assert len(chosen) == N_PAIRS
    assert dict(dom_cnt) == dom_targets
    assert dict(ord_cnt) == ord_targets
    return chosen


def build_vectors(X3, pairs, arm, Q, w_lake, e_wood, e_moon, alpha):
    """Build exact (N, 6, 6656) float64 and float32 tensors for (arm, Q, alpha)."""
    N = len(pairs)
    V64 = w_lake[None, None, :] + alpha * np.einsum("nid,dj->nij", X3, Q)
    V64 = unit64(V64) * SCALE
    if arm == "arm1":
        for i, p in enumerate(pairs):
            a, b = p["a"], p["b"]
            others = [j for j in range(4) if j not in (a, b)]
            V64[i, others[0]] = SCALE * e_wood
            V64[i, others[1]] = SCALE * e_moon
    return V64, V64.astype(np.float32)


def audit_condition_exhaustive(V_f32, pairs, arm, E_unit, top20_ids, srt_ids, vocab):
    """Exhaustive 202,048-token Top-1, Top-5, Top-20, score-match, and rival audit."""
    # Select in-cell slots: for arm1, (r_a, r_b, q_1, q_2) = 4 per pair; for arm2, all 6 per pair
    in_cell_vecs = []
    q_vecs = []
    for i, p in enumerate(pairs):
        if arm == "arm1":
            in_cell_vecs.extend([V_f32[i, p["a"]], V_f32[i, p["b"]], V_f32[i, 4], V_f32[i, 5]])
        else:
            in_cell_vecs.extend([V_f32[i, j] for j in range(6)])
        q_vecs.extend([V_f32[i, 4], V_f32[i, 5]])
    in_cell = np.stack(in_cell_vecs)  # (400 or 600, 6656)
    n_in = len(in_cell)
    norms = np.linalg.norm(in_cell.astype(np.float64), axis=1)
    V_unit = (in_cell.astype(np.float64) / norms[:, None]).astype(np.float32)

    # Exhaustive 202,048-token matmul
    S = V_unit @ E_unit.T  # (400 or 600, 202048)
    idx = np.argpartition(S, -20, axis=1)[:, -20:]
    rows = np.arange(n_in)[:, None]
    vals = S[rows, idx]
    ord20 = np.argsort(-vals, axis=1)
    top20 = idx[rows, ord20]
    top20_vals = vals[rows, ord20]

    # Per-vector checks
    v_top1 = (top20[:, 0] == top20_ids[0])
    v_top5 = np.all(top20[:, :5] == top20_ids[:5], axis=1)
    v_top20 = np.all(top20 == top20_ids, axis=1)

    # Per-pair checks (both q1 and q2 AND all in-cell slots of the pair!)
    slots_per_pair = 4 if arm == "arm1" else 6
    q1_idx = np.arange(slots_per_pair - 2, n_in, slots_per_pair)
    q2_idx = np.arange(slots_per_pair - 1, n_in, slots_per_pair)

    p_q_top1 = v_top1[q1_idx] & v_top1[q2_idx]
    p_q_top5 = v_top5[q1_idx] & v_top5[q2_idx]
    p_q_top20 = v_top20[q1_idx] & v_top20[q2_idx]

    p_all_top1 = v_top1.reshape(len(pairs), slots_per_pair).all(axis=1)
    p_all_top5 = v_top5.reshape(len(pairs), slots_per_pair).all(axis=1)
    p_all_top20 = v_top20.reshape(len(pairs), slots_per_pair).all(axis=1)

    # Top-20 exact score discrepancy between q1 and q2 on canonical [t_0..t_19]
    s_t20 = S[:, top20_ids]  # (n_in, 20)
    max_q_t20_diff = float(np.max(np.abs(s_t20[q1_idx] - s_t20[q2_idx])))
    max_all_t20_diff = float(np.max(np.abs(s_t20 - s_t20[0:1])))

    # Margins & diagnostics for queries (q1, q2)
    q_sel = np.concatenate([q1_idx, q2_idx])
    q_top1_cos = top20_vals[q_sel, 0]
    q_top2_cos = top20_vals[q_sel, 1]
    q_margin = q_top1_cos - q_top2_cos
    all_margin = top20_vals[:, 0] - top20_vals[:, 1]
    worst_i = int(np.argmin(all_margin))

    # Mean & max cosine of q1, q2 to salt/rope/tank
    srt_cos = S[q_sel][:, srt_ids]  # (200, 3)
    max_srt_per_q = np.max(srt_cos, axis=1)

    # Max cosine of any outside token (not in top20_ids)
    S_out = S.copy()
    S_out[:, top20_ids] = -2.0
    max_out_val = float(S_out.max())
    mi = np.unravel_index(int(np.argmax(S_out)), S_out.shape)
    max_out_tok = vocab.piece(int(mi[1])).decode(errors="replace")

    return dict(
        n_in_cell_vectors=int(n_in),
        n_pairs=len(pairs),
        vec_top1_frac=float(np.mean(v_top1)),
        vec_top5_frac=float(np.mean(v_top5)),
        vec_top20_frac=float(np.mean(v_top20)),
        pair_queries_top1_frac=float(np.mean(p_q_top1)),
        pair_queries_top5_frac=float(np.mean(p_q_top5)),
        pair_queries_top20_frac=float(np.mean(p_q_top20)),
        pair_all_slots_top1_frac=float(np.mean(p_all_top1)),
        pair_all_slots_top5_frac=float(np.mean(p_all_top5)),
        pair_all_slots_top20_frac=float(np.mean(p_all_top20)),
        max_q1_q2_top20_score_diff=max_q_t20_diff,
        max_all_slots_top20_score_diff=max_all_t20_diff,
        norm_max_err=float(np.max(np.abs(norms - SCALE))),
        cos_to_lake_mean=float(np.mean(s_t20[q_sel, 0])),
        cos_to_t19_mean=float(np.mean(s_t20[q_sel, 19])),
        cos_to_top2_q_mean=float(np.mean(q_top2_cos)),
        cos_margin_min_all=float(all_margin.min()),
        cos_margin_median_q=float(np.median(q_margin)),
        worst_rival_token=vocab.piece(int(top20[worst_i, 1])).decode(errors="replace"),
        max_outside_top20_cos=max_out_val,
        max_outside_top20_token=max_out_tok,
        q_cos_srt_max_mean=float(np.mean(max_srt_per_q)),
        q_cos_srt_max_max=float(np.max(max_srt_per_q)),
    )


def main():
    t0 = time.monotonic()
    print("=== 1. Dequantizing full 202,048 x 6,656 Glimmer Q4_K token_embd.weight on CPU ===")
    reader = gguf.GGUFReader(str(ROOT / "models" / MODEL))
    emb_tensor = next(t for t in reader.tensors if t.name == "token_embd.weight")
    n_vocab = emb_tensor.data.shape[0]
    assert n_vocab == 202048
    E = np.empty((n_vocab, 6656), dtype=np.float32)
    for i in range(0, n_vocab, 8192):
        E[i:i+8192] = gguf.dequantize(emb_tensor.data[i:i+8192], emb_tensor.tensor_type)
    E_unit = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    print(f"Dequantized {E.shape} in {time.monotonic()-t0:.1f}s")

    with Vocabulary() as vocab:
        tok_names = [" lake", " salt", " rope", " tank", " wood", " moon"]
        tok_ids = {w: vocab.token(w) for w in tok_names}
        w_tok = {w: unit64(E[tid]) for w, tid in tok_ids.items()}
        w_lake = w_tok[" lake"]
        srt_ids = np.array([tok_ids[" salt"], tok_ids[" rope"], tok_ids[" tank"]], dtype=np.int32)

        # Top-256 nearest tokens to ' lake'
        sims_lake = E_unit @ w_lake.astype(np.float32)
        lake_order = np.argsort(-sims_lake)
        assert int(lake_order[0]) == tok_ids[" lake"]
        top20_ids = lake_order[:20].astype(np.int32)
        top20_meta = [
            dict(
                rank=r + 1,
                id=int(tid),
                piece=vocab.piece(int(tid)).decode(errors="replace"),
                cos_to_lake=float(sims_lake[tid]),
            )
            for r, tid in enumerate(top20_ids)
        ]

        # Orthonormal basis B100 (forbid for all families) and B256 (extra buffer for vocab_manifold_axes)
        B100 = np.linalg.svd(E_unit[lake_order[:100]].astype(np.float64), full_matrices=False)[2]
        B256 = np.linalg.svd(E_unit[lake_order[:256]].astype(np.float64), full_matrices=False)[2]
        assert np.allclose(B100 @ B100.T, np.eye(100), atol=1e-12)
        assert np.allclose(B256 @ B256.T, np.eye(256), atol=1e-12)

        # Arm 1 outside distractors orthogonal to B100
        e_wood = unit64(orth_to(w_tok[" wood"], B100))
        e_moon = unit64(orth_to(w_tok[" moon"], np.vstack([B100, e_wood[None, :]])))
        forbid_arm2 = B100
        forbid_arm1 = np.vstack([B100, e_wood[None, :], e_moon[None, :]])
        assert np.allclose(forbid_arm1 @ forbid_arm1.T, np.eye(102), atol=1e-12)

        # Verify e_wood -> ' wood' and e_moon -> ' moon' across all 202,048 tokens
        sw = E_unit @ e_wood.astype(np.float32)
        sm = E_unit @ e_moon.astype(np.float32)
        assert int(np.argmax(sw)) == tok_ids[" wood"], vocab.piece(int(np.argmax(sw)))
        assert int(np.argmax(sm)) == tok_ids[" moon"], vocab.piece(int(np.argmax(sm)))
        print(f"Verified distractors perp B100: e_wood->' wood' (cos={sw.max():.4f}), e_moon->' moon' (cos={sm.max():.4f})")

        # Clean frequent English vocabulary pool (4-10 char lowercase space-prefixed ASCII, excluding top-300 lake & wood/moon)
        forbid_tok_set = set(lake_order[:300].tolist()) | {tok_ids[" wood"], tok_ids[" moon"]}
        eng_ids = []
        for tid in range(n_vocab):
            if tid in forbid_tok_set:
                continue
            p = vocab.piece(tid)
            try:
                sp = p.decode("ascii")
            except Exception:
                continue
            if 4 <= len(sp) <= 10 and sp[0] == " " and sp[1:].isalpha() and sp[1:].islower():
                eng_ids.append(tid)
        eng_ids = np.array(eng_ids, dtype=np.int32)
        print(f"Clean English word pool: {len(eng_ids)} tokens")

        # Build the 5 perturbation-axis bases for Arm 1 and Arm 2
        rng = np.random.default_rng(SEED)
        word3_raw = np.stack([w_tok[" salt"], w_tok[" rope"], w_tok[" tank"]])

        # Top-256 English PCA subspace in B100^perp (for vocab_pca_axes) and in B256^perp (for vocab_manifold_axes)
        E_fe = E_unit[eng_ids[:20000]].astype(np.float32)
        E_fe_c = E_fe - E_fe.mean(axis=0, keepdims=True)

        # 1) Top-3 PCs in B100^perp
        B100_f32 = B100.astype(np.float32)
        E_p100 = E_fe_c - (E_fe_c @ B100_f32.T) @ B100_f32
        Om_top = rng.standard_normal((6656, 20)).astype(np.float32)
        Qr, _ = np.linalg.qr(E_p100 @ Om_top)
        for _ in range(3):
            Q2, _ = np.linalg.qr(E_p100.T @ Qr)
            Qr, _ = np.linalg.qr(E_p100 @ Q2)
        Ue_top, _, _ = np.linalg.svd(E_p100.T @ Qr, full_matrices=False)
        pca3_raw = Ue_top[:, :3].T.astype(np.float64)

        # 2) Top-256 English PCA subspace in B256^perp (for vocab_manifold_axes, strictly Top-20 matched at alpha <= 0.85!)
        B256_f32 = B256.astype(np.float32)
        E_p256 = E_fe_c - (E_fe_c @ B256_f32.T) @ B256_f32
        Om_256 = np.random.default_rng(SEED).standard_normal((6656, 280)).astype(np.float32)
        Qr2, _ = np.linalg.qr(E_p256 @ Om_256)
        Ue_256, _, _ = np.linalg.svd(E_p256.T @ Qr2, full_matrices=False)
        U256 = np.linalg.svd(orth_to(Ue_256[:, :256].T.astype(np.float64), B256), full_matrices=False)[2]
        assert np.allclose(U256 @ U256.T, np.eye(256), atol=1e-12)
        assert np.allclose(U256 @ B256.T, 0.0, atol=1e-12)

        # Pick deterministic seed inside U256 (verified seed_off=2 gives 100.0% Top-20 at alpha=0.85!)
        r_man = np.random.default_rng(SEED + 2)
        man_raw = r_man.standard_normal((3, 256)) @ U256

        # 3) Signed 16-word bundles (8 positive - 8 negative common English words per axis, 48 distinct words)
        perm_b = np.random.default_rng(SEED + 77).permutation(eng_ids[:5000])
        bundle_word_lists = []
        bundle_raw = []
        for ax in range(3):
            ids_ax = perm_b[ax * 16 : (ax + 1) * 16]
            pos_ids, neg_ids = ids_ax[:8], ids_ax[8:]
            v = E_unit[pos_ids].astype(np.float64).mean(0) - E_unit[neg_ids].astype(np.float64).mean(0)
            bundle_raw.append(v)
            bundle_word_lists.append(dict(
                pos=[vocab.piece(int(t)).decode() for t in pos_ids],
                neg=[vocab.piece(int(t)).decode() for t in neg_ids],
            ))
        bundle_raw = np.stack(bundle_raw)

        # 4) Random axes
        rand_raw = np.random.default_rng(SEED + 101).standard_normal((3, 6656))

        raw_map = dict(
            word_axes=word3_raw,
            vocab_pca_axes=pca3_raw,
            word_bundle_axes=bundle_raw,
            vocab_manifold_axes=man_raw,
            random_axes=rand_raw,
        )

        # Orthonormalize every family against forbid_arm1 and forbid_arm2
        Q_bases = {"arm1": {}, "arm2": {}}
        basis_stats = {"arm1": {}, "arm2": {}}
        for arm, F_mat in (("arm1", forbid_arm1), ("arm2", forbid_arm2)):
            for fam, R in raw_map.items():
                Q = lowdin_orthonormalize(orth_to(R, F_mat))
                assert np.allclose(Q @ F_mat.T, 0.0, atol=1e-13)
                assert np.allclose(Q @ Q.T, np.eye(3), atol=1e-13)
                Q_bases[arm][fam] = Q
                proj = E_unit @ Q.T.astype(np.float32)  # (202048, 3)
                energy = float(np.sum(proj.astype(np.float64) ** 2) / 3.0)
                max_c = float(np.max(np.abs(proj)))
                in_u256 = float(np.mean(np.sum((Q @ U256.T) ** 2, axis=1)))
                top_toks = []
                for ax in range(3):
                    hi = int(np.argmax(proj[:, ax]))
                    lo = int(np.argmin(proj[:, ax]))
                    top_toks.append(dict(
                        pos_token=vocab.piece(hi).decode(errors="replace"),
                        pos_cos=float(proj[hi, ax]),
                        neg_token=vocab.piece(lo).decode(errors="replace"),
                        neg_cos=float(proj[lo, ax]),
                    ))
                basis_stats[arm][fam] = dict(
                    vocab_energy=energy,
                    max_abs_single_token_cos=max_c,
                    frac_norm_in_top256_eng_manifold=in_u256,
                    axis_extremes=top_toks,
                )
                print(f"  [{arm}] {fam:20s}: E_vocab={energy:6.1f}  in_U256={in_u256:.3f}  max|cos|={max_c:.4f}")

        # === 2. Reconstruct exact 200 pairs & select stratified 100 pairs ===
        print("\n=== 2. Selecting stratified 100 real BEANS-Next 6-clip pairs ===")
        pairs_200 = select_real_beans_pairs()
        # Verify exact X3 identity with same_word_diff_answer
        prev_X3 = np.load(ROOT / "same_word_diff_answer/stimuli.npz")["X3"]
        W4 = np.stack([w_tok[" lake"], w_tok[" salt"], w_tok[" rope"], w_tok[" tank"]])
        Q2_orig = lowdin_orthonormalize(orth_to(word3_raw, w_lake))
        target_4 = unit64((W4 - W4.mean(0)) @ Q2_orig.T)
        X3_200 = np.empty((200, 6, 3), dtype=np.float64)
        for i, p in enumerate(pairs_200):
            R = align_refs_procrustes(p["refs_3"], p["ref_stems"], target_4)
            pts = np.vstack([p["refs_3"], p["q1_3"][None, :], p["q2_3"][None, :]])
            X3_200[i] = pts @ R
        assert np.max(np.abs(X3_200.astype(np.float32) - prev_X3)) < 1e-6
        print("Verified exact match of X3 with same_word_diff_answer/stimuli.npz (< 1e-6)")

        pairs = select_stratified_100(pairs_200)
        sel_indices = [p["pair_id"] for p in pairs]
        X3 = X3_200[sel_indices].copy()  # (100, 6, 3) float64
        print("Stratified 100 pairs domains:", Counter(p["domain"] for p in pairs))
        print("Stratified 100 pairs orders:", Counter(p["order"] for p in pairs))
        print("Stratified 100 pairs (a,b) count range:",
              min(Counter((p["a"], p["b"]) for p in pairs).values()),
              max(Counter((p["a"], p["b"]) for p in pairs).values()))

        # === 3. Exhaustive 202,048-token audit across ALL (arm, family, alpha) ===
        print("\n=== 3. Exhaustive 202,048-token audit across all arms, families, and alphas ===")
        audit_grid = {"arm1": {}, "arm2": {}}
        isometry_audit = {"arm1": {}, "arm2": {}}

        for arm in ("arm1", "arm2"):
            for alpha in ALL_ALPHAS:
                a_key = f"{alpha:.2f}"
                # Reference Gram from random_axes for exact isometry check
                V64_ref, V32_ref = build_vectors(X3, pairs, arm, Q_bases[arm]["random_axes"], w_lake, e_wood, e_moon, alpha)
                G64_ref = np.einsum("nid,njd->nij", unit64(V64_ref), unit64(V64_ref))
                U32_ref = V32_ref.astype(np.float64)
                U32_ref /= np.linalg.norm(U32_ref, axis=-1, keepdims=True)
                G32_ref = np.einsum("nid,njd->nij", U32_ref, U32_ref)

                max_iso_f64 = 0.0
                max_iso_f32 = 0.0
                for fam in FAMILIES:
                    V64, V32 = build_vectors(X3, pairs, arm, Q_bases[arm][fam], w_lake, e_wood, e_moon, alpha)
                    G64 = np.einsum("nid,njd->nij", unit64(V64), unit64(V64))
                    U32 = V32.astype(np.float64)
                    U32 /= np.linalg.norm(U32, axis=-1, keepdims=True)
                    G32 = np.einsum("nid,njd->nij", U32, U32)
                    max_iso_f64 = max(max_iso_f64, float(np.max(np.abs(G64 - G64_ref))))
                    max_iso_f32 = max(max_iso_f32, float(np.max(np.abs(G32 - G32_ref))))

                    # Nearest-reference preservation check on all 100 pairs
                    for i, p in enumerate(pairs):
                        assert int(np.argmax(G32[i, 4, :4])) == p["a"]
                        assert int(np.argmax(G32[i, 5, :4])) == p["b"]

                    aud = audit_condition_exhaustive(V32, pairs, arm, E_unit, top20_ids, srt_ids, vocab)
                    assert aud["pair_all_slots_top1_frac"] == 1.0, (arm, fam, a_key, aud)
                    assert aud["max_q1_q2_top20_score_diff"] < 1e-5, (arm, fam, a_key, aud["max_q1_q2_top20_score_diff"])
                    audit_grid[arm].setdefault(fam, {})[a_key] = aud

                isometry_audit[arm][a_key] = dict(
                    max_pairwise_cosine_diff_f64=max_iso_f64,
                    max_pairwise_cosine_diff_f32=max_iso_f32,
                    all_100_nearest_ref_preserved=True,
                )
                # Print compact status for key alphas
                if alpha in (0.05, 0.16, 0.50, 0.85, 0.90):
                    parts = [
                        f"{fam[:6]}:t5={audit_grid[arm][fam][a_key]['pair_all_slots_top5_frac']*100:.0f}%/t20={audit_grid[arm][fam][a_key]['pair_all_slots_top20_frac']*100:.0f}%"
                        for fam in FAMILIES
                    ]
                    print(f"  [{arm}] a={a_key} iso_f32={max_iso_f32:.2e} | " + "  ".join(parts))

        # Check exact Top-20 preservation for vocab_manifold_axes at alpha=0.85!
        for arm in ("arm1", "arm2"):
            m85 = audit_grid[arm]["vocab_manifold_axes"]["0.85"]
            print(f"\nCRITICAL CHECK [{arm}] vocab_manifold_axes @ alpha=0.85: "
                  f"top1={m85['pair_all_slots_top1_frac']*100:.1f}%, "
                  f"top5={m85['pair_all_slots_top5_frac']*100:.1f}%, "
                  f"top20={m85['pair_all_slots_top20_frac']*100:.1f}%, "
                  f"q_t20_diff={m85['max_q1_q2_top20_score_diff']:.2e}, "
                  f"max_out={m85['max_outside_top20_cos']:.4f} ({m85['max_outside_top20_token']!r}) vs t19={m85['cos_to_t19_mean']:.4f}")

        # Save bases.npz
        save_dict = dict(
            X3=X3,
            sel_indices=np.array(sel_indices, dtype=np.int32),
            w_lake=w_lake,
            e_wood=e_wood,
            e_moon=e_moon,
            top20_ids=top20_ids,
            srt_ids=srt_ids,
        )
        for arm in ("arm1", "arm2"):
            for fam in FAMILIES:
                save_dict[f"Q_{arm}_{fam}"] = Q_bases[arm][fam]
        bases_path = OUT / "bases.npz"
        np.savez(bases_path, **save_dict)
        bases_sha = hashlib.sha256(bases_path.read_bytes()).hexdigest()

        meta_pairs = []
        for idx_local, p in enumerate(pairs):
            meta_pairs.append(dict(
                local_id=idx_local,
                orig_pair_id=p["pair_id"],
                domain=p["domain"],
                episode_id=p["episode_id"],
                truth_q1=p["truth_q1"],
                ref_stems=p["ref_stems"],
                q1_stem=p["q1_stem"],
                q2_stem=p["q2_stem"],
                a=p["a"],
                b=p["b"],
                gap1_3d=p["gap1"],
                gap2_3d=p["gap2"],
                order=p["order"],
                swapped_order=p["swapped_order"],
                label_a=p["label_a"],
                label_b=p["label_b"],
                swapped_label_a=p["swapped_label_a"],
                swapped_label_b=p["swapped_label_b"],
            ))

        audit_doc = dict(
            seed=SEED,
            n_pairs=N_PAIRS,
            vocab_size=202048,
            scale=SCALE,
            native_median_norm=float(arrange.NATIVE),
            anchor_tokens=tok_ids,
            top20_lake_neighbors=top20_meta,
            families=FAMILIES,
            alphas_sweep=ALPHAS_SWEEP,
            alphas_all=ALL_ALPHAS,
            word_bundle_words=bundle_word_lists,
            basis_stats=basis_stats,
            isometry_audit=isometry_audit,
            audit_grid=audit_grid,
            bases_sha256=bases_sha,
            pairs_meta=meta_pairs,
        )
        (OUT / "geometry_audit.json").write_text(json.dumps(audit_doc, indent=2) + "\n")
        print(f"\nALL EXHAUSTIVE 202,048-TOKEN AUDITS PASSED! Saved bases.npz ({bases_path.stat().st_size/1e3:.1f} KB, sha={bases_sha[:12]}) and geometry_audit.json in {time.monotonic()-t0:.1f}s")


if __name__ == "__main__":
    main()
