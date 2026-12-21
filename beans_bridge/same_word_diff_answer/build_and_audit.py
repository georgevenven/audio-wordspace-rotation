"""CPU-only stimulus construction and exhaustive 202,048-token Voronoi audit.

Builds all three arms of the 'Same Nearest Word, Different Nearest Reference'
counterfactual experiment from real BEANS-Next 5-encoder clips (induction/codes.npz),
verifies every single vector exhaustively against all 202,048 dequantized Q4_K
embeddings in Glimmer's token_embd.weight table, and saves stimuli.npz +
geometry_audit.json BEFORE any GPU/CUDA call.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys, time, json, hashlib
from pathlib import Path
from collections import Counter, defaultdict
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

import gguf
from token_check import Vocabulary
from glimmer import MODEL
import arrange
from geometry import directions

MIX = ("BDAC", "CABD", "DBCA", "ACDB")
SCALE = float(5.0 * arrange.NATIVE)
N_PAIRS = 200
ALPHA_MOD = 0.50
ALPHA_HIGH = 0.85
SEED = 20261220


def unit64(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def lowdin_orthonormalize(M):
    """Symmetric Lowdin orthonormalization of rows of M (k, d) -> (k, d)."""
    M = np.asarray(M, dtype=np.float64)
    G = M @ M.T
    evals, evecs = np.linalg.eigh(G)
    assert np.all(evals > 1e-6), evals
    G_inv_sqrt = (evecs / np.sqrt(evals)) @ evecs.T
    Q = G_inv_sqrt @ M
    assert np.allclose(Q @ Q.T, np.eye(len(M)), atol=1e-12)
    return Q


def orth_to(vecs, forbid):
    """Project vecs (1D or 2D) orthogonal to orthonormal rows of forbid."""
    vecs = np.asarray(vecs, dtype=np.float64)
    forbid = np.asarray(forbid, dtype=np.float64)
    if forbid.ndim == 1:
        forbid = forbid[None, :]
    was_1d = (vecs.ndim == 1)
    if was_1d:
        vecs = vecs[None, :]
    out = vecs - (vecs @ forbid.T) @ forbid
    return out[0] if was_1d else out


def sha_bytes(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def select_real_beans_pairs():
    """Select 200 real BEANS-Next 6-clip pairs (67 crow, 67 otter, 66 unseen)."""
    with np.load(ROOT / "induction/codes.npz") as f:
        codes = dict(zip(f["sources"], f["codes"], strict=True))

    domain_files = [
        ("crow", "crow-4way.json", 67),
        ("otter", "giant-otter-4way.json", 67),
        ("unseen", "unseen-species-4way.json", 66),
    ]

    # Build clip pool per domain
    domain_clips = {}
    domain_episodes = {}
    for g, fname, _ in domain_files:
        rows = json.loads((ROOT / "data" / fname).read_text())
        domain_episodes[g] = rows
        stems = sorted({Path(p).stem for r in rows for p in r["paths"]})
        domain_clips[g] = stems

    # Also load truth labels from span/beans-scored.csv for metadata
    import csv
    truth_map = {}
    with (ROOT / "span/beans-scored.csv").open() as f:
        for row in csv.DictReader(f):
            truth_map[(row["domain"], row["id"])] = int(row["truth"])

    rng = np.random.default_rng(SEED)
    selected = []

    for g, fname, target_n in domain_files:
        pool_names = domain_clips[g]
        pool_mat = np.stack([codes[n].astype(np.float64) for n in pool_names])
        candidates = []
        for r in domain_episodes[g]:
            stems = [Path(p).stem for p in r["paths"]]
            if len(set(stems)) < 5:
                continue  # skip exact waveform repeats
            refs = np.stack([codes[s].astype(np.float64) for s in stems[:4]])
            q1 = codes[stems[4]].astype(np.float64)
            mu = refs.mean(0)
            refs_c = unit64(refs - mu)
            B = directions(refs_c)
            if B.shape[0] != 3:
                continue
            # Project q1 into 3D span
            q1_c = unit64(q1 - mu)
            q1_p = q1_c @ B.T
            if np.linalg.norm(q1_p) < 1e-6:
                continue
            q1_p = unit64(q1_p)
            refs_3 = refs_c @ B.T  # already unit norm since refs_c in span(B)
            assert np.allclose(np.linalg.norm(refs_3, axis=1), 1.0, atol=1e-8)
            s1 = refs_3 @ q1_p
            a = int(np.argmax(s1))
            s1_sorted = np.sort(s1)
            gap1 = float(s1_sorted[-1] - s1_sorted[-2])
            if gap1 < 0.15:
                continue

            # Find candidate real clips from same domain with nearest ref b != a and gap >= 0.15
            mask = np.array([n not in stems for n in pool_names])
            cand_names = [n for n, m in zip(pool_names, mask) if m]
            cand = unit64(pool_mat[mask] - mu)
            cand_3 = cand @ B.T
            cand_norms = np.linalg.norm(cand_3, axis=1)
            ok_norm = cand_norms > 1e-6
            cand_3 = cand_3 / np.maximum(cand_norms[:, None], 1e-12)
            S = cand_3 @ refs_3.T  # (N_cand, 4)
            nn = S.argmax(axis=1)
            S_sorted = np.sort(S, axis=1)
            gaps2 = S_sorted[:, -1] - S_sorted[:, -2]
            valid_idx = np.flatnonzero(ok_norm & (nn != a) & (gaps2 >= 0.15))
            if len(valid_idx) == 0:
                continue

            # Pick q2 whose gap is closest to gap1 (so q1 and q2 have matched acoustic margins),
            # while tracking all available b != a for balanced selection
            by_b = {}
            for vi in valid_idx:
                b_val = int(nn[vi])
                diff = abs(float(gaps2[vi]) - gap1)
                if b_val not in by_b or diff < by_b[b_val][0]:
                    by_b[b_val] = (diff, int(vi), float(gaps2[vi]))
            candidates.append(dict(
                domain=g,
                episode_id=r["id"],
                truth_q1=truth_map[(g, r["id"])],
                ref_stems=stems[:4],
                q1_stem=stems[4],
                refs_3=refs_3,
                q1_3=q1_p,
                a=a,
                gap1=gap1,
                by_b=by_b,
                cand_names=cand_names,
                cand_3=cand_3,
            ))

        # Deterministically shuffle and select target_n episodes balancing (a, b) pairs
        perm = rng.permutation(len(candidates))
        ab_counts = Counter()
        chosen_domain = []
        for idx in perm:
            if len(chosen_domain) >= target_n:
                break
            c = candidates[int(idx)]
            a = c["a"]
            # Choose b != a that minimizes (ab_counts[(a, b)], gap_diff)
            best_b = min(c["by_b"].keys(), key=lambda b: (ab_counts[(a, b)], c["by_b"][b][0]))
            _, vi, gap2 = c["by_b"][best_b]
            q2_stem = c["cand_names"][vi]
            q2_3 = c["cand_3"][vi]
            assert len(set(c["ref_stems"] + [c["q1_stem"], q2_stem])) == 6
            assert int(np.argmax(c["refs_3"] @ c["q1_3"])) == a
            assert int(np.argmax(c["refs_3"] @ q2_3)) == best_b
            assert a != best_b
            ab_counts[(a, best_b)] += 1
            chosen_domain.append(dict(
                domain=g,
                episode_id=c["episode_id"],
                truth_q1=c["truth_q1"],
                ref_stems=c["ref_stems"],
                q1_stem=c["q1_stem"],
                q2_stem=q2_stem,
                refs_3=c["refs_3"],
                q1_3=c["q1_3"],
                q2_3=q2_3,
                a=a,
                b=best_b,
                gap1=c["gap1"],
                gap2=gap2,
            ))
        assert len(chosen_domain) == target_n, (g, len(chosen_domain))
        selected.extend(chosen_domain)

    # Assign balanced cyclic letter orders from MIX across all 200 pairs (50 each)
    order_idx = rng.permutation(np.arange(N_PAIRS) % 4)
    for i, item in enumerate(selected):
        order = MIX[int(order_idx[i])]
        a, b = item["a"], item["b"]
        lst = list(order)
        lst[a], lst[b] = lst[b], lst[a]
        swapped = "".join(lst)
        item["pair_id"] = i
        item["order"] = order
        item["swapped_order"] = swapped
        item["label_a"] = order[a]
        item["label_b"] = order[b]
        item["swapped_label_a"] = swapped[a]
        item["swapped_label_b"] = swapped[b]
        assert item["swapped_label_a"] == item["label_b"]
        assert item["swapped_label_b"] == item["label_a"]
    return selected


def align_refs_procrustes(refs_3, ref_stems, target_4):
    """Reference-only canonical 3x3 orthogonal alignment (blind to q1, q2, labels, order)."""
    order = sorted(range(4), key=lambda i: hashlib.sha256(ref_stems[i].encode()).digest())
    src = refs_3[order]  # (4, 3)
    D = src.T @ target_4  # (3, 3)
    U, s, Vt = np.linalg.svd(D)
    R = U @ Vt  # (3, 3) orthogonal
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
    return R


def audit_vectors_exhaustive(V_f32, E_unit_f32, lake_id, vocab, expected_ids=None):
    """Brute-force 202,048-token audit in full 6656-D for cosine AND unit Euclidean."""
    N = V_f32.shape[0]
    norms = np.linalg.norm(V_f32.astype(np.float64), axis=1)
    V_unit = (V_f32.astype(np.float64) / norms[:, None]).astype(np.float32)

    # Full 6656-D matrix multiply against all 202,048 tokens (in batches of 600)
    top1_ids = np.empty(N, dtype=np.int32)
    top1_cos = np.empty(N, dtype=np.float32)
    top2_ids = np.empty(N, dtype=np.int32)
    top2_cos = np.empty(N, dtype=np.float32)
    lake_cos = np.empty(N, dtype=np.float32)

    bs = 600
    for start in range(0, N, bs):
        end = min(N, start + bs)
        sims = V_unit[start:end] @ E_unit_f32.T  # (B, 202048)
        lake_cos[start:end] = sims[:, lake_id]
        # Top-2 via argpartition
        part = np.argpartition(sims, -2, axis=1)[:, -2:]
        rows = np.arange(end - start)[:, None]
        vals = sims[rows, part]
        # Sort the 2 entries descending
        swap = vals[:, 0] < vals[:, 1]
        best_col = np.where(swap, part[:, 1], part[:, 0])
        sec_col = np.where(swap, part[:, 0], part[:, 1])
        best_val = np.where(swap, vals[:, 1], vals[:, 0])
        sec_val = np.where(swap, vals[:, 0], vals[:, 1])
        top1_ids[start:end] = best_col
        top1_cos[start:end] = best_val
        top2_ids[start:end] = sec_col
        top2_cos[start:end] = sec_val

    cos_margins = (top1_cos - top2_cos).astype(np.float64)
    # Exact Euclidean distance on unit vectors: ||u - v||_2 = sqrt(max(0, 2 - 2*cos))
    euc1 = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * top1_cos.astype(np.float64)))
    euc2 = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * top2_cos.astype(np.float64)))
    euc_margins = euc2 - euc1

    if expected_ids is None:
        match_mask = (top1_ids == lake_id)
    else:
        match_mask = (top1_ids == np.asarray(expected_ids, dtype=np.int32))

    # Also check strict Euclidean ordering matches cosine ordering everywhere
    assert np.all(euc_margins >= -1e-7)
    if np.all(match_mask):
        assert np.all(cos_margins > 0) and np.all(euc_margins > 0)

    worst_i = int(np.argmin(cos_margins))
    top2_counter = Counter(vocab.piece(int(t)).decode(errors="replace") for t in top2_ids)

    return dict(
        n_vectors=int(N),
        frac_expected_top1=float(np.mean(match_mask)),
        n_expected_top1=int(np.sum(match_mask)),
        norm_min=float(norms.min()),
        norm_max=float(norms.max()),
        norm_max_err_from_target=float(np.max(np.abs(norms - SCALE))),
        cos_to_top1_min=float(top1_cos.min()),
        cos_to_top1_median=float(np.median(top1_cos)),
        cos_to_top1_max=float(top1_cos.max()),
        cos_margin_min=float(cos_margins.min()),
        cos_margin_p05=float(np.quantile(cos_margins, 0.05)),
        cos_margin_median=float(np.median(cos_margins)),
        cos_margin_max=float(cos_margins.max()),
        unit_euc_margin_min=float(euc_margins.min()),
        unit_euc_margin_median=float(np.median(euc_margins)),
        worst_rival_token=vocab.piece(int(top2_ids[worst_i])).decode(errors="replace"),
        worst_rival_id=int(top2_ids[worst_i]),
        top2_rival_counts=dict(top2_counter.most_common(10)),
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
    norms = np.linalg.norm(E, axis=1)
    E_unit = E / np.maximum(norms[:, None], 1e-12)
    print(f"Dequantized {E.shape} in {time.monotonic()-t0:.2f}s")

    with Vocabulary() as vocab:
        tok_names = [" lake", " salt", " rope", " tank", " wood", " moon"]
        tok_ids = {w: vocab.token(w) for w in tok_names}
        print("Anchor tokens:", tok_ids)
        w = {name: unit64(E[tid]) for name, tid in tok_ids.items()}

        # === Bases for Arm 2 (all 6 slots inside ' lake') ===
        w_lake = w[" lake"]
        word3_raw = np.stack([w[" salt"], w[" rope"], w[" tank"]])
        Q2_word = lowdin_orthonormalize(orth_to(word3_raw, w_lake))  # (3, 6656)
        assert np.allclose(Q2_word @ w_lake, 0.0, atol=1e-14)
        assert np.allclose(Q2_word @ Q2_word.T, np.eye(3), atol=1e-14)

        rng_q = np.random.default_rng(SEED + 101)
        R2_raw = rng_q.standard_normal((3, 6656))
        Q2_rand = lowdin_orthonormalize(orth_to(R2_raw, w_lake))
        assert np.allclose(Q2_rand @ w_lake, 0.0, atol=1e-14)
        assert np.allclose(Q2_rand @ Q2_rand.T, np.eye(3), atol=1e-14)

        # === Bases for Arm 1 (r_a, r_b, q_1, q_2 inside ' lake'; r_c=' wood', r_d=' moon') ===
        e_wood = unit64(orth_to(w[" wood"], w_lake))
        e_moon = unit64(orth_to(w[" moon"], np.vstack([w_lake, e_wood])))
        forbid_arm1 = np.vstack([w_lake, e_wood, e_moon])
        assert np.allclose(forbid_arm1 @ forbid_arm1.T, np.eye(3), atol=1e-14)

        Q1_word = lowdin_orthonormalize(orth_to(word3_raw, forbid_arm1))  # (3, 6656)
        assert np.allclose(Q1_word @ forbid_arm1.T, 0.0, atol=1e-14)
        assert np.allclose(Q1_word @ Q1_word.T, np.eye(3), atol=1e-14)

        R1_raw = rng_q.standard_normal((3, 6656))
        Q1_rand = lowdin_orthonormalize(orth_to(R1_raw, forbid_arm1))
        assert np.allclose(Q1_rand @ forbid_arm1.T, 0.0, atol=1e-14)
        assert np.allclose(Q1_rand @ Q1_rand.T, np.eye(3), atol=1e-14)

        # Check e_wood and e_moon #1 nearest tokens
        ew_audit = audit_vectors_exhaustive((SCALE * e_wood[None, :]).astype(np.float32), E_unit, tok_ids[" wood"], vocab)
        em_audit = audit_vectors_exhaustive((SCALE * e_moon[None, :]).astype(np.float32), E_unit, tok_ids[" moon"], vocab)
        assert ew_audit["frac_expected_top1"] == 1.0 and em_audit["frac_expected_top1"] == 1.0
        print(f"Arm 1 outside distractors verified: e_wood -> ' wood' (cos={ew_audit['cos_to_top1_min']:.4f}, margin={ew_audit['cos_margin_min']:.4f}), "
              f"e_moon -> ' moon' (cos={em_audit['cos_to_top1_min']:.4f}, margin={em_audit['cos_margin_min']:.4f})")

        # Canonical 4-vertex target tetrahedron in R^3 from centered (lake, salt, rope, tank) projected onto Q2_word
        W4 = np.stack([w[" lake"], w[" salt"], w[" rope"], w[" tank"]])
        W4_c = W4 - W4.mean(0)
        target_4 = unit64(W4_c @ Q2_word.T)  # (4, 3)

        print("\n=== 2. Selecting 200 real BEANS-Next 5-encoder 6-clip pairs ===")
        pairs = select_real_beans_pairs()
        print("Domain counts:", Counter(p["domain"] for p in pairs))
        print("Order counts:", Counter(p["order"] for p in pairs))
        print("(a, b) pair counts (12 ordered pairs):", len(Counter((p["a"], p["b"]) for p in pairs)),
              "min/max count:", min(Counter((p["a"], p["b"]) for p in pairs).values()),
              max(Counter((p["a"], p["b"]) for p in pairs).values()))
        print(f"3D acoustic cosine gap median: q1={np.median([p['gap1'] for p in pairs]):.4f}, "
              f"q2={np.median([p['gap2'] for p in pairs]):.4f}")

        # Align each pair's 6 3D unit vectors with reference-only Procrustes R
        X3 = np.empty((N_PAIRS, 6, 3), dtype=np.float64)
        for i, p in enumerate(pairs):
            R = align_refs_procrustes(p["refs_3"], p["ref_stems"], target_4)
            pts = np.vstack([p["refs_3"], p["q1_3"][None, :], p["q2_3"][None, :]])  # (6, 3)
            pts_rot = pts @ R
            assert np.allclose(np.linalg.norm(pts_rot, axis=1), 1.0, atol=1e-10)
            X3[i] = pts_rot

        def embed_ball(X_3, Q, alpha):
            # X_3: (..., 3), Q: (3, 6656) -> float64 unit * SCALE
            V = w_lake + alpha * (X_3 @ Q)
            V = unit64(V) * SCALE
            return V

        # Build ALL conditions in float64 first (for exact isometry check), then cast to float32
        print("\n=== 3. Constructing all experimental conditions ===")
        conds_f64 = {}

        # Arm 1: r_a, r_b, q_1, q_2 inside ' lake' cell (alpha=0.85); r_c=e_wood, r_d=e_moon
        for tag, Q in [("arm1_word", Q1_word), ("arm1_random", Q1_rand)]:
            arr = np.empty((N_PAIRS, 6, 6656), dtype=np.float64)
            for i, p in enumerate(pairs):
                a, b = p["a"], p["b"]
                others = [j for j in range(4) if j not in (a, b)]
                c_idx, d_idx = others[0], others[1]
                arr[i, a] = embed_ball(X3[i, a], Q, ALPHA_HIGH)
                arr[i, b] = embed_ball(X3[i, b], Q, ALPHA_HIGH)
                arr[i, c_idx] = SCALE * e_wood
                arr[i, d_idx] = SCALE * e_moon
                arr[i, 4] = embed_ball(X3[i, 4], Q, ALPHA_HIGH)
                arr[i, 5] = embed_ball(X3[i, 5], Q, ALPHA_HIGH)
            conds_f64[tag] = arr

        # Arm 1 snapped: keep arm1_word refs identical, snap BOTH queries q1, q2 to SCALE * w_lake
        arr_snap1 = conds_f64["arm1_word"].copy()
        arr_snap1[:, 4, :] = SCALE * w_lake
        arr_snap1[:, 5, :] = SCALE * w_lake
        conds_f64["arm1_snapped"] = arr_snap1

        # Arm 2: ALL 6 slots inside ' lake' cell at alpha=0.50 and alpha=0.85
        conds_f64["arm2_a050_word"] = embed_ball(X3, Q2_word, ALPHA_MOD)
        conds_f64["arm2_a050_random"] = embed_ball(X3, Q2_rand, ALPHA_MOD)
        conds_f64["arm2_a085_word"] = embed_ball(X3, Q2_word, ALPHA_HIGH)
        conds_f64["arm2_a085_random"] = embed_ball(X3, Q2_rand, ALPHA_HIGH)

        # Arm 2 snapped: all 6 vectors replaced by SCALE * w_lake
        arr_snap2 = np.broadcast_to(SCALE * w_lake, (N_PAIRS, 6, 6656)).copy()
        conds_f64["arm2_snapped"] = arr_snap2

        # Cast to float32 (exact tensors passed to Glimmer's forward())
        conds_f32 = {k: v.astype(np.float32) for k, v in conds_f64.items()}

        print("\n=== 4. Auditing exact isometry & nearest-reference preservation ===")
        isometry_audit = {}
        for pair_name, k_word, k_rand in [
            ("arm1_a085", "arm1_word", "arm1_random"),
            ("arm2_a050", "arm2_a050_word", "arm2_a050_random"),
            ("arm2_a085", "arm2_a085_word", "arm2_a085_random"),
        ]:
            max_diff_f64 = 0.0
            max_diff_f32 = 0.0
            q1_gaps, q2_gaps = [], []
            for i, p in enumerate(pairs):
                a, b = p["a"], p["b"]
                # float64 gram
                Aw64 = unit64(conds_f64[k_word][i])
                Ar64 = unit64(conds_f64[k_rand][i])
                Gw64 = Aw64 @ Aw64.T
                Gr64 = Ar64 @ Ar64.T
                max_diff_f64 = max(max_diff_f64, float(np.max(np.abs(Gw64 - Gr64))))
                # float32 gram
                Aw32 = conds_f32[k_word][i].astype(np.float64)
                Aw32 /= np.linalg.norm(Aw32, axis=1, keepdims=True)
                Ar32 = conds_f32[k_rand][i].astype(np.float64)
                Ar32 /= np.linalg.norm(Ar32, axis=1, keepdims=True)
                Gw32 = Aw32 @ Aw32.T
                Gr32 = Ar32 @ Ar32.T
                max_diff_f32 = max(max_diff_f32, float(np.max(np.abs(Gw32 - Gr32))))

                # Verify argmax_j cos(q1, r_j) == a != b == argmax_j cos(q2, r_j) in BOTH word and rand
                for G in (Gw32, Gr32):
                    s_q1 = G[4, :4]
                    s_q2 = G[5, :4]
                    assert int(np.argmax(s_q1)) == a, (pair_name, i, s_q1, a)
                    assert int(np.argmax(s_q2)) == b, (pair_name, i, s_q2, b)
                    assert s_q1[a] > s_q1[b] and s_q2[b] > s_q2[a]
                s_q1 = Gw32[4, :4]
                s_q2 = Gw32[5, :4]
                q1_gaps.append(float(s_q1[a] - np.max(np.delete(s_q1, a))))
                q2_gaps.append(float(s_q2[b] - np.max(np.delete(s_q2, b))))

            isometry_audit[pair_name] = dict(
                max_pairwise_cosine_diff_f64=max_diff_f64,
                max_pairwise_cosine_diff_f32=max_diff_f32,
                all_200_q1_nearest_a=True,
                all_200_q2_nearest_b=True,
                q1_embed_cos_gap_min=float(np.min(q1_gaps)),
                q1_embed_cos_gap_median=float(np.median(q1_gaps)),
                q2_embed_cos_gap_min=float(np.min(q2_gaps)),
                q2_embed_cos_gap_median=float(np.median(q2_gaps)),
            )
            print(f"  {pair_name}: max_cos_diff f64={max_diff_f64:.2e}, f32={max_diff_f32:.2e}, "
                  f"embed_gap med q1={np.median(q1_gaps):.4f} q2={np.median(q2_gaps):.4f}")

        # Verify bitwise snapped equality
        assert np.array_equal(conds_f32["arm1_snapped"][:, 4], conds_f32["arm1_snapped"][:, 5])
        assert np.array_equal(conds_f32["arm2_snapped"][:, 4], conds_f32["arm2_snapped"][:, 5])
        assert np.array_equal(conds_f32["arm1_snapped"][:, :4], conds_f32["arm1_word"][:, :4])

        print("\n=== 5. EXHAUSTIVE 202,048-TOKEN VORONOI AUDIT OF EVERY SINGLE VECTOR ===")
        voronoi_audit = {}
        lake_id = tok_ids[" lake"]

        # Arm 1: audit the 4 in-cell vectors (r_a, r_b, q_1, q_2) = 800 vectors per condition,
        # AND audit the 2 outside distractors (r_c -> ' wood', r_d -> ' moon')
        for tag in ["arm1_word", "arm1_random", "arm1_snapped"]:
            arr = conds_f32[tag]
            in_cell = []
            for i, p in enumerate(pairs):
                a, b = p["a"], p["b"]
                in_cell.extend([arr[i, a], arr[i, b], arr[i, 4], arr[i, 5]])
            in_cell = np.stack(in_cell)  # (800, 6656)
            aud = audit_vectors_exhaustive(in_cell, E_unit, lake_id, vocab)
            assert aud["frac_expected_top1"] == 1.0, (tag, aud)
            assert aud["cos_margin_min"] >= 0.03, (tag, aud["cos_margin_min"])
            # Also separately audit just the 400 queries (q1, q2)
            qs = arr[:, 4:6, :].reshape(-1, 6656)
            aud_q = audit_vectors_exhaustive(qs, E_unit, lake_id, vocab)
            assert aud_q["frac_expected_top1"] == 1.0 and aud_q["cos_margin_min"] >= 0.03
            voronoi_audit[tag] = dict(in_cell_ra_rb_q1_q2=aud, queries_only=aud_q)
            print(f"  {tag:18s}: 800/800 (100.0%) #1==' lake'  "
                  f"cos_margin min={aud['cos_margin_min']:+.4f} (vs {aud['worst_rival_token']!r})  "
                  f"med={aud['cos_margin_median']:+.4f}  euc_margin min={aud['unit_euc_margin_min']:+.4f}")

        # Arm 2: audit ALL 6 vectors (r_0..r_3, q_1, q_2) = 1,200 vectors per condition!
        for tag in ["arm2_a050_word", "arm2_a050_random", "arm2_a085_word", "arm2_a085_random", "arm2_snapped"]:
            arr = conds_f32[tag]
            all6 = arr.reshape(-1, 6656)  # (1200, 6656)
            aud = audit_vectors_exhaustive(all6, E_unit, lake_id, vocab)
            assert aud["frac_expected_top1"] == 1.0, (tag, aud)
            assert aud["cos_margin_min"] >= 0.03, (tag, aud["cos_margin_min"])
            qs = arr[:, 4:6, :].reshape(-1, 6656)
            aud_q = audit_vectors_exhaustive(qs, E_unit, lake_id, vocab)
            assert aud_q["frac_expected_top1"] == 1.0 and aud_q["cos_margin_min"] >= 0.03
            voronoi_audit[tag] = dict(all_6_slots=aud, queries_only=aud_q)
            print(f"  {tag:18s}: 1200/1200 (100.0%) #1==' lake'  "
                  f"cos_margin min={aud['cos_margin_min']:+.4f} (vs {aud['worst_rival_token']!r})  "
                  f"med={aud['cos_margin_median']:+.4f}  euc_margin min={aud['unit_euc_margin_min']:+.4f}")

        # Save metadata and stimuli.npz
        meta_pairs = []
        for p in pairs:
            meta_pairs.append(dict(
                pair_id=p["pair_id"],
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

        stim_path = OUT / "stimuli.npz"
        np.savez(
            stim_path,
            **conds_f32,
            X3=X3.astype(np.float32),
        )
        stim_sha = hashlib.sha256(stim_path.read_bytes()).hexdigest()

        audit_doc = dict(
            seed=SEED,
            n_pairs=N_PAIRS,
            vocab_size=202048,
            scale=SCALE,
            native_median_norm=float(arrange.NATIVE),
            alpha_moderate=ALPHA_MOD,
            alpha_near_boundary=ALPHA_HIGH,
            anchor_tokens=tok_ids,
            arm1_outside_distractors=dict(e_wood=ew_audit, e_moon=em_audit),
            isometry_audit=isometry_audit,
            voronoi_audit=voronoi_audit,
            stimuli_sha256=stim_sha,
            pairs_meta=meta_pairs,
        )
        (OUT / "geometry_audit.json").write_text(json.dumps(audit_doc, indent=2) + "\n")
        print(f"\nALL GEOMETRY AUDITS PASSED! Saved stimuli.npz ({stim_path.stat().st_size/1e6:.1f} MB, sha={stim_sha[:12]}) and geometry_audit.json in {time.monotonic()-t0:.1f}s")


if __name__ == "__main__":
    main()
