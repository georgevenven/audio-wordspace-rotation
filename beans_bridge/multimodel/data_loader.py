"""Pure-CPU loader and exact math utilities for Multi-Model Replication.

Reads existing sealed datasets in beans_bridge/ (read-only) and verifies exact
cosine accuracies and pair structures against the original Glimmer baselines.
"""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, permutations
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
MIX = ("BDAC", "CABD", "DBCA", "ACDB")
PRIMARY_WORDS = ["lake", "salt", "rope", "tank"]
SECOND_WORDS = ["pen", "wood", "soap", "moon"]
LEX = ["up", "right", "down", "left"]
THINGS = ["apple", "bell", "hat", "key"]
CARDINAL = ["north", "east", "south", "west"]
BOARDS = list(permutations(range(4)))
SONGMAE_DIM = 1536


def unit64(x):
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(n < 1e-12):
        raise ValueError("zero-length vector")
    return x / n


def directions(x):
    """Orthonormal basis of the centered 4-reference span (rank 3)."""
    _, s, vt = np.linalg.svd(np.asarray(x, dtype=np.float64), full_matrices=False)
    assert s[2] > 1e-6 * s[0] and s[3] < 1e-6 * s[0], f"unexpected singular values: {s}"
    return vt[:3]


def project_to_ref_span(raw5):
    """Center by 4-reference mean, unit-normalize, project query onto 3D ref span."""
    raw5 = np.asarray(raw5, dtype=np.float64)
    assert raw5.shape[0] == 5
    centered = unit64(raw5 - raw5[:4].mean(axis=0, keepdims=True))
    B = directions(centered[:4])  # (3, D)
    # Refs are already in span(B); project query onto span(B) and renormalize
    q_proj = (centered[4] @ B.T) @ B
    q_unit = unit64(q_proj)
    v = centered.copy()
    v[4] = q_unit
    # 3D coordinates in orthonormal basis B
    coords3 = v @ B.T  # (5, 3), all unit norm
    assert np.allclose(np.linalg.norm(coords3, axis=1), 1.0, atol=1e-7)
    return v, coords3, B


def _hash_bytes(arr):
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float64).tobytes()).digest()


def _random_rot3(key_bytes):
    rng = np.random.default_rng(int.from_bytes(key_bytes[:8], "little"))
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.diag(r))


class Carrier:
    """Exact rank-3 Procrustes isometry from 4 reference vectors to 4 word anchors.

    Order-independent: sorts references by SHA-256 of their float64 bytes before SVD.
    """

    def __init__(self, support, words, shift=0):
        # support: (4, k) in a 3D span (e.g. coords3[:4] or full v[:4])
        # words: (4, D) target word embeddings (float64)
        support = np.asarray(support, dtype=np.float64)
        words = np.asarray(words, dtype=np.float64)
        assert support.shape[0] == 4 and words.shape[0] == 4
        identity = [_hash_bytes(a) for a in support]
        assert len(set(identity)) == 4
        order = sorted(range(4), key=identity.__getitem__)
        source = support[order]
        anchors = np.roll(words, shift, axis=0)
        self.origin = anchors.mean(axis=0)
        centered = anchors - self.origin
        self.radius = float(np.linalg.norm(centered, axis=1).mean())
        left = self._basis(source)
        right = self._basis(centered)
        d = (source @ left.T).T @ (centered @ right.T)
        u, s, vt = np.linalg.svd(d, full_matrices=False)
        assert min(s) > 1e-6 * max(s)
        self.input = left.T @ (u @ vt)  # (k, 3)
        self.output = right  # (3, D)
        assert np.allclose(self.input.T @ self.input, np.eye(3), atol=1e-8)
        assert np.allclose(self.output @ self.output.T, np.eye(3), atol=1e-8)
        self.random = _random_rot3(hashlib.sha256(source.tobytes()).digest())

    @staticmethod
    def _basis(x):
        _, s, vt = np.linalg.svd(x, full_matrices=False)
        assert s[2] > 1e-6 * s[0]
        if len(s) >= 4:
            assert s[3] < 1e-6 * s[0]
        return vt[:3]

    def place(self, recordings, rotate=False, broken=False):
        recordings = np.asarray(recordings, dtype=np.float64)
        y = recordings @ self.input  # (N, 3)
        if rotate:
            y = y @ self.random
        if broken:
            y = y.copy()
            y[-1] = y[-1] @ _random_rot3(_hash_bytes(recordings[-1]))
        return y @ self.output  # (N, D)


def random_isometric_place(coords3, hidden_size, seed_key):
    """Place 5 unit 3D vectors into a random isotropic 3D orthonormal subspace of R^hidden_size.

    Preserves exact pairwise cosines and unit norms (< 1e-12 in float64, < 1e-6 in float32).
    """
    coords3 = np.asarray(coords3, dtype=np.float64)
    digest = hashlib.sha256(str(seed_key).encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    mat = rng.standard_normal((hidden_size, 3))
    q, r = np.linalg.qr(mat)
    q = q * np.sign(np.diag(r))  # (hidden_size, 3) orthonormal columns
    out = coords3 @ q.T  # (5, hidden_size)
    return out


def build_episode_arms(coords3, anchors_primary, anchors_second, hidden_size, scale, seed_key, include_all=True):
    """Build exact isometric arms (rigid, other, spun, random, broken) at target norm `scale`."""
    c_prim = Carrier(coords3[:4], anchors_primary)
    rigid = c_prim.place(coords3)
    broken = c_prim.place(coords3, broken=True)
    rand = random_isometric_place(coords3, hidden_size, f"rand:{seed_key}")
    arms = {
        "rigid": (rigid * scale).astype(np.float32),
        "random": (rand * scale).astype(np.float32),
        "broken": (broken * scale).astype(np.float32),
    }
    if include_all:
        spun = c_prim.place(coords3, rotate=True)
        c_sec = Carrier(coords3[:4], anchors_second)
        other = c_sec.place(coords3)
        arms["spun"] = (spun * scale).astype(np.float32)
        arms["other"] = (other * scale).astype(np.float32)

    # Strict geometry audit
    ref_gram = coords3 @ coords3.T
    for tag, arr in arms.items():
        assert arr.shape == (5, hidden_size) and np.isfinite(arr).all()
        norms = np.linalg.norm(arr.astype(np.float64), axis=1)
        assert np.allclose(norms, scale, atol=2e-4, rtol=0), (tag, norms, scale)
        if tag == "broken":
            assert np.allclose(arr[:4], arms["rigid"][:4], atol=1e-6)
            continue
        u = unit64(arr.astype(np.float64))
        err = float(np.max(np.abs(u @ u.T - ref_gram)))
        assert err < 1e-5, (tag, err)
    return arms


def load_beans_episodes():
    """Load the exact 600 non-zebra BEANS-Next episodes (pooled & SongMAE-only)."""
    with np.load(ROOT / "induction/codes.npz") as f:
        codes = dict(zip(f["sources"], f["codes"], strict=True))

    domain_files = {
        "crow": "crow-4way.json",
        "otter": "giant-otter-4way.json",
        "unseen": "unseen-species-4way.json",
    }
    raw_by_key = {}
    for dom, fname in domain_files.items():
        for r in json.loads((ROOT / "data" / fname).read_text()):
            stems = [Path(p).stem for p in r["paths"]]
            raw_by_key[(dom, r["id"])] = stems

    files_by_id = {}
    with (ROOT / "proof/questions.csv").open() as f:
        for r in csv.DictReader(f):
            files_by_id[r["item"]] = {r[a] for a in "ABCDQ"}

    pooled_eps = []
    song_eps = []
    with (ROOT / "direct/beans-paired.csv").open() as f:
        for row in csv.DictReader(f):
            if row["domain"] == "zebra":
                continue
            dom = row["domain"]
            eid = row["id"]
            stems = raw_by_key[(dom, eid)]
            x_full = np.stack([codes[s].astype(np.float64) for s in stems])  # (5, 5632)
            if row["series"] == "pooled":
                x = x_full
                target_list = pooled_eps
            elif row["series"] == "song":
                x = unit64(x_full[:, :SONGMAE_DIM])
                target_list = song_eps
            else:
                continue

            _, coords3, _ = project_to_ref_span(x)
            sims = coords3[:4] @ coords3[4]
            nearest = int(np.argmax(sims))
            assert nearest == int(row["nearest"]), (row["series"], eid, nearest, row["nearest"])
            target_list.append(
                dict(
                    series=row["series"],
                    id=eid,
                    domain=dom,
                    order=row["order"],
                    group=row["group"],
                    truth=int(row["truth"]),
                    nearest=nearest,
                    duplicate=int(row["duplicate"]),
                    files=files_by_id[eid],
                    stems=stems,
                    coords3=coords3,
                )
            )

    assert len(pooled_eps) == 600 and len(song_eps) == 600
    assert abs(np.mean([e["nearest"] == e["truth"] for e in pooled_eps]) - 0.6950) < 1e-9
    assert abs(np.mean([e["nearest"] == e["truth"] for e in song_eps]) - 0.5900) < 1e-9
    return pooled_eps, song_eps


def load_vision_episodes():
    """Load exact 200 disjoint CIFAR-10 DINOv2-small episodes."""
    plan = json.loads((ROOT / "vision_rotation/plan.json").read_text())
    d = np.load(ROOT / "vision_rotation/embeddings.npz")
    x_all, orig_idx = d["x"], d["idx"]
    orig_to_pos = {int(v): i for i, v in enumerate(orig_idx)}

    episodes = []
    for ep in plan["episodes"]:
        ref_pos = [orig_to_pos[i] for i in ep["ref_orig_idx"]]
        q_pos = orig_to_pos[ep["q_orig_idx"]]
        raw5 = x_all[ref_pos + [q_pos]].astype(np.float64)
        _, coords3, _ = project_to_ref_span(raw5)
        nearest = int(np.argmax(coords3[:4] @ coords3[4]))
        assert nearest == int(ep["nearest"]), (ep["id"], nearest, ep["nearest"])
        episodes.append(
            dict(
                id=ep["id"],
                order=ep["order"],
                truth=int(ep["truth"]),
                nearest=nearest,
                group=ep["id"],
                coords3=coords3,
            )
        )
    assert len(episodes) == 200
    assert abs(np.mean([e["nearest"] == e["truth"] for e in episodes]) - 0.8550) < 1e-9
    return episodes


def load_subvoronoi_pairs():
    """Load the exact 100 stratified real BEANS-Next 6-clip pairs from sub_voronoi_ladder."""
    audit = json.loads((ROOT / "sub_voronoi_ladder/geometry_audit.json").read_text())
    pairs_meta = audit["pairs_meta"]
    assert len(pairs_meta) == 100

    with np.load(ROOT / "induction/codes.npz") as f:
        codes = dict(zip(f["sources"], f["codes"], strict=True))

    pairs = []
    for p in pairs_meta:
        refs = np.stack([codes[s].astype(np.float64) for s in p["ref_stems"]])
        q1 = codes[p["q1_stem"]].astype(np.float64)
        q2 = codes[p["q2_stem"]].astype(np.float64)
        mu = refs.mean(axis=0)
        refs_c = unit64(refs - mu)
        B = directions(refs_c)
        refs_3 = refs_c @ B.T
        q1_3 = unit64(unit64(q1 - mu) @ B.T)
        q2_3 = unit64(unit64(q2 - mu) @ B.T)
        assert int(np.argmax(refs_3 @ q1_3)) == p["a"]
        assert int(np.argmax(refs_3 @ q2_3)) == p["b"]
        pairs.append(
            dict(
                local_id=p["local_id"],
                domain=p["domain"],
                episode_id=p["episode_id"],
                ref_stems=p["ref_stems"],
                a=int(p["a"]),
                b=int(p["b"]),
                order=p["order"],
                swapped_order=p["swapped_order"],
                label_a=p["label_a"],
                label_b=p["label_b"],
                refs_3=refs_3,
                q1_3=q1_3,
                q2_3=q2_3,
            )
        )
    return pairs


def synthetic_pilot_episodes(n=96, seed=1070419):
    """96-episode synthetic 3D pilot (matching speak/prompt.py simulations)."""
    rng = np.random.default_rng(seed)
    target = rng.permutation(np.arange(n) % 4)
    orders = rng.permutation(np.arange(n) % 4)
    eps = []
    for i, (t, o) in enumerate(zip(target, orders, strict=True)):
        x = rng.standard_normal((5, 384))
        x[4] += (1.0 if i % 2 else 0.08) * x[0]
        x -= x[:4].mean(axis=0)
        x = unit64(x)
        closest = int(np.argmax(x[:4] @ x[4]))
        x[[t, closest]] = x[[closest, t]]
        B = directions(x[:4])
        coords3 = x @ B.T
        coords3 = unit64(coords3)
        assert int(np.argmax(coords3[:4] @ coords3[4])) == int(t)
        eps.append(dict(id=f"S{i:03d}", order=MIX[int(o)], truth=int(t), nearest=int(t), coords3=coords3))
    return eps


def rank_hex(tag, k):
    return hashlib.sha256(f"{tag}:{k}".encode()).hexdigest()


def board_for_speech(k):
    return BOARDS[int(rank_hex("compass-board", k), 16) % len(BOARDS)]


def relabel_board(b):
    return tuple((j + 1) % 4 for j in b)


def tetrahedron(prototypes):
    prototypes = np.asarray(prototypes, dtype=np.float64)
    assert prototypes.ndim == 2 and len(prototypes) == 4
    centroid = prototypes.mean(axis=0)
    x = prototypes - centroid
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    assert s[-1] < 1e-8 * s[0] and s[2] > 1e-6 * s[0]
    frame = u[:, :3] @ vt[:3]
    assert np.allclose(frame @ frame.T, np.eye(4) - 0.25, atol=1e-9)
    radius = float(np.linalg.norm(x, axis=1).mean())
    return centroid, frame, radius


def project_speech(raw, source_protos, target_words):
    a, f, _ = tetrahedron(source_protos)
    b, h, r = tetrahedron(target_words)
    coeff = (np.asarray(raw, dtype=np.float64) - a) @ f.T
    direction = unit64(coeff)
    out = direction @ h
    assert np.allclose(out @ h.T, direction, atol=1e-9)
    assert np.allclose(np.linalg.norm(out, axis=-1), 1.0, atol=1e-9)
    return (b + r * out).astype(np.float32), coeff


def load_speech_bridge():
    """Load exact 1,639 Speech Commands v2 HuBERT clips + 4 eSpeak prototypes."""
    with np.load(ROOT / "compass/vectors.npz") as f:
        roots = f["dictionary"].astype(np.float64)  # (4, 2304)
        samples = f["samples"].astype(np.float64)  # (1639, 2304)
        keys = [str(k) for k in f["keys"]]
    key_meta = json.loads((ROOT / "compass/key.json").read_text())
    word_to_idx = {w: i for i, w in enumerate(LEX)}
    truth = np.array([word_to_idx[key_meta[k]["word"]] for k in keys], dtype=np.int64)
    groups = np.array([key_meta[k]["group"] for k in keys])
    boards = [board_for_speech(k) for k in keys]

    # Exact scrambled control (same seed 717231 as native/prepare.py)
    rng = np.random.default_rng(717231)
    x = samples - roots.mean(axis=0)
    broken = x[:, rng.permutation(x.shape[-1])] * rng.choice([-1.0, 1.0], x.shape[-1]) + roots.mean(axis=0)

    # Nearest synthetic prototype lookup rule (exact match to native/prepare.py)
    _, f_src, _ = tetrahedron(roots)
    polar_nn = ((samples - roots.mean(axis=0)) @ f_src.T).argmax(axis=1)
    ordinary_nn = (unit64(x) @ unit64(roots - roots.mean(axis=0)).T).argmax(axis=1)
    nn_acc = float(np.mean(ordinary_nn == truth))
    assert len(keys) == 1639 and abs(nn_acc - 1501 / 1639) < 1e-6, nn_acc
    return dict(
        keys=keys,
        roots=roots,
        samples=samples,
        broken_samples=broken,
        truth=truth,
        groups=groups,
        boards=boards,
        ordinary_nn=ordinary_nn,
        polar_nn=polar_nn,
        nn_acc=nn_acc,
    )


def lowdin_orthonormalize(M):
    M = np.asarray(M, dtype=np.float64)
    G = M @ M.T
    evals, evecs = np.linalg.eigh(G)
    assert np.all(evals > 1e-6), evals
    G_inv_sqrt = (evecs / np.sqrt(evals)) @ evecs.T
    Q = G_inv_sqrt @ M
    assert np.allclose(Q @ Q.T, np.eye(len(M)), atol=1e-12)
    return Q


def orth_to(vecs, forbid):
    vecs = np.asarray(vecs, dtype=np.float64)
    forbid = np.asarray(forbid, dtype=np.float64)
    if forbid.ndim == 1:
        forbid = forbid[None, :]
    was_1d = vecs.ndim == 1
    if was_1d:
        vecs = vecs[None, :]
    out = vecs - (vecs @ forbid.T) @ forbid
    return out[0] if was_1d else out


def align_refs_procrustes(refs_3, ref_stems, target_4):
    order = sorted(range(4), key=lambda i: hashlib.sha256(ref_stems[i].encode()).digest())
    src = refs_3[order]
    D = src.T @ target_4
    U, _, Vt = np.linalg.svd(D)
    R = U @ Vt
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
    return R


def boot_means(values, groups=None, n=9999, seed=72144):
    v = np.asarray(values, dtype=np.float64)
    if v.ndim == 1:
        v = v[:, None]
    if groups is None:
        groups = np.arange(len(v))
    _, ix = np.unique(groups, return_inverse=True)
    ng = int(ix.max()) + 1
    d = np.bincount(ix)
    aver = np.zeros((ng, v.shape[1]), dtype=np.float64)
    np.add.at(aver, ix, v)
    rng = np.random.default_rng(seed)
    blocks = []
    for j in range(0, n, 256):
        m = min(256, n - j)
        draw = rng.integers(ng, size=(m, ng))
        blocks.append(aver[draw].sum(axis=1) / d[draw].sum(axis=1)[:, None])
    return np.concatenate(blocks, axis=0)


def summarize_metric(arr, groups=None, seed=72144):
    arr = np.asarray(arr, dtype=np.float64)
    bm = boot_means(arr, groups=groups, seed=seed)[:, 0]
    ci = np.quantile(bm, [0.025, 0.975]).tolist()
    return dict(mean=float(arr.mean()), ci95=[float(ci[0]), float(ci[1])], n=int(len(arr)))


def summarize_paired_contrast(arr, seed=72144):
    arr = np.asarray(arr, dtype=np.float64)
    bm = boot_means(arr, seed=seed)[:, 0]
    ci = np.quantile(bm, [0.025, 0.975]).tolist()
    pos = int(np.sum(arr > 0))
    neg = int(np.sum(arr < 0))
    pval = float(binomtest(pos, pos + neg, 0.5).pvalue) if (pos + neg) > 0 else 1.0
    return dict(
        mean=float(arr.mean()),
        ci95=[float(ci[0]), float(ci[1])],
        pos=pos,
        neg=neg,
        frac_pos=float(pos / len(arr)),
        sign_test_p=pval,
        n=int(len(arr)),
    )


def contradiction_pair_bound(episodes, old_logits, old_preds, new_logits, new_preds, target_field="truth"):
    """Exact Additive-Bias Contradiction-Pair Bound (from beans_bridge/limits/transfer_bound.py).

    Operates on the 598 non-duplicate trials with exact Fraction verification.
    """
    items = {}
    for ep, oz, op, nz, np_ in zip(episodes, old_logits, old_preds, new_logits, new_preds, strict=True):
        if ep["duplicate"]:
            continue
        items[ep["id"]] = dict(
            z=np.asarray(oz, dtype=np.float64),
            new_z=np.asarray(nz, dtype=np.float64),
            old=int(op),
            word=int(np_),
            condition=(ep["domain"], ep["order"]),
            group=ep["group"],
            files=ep["files"],
            truth=ep["truth"],
            nearest=ep["nearest"],
        )

    graphs = {"original": nx.Graph(), "slack": nx.Graph()}
    by_cond = defaultdict(list)
    for eid, r in items.items():
        by_cond[r["condition"]].append(eid)

    comparison = []
    for idlist in by_cond.values():
        for i, j in combinations(sorted(idlist), 2):
            x, y = items[i], items[j]
            a, b = x[target_field], y[target_field]
            if a == b or x["group"] == y["group"] or (x["files"] & y["files"]):
                continue
            m0 = (x["z"][b] - x["z"][a]) + (y["z"][a] - y["z"][b])
            m1 = (x["new_z"][b] - x["new_z"][a]) + (y["new_z"][a] - y["new_z"][b])
            comparison.append((m0, m1))
            if m0 > 0:
                graphs["original"].add_edge(i, j)
            if m0 > 0.1:
                graphs["slack"].add_edge(i, j)

    d = np.array(comparison, dtype=np.float64)
    pair_acc = ((d < 0) + 0.5 * (d == 0)).mean(axis=0)
    old_ok = sum(r["old"] == r[target_field] for r in items.values())
    word_ok = sum(r["word"] == r[target_field] for r in items.values())
    summary = dict(
        n=len(items),
        pairs=int(len(d)),
        old_pairs=float(pair_acc[0]),
        word_pairs=float(pair_acc[1]),
        old=int(old_ok),
        word=int(word_ok),
        old_rate=float(old_ok / len(items)),
        word_rate=float(word_ok / len(items)),
    )
    for name, graph in graphs.items():
        witness = sorted(sorted(p) for p in nx.max_weight_matching(graph, maxcardinality=True))
        thresh = Fraction(1, 10) if name == "slack" else Fraction(0)
        used = set()
        for i, j in witness:
            x, y = items[i], items[j]
            a, b = x[target_field], y[target_field]
            assert x["condition"] == y["condition"] and a != b and x["group"] != y["group"]
            assert x["files"].isdisjoint(y["files"])
            assert i not in used and j not in used
            used.update([i, j])
            gap_exact = (
                Fraction(float(x["z"][b]))
                - Fraction(float(x["z"][a]))
                + Fraction(float(y["z"][a]))
                - Fraction(float(y["z"][b]))
            )
            assert gap_exact > thresh
        ceiling = len(items) - len(witness)
        summary[name] = dict(
            ceiling=int(ceiling),
            ceiling_rate=float(ceiling / len(items)),
            excess=int(word_ok - ceiling),
            excess_pp=float(100.0 * (word_ok - ceiling) / len(items)),
            witness_pairs=int(len(witness)),
        )
    return summary


if __name__ == "__main__":
    p_eps, s_eps = load_beans_episodes()
    v_eps = load_vision_episodes()
    sv_pairs = load_subvoronoi_pairs()
    sp = load_speech_bridge()
    syn = synthetic_pilot_episodes()
    print(
        f"CPU self-test PASSED: beans_pooled={len(p_eps)} (cos=69.50%), "
        f"beans_song={len(s_eps)} (cos=59.00%), vision={len(v_eps)} (cos=85.50%), "
        f"subvoronoi_pairs={len(sv_pairs)}, speech={len(sp['keys'])} (nn={sp['nn_acc']*100:.2f}%), "
        f"synthetic={len(syn)}"
    )
