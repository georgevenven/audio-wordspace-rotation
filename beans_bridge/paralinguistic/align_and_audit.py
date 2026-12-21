"""Zero-semantics 5-vector arbitrary-word Procrustes (lake, salt, rope, tank) vs random-rotation control
for human paralinguistic 4-way matching:
- 2A Speaker (Cross-Word): both frozen HuBERT Base and frozen AST
- 2B Emotion (Cross-Speaker RAVDESS): frozen HuBERT Base
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "orient"))
sys.path.insert(0, str(ROOT / "bridge"))
from common import H, jread, save
from rotate import Carrier, audit as carrier_audit

HERE = ROOT / "paralinguistic"
NATIVE = 5.131447792053223
GAIN = 5.0 * NATIVE
DIM = 6656


def unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    assert np.all(n > 1e-10)
    return x / n


def span_project_5(raw_5):
    """Exact question/REPORT.md 5-vector geometry:
    Center on reference mean, L2-normalize all 5, project query onto 3D reference span & re-normalize.
    """
    x = raw_5.astype(np.float64)
    c = x - x[:4].mean(axis=0, keepdims=True)
    c = unit(c)
    raw_cos = c[:4] @ c[4]
    _, s, vt = np.linalg.svd(c[:4], full_matrices=False)
    assert s[2] > 1e-6 * s[0] and s[3] < 1e-6 * s[0], s
    basis = vt[:3]
    coords = c @ basis.T
    coords[4] = coords[4] / np.linalg.norm(coords[4])
    assert np.allclose(np.linalg.norm(coords, axis=1), 1.0, atol=1e-10)
    span_cos = coords[:4] @ coords[4]
    assert int(np.argmax(span_cos)) == int(np.argmax(raw_cos)), (raw_cos, span_cos)
    x_full = coords @ basis
    return x_full, coords, int(np.argmax(span_cos)), span_cos


def random_frame_mix(coords_3d, seed_bytes):
    """Random orthogonal 3D -> 6656D frame preserving all 10 pairwise cosines identically."""
    seed = int.from_bytes(seed_bytes[:8], "little")
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((DIM, 3))
    q, r = np.linalg.qr(g, mode="reduced")
    q = q * np.sign(np.diag(r))
    assert np.allclose(q.T @ q, np.eye(3), atol=1e-10)
    return (coords_3d @ q.T).astype(np.float32)


def make_hubert_views(mean_arr, std_arr):
    def concat_unit(blocks):
        return unit(np.concatenate([unit(b) for b in blocks], axis=-1))

    return {
        "layer_1_4_mean_std": concat_unit([mean_arr[:, i] for i in range(0, 4)] + [std_arr[:, i] for i in range(0, 4)]),
        "layer_1_6_mean_std": concat_unit([mean_arr[:, i] for i in range(0, 6)] + [std_arr[:, i] for i in range(0, 6)]),
        "layer_4_6_mean_std": concat_unit([mean_arr[:, i] for i in range(3, 6)] + [std_arr[:, i] for i in range(3, 6)]),
        "layer_5_8_mean_std": concat_unit([mean_arr[:, i] for i in range(4, 8)] + [std_arr[:, i] for i in range(4, 8)]),
        "layer_9_12_mean_std": concat_unit([mean_arr[:, i] for i in range(8, 12)] + [std_arr[:, i] for i in range(8, 12)]),
        "all_12_mean_std": concat_unit([mean_arr[:, i] for i in range(12)] + [std_arr[:, i] for i in range(12)]),
    }


def eval_cosine_pilot(views, keys, episodes):
    idx = {str(k): i for i, k in enumerate(keys)}
    scores = {}
    for name, feats in views.items():
        correct = sum(
            int(span_project_5(np.stack([feats[idx[c]] for c in ep["clips"]]))[2] == ep["target"])
            for ep in episodes
        )
        scores[name] = correct / len(episodes)
    return scores


def build_task_slots(task_name, feats, keys, episodes, anchors):
    idx = {str(k): i for i, k in enumerate(keys)}
    out_word, out_rand, out_broken, ep_meta = [], [], [], []
    max_ew = max_er = max_ewr = 0.0
    exact_cos_correct = 0

    for ep in episodes:
        raw = np.stack([feats[idx[c]] for c in ep["clips"]])
        x_full, coords_3d, nearest, span_cos = span_project_5(raw)
        gram_ref = coords_3d @ coords_3d.T

        carrier = Carrier(x_full[:4], anchors[:4])
        carrier_audit(x_full, carrier)

        w_scaled = (carrier.place(x_full).astype(np.float32) * GAIN).astype(np.float32)
        b_scaled = (carrier.place(x_full, broken=True).astype(np.float32) * GAIN).astype(np.float32)
        r_scaled = (
            random_frame_mix(coords_3d, bytes.fromhex(H(ep["episode_id"] + "|" + task_name))) * GAIN
        ).astype(np.float32)

        gram_w = unit(w_scaled.astype(np.float64)) @ unit(w_scaled.astype(np.float64)).T
        gram_r = unit(r_scaled.astype(np.float64)) @ unit(r_scaled.astype(np.float64)).T
        ew = float(np.max(np.abs(gram_w - gram_ref)))
        er = float(np.max(np.abs(gram_r - gram_ref)))
        ewr = float(np.max(np.abs(gram_w - gram_r)))
        assert ew < 1e-6 and er < 1e-6 and ewr < 1e-6, (ew, er, ewr)
        assert np.array_equal(w_scaled[:4], b_scaled[:4])
        assert int(np.argmax(gram_w[4, :4])) == nearest == int(np.argmax(gram_r[4, :4]))

        max_ew = max(max_ew, ew)
        max_er = max(max_er, er)
        max_ewr = max(max_ewr, ewr)
        exact_cos_correct += int(nearest == ep["target"])

        out_word.append(w_scaled)
        out_rand.append(r_scaled)
        out_broken.append(b_scaled)
        ep_meta.append(
            dict(
                episode_id=ep["episode_id"],
                target=ep["target"],
                order=ep["order"],
                nearest=nearest,
                span_cos=span_cos.tolist(),
                word_sha=H(w_scaled.tobytes()),
                random_sha=H(r_scaled.tobytes()),
                broken_sha=H(b_scaled.tobytes()),
                max_cos_err_wr=ewr,
            )
        )

    stats = dict(
        n=len(episodes),
        exact_cosine_correct=exact_cos_correct,
        exact_cosine_acc=exact_cos_correct / len(episodes),
        max_cos_err_word=max_ew,
        max_cos_err_rand=max_er,
        max_cos_err_word_vs_random=max_ewr,
    )
    return np.stack(out_word), np.stack(out_rand), np.stack(out_broken), ep_meta, stats


def main():
    anchors = np.load(ROOT / "orient/keys.npy", allow_pickle=False)[:4]
    assert anchors.shape == (4, DIM)

    # 2A Speaker - HuBERT Base
    with np.load(HERE / "speaker_hubert.npz") as f:
        spk_h_keys = f["keys"]
        spk_h_views = make_hubert_views(f["mean"], f["std"])
    spk_pilot = jread(HERE / "speaker_pilot_plan.json")
    spk_eval = jread(HERE / "speaker_eval_plan.json")
    spk_h_pilot = eval_cosine_pilot(spk_h_views, spk_h_keys, spk_pilot)
    best_spk_h = max(spk_h_pilot, key=lambda k: (spk_h_pilot[k], k))
    print("[2A Speaker HuBERT] 20-ep pilot:", {k: round(v, 3) for k, v in spk_h_pilot.items()}, "->", best_spk_h)

    # 2A Speaker - AST
    with np.load(HERE / "speaker_ast.npz") as f:
        spk_a_keys = f["keys"]
        spk_a_emb = unit(f["emb"].astype(np.float64))
    spk_a_pilot = eval_cosine_pilot({"ast_pooler": spk_a_emb}, spk_a_keys, spk_pilot)
    print("[2A Speaker AST   ] 20-ep pilot:", spk_a_pilot)

    # 2B Emotion - HuBERT Base
    with np.load(HERE / "emotion_hubert.npz") as f:
        emo_h_keys = f["keys"]
        emo_h_views = make_hubert_views(f["mean"], f["std"])
    emo_pilot = jread(HERE / "emotion_pilot_strong_plan.json")
    emo_eval = jread(HERE / "emotion_eval_strong_plan.json")
    emo_h_pilot = eval_cosine_pilot(emo_h_views, emo_h_keys, emo_pilot)
    best_emo_h = max(emo_h_pilot, key=lambda k: (emo_h_pilot[k], k))
    print("[2B Emotion HuBERT] 20-ep pilot:", {k: round(v, 3) for k, v in emo_h_pilot.items()}, "->", best_emo_h)

    sh_w, sh_r, sh_b, sh_meta, sh_stats = build_task_slots("speaker_hubert", spk_h_views[best_spk_h], spk_h_keys, spk_eval, anchors)
    sa_w, sa_r, sa_b, sa_meta, sa_stats = build_task_slots("speaker_ast", spk_a_emb, spk_a_keys, spk_eval, anchors)
    eh_w, eh_r, eh_b, eh_meta, eh_stats = build_task_slots("emotion_hubert", emo_h_views[best_emo_h], emo_h_keys, emo_eval, anchors)

    np.savez(
        HERE / "slots.npz",
        speaker_hubert_word=sh_w, speaker_hubert_random=sh_r, speaker_hubert_broken=sh_b,
        speaker_ast_word=sa_w, speaker_ast_random=sa_r, speaker_ast_broken=sa_b,
        emotion_hubert_word=eh_w, emotion_hubert_random=eh_r, emotion_hubert_broken=eh_b,
    )
    audit = dict(
        anchor_words=["lake", "salt", "rope", "tank"],
        gain=GAIN,
        speaker_hubert=dict(selected_view=best_spk_h, pilot_scores=spk_h_pilot, eval_stats=sh_stats),
        speaker_ast=dict(selected_view="ast_pooler", pilot_scores=spk_a_pilot, eval_stats=sa_stats),
        emotion_hubert=dict(selected_view=best_emo_h, intensity_split="strong_plus_neutral", pilot_scores=emo_h_pilot, eval_stats=eh_stats),
    )
    save(HERE / "geometry_audit.json", audit, True)
    save(HERE / "speaker_hubert_geometry.json", sh_meta, True)
    save(HERE / "speaker_ast_geometry.json", sa_meta, True)
    save(HERE / "emotion_hubert_geometry.json", eh_meta, True)
    print(f"[2A Speaker HuBERT 320] cosine={sh_stats['exact_cosine_correct']}/320 ({100*sh_stats['exact_cosine_acc']:.2f}%) | max|cos_w-cos_r|={sh_stats['max_cos_err_word_vs_random']:.2e}")
    print(f"[2A Speaker AST    320] cosine={sa_stats['exact_cosine_correct']}/320 ({100*sa_stats['exact_cosine_acc']:.2f}%) | max|cos_w-cos_r|={sa_stats['max_cos_err_word_vs_random']:.2e}")
    print(f"[2B Emotion HuBERT 320] cosine={eh_stats['exact_cosine_correct']}/320 ({100*eh_stats['exact_cosine_acc']:.2f}%) | max|cos_w-cos_r|={eh_stats['max_cos_err_word_vs_random']:.2e}")


if __name__ == "__main__":
    main()
