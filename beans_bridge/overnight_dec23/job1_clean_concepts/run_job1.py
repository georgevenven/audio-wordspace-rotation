"""Job 1 (overnight_dec23): Ruthlessly clean the 300 synthetic concepts (a + b + c)
using ZERO real ESC-50 audio, refit centered orthogonal Procrustes (primary) and Ridge
(secondary) on CPU across all 5 canonical 40/10 splits, and compare:
  1. Old 300 concepts
  2. Job 1 cleaned concepts (after (a) explicit + (b) conservative relatives/sound-alikes
     + (c) pre-registered synthetic Dasheng cosine filter cos > 0.50 or top-10%)
  3. 25 random removals of the EXACT same count removed in (a)+(b)+(c).

Outputs saved to beans_bridge/overnight_dec23/job1_clean_concepts/.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import wilcoxon

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT = BASE / "beans_bridge" / "overnight_dec23" / "job1_clean_concepts"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261223
READABLE_LAYERS = ["embed_tokens"] + [f"L{i}" for i in range(15)]
LAMBDAS = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]

# (a) Explicit user-named removals (11 concepts)
EXPLICIT_A = {
    "wild boar grunting": "pig",
    "throat clearing": "coughing",
    "blowing nose": "sneezing",
    "metronome beat": "clock tick",
    "pendulum swinging": "clock tick",
    "telephone ringing": "clock alarm",
    "oven timer dinging": "clock alarm",
    "whimpering": "crying baby",
    "magpie chattering": "crow",
    "creek babbling": "pouring water",
    "coyote yipping": "dog",
}

# (b) Conservative manual audit of synonyms, biological/physical relatives, & sound-alikes
CONSERVATIVE_B = {
    # Animals (birds, felines, ungulates, grunting relatives)
    "cougar screaming": "cat (feline relative)",
    "lion roaring": "cat (feline relative)",
    "moose bellowing": "cow (large ungulate bellowing)",
    "turkey gobbling": "rooster/hen (poultry relative)",
    "duck quacking": "chirping birds/crow/rooster/hen (avian)",
    "eagle screeching": "chirping birds/crow (avian)",
    "flamingo squawking": "chirping birds/crow (avian)",
    "hawk shrieking": "chirping birds/crow (avian)",
    "kookaburra calling": "chirping birds/crow (avian)",
    "loon wailing": "chirping birds/crow (avian)",
    "ostrich booming": "chirping birds/crow (avian)",
    "owl hooting": "chirping birds/crow (avian)",
    "parrot squawking": "chirping birds/crow (avian)",
    "peacock calling": "chirping birds/crow (avian)",
    "penguin braying": "chirping birds/crow (avian)",
    "seagull squawking": "chirping birds/crow (avian)",
    "woodpecker drumming": "chirping birds/door wood knock (avian/wood tapping)",
    "grunting": "pig (grunting sound-alike)",
    "baboon grunting": "pig (grunting sound-alike)",
    "hippo grunting": "pig (grunting sound-alike)",
    # Nature / water / fire / thunder
    "river rapids": "sea waves/pouring water (flowing water)",
    "hot spring bubbling": "pouring water/water drops/toilet flush (bubbling water)",
    "soup boiling": "pouring water/water drops (bubbling liquid)",
    "blowing soap bubbles": "water drops/pouring water (bubbling)",
    "bacon frying": "crackling fire (sizzling/crackling)",
    "corn kernels bursting": "crackling fire/fireworks (popping/crackling)",
    "matchstick striking": "crackling fire (fire ignition)",
    "twigs snapping": "crackling fire (wood crackling)",
    "tree branch snapping": "crackling fire (wood snapping)",
    "avalanche rumbling": "thunderstorm (low environmental rumble)",
    "earthquake tremor": "thunderstorm (low environmental rumble)",
    "frozen lake booming": "thunderstorm (low booming)",
    "glacier calving": "thunderstorm (booming crack)",
    # Human non-speech
    "groaning": "crying baby (human vocal distress)",
    "screaming": "crying baby (human vocal distress)",
    "shushing": "breathing (airflow hiss)",
    "lip smacking": "drinking sipping (mouth sound)",
    "chewing crunchy food": "drinking sipping/brushing teeth (mouth sound)",
    # Interior / domestic clicks, knocks, alarms, motors, glass
    "finger tapping desk": "door wood knock (wood tapping)",
    "gavel banging": "door wood knock (wood knocking)",
    "rolling pin thumping": "door wood knock (wood thumping)",
    "light switch flipping": "mouse click (sharp mechanical click)",
    "camera shutter snapping": "mouse click (sharp click)",
    "padlock latching": "mouse click/can opening (metallic click)",
    "seatbelt buckling": "mouse click (mechanical click)",
    "stapler punching": "mouse click/keyboard typing (office click)",
    "hole puncher": "mouse click/keyboard typing (office click)",
    "arcade joystick": "mouse click/keyboard typing (switch clicking)",
    "turn signal blinker": "clock tick (periodic relay click)",
    "geiger counter": "clock tick/mouse click (rapid clicking)",
    "microwave beeping": "clock alarm (electronic alarm beep)",
    "crosswalk beeping": "clock alarm (periodic electronic beep)",
    "forklift reversing beep": "clock alarm (periodic warning beep)",
    "morse code beeping": "clock alarm (electronic tone beeps)",
    "elevator ding": "clock alarm/church bells (bell ding)",
    "busy phone signal": "clock alarm (electronic alert tone)",
    "telephone dial tone": "clock alarm (continuous phone tone)",
    "blender whirring": "vacuum cleaner/washing machine (appliance motor)",
    "coffee grinder": "vacuum cleaner/washing machine (appliance motor)",
    "electric shaver buzzing": "vacuum cleaner/insects (electric buzzing motor)",
    "ice crusher": "washing machine/glass breaking (appliance crushing)",
    "corkscrew pulling": "can opening (container opening)",
    "bowling pins crashing": "glass breaking (loud crashing impact)",
    # Exterior / urban / power tools / bells / horns / bangs
    "starting pistol": "fireworks (impulsive bang)",
    "ship fog signal": "car horn (loud horn blast)",
    "triangle ringing": "church bells (metallic bell ringing)",
    "angle grinder sparks": "chainsaw/hand saw (abrasive rotary tool)",
    "power drill whirring": "chainsaw/vacuum cleaner (rotary power tool)",
    "jackhammer pounding": "chainsaw/engine (heavy pneumatic tool)",
    "lathe turning metal": "chainsaw/engine (rotary machine)",
    "file rasping metal": "hand saw (manual scraping/sawing)",
    "conveyor belt humming": "engine/washing machine (continuous machinery)",
    "escalator humming": "engine/washing machine (continuous machinery)",
    "air compressor pumping": "engine (motorized compressor)",
    "garage shutter rolling": "train/engine (heavy rolling metal)",
    "hydraulic press": "engine (industrial machinery)",
    "treadmill belt": "washing machine/engine (motorized belt)",
}


def l2_norm(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def bootstrap_ci(vals, n_boot=10000, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, dtype=np.float64)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(len(vals))), [float(lo), float(hi)]


def fit_procrustes(X_tr, Y_tr):
    mu_x = X_tr.mean(axis=0)
    mu_y = Y_tr.mean(axis=0)
    Xc = X_tr - mu_x
    Yc = Y_tr - mu_y
    M = Xc.T @ Yc  # (dx, dy)
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt  # (dx, dy) orthonormal columns/rows
    denom = float(np.sum(Xc * Xc))
    scale = float(np.sum(S) / max(denom, 1e-12))
    return mu_x, mu_y, R, scale


def fit_ridge(X_tr, Y_tr, lam):
    mu_x = X_tr.mean(axis=0)
    mu_y = Y_tr.mean(axis=0)
    Xc = X_tr - mu_x
    Yc = Y_tr - mu_y
    # Dual/primal ridge: (Xc^T Xc + lam I)^{-1} Xc^T Yc
    # Since n_tr <= 300 < dx=768, use dual form: Xc^T (Xc Xc^T + lam I)^{-1} Yc
    K = Xc @ Xc.T + lam * np.eye(Xc.shape[0], dtype=np.float64)
    W = Xc.T @ np.linalg.solve(K, Yc)
    return mu_x, mu_y, W


def synth_inner_cv_procrustes(X_proto, Y_layers, n_folds=5, seed=SEED):
    """Select best layer strictly via 5-fold CV over synthetic concepts (10-way synth eval)."""
    M = X_proto.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(M)
    folds = np.array_split(perm, n_folds)
    scores_by_layer = {}
    for li, lname in enumerate(READABLE_LAYERS):
        Y = Y_layers[:, li, :]
        correct_list = []
        for f_idx in range(n_folds):
            val_idx = folds[f_idx]
            tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != f_idx])
            mu_x, mu_y, R, scale = fit_procrustes(X_proto[tr_idx], Y[tr_idx])
            pred = (X_proto[val_idx] - mu_x) @ R  # centered direction
            Yc_val = Y[val_idx] - mu_y
            sims = l2_norm(pred) @ l2_norm(Yc_val).T  # (n_val, n_val)
            # Evaluate 10-way random episodes inside val_idx (deterministic)
            # For exact reproducibility & full coverage, evaluate full n_val-way AND 10-way chunks
            rng_ep = np.random.default_rng(seed + 1000 + f_idx)
            vperm = rng_ep.permutation(len(val_idx))
            n_groups = len(val_idx) // 10
            for g in range(n_groups):
                grp = vperm[g * 10 : (g + 1) * 10]
                sub = sims[np.ix_(grp, grp)]
                preds = np.argmax(sub, axis=1)
                correct_list.extend((preds == np.arange(10)).astype(float).tolist())
        scores_by_layer[lname] = float(np.mean(correct_list))
    best_layer = max(READABLE_LAYERS, key=lambda ln: scores_by_layer[ln])
    return best_layer, scores_by_layer


def synth_inner_cv_ridge(X_proto, Y_layers, n_folds=5, seed=SEED):
    M = X_proto.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(M)
    folds = np.array_split(perm, n_folds)
    best_score = -1.0
    best_pair = ("L8", 1.0)
    scores = {}
    for li, lname in enumerate(READABLE_LAYERS):
        Y = Y_layers[:, li, :]
        for lam in LAMBDAS:
            correct_list = []
            for f_idx in range(n_folds):
                val_idx = folds[f_idx]
                tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != f_idx])
                mu_x, mu_y, W = fit_ridge(X_proto[tr_idx], Y[tr_idx], lam)
                pred = (X_proto[val_idx] - mu_x) @ W
                Yc_val = Y[val_idx] - mu_y
                sims = l2_norm(pred) @ l2_norm(Yc_val).T
                rng_ep = np.random.default_rng(seed + 1000 + f_idx)
                vperm = rng_ep.permutation(len(val_idx))
                n_groups = len(val_idx) // 10
                for g in range(n_groups):
                    grp = vperm[g * 10 : (g + 1) * 10]
                    sub = sims[np.ix_(grp, grp)]
                    preds = np.argmax(sub, axis=1)
                    correct_list.extend((preds == np.arange(10)).astype(float).tolist())
            sc = float(np.mean(correct_list))
            scores[f"{lname}_lam{lam}"] = sc
            if sc > best_score:
                best_score = sc
                best_pair = (lname, lam)
    return best_pair[0], best_pair[1], best_score


def eval_on_esc50(X_synth, Y_synth_layer, X_esc, y_esc, Y_esc_layer, method="procrustes", lam=1.0, center_mode="other40"):
    """Evaluate fitted synthetic map on all 5 canonical rotating 40/10 splits of ESC-50.
    Returns per-class 10-way (n=50), per-class 5-way (n=50), per-pair 2-way (n=25),
    and per-clip prediction arrays.
    """
    if method == "procrustes":
        mu_x_s, mu_y_s, R, scale = fit_procrustes(X_synth, Y_synth_layer)
        W = R
    else:
        mu_x_s, mu_y_s, W = fit_ridge(X_synth, Y_synth_layer, lam)

    acc10_by_class = np.zeros(50, dtype=np.float64)
    acc5_by_class = np.zeros(50, dtype=np.float64)
    acc2_by_pair = np.zeros(25, dtype=np.float64)
    pred10_all = np.zeros(len(y_esc), dtype=np.int64)
    pred2_all = np.zeros(len(y_esc), dtype=np.int64)

    pair_idx = 0
    for s in range(5):
        unseen = [c for c in range(50) if c % 5 == s]
        seen_mask = ~np.isin(y_esc, unseen)
        test_mask = np.isin(y_esc, unseen)
        test_idx = np.where(test_mask)[0]

        if center_mode == "other40":
            mu_real = X_esc[seen_mask].mean(axis=0)
            Xc_test = X_esc[test_idx] - mu_real
        elif center_mode == "synth_only":
            Xc_test = X_esc[test_idx] - mu_x_s
        else:
            raise ValueError(center_mode)

        pred_y = Xc_test @ W
        Y_unseen_c = Y_esc_layer[unseen] - mu_y_s
        sims = l2_norm(pred_y) @ l2_norm(Y_unseen_c).T  # (400, 10)
        p10_local = np.argmax(sims, axis=1)
        p10_global = np.array([unseen[i] for i in p10_local], dtype=np.int64)
        pred10_all[test_idx] = p10_global

        y_true = y_esc[test_idx]
        for ci, c in enumerate(unseen):
            m = y_true == c
            acc10_by_class[c] = float(np.mean(p10_global[m] == c))
            acc5_by_class[c] = float(np.mean((p10_global[m] // 10) == (c // 10)))

        # 5 same-category pairs inside this split: (unseen[2k], unseen[2k+1])
        for cat in range(5):
            c_pair = [c for c in unseen if c // 10 == cat]
            assert len(c_pair) == 2
            c0, c1 = c_pair
            i0, i1 = unseen.index(c0), unseen.index(c1)
            m0 = y_true == c0
            m1 = y_true == c1
            # predict c0 vs c1
            ok0 = sims[m0, i0] > sims[m0, i1]
            ok1 = sims[m1, i1] > sims[m1, i0]
            acc2_by_pair[pair_idx] = float(0.5 * (np.mean(ok0) + np.mean(ok1)))
            pred2_all[test_idx[m0]] = np.where(ok0, c0, c1)
            pred2_all[test_idx[m1]] = np.where(ok1, c1, c0)
            pair_idx += 1

    m10, se10, ci10 = bootstrap_ci(acc10_by_class)
    m5, se5, ci5 = bootstrap_ci(acc5_by_class)
    m2, se2, ci2 = bootstrap_ci(acc2_by_pair)
    return {
        "way10": {"mean": m10, "se": se10, "ci95": ci10, "n": 50, "per_class": acc10_by_class.tolist()},
        "way5": {"mean": m5, "se": se5, "ci95": ci5, "n": 50, "per_class": acc5_by_class.tolist()},
        "way2": {"mean": m2, "se": se2, "ci95": ci2, "n": 25, "per_pair": acc2_by_pair.tolist()},
        "pred10_all": pred10_all,
        "pred2_all": pred2_all,
    }


def main():
    t0 = time.time()
    print("[Job 1] Loading cached features (ZERO real ESC-50 used in filtering!)...", flush=True)
    meta300 = json.loads((BASE / "beans_bridge" / "concept_scaling_tta" / "concepts_300_audited.json").read_text())
    concepts_300 = [x["concept"] if isinstance(x, dict) else x for x in meta300["concepts_300"]]
    assert len(concepts_300) == 300

    f300 = np.load(BASE / "beans_bridge" / "concept_scaling_tta" / "audioldm2_300concepts_feats.npz", allow_pickle=True)
    fesc_synth = np.load(BASE / "beans_bridge" / "concept_scaling_tta" / "audioldm2_esc50_feats.npz", allow_pickle=True)
    q300 = np.load(BASE / "beans_bridge" / "concept_scaling_tta" / "qwen_300concepts_reps.npz", allow_pickle=True)
    qesc = np.load(BASE / "beans_bridge" / "zero_example_align" / "all_layers_class_reps.npz", allow_pickle=True)
    esc_real = np.load(BASE / "esc" / "feats.npz", allow_pickle=True)

    print("  f300 keys:", list(f300.keys()))
    print("  fesc_synth keys:", list(fesc_synth.keys()))
    print("  q300 keys:", list(q300.keys()))
    print("  qesc keys:", list(qesc.keys()))

    # Extract Dasheng/SongMAE prototypes by exact concept_id / target
    X300_da = l2_norm(np.array([f300["dasheng"][f300["concept_id"] == i].mean(axis=0) for i in range(300)], dtype=np.float64))
    X300_sm = l2_norm(np.array([f300["songmae"][f300["concept_id"] == i].mean(axis=0) for i in range(300)], dtype=np.float64))
    Xesc_synth_da = l2_norm(np.array([fesc_synth["dasheng"][fesc_synth["target"] == i].mean(axis=0) for i in range(50)], dtype=np.float64))
    esc_classes = [str(c) for c in esc_real["classes"]]

    # Qwen prompt_ctx layers: stored as (n_layers, n_concepts, D) -> transpose to (n_concepts, 16, D)
    Y300_all = np.asarray(q300["prompt_ctx"], dtype=np.float64)[:16].transpose(1, 0, 2)
    Yesc_all = np.asarray(qesc["prompt_ctx"], dtype=np.float64)[:16].transpose(1, 0, 2)
    assert Y300_all.shape[:2] == (300, 16), f"Bad Y300 shape: {Y300_all.shape}"
    assert Yesc_all.shape[:2] == (50, 16), f"Bad Yesc shape: {Yesc_all.shape}"

    # Verify ordering of q300 vs concepts_300
    assert [str(c) for c in q300["concepts"]] == concepts_300, "Mismatch q300 concepts!"
    assert [str(c) for c in f300["concepts"]] == concepts_300, "Mismatch f300 concepts!"

    # Step (a) + (b): manual/explicit removals
    dropped_a = []
    dropped_b = []
    surviving_ab_idx = []
    for i, c in enumerate(concepts_300):
        if c in EXPLICIT_A:
            dropped_a.append({"idx": i, "concept": c, "reason": f"explicit (a): {EXPLICIT_A[c]}"})
        elif c in CONSERVATIVE_B:
            dropped_b.append({"idx": i, "concept": c, "reason": f"conservative (b): {CONSERVATIVE_B[c]}"})
        else:
            surviving_ab_idx.append(i)

    found_a = {x["concept"] for x in dropped_a}
    missing_a = set(EXPLICIT_A.keys()) - found_a
    if missing_a:
        print(f"  [WARN] Explicit concepts not found in 300: {missing_a}", flush=True)
    print(f"  After (a): dropped {len(dropped_a)} | After (b): dropped {len(dropped_b)} | Surviving (a+b): {len(surviving_ab_idx)}", flush=True)

    # Step (c): Pre-registered synthetic-acoustic filter (Dasheng SYNTHETIC concepts vs SYNTHETIC ESC-50)
    # Centered strictly by synthetic means — ZERO real ESC-50 audio touched!
    mu_s300 = X300_da[surviving_ab_idx].mean(axis=0)
    mu_sesc = Xesc_synth_da.mean(axis=0)
    sim_synth = l2_norm(X300_da[surviving_ab_idx] - mu_s300) @ l2_norm(Xesc_synth_da - mu_sesc).T
    max_cos_ab = sim_synth.max(axis=1)
    nn_esc_ab = sim_synth.argmax(axis=1)

    # Pre-registered cutoff from PROTOCOL.md: drop if max_cos > 0.70 OR in top 15% closest surviving
    n_top15 = int(np.ceil(0.15 * len(surviving_ab_idx)))
    order_desc = np.argsort(-max_cos_ab)
    top15_local = set(order_desc[:n_top15].tolist())
    thresh_local = set(np.where(max_cos_ab > 0.70)[0].tolist())
    drop_c_local = sorted(top15_local | thresh_local, key=lambda j: -max_cos_ab[j])

    # Also record extreme cos <= 0.50 subset as secondary sensitivity check
    kept_extreme50_idx = [surviving_ab_idx[j] for j in range(len(surviving_ab_idx)) if max_cos_ab[j] <= 0.50]

    dropped_c = []
    kept_idx = []
    drop_c_set = set(drop_c_local)
    for local_j, orig_i in enumerate(surviving_ab_idx):
        nn_name = esc_classes[nn_esc_ab[local_j]]
        mcos = float(max_cos_ab[local_j])
        if local_j in drop_c_set:
            why = []
            if local_j in thresh_local:
                why.append("cos>0.70")
            if local_j in top15_local:
                why.append("top15%")
            dropped_c.append({
                "idx": orig_i,
                "concept": concepts_300[orig_i],
                "max_synth_dasheng_cos": mcos,
                "nearest_synth_esc50": nn_name,
                "reason": f"synthetic acoustic (c): {'+'.join(why)} (cos={mcos:.4f} to synth '{nn_name}')",
            })
        else:
            kept_idx.append(orig_i)

    n_removed = 300 - len(kept_idx)
    n_kept = len(kept_idx)
    print(f"  Step (c) dropped {len(dropped_c)} (cos>0.70: {len(thresh_local)}, top15%: {n_top15}, union: {len(drop_c_set)})", flush=True)
    print(f"  FINAL CLEANED SET: {n_kept} concepts kept (removed {n_removed} / 300); extreme<=0.50 subset={len(kept_extreme50_idx)}", flush=True)
    print(f"  Max remaining synth Dasheng cos to synth ESC-50: {max(max_cos_ab[j] for j in range(len(surviving_ab_idx)) if j not in drop_c_set):.4f}", flush=True)

    # Save cleaned concept manifest BEFORE evaluating on real ESC-50!
    kept_records = []
    surv_pos = {orig_i: local_j for local_j, orig_i in enumerate(surviving_ab_idx)}
    for orig_i in kept_idx:
        lj = surv_pos[orig_i]
        kept_records.append({
            "orig_idx": orig_i,
            "concept": concepts_300[orig_i],
            "max_synth_dasheng_cos": float(max_cos_ab[lj]),
            "nearest_synth_esc50": esc_classes[nn_esc_ab[lj]],
        })
    manifest = {
        "protocol": "PROTOCOL.md Job 1",
        "total_start": 300,
        "n_dropped_a_explicit": len(dropped_a),
        "n_dropped_b_conservative": len(dropped_b),
        "n_dropped_c_synth_acoustic": len(dropped_c),
        "n_removed_total": n_removed,
        "n_kept": n_kept,
        "n_kept_extreme_cos050": len(kept_extreme50_idx),
        "synth_acoustic_cutoff_rule": "max_synth_dasheng_cos > 0.70 OR top 15% closest surviving (centered synthetic Dasheng vs synthetic ESC-50; ZERO real ESC-50 audio)",
        "max_kept_synth_dasheng_cos": max(r["max_synth_dasheng_cos"] for r in kept_records),
        "dropped_a": dropped_a,
        "dropped_b": dropped_b,
        "dropped_c": dropped_c,
        "kept_concepts": kept_records,
        "kept_extreme_cos050_idx": kept_extreme50_idx,
    }
    (OUT / "cleaned_concepts_manifest.json").write_text(json.dumps(manifest, indent=2))

    # Now evaluate on CPU against REAL ESC-50 (for BOTH old 300, cleaned n_kept, and 25 random removals of exact size n_removed)
    X_esc_da = l2_norm(np.asarray(esc_real["dasheng"], dtype=np.float64).mean(axis=1))
    X_esc_sm = l2_norm(np.asarray(esc_real["songmae"], dtype=np.float64).mean(axis=1))
    y_esc = np.asarray(esc_real["target"], dtype=np.int64)
    files_esc = [str(f) for f in esc_real["files"]]

    results = {"n_kept": n_kept, "n_removed": n_removed, "encoders": {}}

    for enc_name, X300, X_esc in [("dasheng", X300_da, X_esc_da), ("songmae", X300_sm, X_esc_sm)]:
        print(f"\n=== Evaluating {enc_name} ===", flush=True)
        enc_res = {}

        # 1. Select best layer via synthetic 5-fold CV for Old 300 and Cleaned (strictly synthetic CV!)
        L_old_proc, cv_old_proc = synth_inner_cv_procrustes(X300, Y300_all)
        L_clean_proc, cv_clean_proc = synth_inner_cv_procrustes(X300[kept_idx], Y300_all[kept_idx])
        L_old_ridge, lam_old_ridge, _ = synth_inner_cv_ridge(X300, Y300_all)
        L_clean_ridge, lam_clean_ridge, _ = synth_inner_cv_ridge(X300[kept_idx], Y300_all[kept_idx])

        print(f"  Synth-CV selected Procrustes layer: old300={L_old_proc} ({cv_old_proc[L_old_proc]*100:.1f}%), clean{n_kept}={L_clean_proc} ({cv_clean_proc[L_clean_proc]*100:.1f}%)", flush=True)
        print(f"  Synth-CV selected Ridge layer:      old300={L_old_ridge}(lam={lam_old_ridge}), clean{n_kept}={L_clean_ridge}(lam={lam_clean_ridge})", flush=True)

        enc_res["synth_cv_selection"] = {
            "procrustes_old300_layer": L_old_proc,
            "procrustes_old300_cv_by_layer": cv_old_proc,
            "procrustes_clean_layer": L_clean_proc,
            "procrustes_clean_cv_by_layer": cv_clean_proc,
            "ridge_old300": {"layer": L_old_ridge, "lam": lam_old_ridge},
            "ridge_clean": {"layer": L_clean_ridge, "lam": lam_clean_ridge},
        }

        # Evaluate across both center_mode='other40' and 'synth_only'
        for cmode in ["other40", "synth_only"]:
            cm_res = {}
            for tag, idxs, L_p, L_r, lam_r in [
                ("old_300", list(range(300)), L_old_proc, L_old_ridge, lam_old_ridge),
                ("clean", kept_idx, L_clean_proc, L_clean_ridge, lam_clean_ridge),
                ("clean_at_old_layer", kept_idx, L_old_proc, L_old_ridge, lam_old_ridge),
                ("clean_extreme_cos050", kept_extreme50_idx, L_clean_proc, L_clean_ridge, lam_clean_ridge),
            ]:
                li_p = READABLE_LAYERS.index(L_p)
                li_r = READABLE_LAYERS.index(L_r)
                r_proc = eval_on_esc50(X300[idxs], Y300_all[idxs, li_p, :], X_esc, y_esc, Yesc_all[:, li_p, :], "procrustes", center_mode=cmode)
                r_emb = eval_on_esc50(X300[idxs], Y300_all[idxs, 0, :], X_esc, y_esc, Yesc_all[:, 0, :], "procrustes", center_mode=cmode)
                r_ridge = eval_on_esc50(X300[idxs], Y300_all[idxs, li_r, :], X_esc, y_esc, Yesc_all[:, li_r, :], "ridge", lam=lam_r, center_mode=cmode)
                cm_res[tag] = {
                    "procrustes_layer": L_p,
                    "procrustes": {k: v for k, v in r_proc.items() if k not in ("pred10_all", "pred2_all")},
                    "procrustes_embed": {k: v for k, v in r_emb.items() if k not in ("pred10_all", "pred2_all")},
                    "ridge_layer": L_r,
                    "ridge_lam": lam_r,
                    "ridge": {k: v for k, v in r_ridge.items() if k not in ("pred10_all", "pred2_all")},
                }
                if enc_name == "dasheng" and cmode == "other40" and tag in ("old_300", "clean"):
                    # Save per-clip predictions CSV
                    rows = ["clip_idx,file,split,true_class,true_name,pred10_proc,correct10_proc,pred2_proc,correct2_proc,pred10_ridge,correct10_ridge"]
                    for ci in range(len(y_esc)):
                        tc = int(y_esc[ci])
                        p10p = int(r_proc["pred10_all"][ci])
                        p2p = int(r_proc["pred2_all"][ci])
                        p10r = int(r_ridge["pred10_all"][ci])
                        rows.append(f"{ci},{files_esc[ci]},{tc%5},{tc},{esc_classes[tc]},{p10p},{int(p10p==tc)},{p2p},{int(p2p==tc)},{p10r},{int(p10r==tc)}")
                    (OUT / f"per_clip_dasheng_{tag}_{cmode}.csv").write_text("\n".join(rows) + "\n")

            # 25 random removals of exact same size n_removed (keeping n_kept concepts)
            rng_rand = np.random.default_rng(SEED + (0 if enc_name == "dasheng" else 500))
            rand_10_proc, rand_5_proc, rand_2_proc = [], [], []
            rand_10_proc_cls = []
            rand_10_ridge, rand_2_ridge = [], []
            li_p_clean = READABLE_LAYERS.index(L_clean_proc)
            li_p_old = READABLE_LAYERS.index(L_old_proc)
            li_r_clean = READABLE_LAYERS.index(L_clean_ridge)
            for rr in range(25):
                r_idx = sorted(rng_rand.choice(300, size=n_kept, replace=False).tolist())
                rp = eval_on_esc50(X300[r_idx], Y300_all[r_idx, li_p_clean, :], X_esc, y_esc, Yesc_all[:, li_p_clean, :], "procrustes", center_mode=cmode)
                rrg = eval_on_esc50(X300[r_idx], Y300_all[r_idx, li_r_clean, :], X_esc, y_esc, Yesc_all[:, li_r_clean, :], "ridge", lam=lam_clean_ridge, center_mode=cmode)
                rand_10_proc.append(rp["way10"]["mean"])
                rand_5_proc.append(rp["way5"]["mean"])
                rand_2_proc.append(rp["way2"]["mean"])
                rand_10_proc_cls.append(rp["way10"]["per_class"])
                rand_10_ridge.append(rrg["way10"]["mean"])
                rand_2_ridge.append(rrg["way2"]["mean"])

            # Paired difference (clean - mean_random_removal) across n=50 classes with 95% CI
            clean_cls = np.array(cm_res["clean"]["procrustes"]["way10"]["per_class"])
            old_cls = np.array(cm_res["old_300"]["procrustes"]["way10"]["per_class"])
            rand_cls_mean = np.mean(np.array(rand_10_proc_cls), axis=0)
            diff_clean_old = clean_cls - old_cls
            diff_clean_rand = clean_cls - rand_cls_mean
            d_co_m, d_co_se, d_co_ci = bootstrap_ci(diff_clean_old)
            d_cr_m, d_cr_se, d_cr_ci = bootstrap_ci(diff_clean_rand)
            p_co = float(wilcoxon(diff_clean_old).pvalue) if np.any(diff_clean_old != 0) else 1.0
            p_cr = float(wilcoxon(diff_clean_rand).pvalue) if np.any(diff_clean_rand != 0) else 1.0

            cm_res["random_removal_25x"] = {
                "n_kept": n_kept,
                "layer_proc": L_clean_proc,
                "procrustes_10way_mean": float(np.mean(rand_10_proc)),
                "procrustes_10way_subset_sd": float(np.std(rand_10_proc, ddof=1)),
                "procrustes_10way_class_ci95": bootstrap_ci(rand_cls_mean)[2],
                "procrustes_5way_mean": float(np.mean(rand_5_proc)),
                "procrustes_2way_mean": float(np.mean(rand_2_proc)),
                "ridge_10way_mean": float(np.mean(rand_10_ridge)),
                "ridge_10way_subset_sd": float(np.std(rand_10_ridge, ddof=1)),
                "ridge_2way_mean": float(np.mean(rand_2_ridge)),
            }
            cm_res["paired_contrasts_procrustes_10way_n50"] = {
                "clean_minus_old300": {"diff": d_co_m, "se": d_co_se, "ci95": d_co_ci, "wilcoxon_p": p_co},
                "clean_minus_rand25": {"diff": d_cr_m, "se": d_cr_se, "ci95": d_cr_ci, "wilcoxon_p": p_cr},
            }

            # Print summary
            p_old = cm_res["old_300"]["procrustes"]
            p_cln = cm_res["clean"]["procrustes"]
            print(f"  [{cmode}] Procrustes 10w: old300({L_old_proc})={p_old['way10']['mean']*100:.2f}% {np.round(np.array(p_old['way10']['ci95'])*100,1).tolist()} | clean{n_kept}({L_clean_proc})={p_cln['way10']['mean']*100:.2f}% {np.round(np.array(p_cln['way10']['ci95'])*100,1).tolist()} | rand25={np.mean(rand_10_proc)*100:.2f}%±{np.std(rand_10_proc,ddof=1)*100:.2f}%", flush=True)
            print(f"           Procrustes  2w: old300={p_old['way2']['mean']*100:.2f}% | clean{n_kept}={p_cln['way2']['mean']*100:.2f}% | rand25={np.mean(rand_2_proc)*100:.2f}%", flush=True)
            print(f"           Paired Δ(clean-old300)={d_co_m*100:+.2f}pp CI[{d_co_ci[0]*100:+.2f},{d_co_ci[1]*100:+.2f}] (p={p_co:.4f}) | Δ(clean-rand25)={d_cr_m*100:+.2f}pp CI[{d_cr_ci[0]*100:+.2f},{d_cr_ci[1]*100:+.2f}] (p={p_cr:.4f})", flush=True)
            print(f"           Ridge      10w: old300({L_old_ridge})={cm_res['old_300']['ridge']['way10']['mean']*100:.2f}% | clean{n_kept}({L_clean_ridge})={cm_res['clean']['ridge']['way10']['mean']*100:.2f}% | rand25={np.mean(rand_10_ridge)*100:.2f}%", flush=True)

            enc_res[cmode] = cm_res

        results["encoders"][enc_name] = enc_res

    results["elapsed_sec"] = round(time.time() - t0, 2)
    (OUT / "job1_results.json").write_text(json.dumps(results, indent=2))
    print(f"\n[Job 1] DONE in {results['elapsed_sec']}s. Saved to {OUT}", flush=True)


if __name__ == "__main__":
    main()
