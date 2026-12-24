"""Steps 2, 3, and 4 (Tasks 2, 3, 4 on FSD50K dev, n = 100 classes, 3,586 clips):
  - Task 2: Replicate ABX (primary, balanced positions, BOTH orders scored) & Odd-One-Out (secondary)
    across Qwen2.5-7B, Llama-3.1-8B, Mistral-7B, Gemma-2-9B using locked prompts & scales from PROTOCOL.md.
    Ladder: L1_identical, L2_noisy (cos=0.85), L3_same_class, L4_same_parent (on classes with >=1 sibling).
    Arms: word_with_mean, destroyed, no_signal, real_words, cpu_cosine.
  - Task 3: Full 3 x 2 Subspace x Mean control ({word, random, lowest_variance} x {with_mean, without_mean})
    at the EXACT SAME L2 norm size on L1_identical and L3_same_class (ABX + Odd4, all 4 LLMs).
  - Task 4: P(choose Y) vs cosine gap cos(X, Y) - cos(X, Z) per model, saved JSON + PNG curve figure.
  - Saves EVERY raw & calibrated logit per trial to per-trial CSVs.
  - Deletes each non-Qwen temp model cache immediately after finishing that model (disk discipline).
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

V3_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(V3_DIR))

from v3_core import (
    ABX_TEMPLATES,
    BASE,
    MODEL_ORDER,
    ODD4_TEMPLATES,
    SEED,
    V3Injector,
    add_calibrated_noise,
    bootstrap_ci,
    build_subspaces_v3,
    class_level_summary,
    l2_norm,
    load_llm_v3,
    paired_stat,
    rotate_trial_v3,
    score_abx_both_orders_metrics,
    tie_aware_hits,
    unload_llm_v3,
)

SUBSPACE_CELLS = [
    ("word_with_mean", "word", True),
    ("word_no_mean", "word", False),
    ("random_with_mean", "random", True),
    ("random_no_mean", "random", False),
    ("lowest_var_with_mean", "lowest_variance", True),
    ("lowest_var_no_mean", "lowest_variance", False),
]


def load_fsd50k_dev():
    npz = np.load(BASE / "beans_bridge" / "fix_dec23" / "fsd50k_dev_dasheng_feats.npz", allow_pickle=True)
    X = l2_norm(npz["dasheng"])
    y = npz["class_id"].astype(np.int64)
    raw_labels = [str(s) for s in npz["raw_labels"]]
    prompt_names = [str(s) for s in npz["prompt_names"]]

    grp_json = json.loads((BASE / "beans_bridge" / "fix_dec23" / "fsd50k_dev_groups_locked.json").read_text())
    label_to_parent = {}
    for g in grp_json["groups"]:
        for cinfo in g["classes"]:
            label_to_parent[cinfo["raw_label"]] = cinfo["immediate_parent"]
    parents = [label_to_parent[rl] for rl in raw_labels]
    return X, y, raw_labels, prompt_names, parents


def build_fsd50k_abx_trials(X, y, prompt_names, parents):
    """Build deterministic FSD50K dev ABX trials (100 classes x 10 trials/class = 1,000/level;
    L4_same_parent on all classes with >=1 same-parent sibling).
    STRICTLY zero clip reuse within any trial except L1_identical (exact copy) and L2_noisy (noisy copy).
    """
    rng = np.random.default_rng(SEED + 2000)
    n_c = len(prompt_names)
    by_c = {c: np.flatnonzero(y == c) for c in range(n_c)}
    by_parent = defaultdict(list)
    for c, p in enumerate(parents):
        by_parent[p].append(c)

    out = {}
    for lv in ["L1_identical", "L2_noisy", "L3_same_class", "L4_same_parent"]:
        trials = []
        for c in range(n_c):
            p_c = parents[c]
            siblings = [oc for oc in by_parent[p_c] if oc != c]
            if lv == "L4_same_parent" and not siblings:
                continue
            non_siblings = [oc for oc in range(n_c) if parents[oc] != p_c]
            pool = rng.permutation(by_c[c])
            L_pool = len(pool)

            for t in range(10):
                i_x = int(pool[(2 * t) % L_pool])
                i_m = int(pool[(2 * t + 1) % L_pool])
                assert i_x != i_m
                v_x = X[i_x]
                if lv == "L1_identical":
                    v_match = X[i_x].copy()
                    w_match = prompt_names[c]
                elif lv == "L2_noisy":
                    v_match = add_calibrated_noise(X[i_x], target_cos=0.85, rng=rng)
                    w_match = prompt_names[c]
                elif lv == "L3_same_class":
                    v_match = X[i_m]
                    w_match = prompt_names[c]
                else:  # L4_same_parent
                    sc = int(siblings[t % len(siblings)])
                    v_match = X[int(rng.choice(by_c[sc]))]
                    w_match = prompt_names[sc]

                fc = int(rng.choice(non_siblings))
                v_foil = X[int(rng.choice(by_c[fc]))]
                w_foil = prompt_names[fc]

                # Destroyed control: 3 distinct random classes
                rc0, rc1, rc2 = rng.choice(n_c, size=3, replace=False)
                d_x = X[int(rng.choice(by_c[int(rc0)]))]
                d_A = X[int(rng.choice(by_c[int(rc1)]))]
                d_B = X[int(rng.choice(by_c[int(rc2)]))]

                true_slot_o1 = t % 2
                if true_slot_o1 == 0:
                    candA, candB = v_match, v_foil
                    wA, wB = w_match, w_foil
                else:
                    candA, candB = v_foil, v_match
                    wA, wB = w_foil, w_match

                trials.append({
                    "trial_idx": len(trials),
                    "class_id": c,
                    "true_slot_o1": int(true_slot_o1),
                    "v_x": v_x,
                    "candA": candA,
                    "candB": candB,
                    "cos_x_candA": float(np.dot(v_x, candA)),
                    "cos_x_candB": float(np.dot(v_x, candB)),
                    "d_x": d_x,
                    "d_A": d_A,
                    "d_B": d_B,
                    "w_x": prompt_names[c],
                    "wA": wA,
                    "wB": wB,
                })
        out[lv] = trials
    return out


def build_fsd50k_odd4_trials(X, y, prompt_names, parents):
    """Build deterministic FSD50K dev Odd4 trials (100 classes x 8 trials/class = 800/level,
    exactly 2 trials per odd slot 0..3 per class). Strictly zero clip reuse except L1/L2."""
    rng = np.random.default_rng(SEED + 3000)
    n_c = len(prompt_names)
    by_c = {c: np.flatnonzero(y == c) for c in range(n_c)}

    out = {}
    for lv in ["L1_identical", "L2_noisy", "L3_same_class"]:
        trials = []
        for c in range(n_c):
            non_siblings = [oc for oc in range(n_c) if parents[oc] != parents[c]]
            pool = rng.permutation(by_c[c])
            L_pool = len(pool)

            for t in range(8):
                odd_pos = t % 4
                i0 = int(pool[(3 * t) % L_pool])
                i1 = int(pool[(3 * t + 1) % L_pool])
                i2 = int(pool[(3 * t + 2) % L_pool])
                if lv == "L1_identical":
                    maj = [X[i0].copy(), X[i0].copy(), X[i0].copy()]
                elif lv == "L2_noisy":
                    maj = [
                        X[i0].copy(),
                        add_calibrated_noise(X[i0], target_cos=0.85, rng=rng),
                        add_calibrated_noise(X[i0], target_cos=0.85, rng=rng),
                    ]
                else:
                    assert len({i0, i1, i2}) == 3
                    maj = [X[i0], X[i1], X[i2]]

                oc = int(rng.choice(non_siblings))
                v_odd = X[int(rng.choice(by_c[oc]))]
                w_odd = prompt_names[oc]

                slots_v, slots_w = [], []
                mi = 0
                for p in range(4):
                    if p == odd_pos:
                        slots_v.append(v_odd)
                        slots_w.append(w_odd)
                    else:
                        slots_v.append(maj[mi])
                        slots_w.append(prompt_names[c])
                        mi += 1

                # Destroyed control: 4 distinct random classes
                rcs = rng.choice(n_c, size=4, replace=False)
                d_slots = [X[int(rng.choice(by_c[int(rc)]))] for rc in rcs]

                trials.append({
                    "trial_idx": len(trials),
                    "class_id": c,
                    "odd_pos": int(odd_pos),
                    "vecs": np.stack(slots_v, axis=0),
                    "d_vecs": np.stack(d_slots, axis=0),
                    "words": slots_w,
                })
        out[lv] = trials
    return out


def cpu_abx_metrics(trials):
    cids = np.array([t["class_id"] for t in trials])
    y1 = np.array([t["true_slot_o1"] for t in trials])
    scores = np.array([[t["cos_x_candA"], t["cos_x_candB"]] for t in trials], dtype=np.float64)
    hits = tie_aware_hits(scores, y1)
    return class_level_summary(hits, cids), hits


def cpu_odd4_metrics(trials):
    """CPU cosine Odd-One-Out: item with lowest average cosine similarity to the other 3 items."""
    cids = np.array([t["class_id"] for t in trials])
    y = np.array([t["odd_pos"] for t in trials])
    scores = np.zeros((len(trials), 4), dtype=np.float64)
    for i, tr in enumerate(trials):
        S = tr["vecs"] @ tr["vecs"].T
        # Higher score = more likely odd-one-out = lower sum of cosines with the other 3
        scores[i] = -(S.sum(axis=1) - np.diag(S))
    hits = tie_aware_hits(scores, y)
    return class_level_summary(hits, cids), hits


def run_abx_arm(inj, ids, slot_pos, sub, trials, scale_mult, nosig, arm_name, subspace_kind, with_mean, use_destroyed, seed_offset, opt_keys=("1", "2")):
    rng = np.random.default_rng(SEED + seed_offset)
    N = len(trials)
    D = sub["D_llm"]
    V_o1 = np.empty((N, 3, D), dtype=np.float32)
    V_o2 = np.empty((N, 3, D), dtype=np.float32)
    y1 = np.empty(N, dtype=np.int64)
    cids = np.empty(N, dtype=np.int64)

    for i, tr in enumerate(trials):
        raw3 = np.stack([tr["d_x"], tr["d_A"], tr["d_B"]], axis=0) if use_destroyed else np.stack([tr["v_x"], tr["candA"], tr["candB"]], axis=0)
        emb3, _ = rotate_trial_v3(raw3, sub, rng, subspace_kind=subspace_kind, with_mean=with_mean, scale_mult=scale_mult)
        V_o1[i] = emb3.astype(np.float32)
        V_o2[i] = emb3[[0, 2, 1]].astype(np.float32)
        y1[i] = tr["true_slot_o1"]
        cids[i] = tr["class_id"]

    lg_o1 = inj.score_injected_batch(ids, slot_pos, V_o1, list(opt_keys))
    lg_o2 = inj.score_injected_batch(ids, slot_pos, V_o2, list(opt_keys))
    m = score_abx_both_orders_metrics(lg_o1[:, 0], lg_o1[:, 1], lg_o2[:, 0], lg_o2[:, 1], y1, cids, nosig)
    return m, lg_o1, lg_o2


def run_odd4_arm(inj, ids, slot_pos, sub, trials, scale_mult, nosig, subspace_kind, with_mean, use_destroyed, seed_offset, opt_keys=("1", "2", "3", "4")):
    rng = np.random.default_rng(SEED + seed_offset)
    N = len(trials)
    D = sub["D_llm"]
    V = np.empty((N, 4, D), dtype=np.float32)
    y = np.empty(N, dtype=np.int64)
    cids = np.empty(N, dtype=np.int64)

    for i, tr in enumerate(trials):
        raw4 = tr["d_vecs"] if use_destroyed else tr["vecs"]
        emb4, _ = rotate_trial_v3(raw4, sub, rng, subspace_kind=subspace_kind, with_mean=with_mean, scale_mult=scale_mult)
        V[i] = emb4.astype(np.float32)
        y[i] = tr["odd_pos"]
        cids[i] = tr["class_id"]

    lg = inj.score_injected_batch(ids, slot_pos, V, list(opt_keys))
    h_raw = tie_aware_hits(lg, y)
    h_cal = tie_aware_hits(lg - nosig[None, :], y)
    return {
        "raw": class_level_summary(h_raw, cids),
        "cal": class_level_summary(h_cal, cids),
        "hits_raw": h_raw,
        "hits_cal": h_cal,
    }, lg


def compute_cosine_gap_curves(models_run):
    """Task 4: Chance of choosing Y against cosine gap cos(X, Y) - cos(X, Z) per model,
    directly from saved per_trial_abx_<model>_fsd50k.csv (L3_same_class, word_with_mean vs destroyed).
    Reports order-paired (zero-bias primary), single-order raw, and single-order no_signal-calibrated curves.
    """
    edges = np.array([-1.0, -0.40, -0.25, -0.15, -0.07, 0.0, 0.07, 0.15, 0.25, 0.40, 1.0])
    curve_out = {"edges": edges.tolist(), "models": {}}

    fig, (ax_p, ax_r) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=160, sharey=True)
    colors = {
        "qwen25_7b": "#1f77b4",
        "llama31_8b": "#d62728",
        "mistral_7b": "#2ca02c",
        "gemma2_9b": "#9467bd",
    }
    labels = {
        "qwen25_7b": "Qwen2.5-7B",
        "llama31_8b": "Llama-3.1-8B",
        "mistral_7b": "Mistral-7B-v0.3",
        "gemma2_9b": "Gemma-2-9B",
    }

    for mk in models_run:
        csv_p = V3_DIR / f"per_trial_abx_{mk}_fsd50k.csv"
        if not csv_p.exists():
            continue
        for arm_tag in ["word_with_mean", "destroyed"]:
            gaps, chose_y_paired, chose_y_raw, chose_y_cal, prob_y_paired = [], [], [], [], []
            with csv_p.open() as f:
                for row in csv.DictReader(f):
                    if row["level"] != "L3_same_class" or row["arm"] != arm_tag:
                        continue
                    cA = float(row["cos_x_candA"])
                    cB = float(row["cos_x_candB"])
                    l1_o1, l2_o1 = float(row["l1_o1"]), float(row["l2_o1"])
                    l1_o2, l2_o2 = float(row["l1_o2"]), float(row["l2_o2"])
                    ns1, ns2 = float(row["nosig_1"]), float(row["nosig_2"])
                    # Order-paired zero-bias margin for candA over candB
                    mA = 0.5 * ((l1_o1 - l2_o1) + (l2_o2 - l1_o2))
                    # Decision 1: Y=candA, Z=candB -> gap = cA - cB, paired margin = +mA
                    d1_raw = l1_o1 - l2_o1
                    d1_cal = (l1_o1 - ns1) - (l2_o1 - ns2)
                    gaps.append(cA - cB)
                    chose_y_paired.append(1.0 if mA > 0 else (0.5 if mA == 0 else 0.0))
                    prob_y_paired.append(1.0 / (1.0 + np.exp(-np.clip(mA, -30, 30))))
                    chose_y_raw.append(1.0 if d1_raw > 0 else (0.5 if d1_raw == 0 else 0.0))
                    chose_y_cal.append(1.0 if d1_cal > 0 else (0.5 if d1_cal == 0 else 0.0))
                    # Decision 2: Y=candB, Z=candA -> gap = cB - cA, paired margin = -mA
                    d2_raw = l1_o2 - l2_o2
                    d2_cal = (l1_o2 - ns1) - (l2_o2 - ns2)
                    gaps.append(cB - cA)
                    chose_y_paired.append(1.0 if -mA > 0 else (0.5 if mA == 0 else 0.0))
                    prob_y_paired.append(1.0 / (1.0 + np.exp(-np.clip(-mA, -30, 30))))
                    chose_y_raw.append(1.0 if d2_raw > 0 else (0.5 if d2_raw == 0 else 0.0))
                    chose_y_cal.append(1.0 if d2_cal > 0 else (0.5 if d2_cal == 0 else 0.0))

            gaps = np.array(gaps)
            chose_y_paired = np.array(chose_y_paired)
            chose_y_raw = np.array(chose_y_raw)
            chose_y_cal = np.array(chose_y_cal)
            prob_y_paired = np.array(prob_y_paired)

            bins_data = []
            xs, ys_p, lo_p, hi_p, ys_r = [], [], [], [], []
            for bi in range(len(edges) - 1):
                lo, hi = edges[bi], edges[bi + 1]
                mask = (gaps >= lo) & (gaps < hi if bi < len(edges) - 2 else gaps <= hi)
                n_b = int(mask.sum())
                if n_b == 0:
                    continue
                m_p, _, ci_p = bootstrap_ci(chose_y_paired[mask], n_boot=2000, seed=SEED + bi)
                m_c, _, ci_c = bootstrap_ci(chose_y_cal[mask], n_boot=2000, seed=SEED + 100 + bi)
                m_r = float(chose_y_raw[mask].mean())
                m_sp = float(prob_y_paired[mask].mean())
                x_mid = float(gaps[mask].mean())
                bins_data.append({
                    "bin": [float(lo), float(hi)],
                    "mean_gap": x_mid,
                    "n_decisions": n_b,
                    "p_choose_Y_paired": m_p,
                    "ci95_paired": ci_p,
                    "mean_sigmoid_Y_paired": m_sp,
                    "p_choose_Y_raw": m_r,
                    "p_choose_Y_cal": m_c,
                    "ci95_cal": ci_c,
                })
                xs.append(x_mid)
                ys_p.append(m_p)
                lo_p.append(ci_p[0])
                hi_p.append(ci_p[1])
                ys_r.append(m_r)

            rho_p, pval_p = spearmanr(gaps, chose_y_paired)
            rho_r, pval_r = spearmanr(gaps, chose_y_raw)
            rho_c, pval_c = spearmanr(gaps, chose_y_cal)
            if mk not in curve_out["models"]:
                curve_out["models"][mk] = {}
            curve_out["models"][mk][arm_tag] = {
                "n_decisions": int(len(gaps)),
                "spearman_rho_paired": float(rho_p),
                "spearman_p_paired": float(pval_p),
                "spearman_rho_raw": float(rho_r),
                "spearman_p_raw": float(pval_r),
                "spearman_rho_cal": float(rho_c),
                "spearman_p_cal": float(pval_c),
                "bins": bins_data,
            }
            if arm_tag == "word_with_mean":
                ax_p.plot(xs, ys_p, marker="o", linewidth=2.1, color=colors[mk], label=f"{labels[mk]} (rho={rho_p:.2f})")
                ax_p.fill_between(xs, lo_p, hi_p, color=colors[mk], alpha=0.14)
                ax_r.plot(xs, ys_r, marker="o", linewidth=2.0, color=colors[mk], label=f"{labels[mk]} (rho={rho_r:.2f})")
            elif mk == models_run[0]:
                ax_p.plot(xs, ys_p, linestyle="--", linewidth=1.3, color="#666666", label=f"Destroyed ({labels[mk]})")
                ax_r.plot(xs, ys_r, linestyle="--", linewidth=1.3, color="#666666", label=f"Destroyed ({labels[mk]})")

    for ax, ttl in [
        (ax_p, "Order-Paired (Zero Option/Slot Bias — Primary)"),
        (ax_r, "Single-Order Raw (Shows Raw Slot/Option Offset)"),
    ]:
        ax.step([-0.65, 0.0, 0.65], [0.0, 1.0, 1.0], where="post", color="#111111", linestyle=":", linewidth=1.6, label="CPU cosine (step at 0)")
        ax.axhline(0.5, color="#aaaaaa", linestyle="-.", linewidth=0.9)
        ax.axvline(0.0, color="#aaaaaa", linestyle="-.", linewidth=0.9)
        ax.set_xlim(-0.65, 0.65)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Cosine gap: cos(X, Y) - cos(X, Z)", fontsize=10.5)
        ax.set_title(ttl, fontsize=11)
        ax.legend(loc="upper left", fontsize=8.3, frameon=True)
        ax.grid(True, alpha=0.25)
    ax_p.set_ylabel("P(LLM chooses Y)", fontsize=11)
    fig.suptitle("FSD50K Dev (L3 Different Clips, n=100 classes): Choice Curve vs Cosine Gap", fontsize=12)
    fig.tight_layout()
    fig.savefig(V3_DIR / "fig_v3_cosine_gap_curve.png")
    plt.close(fig)

    (V3_DIR / "task4_cosine_gap_curve.json").write_text(json.dumps(curve_out, indent=2))
    print("Saved updated Task 4 curve JSON & fig_v3_cosine_gap_curve.png", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODEL_ORDER)
    ap.add_argument("--curve-only", action="store_true")
    args = ap.parse_args()

    if args.curve_only:
        compute_cosine_gap_curves(args.models)
        return

    dev_cfg = json.loads((V3_DIR / "v3_dev_chosen.json").read_text())
    X, y, raw_labels, prompt_names, parents = load_fsd50k_dev()
    abx_trials_by_lv = build_fsd50k_abx_trials(X, y, prompt_names, parents)
    odd4_trials_by_lv = build_fsd50k_odd4_trials(X, y, prompt_names, parents)

    # CPU baselines once
    cpu_abx = {lv: cpu_abx_metrics(trs)[0] for lv, trs in abx_trials_by_lv.items()}
    cpu_odd4 = {lv: cpu_odd4_metrics(trs)[0] for lv, trs in odd4_trials_by_lv.items()}
    print("CPU ABX:", {lv: round(v["mean"] * 100, 2) for lv, v in cpu_abx.items()}, flush=True)
    print("CPU ODD4:", {lv: round(v["mean"] * 100, 2) for lv, v in cpu_odd4.items()}, flush=True)

    for mk in args.models:
        t0 = time.time()
        mcfg = dev_cfg["models"][mk]
        abx_tpl = ABX_TEMPLATES[mcfg["chosen_abx_template"]]
        odd4_tpl = ODD4_TEMPLATES[mcfg["chosen_odd4_template"]]
        scale_mult = float(mcfg["chosen_scale_mult"])
        print(f"\n================ [{mk}] FSD50K Dev (Tasks 2 & 3) scale={scale_mult} ================", flush=True)

        model, tok, spec = load_llm_v3(mk)
        try:
            inj = V3Injector(model, tok, placeholder=spec["placeholder"], batch_size=spec["batch_size"])
            ids_abx, pos_abx = inj.build_template_ids_and_slots(abx_tpl, 3)
            ids_odd, pos_odd = inj.build_template_ids_and_slots(odd4_tpl, 4)

            E_np = model.model.embed_tokens.weight.detach().float().cpu().numpy()
            sub = build_subspaces_v3(E_np, d_in=768, seed=SEED)

            abx_opts = abx_tpl["options"]
            odd_opts = odd4_tpl["options"]
            nosig_abx = inj.score_injected_batch(ids_abx, pos_abx, None, abx_opts)[0]
            nosig_odd = inj.score_injected_batch(ids_odd, pos_odd, None, odd_opts)[0]
            print(f"  nosig_abx={nosig_abx.round(3).tolist()} | nosig_odd={nosig_odd.round(3).tolist()}", flush=True)

            abx_rows = []
            odd_rows = []
            res = {
                "model": mk,
                "repo": spec["repo"],
                "chosen_abx_template": mcfg["chosen_abx_template"],
                "chosen_odd4_template": mcfg["chosen_odd4_template"],
                "chosen_scale_mult": scale_mult,
                "nosig_abx_logits": nosig_abx.tolist(),
                "nosig_odd4_logits": nosig_odd.tolist(),
                "cpu_abx": {lv: {k: v for k, v in d.items() if k != "per_class"} for lv, d in cpu_abx.items()},
                "cpu_odd4": {lv: {k: v for k, v in d.items() if k != "per_class"} for lv, d in cpu_odd4.items()},
                "abx": {},
                "odd4": {},
                "subspace_3x2_abx": {},
                "subspace_3x2_odd4": {},
            }

            # --- TASK 2 + TASK 3: ABX ---
            for li, lv in enumerate(["L1_identical", "L2_noisy", "L3_same_class", "L4_same_parent"]):
                trs = abx_trials_by_lv[lv]
                res["abx"][lv] = {}
                cids = np.array([t["class_id"] for t in trs])
                y1 = np.array([t["true_slot_o1"] for t in trs])

                # 1. Primary word_with_mean
                m_w, lg1, lg2 = run_abx_arm(inj, ids_abx, pos_abx, sub, trs, scale_mult, nosig_abx, "word_with_mean", "word", True, False, 10000 + li * 100 + 1, opt_keys=abx_opts)
                res["abx"][lv]["word_with_mean"] = {k: {kk: vv for kk, vv in m_w[k].items() if kk != "per_class"} for k in ["paired", "single_raw", "single_cal"]}
                for i, tr in enumerate(trs):
                    abx_rows.append([mk, lv, "word_with_mean", tr["trial_idx"], tr["class_id"], tr["true_slot_o1"],
                                     f"{tr['cos_x_candA']:.6f}", f"{tr['cos_x_candB']:.6f}",
                                     f"{lg1[i,0]:.6f}", f"{lg1[i,1]:.6f}", f"{lg2[i,0]:.6f}", f"{lg2[i,1]:.6f}",
                                     f"{nosig_abx[0]:.6f}", f"{nosig_abx[1]:.6f}",
                                     f"{m_w['hits_paired'][i]:.4f}", f"{m_w['hits_single_raw'][i]:.4f}", f"{m_w['hits_single_cal'][i]:.4f}"])

                # 2. Destroyed class structure
                m_d, lg1_d, lg2_d = run_abx_arm(inj, ids_abx, pos_abx, sub, trs, scale_mult, nosig_abx, "destroyed", "word", True, True, 10000 + li * 100 + 2, opt_keys=abx_opts)
                res["abx"][lv]["destroyed"] = {k: {kk: vv for kk, vv in m_d[k].items() if kk != "per_class"} for k in ["paired", "single_raw", "single_cal"]}
                for i, tr in enumerate(trs):
                    abx_rows.append([mk, lv, "destroyed", tr["trial_idx"], tr["class_id"], tr["true_slot_o1"],
                                     f"{tr['cos_x_candA']:.6f}", f"{tr['cos_x_candB']:.6f}",
                                     f"{lg1_d[i,0]:.6f}", f"{lg1_d[i,1]:.6f}", f"{lg2_d[i,0]:.6f}", f"{lg2_d[i,1]:.6f}",
                                     f"{nosig_abx[0]:.6f}", f"{nosig_abx[1]:.6f}",
                                     f"{m_d['hits_paired'][i]:.4f}", f"{m_d['hits_single_raw'][i]:.4f}", f"{m_d['hits_single_cal'][i]:.4f}"])

                # Paired stat word_with_mean vs destroyed
                res["abx"][lv]["word_vs_destroyed_paired"] = paired_stat(m_w["paired"]["per_class"], m_d["paired"]["per_class"])

                # 3. No-signal arm
                lg1_ns = np.tile(nosig_abx, (len(trs), 1))
                m_ns = score_abx_both_orders_metrics(lg1_ns[:, 0], lg1_ns[:, 1], lg1_ns[:, 0], lg1_ns[:, 1], y1, cids, nosig_abx)
                res["abx"][lv]["no_signal"] = {k: {kk: vv for kk, vv in m_ns[k].items() if kk != "per_class"} for k in ["paired", "single_raw", "single_cal"]}

                # 4. Real-words ceiling (on L3_same_class and L4_same_parent; L1/L2 have identical class names so L3 covers identical-word!)
                if lv in ["L3_same_class", "L4_same_parent"]:
                    p_o1 = [inj.render_prompt(abx_tpl, [f" {t['w_x']}", f" {t['wA']}", f" {t['wB']}"]) for t in trs]
                    p_o2 = [inj.render_prompt(abx_tpl, [f" {t['w_x']}", f" {t['wB']}", f" {t['wA']}"]) for t in trs]
                    lg1_rw = inj.score_text_prompts(p_o1, abx_opts)
                    lg2_rw = inj.score_text_prompts(p_o2, abx_opts)
                    m_rw = score_abx_both_orders_metrics(lg1_rw[:, 0], lg1_rw[:, 1], lg2_rw[:, 0], lg2_rw[:, 1], y1, cids, nosig_abx)
                    res["abx"][lv]["real_words"] = {k: {kk: vv for kk, vv in m_rw[k].items() if kk != "per_class"} for k in ["paired", "single_raw", "single_cal"]}
                    for i, tr in enumerate(trs):
                        abx_rows.append([mk, lv, "real_words", tr["trial_idx"], tr["class_id"], tr["true_slot_o1"],
                                         f"{tr['cos_x_candA']:.6f}", f"{tr['cos_x_candB']:.6f}",
                                         f"{lg1_rw[i,0]:.6f}", f"{lg1_rw[i,1]:.6f}", f"{lg2_rw[i,0]:.6f}", f"{lg2_rw[i,1]:.6f}",
                                         f"{nosig_abx[0]:.6f}", f"{nosig_abx[1]:.6f}",
                                         f"{m_rw['hits_paired'][i]:.4f}", f"{m_rw['hits_single_raw'][i]:.4f}", f"{m_rw['hits_single_cal'][i]:.4f}"])

                print(
                    f"  [ABX {lv}] word={m_w['paired']['mean']*100:.2f}% "
                    f"[{m_w['paired']['ci95'][0]*100:.1f},{m_w['paired']['ci95'][1]*100:.1f}] "
                    f"vs dest={m_d['paired']['mean']*100:.2f}% (diff={res['abx'][lv]['word_vs_destroyed_paired']['diff']*100:+.2f}pp) "
                    f"| CPU={cpu_abx[lv]['mean']*100:.2f}%",
                    flush=True,
                )

                # Task 3: Remaining 5 cells of 3 x 2 Subspace x Mean on L1_identical and L3_same_class
                if lv in ["L1_identical", "L3_same_class"]:
                    res["subspace_3x2_abx"][lv] = {"word_with_mean": res["abx"][lv]["word_with_mean"]}
                    for ci_cell, (cell_name, sk, wm) in enumerate(SUBSPACE_CELLS[1:], start=1):
                        m_c, lg1_c, lg2_c = run_abx_arm(inj, ids_abx, pos_abx, sub, trs, scale_mult, nosig_abx, cell_name, sk, wm, False, 20000 + li * 100 + ci_cell, opt_keys=abx_opts)
                        res["subspace_3x2_abx"][lv][cell_name] = {k: {kk: vv for kk, vv in m_c[k].items() if kk != "per_class"} for k in ["paired", "single_raw", "single_cal"]}
                        for i, tr in enumerate(trs):
                            abx_rows.append([mk, lv, cell_name, tr["trial_idx"], tr["class_id"], tr["true_slot_o1"],
                                             f"{tr['cos_x_candA']:.6f}", f"{tr['cos_x_candB']:.6f}",
                                             f"{lg1_c[i,0]:.6f}", f"{lg1_c[i,1]:.6f}", f"{lg2_c[i,0]:.6f}", f"{lg2_c[i,1]:.6f}",
                                             f"{nosig_abx[0]:.6f}", f"{nosig_abx[1]:.6f}",
                                             f"{m_c['hits_paired'][i]:.4f}", f"{m_c['hits_single_raw'][i]:.4f}", f"{m_c['hits_single_cal'][i]:.4f}"])
                    print(
                        f"    [3x2 ABX {lv}] " + " | ".join(
                            f"{cn}={res['subspace_3x2_abx'][lv][cn]['paired']['mean']*100:.1f}%"
                            for cn, _, _ in SUBSPACE_CELLS
                        ),
                        flush=True,
                    )

            # --- TASK 2 + TASK 3: ODD-ONE-OUT OF 4 ---
            for li, lv in enumerate(["L1_identical", "L2_noisy", "L3_same_class"]):
                trs = odd4_trials_by_lv[lv]
                res["odd4"][lv] = {}
                cids = np.array([t["class_id"] for t in trs])
                y_o = np.array([t["odd_pos"] for t in trs])

                m_w, lg_w = run_odd4_arm(inj, ids_odd, pos_odd, sub, trs, scale_mult, nosig_odd, "word", True, False, 30000 + li * 100 + 1, opt_keys=odd_opts)
                res["odd4"][lv]["word_with_mean"] = {k: {kk: vv for kk, vv in m_w[k].items() if kk != "per_class"} for k in ["raw", "cal"]}
                for i, tr in enumerate(trs):
                    odd_rows.append([mk, lv, "word_with_mean", tr["trial_idx"], tr["class_id"], tr["odd_pos"],
                                     f"{lg_w[i,0]:.6f}", f"{lg_w[i,1]:.6f}", f"{lg_w[i,2]:.6f}", f"{lg_w[i,3]:.6f}",
                                     f"{nosig_odd[0]:.6f}", f"{nosig_odd[1]:.6f}", f"{nosig_odd[2]:.6f}", f"{nosig_odd[3]:.6f}",
                                     f"{m_w['hits_raw'][i]:.4f}", f"{m_w['hits_cal'][i]:.4f}"])

                m_d, lg_d = run_odd4_arm(inj, ids_odd, pos_odd, sub, trs, scale_mult, nosig_odd, "word", True, True, 30000 + li * 100 + 2, opt_keys=odd_opts)
                res["odd4"][lv]["destroyed"] = {k: {kk: vv for kk, vv in m_d[k].items() if kk != "per_class"} for k in ["raw", "cal"]}
                for i, tr in enumerate(trs):
                    odd_rows.append([mk, lv, "destroyed", tr["trial_idx"], tr["class_id"], tr["odd_pos"],
                                     f"{lg_d[i,0]:.6f}", f"{lg_d[i,1]:.6f}", f"{lg_d[i,2]:.6f}", f"{lg_d[i,3]:.6f}",
                                     f"{nosig_odd[0]:.6f}", f"{nosig_odd[1]:.6f}", f"{nosig_odd[2]:.6f}", f"{nosig_odd[3]:.6f}",
                                     f"{m_d['hits_raw'][i]:.4f}", f"{m_d['hits_cal'][i]:.4f}"])

                res["odd4"][lv]["word_vs_destroyed_cal"] = paired_stat(m_w["cal"]["per_class"], m_d["cal"]["per_class"])

                # No-signal
                lg_ns = np.tile(nosig_odd, (len(trs), 1))
                res["odd4"][lv]["no_signal"] = {
                    "raw": {k: v for k, v in class_level_summary(tie_aware_hits(lg_ns, y_o), cids).items() if k != "per_class"},
                    "cal": {k: v for k, v in class_level_summary(tie_aware_hits(lg_ns - nosig_odd[None, :], y_o), cids).items() if k != "per_class"},
                }

                # Real words (on L3_same_class)
                if lv == "L3_same_class":
                    prompts_rw = [inj.render_prompt(odd4_tpl, [f" {w}" for w in tr["words"]]) for tr in trs]
                    lg_rw = inj.score_text_prompts(prompts_rw, odd_opts)
                    h_r, h_c = tie_aware_hits(lg_rw, y_o), tie_aware_hits(lg_rw - nosig_odd[None, :], y_o)
                    res["odd4"][lv]["real_words"] = {
                        "raw": {k: v for k, v in class_level_summary(h_r, cids).items() if k != "per_class"},
                        "cal": {k: v for k, v in class_level_summary(h_c, cids).items() if k != "per_class"},
                    }
                    for i, tr in enumerate(trs):
                        odd_rows.append([mk, lv, "real_words", tr["trial_idx"], tr["class_id"], tr["odd_pos"],
                                         f"{lg_rw[i,0]:.6f}", f"{lg_rw[i,1]:.6f}", f"{lg_rw[i,2]:.6f}", f"{lg_rw[i,3]:.6f}",
                                         f"{nosig_odd[0]:.6f}", f"{nosig_odd[1]:.6f}", f"{nosig_odd[2]:.6f}", f"{nosig_odd[3]:.6f}",
                                         f"{h_r[i]:.4f}", f"{h_c[i]:.4f}"])

                print(
                    f"  [ODD4 {lv}] word_cal={m_w['cal']['mean']*100:.2f}% "
                    f"[{m_w['cal']['ci95'][0]*100:.1f},{m_w['cal']['ci95'][1]*100:.1f}] "
                    f"vs dest={m_d['cal']['mean']*100:.2f}% | CPU={cpu_odd4[lv]['mean']*100:.2f}%",
                    flush=True,
                )

                # Task 3: 3x2 subspace control on Odd4 (L1_identical and L3_same_class)
                if lv in ["L1_identical", "L3_same_class"]:
                    res["subspace_3x2_odd4"][lv] = {"word_with_mean": res["odd4"][lv]["word_with_mean"]}
                    for ci_cell, (cell_name, sk, wm) in enumerate(SUBSPACE_CELLS[1:], start=1):
                        m_c, lg_c = run_odd4_arm(inj, ids_odd, pos_odd, sub, trs, scale_mult, nosig_odd, sk, wm, False, 40000 + li * 100 + ci_cell, opt_keys=odd_opts)
                        res["subspace_3x2_odd4"][lv][cell_name] = {k: {kk: vv for kk, vv in m_c[k].items() if kk != "per_class"} for k in ["raw", "cal"]}
                        for i, tr in enumerate(trs):
                            odd_rows.append([mk, lv, cell_name, tr["trial_idx"], tr["class_id"], tr["odd_pos"],
                                             f"{lg_c[i,0]:.6f}", f"{lg_c[i,1]:.6f}", f"{lg_c[i,2]:.6f}", f"{lg_c[i,3]:.6f}",
                                             f"{nosig_odd[0]:.6f}", f"{nosig_odd[1]:.6f}", f"{nosig_odd[2]:.6f}", f"{nosig_odd[3]:.6f}",
                                             f"{m_c['hits_raw'][i]:.4f}", f"{m_c['hits_cal'][i]:.4f}"])
                    print(
                        f"    [3x2 ODD4 {lv}] " + " | ".join(
                            f"{cn}={res['subspace_3x2_odd4'][lv][cn]['cal']['mean']*100:.1f}%"
                            for cn, _, _ in SUBSPACE_CELLS
                        ),
                        flush=True,
                    )

            # Save CSVs & JSON for this model
            with (V3_DIR / f"per_trial_abx_{mk}_fsd50k.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["model", "level", "arm", "trial_idx", "class_id", "true_slot_o1",
                            "cos_x_candA", "cos_x_candB", "l1_o1", "l2_o1", "l1_o2", "l2_o2",
                            "nosig_1", "nosig_2", "hit_paired", "hit_single_raw", "hit_single_cal"])
                w.writerows(abx_rows)
            with (V3_DIR / f"per_trial_odd4_{mk}_fsd50k.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["model", "level", "arm", "trial_idx", "class_id", "odd_pos",
                            "l1", "l2", "l3", "l4", "nosig_1", "nosig_2", "nosig_3", "nosig_4",
                            "hit_raw", "hit_cal"])
                w.writerows(odd_rows)

            res["elapsed_sec"] = round(time.time() - t0, 1)
            (V3_DIR / f"task2_3_{mk}_fsd50k.json").write_text(json.dumps(res, indent=2))
            print(f"  DONE [{mk}] in {res['elapsed_sec']}s", flush=True)
        finally:
            unload_llm_v3(model, tok, mk, delete_temp_cache=True)

    # Task 4: Cosine gap curve across all available models
    compute_cosine_gap_curves(MODEL_ORDER)


if __name__ == "__main__":
    main()
