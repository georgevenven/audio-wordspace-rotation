"""Run Tests 1, 2, 3, 4, and 5 for beans_bridge/first_contact_v4/ on a single specified model (--model).
MUST ONLY BE RUN AFTER PROTOCOL.md IS PUSHED!
  - Test 1 (PRIMARY): Same vectors & SAME trial rotations Q across 3 questions:
      "Is X more like Y or Z?", "Is X less like Y or Z?", "Which letter comes first, Y or Z?"
      on FSD50K dev (n = 100 classes, L3_same_class & L1_identical, both orders).
  - Test 2: All 10 paraphrases P01..P10 on FSD50K dev L3_same_class (same rotated vectors, all 10 reported).
  - Test 3: Harder relations on made-up vectors with exact known geometry:
      between (orth & geod), rank3 (6-way + top-1 + Kendall tau), analogy (orth & signed + B-proximity diag).
  - Test 4: SongMAE birdsong redo (n = 33 classes, 1536-D): wrong option from SAME BIRD (diff rec) and
      SAME BIRD + SAME RECORDING as query X! LLM and CPU cosine side by side.
  - Test 5: Scrambled control redo (FSD50K dev, 1,000 trials): save scrambled clips' OWN cosines and test
      whether LLM choices track own cosine gap while staying ~50% vs original destroyed labels.
Saves EVERY raw & calibrated logit per trial to CSVs.
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

V4_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(V4_DIR))

from v4_core import (
    ANALOGY_TEMPLATES,
    BASE,
    BETWEEN_TEMPLATES,
    RANK3_PERMS,
    RANK3_TEMPLATES,
    SEED,
    TEST1_QUESTIONS,
    TEST2_PARAPHRASES,
    V4Injector,
    bootstrap_ci,
    build_abx_question_template,
    build_subspaces_v4,
    class_level_summary,
    generate_analogy_trials,
    generate_between_trials,
    generate_rank3_trials,
    l2_norm,
    load_llm_v4,
    paired_stat,
    rank3_kendall_tau,
    rotate_trial_v4,
    score_abx_both_orders_metrics,
    tie_aware_hits,
    unload_llm_v4,
)


def load_fsd50k_dev():
    npz = np.load(BASE / "beans_bridge" / "fix_dec23" / "fsd50k_dev_dasheng_feats.npz", allow_pickle=True)
    X = l2_norm(npz["dasheng"])
    y = npz["class_id"].astype(np.int64)
    raw_labels = [str(s) for s in npz["raw_labels"]]
    prompt_names = [str(s) for s in npz["prompt_names"]]
    grp_json = json.loads((BASE / "beans_bridge" / "fix_dec23" / "fsd50k_dev_groups_locked.json").read_text())
    l2p = {ci["raw_label"]: ci["immediate_parent"] for g in grp_json["groups"] for ci in g["classes"]}
    parents = [l2p[rl] for rl in raw_labels]
    return X, y, prompt_names, parents


def build_fsd50k_abx_and_scrambled(X, y, prompt_names, parents):
    """Build deterministic FSD50K dev ABX trials (100 classes x 10 trials/class = 1,000/level for L1 & L3)
    AND 1,000 scrambled trials (3 distinct random classes) WITH their own exact cosines saved!"""
    rng = np.random.default_rng(SEED + 1000)
    n_c = len(prompt_names)
    by_c = {c: np.flatnonzero(y == c) for c in range(n_c)}

    out = {}
    for lv in ["L1_identical", "L3_same_class"]:
        trials = []
        for c in range(n_c):
            non_sibs = [oc for oc in range(n_c) if parents[oc] != parents[c]]
            pool = rng.permutation(by_c[c])
            Lp = len(pool)
            for t in range(10):
                i_x = int(pool[(2 * t) % Lp])
                i_m = int(pool[(2 * t + 1) % Lp])
                assert i_x != i_m
                v_x = X[i_x]
                v_m = X[i_x].copy() if lv == "L1_identical" else X[i_m]
                fc = int(rng.choice(non_sibs))
                v_f = X[int(rng.choice(by_c[fc]))]
                slot_o1 = t % 2
                candA, candB = (v_m, v_f) if slot_o1 == 0 else (v_f, v_m)
                trials.append({
                    "trial_idx": len(trials),
                    "class_id": c,
                    "true_slot_o1": int(slot_o1),
                    "v_x": v_x,
                    "candA": candA,
                    "candB": candB,
                    "cos_x_candA": float(np.dot(v_x, candA)),
                    "cos_x_candB": float(np.dot(v_x, candB)),
                })
        out[lv] = trials

    # Test 5: Scrambled trials with OWN cosines saved!
    scram = []
    for c in range(n_c):
        for t in range(10):
            rc0, rc1, rc2 = rng.choice(n_c, size=3, replace=False)
            dx = X[int(rng.choice(by_c[int(rc0)]))]
            dA = X[int(rng.choice(by_c[int(rc1)]))]
            dB = X[int(rng.choice(by_c[int(rc2)]))]
            cA = float(np.dot(dx, dA))
            cB = float(np.dot(dx, dB))
            scram.append({
                "trial_idx": len(scram),
                "class_id": c,
                "orig_label_slot_o1": int(t % 2),
                "own_closer_slot_o1": 0 if cA >= cB else 1,
                "v_x": dx,
                "candA": dA,
                "candB": dB,
                "cos_dx_dA": cA,
                "cos_dx_dB": cB,
            })
    return out, scram


def build_songmae_birdsong_redo():
    """Test 4: SongMAE birdsong (1536-D) with wrong option from:
      1. same_bird_diff_rec: different syllable of SAME bird (different recording from query)
      2. same_bird_same_rec: different syllable of SAME bird AND SAME recording as query X!
      (Match is ALWAYS a different recording of the exact same (bird, syl) class!)
    """
    d = np.load(BASE / "beans_bridge" / "first_contact_v3" / "sender_songmae_birdsong.npz", allow_pickle=True)
    X = l2_norm(d["X"])
    y = d["y"].astype(np.int64)
    fids = d["file_id"].astype(np.int64)
    names = [str(s) for s in d["class_names"]]

    by_bird = defaultdict(list)
    for ci, nm in enumerate(names):
        by_bird[nm.split("_")[0]].append(ci)
    by_bf = defaultdict(lambda: defaultdict(list))
    for idx in range(len(y)):
        ci = int(y[idx])
        by_bf[names[ci].split("_")[0]][int(fids[idx])].append((idx, ci))

    eligible = [ci for ci, nm in enumerate(names) if len(by_bird[nm.split("_")[0]]) >= 2]
    rng = np.random.default_rng(SEED + 4000)

    out = {"same_bird_diff_rec": [], "same_bird_same_rec": [], "L1_identical": []}
    for new_cid, ci in enumerate(eligible):
        bird = names[ci].split("_")[0]
        same_bird_others = [oc for oc in by_bird[bird] if oc != ci]
        c_idxs = np.flatnonzero(y == ci)

        # Valid queries for same_rec (have both a diff-rec match AND a same-rec different-syllable foil!)
        valid_q = []
        for i in c_idxs:
            fi = int(fids[i])
            diff_matches = [int(j) for j in c_idxs if int(fids[j]) != fi]
            same_rec_foils = [int(idx) for (idx, cj) in by_bf[bird][fi] if cj != ci]
            diff_rec_foils = [int(idx) for f2, lst in by_bf[bird].items() if f2 != fi for (idx, cj) in lst if cj != ci]
            if diff_matches and same_rec_foils and diff_rec_foils:
                valid_q.append((int(i), diff_matches, same_rec_foils, diff_rec_foils))
        assert len(valid_q) >= 5, f"Class {names[ci]} had only {len(valid_q)} valid queries"
        rng.shuffle(valid_q)

        for t in range(10):
            i_x, d_matches, sr_foils, dr_foils = valid_q[t % len(valid_q)]
            i_m = d_matches[t % len(d_matches)]
            i_f_sr = sr_foils[t % len(sr_foils)]
            i_f_dr = dr_foils[t % len(dr_foils)]
            slot_o1 = t % 2

            # Destroyed control: 3 distinct random classes from same bird if >=3 else across birds
            rc_pool = same_bird_others + [ci]
            if len(rc_pool) >= 3:
                rc3 = rng.choice(rc_pool, size=3, replace=False)
            else:
                rc3 = rng.choice(eligible, size=3, replace=False)
            d_x = X[int(rng.choice(np.flatnonzero(y == int(rc3[0]))))]
            d_A = X[int(rng.choice(np.flatnonzero(y == int(rc3[1]))))]
            d_B = X[int(rng.choice(np.flatnonzero(y == int(rc3[2]))))]

            for cond, v_m, v_f in [
                ("L1_identical", X[i_x].copy(), X[i_f_sr]),
                ("same_bird_diff_rec", X[i_m], X[i_f_dr]),
                ("same_bird_same_rec", X[i_m], X[i_f_sr]),
            ]:
                candA, candB = (v_m, v_f) if slot_o1 == 0 else (v_f, v_m)
                out[cond].append({
                    "trial_idx": len(out[cond]),
                    "class_id": new_cid,
                    "orig_class": names[ci],
                    "bird": bird,
                    "true_slot_o1": int(slot_o1),
                    "v_x": X[i_x],
                    "candA": candA,
                    "candB": candB,
                    "cos_x_candA": float(np.dot(X[i_x], candA)),
                    "cos_x_candB": float(np.dot(X[i_x], candB)),
                    "d_x": d_x,
                    "d_A": d_A,
                    "d_B": d_B,
                })
    return out, len(eligible)


def spearman_cos_metrics(cos_A, cos_B, margin_A):
    """Compute both binary-choice and continuous-margin Spearman correlation with cosine gap across both orders."""
    gaps = np.concatenate([cos_A - cos_B, cos_B - cos_A])
    margins = np.concatenate([margin_A, -margin_A])
    chose_Y = np.where(margins > 0, 1.0, np.where(margins == 0, 0.5, 0.0))
    rho_bin, p_bin = spearmanr(gaps, chose_Y)
    rho_m, p_m = spearmanr(gaps, margins)
    return {
        "spearman_rho_choice": float(rho_bin),
        "spearman_p_choice": float(p_bin),
        "spearman_rho_margin": float(rho_m),
        "spearman_p_margin": float(p_m),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--keep-cache", action="store_true")
    args = ap.parse_args()

    mk = args.model
    t0 = time.time()
    wcfg = json.loads((V4_DIR / "v4_words_check.json").read_text())["models"][mk]
    scale_mult = float(wcfg["locked_scale_mult"])
    # Lock neutral xyz_12 header for ALL 4 models (direct_12's "Compare X to..." primed irrelevant on words!)
    abx_fam = "xyz_12"
    bet_tpl = BETWEEN_TEMPLATES[wcfg["chosen_between_tpl"]]
    rk_tpl = RANK3_TEMPLATES[wcfg["chosen_rank3_tpl"]]
    an_tpl = ANALOGY_TEMPLATES[wcfg["chosen_analogy_tpl"]]

    X_fsd, y_fsd, prompt_names, parents = load_fsd50k_dev()
    fsd_abx, fsd_scram = build_fsd50k_abx_and_scrambled(X_fsd, y_fsd, prompt_names, parents)
    bird_trials, n_bird_classes = build_songmae_birdsong_redo()

    # Synthetic made-up vector datasets for Test 3
    t3_bet_orth = generate_between_trials(n_trials=210, d=768, endpoint_cos=0.0, seed=SEED + 3100)
    t3_bet_geod = generate_between_trials(n_trials=210, d=768, endpoint_cos=0.3, seed=SEED + 3150)
    t3_rank3 = generate_rank3_trials(n_trials=216, d=768, target_cos=(0.90, 0.55, 0.15), seed=SEED + 3200)
    t3_an_orth = generate_analogy_trials(n_trials=200, d=768, mode="orth", seed=SEED + 3300)
    t3_an_signed = generate_analogy_trials(n_trials=200, d=768, mode="signed", seed=SEED + 3350)

    print(f"\n================ [v4 Tests 1-5: {mk}] fam={abx_fam}, scale={scale_mult} ================", flush=True)
    model, tok, spec = load_llm_v4(mk)
    try:
        inj = V4Injector(model, tok, placeholder=spec["placeholder"], batch_size=spec["batch_size"])
        E_np = model.model.embed_tokens.weight.detach().float().cpu().numpy()
        sub768 = build_subspaces_v4(E_np, d_in=768, seed=SEED)
        sub1536 = build_subspaces_v4(E_np, d_in=1536, seed=SEED)
        D = sub768["D_llm"]

        res = {
            "model": mk,
            "repo": spec["repo"],
            "locked_scale_mult": scale_mult,
            "chosen_abx_family": abx_fam,
            "chosen_between_tpl": wcfg["chosen_between_tpl"],
            "chosen_rank3_tpl": wcfg["chosen_rank3_tpl"],
            "chosen_analogy_tpl": wcfg["chosen_analogy_tpl"],
            "test1_same_vectors_diff_question": {},
            "test2_paraphrases": {},
            "test3_harder_relations": {},
            "test4_birdsong_redo": {},
            "test5_scrambled_own_cosines": {},
        }

        # Log words-only check for all 4 Test 1 questions under locked neutral xyz_12
        from step1_words_check_v4 import build_word_abx_50, eval_word_abx_question
        abx_w50 = build_word_abx_50()
        res["test1_words_only_xyz12"] = {
            qk: eval_word_abx_question(inj, build_abx_question_template(abx_fam, qtxt), abx_w50, flip_target=(qk in ("less_like", "less_similar")))
            for qk, qtxt in TEST1_QUESTIONS.items()
        }
        print("  Test 1 WORDS-ONLY (xyz_12):", {k: round(v["paired"] * 100, 1) for k, v in res["test1_words_only_xyz12"].items()},
              "irrel_Y:", round(res["test1_words_only_xyz12"]["irrelevant"]["chose_Y_raw"] * 100, 1), flush=True)

        # ===================================================================
        # TEST 1 (PRIMARY): SAME VECTORS & SAME ROTATIONS Q, 4 QUESTIONS!
        # ===================================================================
        print("\n--- Test 1: Same Vectors, Different Question (FSD50K dev, n=100) ---", flush=True)
        t1_rows = []
        precomp_fsd = {}  # Keep exact L3 rotated vectors for Test 2 as well!

        for li, lv in enumerate(["L3_same_class", "L1_identical"]):
            trs = fsd_abx[lv]
            N = len(trs)
            rng = np.random.default_rng(SEED + 11000 + li * 100)
            V_o1 = np.empty((N, 3, D), dtype=np.float32)
            V_o2 = np.empty((N, 3, D), dtype=np.float32)
            y1 = np.array([t["true_slot_o1"] for t in trs], dtype=np.int64)
            cids = np.array([t["class_id"] for t in trs], dtype=np.int64)
            cosA = np.array([t["cos_x_candA"] for t in trs], dtype=np.float64)
            cosB = np.array([t["cos_x_candB"] for t in trs], dtype=np.float64)
            for i, tr in enumerate(trs):
                emb3, _ = rotate_trial_v4(
                    np.stack([tr["v_x"], tr["candA"], tr["candB"]], axis=0),
                    sub768, rng, subspace_kind="word", with_mean=True, scale_mult=scale_mult
                )
                V_o1[i] = emb3.astype(np.float32)
                V_o2[i] = emb3[[0, 2, 1]].astype(np.float32)
            precomp_fsd[lv] = (trs, V_o1, V_o2, y1, cids, cosA, cosB)

            lv_out = {}
            margins_store = {}
            closer_hits_store = {}
            for qk, qtxt in TEST1_QUESTIONS.items():
                tpl = build_abx_question_template(abx_fam, qtxt)
                ids, pos = inj.build_template_ids_and_slots(tpl, 3)
                ns = inj.score_injected_batch(ids, pos, None, tpl["options"])[0]
                lg1 = inj.score_injected_batch(ids, pos, V_o1, tpl["options"])
                lg2 = inj.score_injected_batch(ids, pos, V_o2, tpl["options"])

                # Score relative to CLOSER clip (y1) AND for less_like relative to FARTHER clip (1 - y1)!
                m_closer = score_abx_both_orders_metrics(lg1[:, 0], lg1[:, 1], lg2[:, 0], lg2[:, 1], y1, cids, ns, n_classes=100)
                m_farther = score_abx_both_orders_metrics(lg1[:, 0], lg1[:, 1], lg2[:, 0], lg2[:, 1], 1 - y1, cids, ns, n_classes=100)
                chose_Y_raw = float(0.5 * (np.mean(lg1[:, 0] > lg1[:, 1]) + np.mean(lg2[:, 0] > lg2[:, 1])))
                sp = spearman_cos_metrics(cosA, cosB, m_closer["margin_A"])

                margins_store[qk] = m_closer["margin_A"]
                closer_hits_store[qk] = m_closer["paired"]["per_class"]

                q_summary = {
                    "nosig_logits": ns.tolist(),
                    "closer_paired": {k: v for k, v in m_closer["paired"].items() if k != "per_class"},
                    "closer_single_raw": {k: v for k, v in m_closer["single_raw"].items() if k != "per_class"},
                    "closer_single_cal": {k: v for k, v in m_closer["single_cal"].items() if k != "per_class"},
                    "farther_paired": {k: v for k, v in m_farther["paired"].items() if k != "per_class"},
                    "chose_Y_raw": chose_Y_raw,
                    **sp,
                }
                lv_out[qk] = q_summary

                for i, tr in enumerate(trs):
                    t1_rows.append([
                        mk, lv, qk, tr["trial_idx"], tr["class_id"], tr["true_slot_o1"],
                        f"{tr['cos_x_candA']:.6f}", f"{tr['cos_x_candB']:.6f}",
                        f"{lg1[i,0]:.6f}", f"{lg1[i,1]:.6f}", f"{lg2[i,0]:.6f}", f"{lg2[i,1]:.6f}",
                        f"{ns[0]:.6f}", f"{ns[1]:.6f}",
                        f"{m_closer['hits_paired'][i]:.4f}", f"{m_farther['hits_paired'][i]:.4f}",
                    ])

            # Flip analysis: exact trial-by-trial flip rate between more_like and less_like / less_similar!
            m_more = margins_store["more_like"]
            for lkey in ["less_like", "less_similar"]:
                m_l = margins_store[lkey]
                flipped = ((m_more * m_l) < 0).astype(np.float64)
                lv_out[f"flip_rate_more_vs_{lkey}"] = {k: v for k, v in class_level_summary(flipped, cids, n_classes=100).items() if k != "per_class"}
                lv_out[f"more_minus_{lkey}_closer_paired"] = paired_stat(closer_hits_store["more_like"], closer_hits_store[lkey])
            lv_out["more_minus_irrel_closer_paired"] = paired_stat(closer_hits_store["more_like"], closer_hits_store["irrelevant"])
            res["test1_same_vectors_diff_question"][lv] = lv_out

            print(
                f"  [Test1 {lv}] more={lv_out['more_like']['closer_paired']['mean']*100:.2f}% (rho={lv_out['more_like']['spearman_rho_choice']:+.3f}) "
                f"| less_like(far)={lv_out['less_like']['farther_paired']['mean']*100:.2f}% (flip={lv_out['flip_rate_more_vs_less_like']['mean']*100:.1f}%, rho={lv_out['less_like']['spearman_rho_choice']:+.3f}) "
                f"| less_sim(far)={lv_out['less_similar']['farther_paired']['mean']*100:.2f}% (flip={lv_out['flip_rate_more_vs_less_similar']['mean']*100:.1f}%, rho={lv_out['less_similar']['spearman_rho_choice']:+.3f}) "
                f"| irrel(Y={lv_out['irrelevant']['chose_Y_raw']*100:.1f}%, closer={lv_out['irrelevant']['closer_paired']['mean']*100:.2f}%, rho={lv_out['irrelevant']['spearman_rho_choice']:+.3f})",
                flush=True,
            )

        with (V4_DIR / f"per_trial_test1_{mk}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "level", "question", "trial_idx", "class_id", "true_slot_o1",
                        "cos_x_candA", "cos_x_candB", "l1_o1", "l2_o1", "l1_o2", "l2_o2",
                        "nosig_1", "nosig_2", "hit_closer_paired", "hit_farther_paired"])
            w.writerows(t1_rows)

        # ===================================================================
        # TEST 2: 10 PARAPHRASES ON FSD50K DEV L3_same_class (ALL 10 REPORTED!)
        # ===================================================================
        print("\n--- Test 2: 10 Paraphrases (FSD50K dev L3_same_class, n=100) ---", flush=True)
        trs, V_o1, V_o2, y1, cids, cosA, cosB = precomp_fsd["L3_same_class"]
        t2_rows = []
        p_means = []
        for pid, qtxt in TEST2_PARAPHRASES:
            tpl = build_abx_question_template(abx_fam, qtxt)
            ids, pos = inj.build_template_ids_and_slots(tpl, 3)
            ns = inj.score_injected_batch(ids, pos, None, tpl["options"])[0]
            lg1 = inj.score_injected_batch(ids, pos, V_o1, tpl["options"])
            lg2 = inj.score_injected_batch(ids, pos, V_o2, tpl["options"])
            m = score_abx_both_orders_metrics(lg1[:, 0], lg1[:, 1], lg2[:, 0], lg2[:, 1], y1, cids, ns, n_classes=100)
            sp = spearman_cos_metrics(cosA, cosB, m["margin_A"])
            res["test2_paraphrases"][pid] = {
                "question": qtxt,
                "nosig_logits": ns.tolist(),
                "paired": {k: v for k, v in m["paired"].items() if k != "per_class"},
                "single_raw": {k: v for k, v in m["single_raw"].items() if k != "per_class"},
                "single_cal": {k: v for k, v in m["single_cal"].items() if k != "per_class"},
                **sp,
            }
            p_means.append(m["paired"]["mean"])
            for i, tr in enumerate(trs):
                t2_rows.append([
                    mk, pid, tr["trial_idx"], tr["class_id"], tr["true_slot_o1"],
                    f"{lg1[i,0]:.6f}", f"{lg1[i,1]:.6f}", f"{lg2[i,0]:.6f}", f"{lg2[i,1]:.6f}",
                    f"{ns[0]:.6f}", f"{ns[1]:.6f}",
                    f"{m['hits_paired'][i]:.4f}", f"{m['hits_single_raw'][i]:.4f}", f"{m['hits_single_cal'][i]:.4f}",
                ])
            print(
                f"  [{pid:20s}] paired={m['paired']['mean']*100:.2f}% [{m['paired']['ci95'][0]*100:.1f},{m['paired']['ci95'][1]*100:.1f}] "
                f"(raw={m['single_raw']['mean']*100:.1f}%, cal={m['single_cal']['mean']*100:.1f}%) rho={sp['spearman_rho_choice']:+.3f}",
                flush=True,
            )
        res["test2_summary"] = {
            "mean_across_10": float(np.mean(p_means)),
            "sd_across_10": float(np.std(p_means, ddof=1)),
            "min_across_10": float(np.min(p_means)),
            "max_across_10": float(np.max(p_means)),
            "n_ci_above_50": int(sum(res["test2_paraphrases"][pid]["paired"]["ci95"][0] > 0.5 for pid, _ in TEST2_PARAPHRASES)),
        }
        with (V4_DIR / f"per_trial_test2_paraphrases_{mk}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "paraphrase_id", "trial_idx", "class_id", "true_slot_o1",
                        "l1_o1", "l2_o1", "l1_o2", "l2_o2", "nosig_1", "nosig_2",
                        "hit_paired", "hit_single_raw", "hit_single_cal"])
            w.writerows(t2_rows)

        # ===================================================================
        # TEST 3: HARDER RELATIONS ON MADE-UP VECTORS WITH KNOWN GEOMETRY
        # ===================================================================
        print("\n--- Test 3: Harder Relations on Made-Up Vectors ---", flush=True)
        # 3a. Between (orth & geod)
        ids_b, pos_b = inj.build_template_ids_and_slots(bet_tpl, 3)
        ns_b = inj.score_injected_batch(ids_b, pos_b, None, bet_tpl["options"])[0]
        bet_rows = []
        res["test3_harder_relations"]["between"] = {}
        for btag, btrs, soff in [("between_orth_c0", t3_bet_orth, 31000), ("between_geod_c03", t3_bet_geod, 31500)]:
            res["test3_harder_relations"]["between"][btag] = {"cpu_exact": 1.0, "chance": 1.0 / 3.0}
            y_b = np.array([t["mid_pos"] for t in btrs], dtype=np.int64)
            per_t_store = {}
            for arm_lbl, use_dest in [("word_with_mean", False), ("destroyed", True)]:
                rng = np.random.default_rng(SEED + soff + (1 if use_dest else 0))
                V = np.empty((len(btrs), 3, D), dtype=np.float32)
                for i, tr in enumerate(btrs):
                    raw = tr["d_vecs"] if use_dest else tr["vecs"]
                    emb, _ = rotate_trial_v4(raw, sub768, rng, subspace_kind="word", with_mean=True, scale_mult=scale_mult)
                    V[i] = emb.astype(np.float32)
                lg = inj.score_injected_batch(ids_b, pos_b, V, bet_tpl["options"])
                h_r = tie_aware_hits(lg, y_b)
                h_c = tie_aware_hits(lg - ns_b[None, :], y_b)
                mr, ser, cir = bootstrap_ci(h_r, seed=SEED)
                mc, sec, cic = bootstrap_ci(h_c, seed=SEED)
                per_t_store[arm_lbl] = h_c
                res["test3_harder_relations"]["between"][btag][arm_lbl] = {
                    "raw": {"mean": mr, "se": ser, "ci95": cir, "n": len(btrs)},
                    "cal": {"mean": mc, "se": sec, "ci95": cic, "n": len(btrs)},
                }
                for i, tr in enumerate(btrs):
                    bet_rows.append([mk, btag, arm_lbl, tr["trial_idx"], tr["mid_pos"],
                                     f"{lg[i,0]:.6f}", f"{lg[i,1]:.6f}", f"{lg[i,2]:.6f}",
                                     f"{ns_b[0]:.6f}", f"{ns_b[1]:.6f}", f"{ns_b[2]:.6f}",
                                     f"{h_r[i]:.4f}", f"{h_c[i]:.4f}"])
            res["test3_harder_relations"]["between"][btag]["word_vs_destroyed_cal"] = paired_stat(per_t_store["word_with_mean"], per_t_store["destroyed"])
            print(
                f"  [{btag:18s}] cal={res['test3_harder_relations']['between'][btag]['word_with_mean']['cal']['mean']*100:.2f}% "
                f"(raw={res['test3_harder_relations']['between'][btag]['word_with_mean']['raw']['mean']*100:.2f}%) "
                f"vs dest={res['test3_harder_relations']['between'][btag]['destroyed']['cal']['mean']*100:.2f}% (chance=33.3%)",
                flush=True,
            )
        with (V4_DIR / f"per_trial_test3_between_{mk}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "variant", "arm", "trial_idx", "mid_pos",
                        "l1", "l2", "l3", "ns1", "ns2", "ns3", "hit_raw", "hit_cal"])
            w.writerows(bet_rows)

        # 3b. Rank 3 by closeness to X (6 permutations)
        ids_r, pos_r = inj.build_template_ids_and_slots(rk_tpl, 4)
        ns_r = inj.score_injected_batch(ids_r, pos_r, None, rk_tpl["options"])[0]
        rk_rows = []
        res["test3_harder_relations"]["rank3"] = {"cpu_exact": 1.0, "chance_exact": 1.0 / 6.0, "chance_top1": 1.0 / 3.0}
        y_r = np.array([t["true_perm_idx"] for t in t3_rank3], dtype=np.int64)
        rk_store = {}
        for arm_lbl, use_dest in [("word_with_mean", False), ("destroyed", True)]:
            rng = np.random.default_rng(SEED + 32000 + (1 if use_dest else 0))
            V = np.empty((len(t3_rank3), 4, D), dtype=np.float32)
            for i, tr in enumerate(t3_rank3):
                raw = tr["d_vecs"] if use_dest else tr["vecs"]
                emb, _ = rotate_trial_v4(raw, sub768, rng, subspace_kind="word", with_mean=True, scale_mult=scale_mult)
                V[i] = emb.astype(np.float32)
            lg = inj.score_injected_batch(ids_r, pos_r, V, rk_tpl["options"])
            lg_cal = lg - ns_r[None, :]
            h_r = tie_aware_hits(lg, y_r)
            h_c = tie_aware_hits(lg_cal, y_r)
            preds_c = np.argmax(lg_cal, axis=1)
            top1_c = np.array([1.0 if RANK3_PERMS[preds_c[i]][0] == RANK3_PERMS[y_r[i]][0] else 0.0 for i in range(len(y_r))])
            taus_c = np.array([rank3_kendall_tau(preds_c[i], y_r[i]) for i in range(len(y_r))])
            rk_store[arm_lbl] = h_c
            mr, ser, cir = bootstrap_ci(h_r, seed=SEED)
            mc, sec, cic = bootstrap_ci(h_c, seed=SEED)
            mt1, set1, cit1 = bootstrap_ci(top1_c, seed=SEED)
            mtau, setau, citau = bootstrap_ci(taus_c, seed=SEED)
            res["test3_harder_relations"]["rank3"][arm_lbl] = {
                "raw_exact6": {"mean": mr, "se": ser, "ci95": cir, "n": len(t3_rank3)},
                "cal_exact6": {"mean": mc, "se": sec, "ci95": cic, "n": len(t3_rank3)},
                "cal_top1": {"mean": mt1, "se": set1, "ci95": cit1, "n": len(t3_rank3)},
                "cal_kendall_tau": {"mean": mtau, "se": setau, "ci95": citau, "n": len(t3_rank3)},
            }
            for i, tr in enumerate(t3_rank3):
                rk_rows.append([mk, arm_lbl, tr["trial_idx"], tr["true_perm_idx"]]
                               + [f"{lg[i,k]:.6f}" for k in range(6)]
                               + [f"{ns_r[k]:.6f}" for k in range(6)]
                               + [f"{h_r[i]:.4f}", f"{h_c[i]:.4f}", f"{top1_c[i]:.4f}", f"{taus_c[i]:.4f}"])
        res["test3_harder_relations"]["rank3"]["word_vs_destroyed_cal"] = paired_stat(rk_store["word_with_mean"], rk_store["destroyed"])
        print(
            f"  [rank3 (6-way)     ] exact6_cal={res['test3_harder_relations']['rank3']['word_with_mean']['cal_exact6']['mean']*100:.2f}% "
            f"(raw={res['test3_harder_relations']['rank3']['word_with_mean']['raw_exact6']['mean']*100:.2f}%, "
            f"top1={res['test3_harder_relations']['rank3']['word_with_mean']['cal_top1']['mean']*100:.1f}%, "
            f"tau={res['test3_harder_relations']['rank3']['word_with_mean']['cal_kendall_tau']['mean']:+.3f}) "
            f"vs dest={res['test3_harder_relations']['rank3']['destroyed']['cal_exact6']['mean']*100:.2f}% (chance=16.7%)",
            flush=True,
        )
        with (V4_DIR / f"per_trial_test3_rank3_{mk}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "arm", "trial_idx", "true_perm_idx"]
                       + [f"l{k}" for k in range(1, 7)] + [f"ns{k}" for k in range(1, 7)]
                       + ["hit_raw", "hit_cal", "top1_cal", "kendall_tau_cal"])
            w.writerows(rk_rows)

        # 3c. Analogy (orth & signed, BOTH orders) + diagnostic B-proximity ABX on exact same analogy_signed vectors!
        ids_a, pos_a = inj.build_template_ids_and_slots(an_tpl, 5)
        ns_a = inj.score_injected_batch(ids_a, pos_a, None, an_tpl["options"])[0]
        an_rows = []
        res["test3_harder_relations"]["analogy"] = {}
        for atag, atrs, soff in [("analogy_orth", t3_an_orth, 33000), ("analogy_signed", t3_an_signed, 33500)]:
            res["test3_harder_relations"]["analogy"][atag] = {"cpu_offset": 1.0, "cpu_nearest_C": 0.5}
            y_a = np.array([t["true_slot_o1"] for t in atrs], dtype=np.int64)
            cids_a = np.arange(len(atrs))
            an_store = {}
            for arm_lbl, use_dest in [("word_with_mean", False), ("destroyed", True)]:
                rng = np.random.default_rng(SEED + soff + (1 if use_dest else 0))
                V1 = np.empty((len(atrs), 5, D), dtype=np.float32)
                V2 = np.empty((len(atrs), 5, D), dtype=np.float32)
                for i, tr in enumerate(atrs):
                    raw = tr["d_vecs"] if use_dest else tr["vecs"]
                    emb, _ = rotate_trial_v4(raw, sub768, rng, subspace_kind="word", with_mean=True, scale_mult=scale_mult)
                    V1[i] = emb.astype(np.float32)
                    V2[i] = emb[[0, 1, 2, 4, 3]].astype(np.float32)  # swap Y & Z under exact same rotation Q!
                lg1 = inj.score_injected_batch(ids_a, pos_a, V1, an_tpl["options"])
                lg2 = inj.score_injected_batch(ids_a, pos_a, V2, an_tpl["options"])
                m = score_abx_both_orders_metrics(lg1[:, 0], lg1[:, 1], lg2[:, 0], lg2[:, 1], y_a, cids_a, ns_a)
                an_store[arm_lbl] = m["hits_paired"]
                res["test3_harder_relations"]["analogy"][atag][arm_lbl] = {
                    k: {kk: vv for kk, vv in m[k].items() if kk != "per_class"} for k in ["paired", "single_raw", "single_cal"]
                }
                for i, tr in enumerate(atrs):
                    an_rows.append([mk, atag, arm_lbl, tr["trial_idx"], tr["true_slot_o1"],
                                    f"{lg1[i,0]:.6f}", f"{lg1[i,1]:.6f}", f"{lg2[i,0]:.6f}", f"{lg2[i,1]:.6f}",
                                    f"{ns_a[0]:.6f}", f"{ns_a[1]:.6f}",
                                    f"{m['hits_paired'][i]:.4f}", f"{m['hits_single_raw'][i]:.4f}", f"{m['hits_single_cal'][i]:.4f}"])
            res["test3_harder_relations"]["analogy"][atag]["word_vs_destroyed_paired"] = paired_stat(an_store["word_with_mean"], an_store["destroyed"])
            print(
                f"  [{atag:18s}] paired={res['test3_harder_relations']['analogy'][atag]['word_with_mean']['paired']['mean']*100:.2f}% "
                f"[{res['test3_harder_relations']['analogy'][atag]['word_with_mean']['paired']['ci95'][0]*100:.1f},"
                f"{res['test3_harder_relations']['analogy'][atag]['word_with_mean']['paired']['ci95'][1]*100:.1f}] "
                f"vs dest={res['test3_harder_relations']['analogy'][atag]['destroyed']['paired']['mean']*100:.2f}%",
                flush=True,
            )
        with (V4_DIR / f"per_trial_test3_analogy_{mk}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "variant", "arm", "trial_idx", "true_slot_o1",
                        "l1_o1", "l2_o1", "l1_o2", "l2_o2", "ns1", "ns2",
                        "hit_paired", "hit_single_raw", "hit_single_cal"])
            w.writerows(an_rows)

        # ===================================================================
        # TEST 4: BIRDSONG REDO (SAME BIRD & SAME RECORDING, n = 33 classes)
        # ===================================================================
        print(f"\n--- Test 4: SongMAE Birdsong Redo (n={n_bird_classes} classes, 1536-D) ---", flush=True)
        tpl_main = build_abx_question_template(abx_fam, TEST1_QUESTIONS["more_like"])
        ids_m, pos_m = inj.build_template_ids_and_slots(tpl_main, 3)
        ns_m = inj.score_injected_batch(ids_m, pos_m, None, tpl_main["options"])[0]
        t4_rows = []

        for ci_b, cond in enumerate(["L1_identical", "same_bird_diff_rec", "same_bird_same_rec"]):
            trs = bird_trials[cond]
            y1 = np.array([t["true_slot_o1"] for t in trs], dtype=np.int64)
            cids = np.array([t["class_id"] for t in trs], dtype=np.int64)
            cpu_scores = np.array([[t["cos_x_candA"], t["cos_x_candB"]] for t in trs])
            cpu_sum = {k: v for k, v in class_level_summary(tie_aware_hits(cpu_scores, y1), cids, n_classes=n_bird_classes).items() if k != "per_class"}

            cond_out = {"cpu_cosine": cpu_sum}
            pc_store = {}
            for ai, (arm_lbl, sk, wm, use_dest) in enumerate([
                ("word_with_mean", "word", True, False),
                ("destroyed", "word", True, True),
            ]):
                rng = np.random.default_rng(SEED + 41000 + ci_b * 100 + ai)
                V1 = np.empty((len(trs), 3, D), dtype=np.float32)
                V2 = np.empty((len(trs), 3, D), dtype=np.float32)
                for i, tr in enumerate(trs):
                    raw3 = np.stack([tr["d_x"], tr["d_A"], tr["d_B"]], axis=0) if use_dest else np.stack([tr["v_x"], tr["candA"], tr["candB"]], axis=0)
                    emb3, _ = rotate_trial_v4(raw3, sub1536, rng, subspace_kind=sk, with_mean=wm, scale_mult=scale_mult)
                    V1[i] = emb3.astype(np.float32)
                    V2[i] = emb3[[0, 2, 1]].astype(np.float32)
                lg1 = inj.score_injected_batch(ids_m, pos_m, V1, tpl_main["options"])
                lg2 = inj.score_injected_batch(ids_m, pos_m, V2, tpl_main["options"])
                m = score_abx_both_orders_metrics(lg1[:, 0], lg1[:, 1], lg2[:, 0], lg2[:, 1], y1, cids, ns_m, n_classes=n_bird_classes)
                pc_store[arm_lbl] = m["paired"]["per_class"]
                cond_out[arm_lbl] = {k: {kk: vv for kk, vv in m[k].items() if kk != "per_class"} for k in ["paired", "single_raw", "single_cal"]}
                for i, tr in enumerate(trs):
                    t4_rows.append([
                        mk, cond, arm_lbl, tr["trial_idx"], tr["class_id"], tr["orig_class"], tr["true_slot_o1"],
                        f"{tr['cos_x_candA']:.6f}", f"{tr['cos_x_candB']:.6f}",
                        f"{lg1[i,0]:.6f}", f"{lg1[i,1]:.6f}", f"{lg2[i,0]:.6f}", f"{lg2[i,1]:.6f}",
                        f"{ns_m[0]:.6f}", f"{ns_m[1]:.6f}",
                        f"{m['hits_paired'][i]:.4f}", f"{m['hits_single_raw'][i]:.4f}", f"{m['hits_single_cal'][i]:.4f}",
                    ])
            cond_out["word_vs_destroyed_paired"] = paired_stat(pc_store["word_with_mean"], pc_store["destroyed"])
            res["test4_birdsong_redo"][cond] = cond_out
            print(
                f"  [{cond:20s}] LLM={cond_out['word_with_mean']['paired']['mean']*100:.2f}% "
                f"[{cond_out['word_with_mean']['paired']['ci95'][0]*100:.1f},{cond_out['word_with_mean']['paired']['ci95'][1]*100:.1f}] "
                f"| dest={cond_out['destroyed']['paired']['mean']*100:.2f}% | CPU={cpu_sum['mean']*100:.2f}%",
                flush=True,
            )
        with (V4_DIR / f"per_trial_test4_birdsong_{mk}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "condition", "arm", "trial_idx", "class_id", "orig_class", "true_slot_o1",
                        "cos_x_candA", "cos_x_candB", "l1_o1", "l2_o1", "l1_o2", "l2_o2",
                        "nosig_1", "nosig_2", "hit_paired", "hit_single_raw", "hit_single_cal"])
            w.writerows(t4_rows)

        # ===================================================================
        # TEST 5: SCRAMBLED CONTROL REDO (SAVE OWN COSINES & TEST TRACKING!)
        # ===================================================================
        print("\n--- Test 5: Scrambled Control Redo (Own Cosines, n=100 classes) ---", flush=True)
        rng = np.random.default_rng(SEED + 51000)
        N_s = len(fsd_scram)
        V1 = np.empty((N_s, 3, D), dtype=np.float32)
        V2 = np.empty((N_s, 3, D), dtype=np.float32)
        for i, tr in enumerate(fsd_scram):
            emb3, _ = rotate_trial_v4(
                np.stack([tr["v_x"], tr["candA"], tr["candB"]], axis=0),
                sub768, rng, subspace_kind="word", with_mean=True, scale_mult=scale_mult
            )
            V1[i] = emb3.astype(np.float32)
            V2[i] = emb3[[0, 2, 1]].astype(np.float32)
        lg1 = inj.score_injected_batch(ids_m, pos_m, V1, tpl_main["options"])
        lg2 = inj.score_injected_batch(ids_m, pos_m, V2, tpl_main["options"])

        y_orig = np.array([t["orig_label_slot_o1"] for t in fsd_scram], dtype=np.int64)
        y_own = np.array([t["own_closer_slot_o1"] for t in fsd_scram], dtype=np.int64)
        cids_s = np.array([t["class_id"] for t in fsd_scram], dtype=np.int64)
        cA_s = np.array([t["cos_dx_dA"] for t in fsd_scram], dtype=np.float64)
        cB_s = np.array([t["cos_dx_dB"] for t in fsd_scram], dtype=np.float64)

        m_orig = score_abx_both_orders_metrics(lg1[:, 0], lg1[:, 1], lg2[:, 0], lg2[:, 1], y_orig, cids_s, ns_m, n_classes=100)
        m_own = score_abx_both_orders_metrics(lg1[:, 0], lg1[:, 1], lg2[:, 0], lg2[:, 1], y_own, cids_s, ns_m, n_classes=100)
        sp_own = spearman_cos_metrics(cA_s, cB_s, m_own["margin_A"])
        own_vs_50 = paired_stat(m_own["paired"]["per_class"], np.full(100, 0.5))

        res["test5_scrambled_own_cosines"] = {
            "nosig_logits": ns_m.tolist(),
            "vs_original_label_paired": {k: v for k, v in m_orig["paired"].items() if k != "per_class"},
            "vs_own_cosine_paired": {k: v for k, v in m_own["paired"].items() if k != "per_class"},
            "vs_own_cosine_single_raw": {k: v for k, v in m_own["single_raw"].items() if k != "per_class"},
            "vs_own_cosine_single_cal": {k: v for k, v in m_own["single_cal"].items() if k != "per_class"},
            "own_cosine_vs_50pct": own_vs_50,
            "mean_abs_own_cos_gap": float(np.mean(np.abs(cA_s - cB_s))),
            **sp_own,
        }
        print(
            f"  [Test5 Scrambled] vs_orig_label={m_orig['paired']['mean']*100:.2f}% "
            f"| vs_OWN_COSINE={m_own['paired']['mean']*100:.2f}% [{m_own['paired']['ci95'][0]*100:.1f},{m_own['paired']['ci95'][1]*100:.1f}] "
            f"(p={own_vs_50['wilcoxon_p']:.2e}) | rho_choice={sp_own['spearman_rho_choice']:+.3f} (rho_margin={sp_own['spearman_rho_margin']:+.3f})",
            flush=True,
        )

        with (V4_DIR / f"per_trial_test5_scrambled_{mk}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "trial_idx", "class_id", "orig_label_slot_o1", "own_closer_slot_o1",
                        "cos_dx_dA", "cos_dx_dB", "own_cos_gap",
                        "l1_o1", "l2_o1", "l1_o2", "l2_o2", "nosig_1", "nosig_2",
                        "hit_orig_paired", "hit_own_cos_paired"])
            for i, tr in enumerate(fsd_scram):
                w.writerow([
                    mk, tr["trial_idx"], tr["class_id"], tr["orig_label_slot_o1"], tr["own_closer_slot_o1"],
                    f"{tr['cos_dx_dA']:.6f}", f"{tr['cos_dx_dB']:.6f}", f"{tr['cos_dx_dA'] - tr['cos_dx_dB']:.6f}",
                    f"{lg1[i,0]:.6f}", f"{lg1[i,1]:.6f}", f"{lg2[i,0]:.6f}", f"{lg2[i,1]:.6f}",
                    f"{ns_m[0]:.6f}", f"{ns_m[1]:.6f}",
                    f"{m_orig['hits_paired'][i]:.4f}", f"{m_own['hits_paired'][i]:.4f}",
                ])

        res["elapsed_sec"] = round(time.time() - t0, 1)
        (V4_DIR / f"results_tests1_5_{mk}.json").write_text(json.dumps(res, indent=2))
        print(f"\n=== DONE Tests 1-5 [{mk}] in {res['elapsed_sec']}s ===", flush=True)
    finally:
        unload_llm_v4(model, tok, mk, delete_temp_cache=(not args.keep_cache))


if __name__ == "__main__":
    main()
