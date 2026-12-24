"""Task 7 — NEXT RUNG (EXPLORATORY, on Qwen2.5-7B and Llama-3.1-8B, FSD50K dev n = 100 classes):
  (a) SORT 6 SIGNALS INTO 2 GROUPS OF 3 (U, V, W, X, Y, Z):
      3 clips from class A + 3 clips from class B shuffled into 6 slots, new random rotation Q per trial.
      All C(5,2) = 10 balanced {3,3} partitions listed as single-token options A..J (chance = 10.0%).
      Arms: word_with_mean, destroyed, lowest_var_no_mean, no_signal, real_words, cpu_partition.
  (b) MATCH 3 SIGNALS TO 3 NAMES (X, Y, Z to 3 sound names):
      All 3! = 6 permutations listed as options 1..6 (chance = 16.7% exact, 33.3% per-slot).
      Evaluates BOTH:
        - 7b_zero_anchor: 3 signals X, Y, Z + 3 names, NO reference signals (honest zero-anchor symmetry test)
        - 7b_relational_anchored: 3 labeled reference clips (1 per class) + 3 test clips X, Y, Z,
          ALL 6 passed through the SAME fresh trial-specific random rotation Q (zero fitted map, zero training!)
      Arms: word_with_mean, destroyed, lowest_var_no_mean, no_signal, real_words, cpu_matching.
  First runs words-only sanity checks on both formats. Saves EVERY per-trial logit to CSVs!
"""
import argparse
import csv
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

V3_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(V3_DIR))

from step2_3_4_fsd50k_dev import load_fsd50k_dev
from v3_core import (
    SEED,
    V3Injector,
    build_subspaces_v3,
    class_level_summary,
    load_llm_v3,
    paired_stat,
    rotate_trial_v3,
    tie_aware_hits,
    unload_llm_v3,
)

# All 10 balanced {3,3} partitions of {0..5} (U=0, V=1, W=2, X=3, Y=4, Z=5) fixing 0 (U) in Group 1
SLOT6_NAMES = ["U", "V", "W", "X", "Y", "Z"]
PARTITIONS_10 = []
for pair in itertools.combinations([1, 2, 3, 4, 5], 2):
    g1 = (0,) + pair
    g2 = tuple(i for i in range(6) if i not in g1)
    PARTITIONS_10.append((g1, g2))
assert len(PARTITIONS_10) == 10
OPT10 = list("ABCDEFGHIJ")

# All 6 permutations of (0, 1, 2) assigning (X, Y, Z) -> (name_p0, name_p1, name_p2)
PERMS_6 = list(itertools.permutations([0, 1, 2]))
OPT6 = ["1", "2", "3", "4", "5", "6"]


def make_sort6_template():
    lines = [
        "Six items U, V, W, X, Y, and Z come from two different categories (three from one, three from the other).",
        "U:{s0}",
        "V:{s1}",
        "W:{s2}",
        "X:{s3}",
        "Y:{s4}",
        "Z:{s5}",
        "Which option splits the six items into the two matching groups of three?",
    ]
    for opt, (g1, g2) in zip(OPT10, PARTITIONS_10):
        s1 = ",".join(SLOT6_NAMES[i] for i in g1)
        s2 = ",".join(SLOT6_NAMES[i] for i in g2)
        lines.append(f"{opt}. {{{s1}}} and {{{s2}}}")
    lines.append("Reply with only a single letter (A through J).")
    return {"use_chat": True, "text": "\n".join(lines), "assistant_prefix": ""}


def make_match3_zero_anchor_prompt_tpl(names3):
    lines = [
        f"Three sound signals X, Y, and Z correspond in some order to: {names3[0]}, {names3[1]}, and {names3[2]}.",
        "X:{s0}",
        "Y:{s1}",
        "Z:{s2}",
        "Which option matches X, Y, and Z to their names?",
    ]
    for opt, perm in zip(OPT6, PERMS_6):
        lines.append(f"{opt}. X={names3[perm[0]]}, Y={names3[perm[1]]}, Z={names3[perm[2]]}")
    lines.append("Reply with only a single digit (1 through 6).")
    return {"use_chat": True, "text": "\n".join(lines), "assistant_prefix": ""}


def make_match3_relational_prompt_tpl(names3):
    lines = [
        "Three reference signals are labeled with their names:",
        f"Reference ({names3[0]}):{{s0}}",
        f"Reference ({names3[1]}):{{s1}}",
        f"Reference ({names3[2]}):{{s2}}",
        "Now three unlabeled test signals X, Y, and Z are given (one from each of the three categories above):",
        "X:{s3}",
        "Y:{s4}",
        "Z:{s5}",
        "Which option matches X, Y, and Z to the three names?",
    ]
    for opt, perm in zip(OPT6, PERMS_6):
        lines.append(f"{opt}. X={names3[perm[0]]}, Y={names3[perm[1]]}, Z={names3[perm[2]]}")
    lines.append("Reply with only a single digit (1 through 6).")
    return {"use_chat": True, "text": "\n".join(lines), "assistant_prefix": ""}


def partition_index_from_labels(labels6):
    """labels6 has three 0s and three 1s; return index in PARTITIONS_10 matching labels6[0]'s group."""
    g1 = tuple(i for i in range(6) if labels6[i] == labels6[0])
    for idx, (pg1, _) in enumerate(PARTITIONS_10):
        if pg1 == g1:
            return idx
    raise ValueError(f"Invalid labels6: {labels6}")


def cpu_sort6_scores(vecs6):
    """For each of the 10 partitions (g1, g2), score = sum of within-group pairwise cosines."""
    S = vecs6 @ vecs6.T
    scores = np.zeros(10, dtype=np.float64)
    for idx, (g1, g2) in enumerate(PARTITIONS_10):
        s1 = S[g1[0], g1[1]] + S[g1[0], g1[2]] + S[g1[1], g1[2]]
        s2 = S[g2[0], g2[1]] + S[g2[0], g2[2]] + S[g2[1], g2[2]]
        scores[idx] = s1 + s2
    return scores


def cpu_match3_rel_scores(refs3, tests3):
    """For each of the 6 permutations perm, score = cos(X, ref[p0]) + cos(Y, ref[p1]) + cos(Z, ref[p2])."""
    S = tests3 @ refs3.T  # (3, 3)
    return np.array([S[0, p[0]] + S[1, p[1]] + S[2, p[2]] for p in PERMS_6], dtype=np.float64)


def build_task7a_trials(X, y, prompt_names, parents):
    """200 trials (100 classes x 2 trials/class) per level (L1_identical, L3_same_class)."""
    rng = np.random.default_rng(SEED + 7001)
    n_c = len(prompt_names)
    by_c = {c: np.flatnonzero(y == c) for c in range(n_c)}
    out = {}
    for lv in ["L1_identical", "L3_same_class"]:
        trials = []
        for c in range(n_c):
            other_cs = [oc for oc in range(n_c) if parents[oc] != parents[c]]
            pool_c = rng.permutation(by_c[c])
            for t in range(2):
                oc = int(rng.choice(other_cs))
                pool_o = rng.permutation(by_c[oc])
                if lv == "L1_identical":
                    va = [X[pool_c[t]].copy()] * 3
                    vb = [X[pool_o[0]].copy()] * 3
                else:
                    va = [X[pool_c[3 * t + k]] for k in range(3)]
                    vb = [X[pool_o[k]] for k in range(3)]
                # Choose target partition balanced across all 10 partitions!
                tgt_pidx = len(trials) % 10
                g1, g2 = PARTITIONS_10[tgt_pidx]
                vecs6 = [None] * 6
                words6 = [None] * 6
                for k, slot in enumerate(g1):
                    vecs6[slot] = va[k]
                    words6[slot] = prompt_names[c]
                for k, slot in enumerate(g2):
                    vecs6[slot] = vb[k]
                    words6[slot] = prompt_names[oc]

                # Destroyed: 6 distinct random classes
                rcs = rng.choice(n_c, size=6, replace=False)
                d_vecs6 = [X[int(rng.choice(by_c[int(rc)]))] for rc in rcs]
                trials.append({
                    "trial_idx": len(trials),
                    "class_id": c,
                    "true_opt": int(tgt_pidx),
                    "vecs": np.stack(vecs6, axis=0),
                    "d_vecs": np.stack(d_vecs6, axis=0),
                    "words": words6,
                })
        out[lv] = trials
    return out


def build_task7b_trials(X, y, prompt_names, parents):
    """200 trials (100 classes x 2 trials/class) per level (L1_identical, L3_same_class)."""
    rng = np.random.default_rng(SEED + 7002)
    n_c = len(prompt_names)
    by_c = {c: np.flatnonzero(y == c) for c in range(n_c)}
    out = {}
    for lv in ["L1_identical", "L3_same_class"]:
        trials = []
        for c in range(n_c):
            other_cs = [oc for oc in range(n_c) if parents[oc] != parents[c]]
            for t in range(2):
                c1, c2 = [int(x) for x in rng.choice(other_cs, size=2, replace=False)]
                cs3 = [c, c1, c2]
                names3 = [prompt_names[k] for k in cs3]
                refs3, tests3 = [], []
                for k in cs3:
                    idxs = rng.choice(by_c[k], size=2, replace=False)
                    refs3.append(X[int(idxs[0])])
                    tests3.append(X[int(idxs[0])].copy() if lv == "L1_identical" else X[int(idxs[1])])
                true_perm_idx = len(trials) % 6
                perm = PERMS_6[true_perm_idx]
                xyz_vecs = np.stack([tests3[perm[0]], tests3[perm[1]], tests3[perm[2]]], axis=0)
                xyz_words = [names3[perm[0]], names3[perm[1]], names3[perm[2]]]
                refs_arr = np.stack(refs3, axis=0)

                rcs = rng.choice(n_c, size=6, replace=False)
                d6 = np.stack([X[int(rng.choice(by_c[int(rc)]))] for rc in rcs], axis=0)
                trials.append({
                    "trial_idx": len(trials),
                    "class_id": c,
                    "true_opt": int(true_perm_idx),
                    "names3": names3,
                    "refs3": refs_arr,
                    "xyz_vecs": xyz_vecs,
                    "d_refs3": d6[:3],
                    "d_xyz": d6[3:],
                    "xyz_words": xyz_words,
                })
        out[lv] = trials
    return out


def eval_match3_trials(inj, sub, trials, scale_mult, relational, arm_kind, seed_offset):
    """Score match-3 trials (each has distinct 3 class names so token IDs differ per trial -> per-trial encode!)."""
    rng = np.random.default_rng(SEED + seed_offset)
    N = len(trials)
    logits = np.empty((N, 6), dtype=np.float64)
    nosigs = np.empty((N, 6), dtype=np.float64)
    y_true = np.array([t["true_opt"] for t in trials], dtype=np.int64)
    cids = np.array([t["class_id"] for t in trials], dtype=np.int64)

    for i, tr in enumerate(trials):
        tpl = make_match3_relational_prompt_tpl(tr["names3"]) if relational else make_match3_zero_anchor_prompt_tpl(tr["names3"])
        n_slots = 6 if relational else 3
        if arm_kind == "real_words":
            slots = ([f" {n}" for n in tr["names3"]] + [f" {w}" for w in tr["xyz_words"]]) if relational else [f" {w}" for w in tr["xyz_words"]]
            p = inj.render_prompt(tpl, slots)
            p_ns = inj.render_prompt(tpl, [inj.placeholder] * n_slots)
            logits[i] = inj.score_text_prompts([p], OPT6)[0]
            nosigs[i] = inj.score_text_prompts([p_ns], OPT6)[0]
            continue

        ids, slot_pos = inj.build_template_ids_and_slots(tpl, n_slots)
        ns = inj.score_injected_batch(ids, slot_pos, None, OPT6)[0]
        nosigs[i] = ns
        if arm_kind == "no_signal":
            logits[i] = ns
            continue

        if relational:
            raw = np.concatenate([tr["d_refs3"], tr["d_xyz"]], axis=0) if arm_kind == "destroyed" else np.concatenate([tr["refs3"], tr["xyz_vecs"]], axis=0)
        else:
            raw = tr["d_xyz"] if arm_kind == "destroyed" else tr["xyz_vecs"]

        sk = "lowest_variance" if arm_kind == "lowest_var_no_mean" else "word"
        wm = (arm_kind != "lowest_var_no_mean")
        emb, _ = rotate_trial_v3(raw, sub, rng, subspace_kind=sk, with_mean=wm, scale_mult=scale_mult)
        logits[i] = inj.score_injected_batch(ids, slot_pos, emb[None, :, :].astype(np.float32), OPT6)[0]

    h_raw = tie_aware_hits(logits, y_true)
    h_cal = tie_aware_hits(logits - nosigs, y_true)
    return {
        "raw": class_level_summary(h_raw, cids),
        "cal": class_level_summary(h_cal, cids),
        "hits_raw": h_raw,
        "hits_cal": h_cal,
    }, logits, nosigs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen25_7b", "llama31_8b"])
    args = ap.parse_args()

    dev_cfg = json.loads((V3_DIR / "v3_dev_chosen.json").read_text())
    X, y, raw_labels, prompt_names, parents = load_fsd50k_dev()
    trs_7a = build_task7a_trials(X, y, prompt_names, parents)
    trs_7b = build_task7b_trials(X, y, prompt_names, parents)

    # CPU baselines
    cpu_7a = {}
    for lv, trs in trs_7a.items():
        scores = np.stack([cpu_sort6_scores(t["vecs"]) for t in trs], axis=0)
        hits = tie_aware_hits(scores, [t["true_opt"] for t in trs])
        cpu_7a[lv] = {k: v for k, v in class_level_summary(hits, [t["class_id"] for t in trs]).items() if k != "per_class"}
    cpu_7b_rel = {}
    for lv, trs in trs_7b.items():
        scores = np.stack([cpu_match3_rel_scores(t["refs3"], t["xyz_vecs"]) for t in trs], axis=0)
        hits = tie_aware_hits(scores, [t["true_opt"] for t in trs])
        cpu_7b_rel[lv] = {k: v for k, v in class_level_summary(hits, [t["class_id"] for t in trs]).items() if k != "per_class"}
    print("CPU 7a (Sort 6->2x3):", {lv: round(v["mean"] * 100, 2) for lv, v in cpu_7a.items()}, flush=True)
    print("CPU 7b_rel (Match 3->3):", {lv: round(v["mean"] * 100, 2) for lv, v in cpu_7b_rel.items()}, flush=True)

    sort6_tpl = make_sort6_template()

    for mk in args.models:
        t0 = time.time()
        scale_mult = float(dev_cfg["models"][mk]["chosen_scale_mult"])
        print(f"\n================ [Task 7: {mk}] scale={scale_mult} ================", flush=True)
        model, tok, spec = load_llm_v3(mk)
        try:
            inj = V3Injector(model, tok, placeholder=spec["placeholder"], batch_size=spec["batch_size"])
            for k in OPT10 + OPT6:
                ids_k = tok.encode(k, add_special_tokens=False)
                assert len(ids_k) == 1, f"Option {k} not single token on {mk}: {ids_k}"
                inj.opt_ids[k] = int(ids_k[0])

            E_np = model.model.embed_tokens.weight.detach().float().cpu().numpy()
            sub = build_subspaces_v3(E_np, d_in=768, seed=SEED)
            ids_6, pos_6 = inj.build_template_ids_and_slots(sort6_tpl, 6)
            nosig_6 = inj.score_injected_batch(ids_6, pos_6, None, OPT10)[0]

            res = {
                "model": mk,
                "chosen_scale_mult": scale_mult,
                "cpu_7a_sort6": cpu_7a,
                "cpu_7b_rel_match3": cpu_7b_rel,
                "task7a_sort6": {},
                "task7b_zero_anchor": {},
                "task7b_relational": {},
            }
            csv_7a, csv_7b = [], []

            # --- 7a: Sort 6 into 2 groups of 3 ---
            for li, lv in enumerate(["L1_identical", "L3_same_class"]):
                trs = trs_7a[lv]
                y_t = np.array([t["true_opt"] for t in trs], dtype=np.int64)
                cids = np.array([t["class_id"] for t in trs], dtype=np.int64)
                res["task7a_sort6"][lv] = {}
                per_c_store = {}

                for ai, (arm_lbl, sk, wm, use_dest) in enumerate([
                    ("word_with_mean", "word", True, False),
                    ("destroyed", "word", True, True),
                    ("lowest_var_no_mean", "lowest_variance", False, False),
                ]):
                    rng = np.random.default_rng(SEED + 71000 + li * 100 + ai)
                    V = np.empty((len(trs), 6, sub["D_llm"]), dtype=np.float32)
                    for i, tr in enumerate(trs):
                        raw = tr["d_vecs"] if use_dest else tr["vecs"]
                        emb, _ = rotate_trial_v3(raw, sub, rng, subspace_kind=sk, with_mean=wm, scale_mult=scale_mult)
                        V[i] = emb.astype(np.float32)
                    lg = inj.score_injected_batch(ids_6, pos_6, V, OPT10)
                    h_r, h_c = tie_aware_hits(lg, y_t), tie_aware_hits(lg - nosig_6[None, :], y_t)
                    mr, mc = class_level_summary(h_r, cids), class_level_summary(h_c, cids)
                    per_c_store[arm_lbl] = mc["per_class"]
                    res["task7a_sort6"][lv][arm_lbl] = {
                        "raw": {k: v for k, v in mr.items() if k != "per_class"},
                        "cal": {k: v for k, v in mc.items() if k != "per_class"},
                    }
                    for i, tr in enumerate(trs):
                        csv_7a.append([mk, lv, arm_lbl, tr["trial_idx"], tr["class_id"], tr["true_opt"]]
                                      + [f"{lg[i,k]:.6f}" for k in range(10)]
                                      + [f"{nosig_6[k]:.6f}" for k in range(10)]
                                      + [f"{h_r[i]:.4f}", f"{h_c[i]:.4f}"])

                # Real words (on L3)
                if lv == "L3_same_class":
                    ps_rw = [inj.render_prompt(sort6_tpl, [f" {w}" for w in tr["words"]]) for tr in trs]
                    lg_rw = inj.score_text_prompts(ps_rw, OPT10)
                    h_r, h_c = tie_aware_hits(lg_rw, y_t), tie_aware_hits(lg_rw - nosig_6[None, :], y_t)
                    res["task7a_sort6"][lv]["real_words"] = {
                        "raw": {k: v for k, v in class_level_summary(h_r, cids).items() if k != "per_class"},
                        "cal": {k: v for k, v in class_level_summary(h_c, cids).items() if k != "per_class"},
                    }
                    for i, tr in enumerate(trs):
                        csv_7a.append([mk, lv, "real_words", tr["trial_idx"], tr["class_id"], tr["true_opt"]]
                                      + [f"{lg_rw[i,k]:.6f}" for k in range(10)]
                                      + [f"{nosig_6[k]:.6f}" for k in range(10)]
                                      + [f"{h_r[i]:.4f}", f"{h_c[i]:.4f}"])

                res["task7a_sort6"][lv]["word_vs_destroyed_cal"] = paired_stat(per_c_store["word_with_mean"], per_c_store["destroyed"])
                print(
                    f"  [7a Sort6 {lv}] word_cal={res['task7a_sort6'][lv]['word_with_mean']['cal']['mean']*100:.2f}% "
                    f"vs dest={res['task7a_sort6'][lv]['destroyed']['cal']['mean']*100:.2f}% "
                    f"| low_no_mu={res['task7a_sort6'][lv]['lowest_var_no_mean']['cal']['mean']*100:.2f}% "
                    f"| CPU={cpu_7a[lv]['mean']*100:.2f}%",
                    flush=True,
                )

            # --- 7b: Match 3 signals to 3 names (zero-anchor AND relational-anchored) ---
            for mode_key, rel_flag in [("task7b_zero_anchor", False), ("task7b_relational", True)]:
                for li, lv in enumerate(["L1_identical", "L3_same_class"]):
                    trs = trs_7b[lv]
                    res[mode_key][lv] = {}
                    per_c_store = {}
                    arms = ["word_with_mean", "destroyed", "lowest_var_no_mean"] + (["real_words"] if lv == "L3_same_class" else [])
                    for ai, arm_lbl in enumerate(arms):
                        m, lg, ns = eval_match3_trials(inj, sub, trs, scale_mult, rel_flag, arm_lbl, 72000 + int(rel_flag) * 1000 + li * 100 + ai)
                        per_c_store[arm_lbl] = m["cal"]["per_class"]
                        res[mode_key][lv][arm_lbl] = {
                            "raw": {k: v for k, v in m["raw"].items() if k != "per_class"},
                            "cal": {k: v for k, v in m["cal"].items() if k != "per_class"},
                        }
                        for i, tr in enumerate(trs):
                            csv_7b.append([mk, mode_key, lv, arm_lbl, tr["trial_idx"], tr["class_id"], tr["true_opt"]]
                                          + [f"{lg[i,k]:.6f}" for k in range(6)]
                                          + [f"{ns[i,k]:.6f}" for k in range(6)]
                                          + [f"{m['hits_raw'][i]:.4f}", f"{m['hits_cal'][i]:.4f}"])
                    res[mode_key][lv]["word_vs_destroyed_cal"] = paired_stat(per_c_store["word_with_mean"], per_c_store["destroyed"])
                    print(
                        f"  [{mode_key:18s} {lv}] word_cal={res[mode_key][lv]['word_with_mean']['cal']['mean']*100:.2f}% "
                        f"vs dest={res[mode_key][lv]['destroyed']['cal']['mean']*100:.2f}% "
                        f"| low_no_mu={res[mode_key][lv]['lowest_var_no_mean']['cal']['mean']*100:.2f}%",
                        flush=True,
                    )

            with (V3_DIR / f"per_trial_task7a_sort6_{mk}.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["model", "level", "arm", "trial_idx", "class_id", "true_opt"]
                           + [f"l_{k}" for k in OPT10] + [f"ns_{k}" for k in OPT10] + ["hit_raw", "hit_cal"])
                w.writerows(csv_7a)
            with (V3_DIR / f"per_trial_task7b_match3_{mk}.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["model", "mode", "level", "arm", "trial_idx", "class_id", "true_opt"]
                           + [f"l_{k}" for k in OPT6] + [f"ns_{k}" for k in OPT6] + ["hit_raw", "hit_cal"])
                w.writerows(csv_7b)

            res["elapsed_sec"] = round(time.time() - t0, 1)
            (V3_DIR / f"task7_{mk}.json").write_text(json.dumps(res, indent=2))
            print(f"  DONE Task 7 [{mk}] in {res['elapsed_sec']}s", flush=True)
        finally:
            unload_llm_v3(model, tok, mk, delete_temp_cache=True)


if __name__ == "__main__":
    main()
