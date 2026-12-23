"""Step 2: Frozen Qwen2.5-7B-Instruct Per-Split Nested Selection, Full 10-Way Unseen Evaluation
(saving every clip's raw & null-calibrated 10-way scores), and Dedicated 2-Way Pair-Alone Evaluation
across all 25 same-category unseen pairs (2,000 clips, both AB and BA orders) for Dasheng & SongMAE.

100% leakage-free per split: every split s in {0..4} independently verifies its seen-Oracle readable
layer pool, selects its layer L*(s), lambda*(s), and radial scaling recipe*(s) strictly inside split s's
40 seen classes, and transfers those exact maps untouched to both 10-way unseen and 2-way pair-alone evaluation.
"""
import json
import os
import time
from pathlib import Path

BASE_DIR = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT_DIR = BASE_DIR / "beans_bridge" / "zero_example_align"
HF_CACHE = BASE_DIR / "beans_bridge" / "icl_alignment" / "_hf_cache"

# MUST be set before importing transformers!
os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_REPO = "Qwen/Qwen2.5-7B-Instruct"
FEATS_PATH = BASE_DIR / "esc" / "feats.npz"
REPS_PATH = OUT_DIR / "all_layers_class_reps.npz"
STEP1_SUMMARY_PATH = OUT_DIR / "step1_cpu_summary.json"

PREFIX_STR = "You hear a single sound:"
PLACEHOLDER = " something"

HIDDEN_RECIPES = [
    "raw",
    "norm_match",
    "radial_s1.5",
    "radial_s2.0",
    "radial_s3.0",
    "radial_s2.0_norm",
    "dev_match_norm",
    "dev_s1.5_norm",
]
EMBED_RECIPES = [
    "raw",
    "norm_match",
    "radial_s2.0_norm",
    "radial_s3.0_norm",
    "radial_s5.0_norm",
    "dev_match_norm",
    "zeromean_s2.0",
]


def l2_norm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def load_esc50():
    z = np.load(FEATS_PATH, allow_pickle=True)
    X_da = l2_norm(z["dasheng"].astype(np.float64).mean(axis=1))
    X_sm = l2_norm(z["songmae"].astype(np.float64).mean(axis=1))
    y = z["target"].astype(np.int64)
    classes = [str(c).replace("_", " ") for c in z["classes"]]
    return dict(dasheng=X_da, songmae=X_sm), y, classes


def make_5_splits(y):
    splits = []
    for s in range(5):
        unseen = [c for c in range(50) if c % 5 == s]
        seen = [c for c in range(50) if c % 5 != s]
        inner_folds = [[] for _ in range(4)]
        for g in range(5):
            cat_seen = [c for c in seen if 10 * g <= c < 10 * (g + 1)]
            for f in range(4):
                inner_folds[f].append(cat_seen[f])
                inner_folds[f].append(cat_seen[f + 4])
        inner_folds = [sorted(f) for f in inner_folds]
        pairs = [(10 * g + s, 10 * g + s + 5) for g in range(5)]
        splits.append(
            dict(
                split_id=s,
                seen_classes=seen,
                unseen_classes=unseen,
                seen_idx=np.flatnonzero(np.isin(y, seen)),
                unseen_idx=np.flatnonzero(np.isin(y, unseen)),
                inner_folds=inner_folds,
                pairs=pairs,
            )
        )
    return splits


def build_prompt_10way(option_names):
    letters = "ABCDEFGHIJ"
    opts = "\n".join(f"{letters[i]}. {name}" for i, name in enumerate(option_names))
    return (
        f"{PREFIX_STR}{PLACEHOLDER}.\n"
        f"Which of the following 10 sounds is this?\n"
        f"{opts}\n"
        f"Answer with only the letter:\n"
    )


def build_prompt_2way(name_a, name_b):
    return (
        f"{PREFIX_STR}{PLACEHOLDER}.\n"
        f"Which of these 2 sounds is this?\n"
        f"A. {name_a}\n"
        f"B. {name_b}\n"
        f"Answer with only the letter (A or B):\n"
    )


def find_placeholder_pos(tok, ids):
    pref_ids = tok.encode(PREFIX_STR, add_special_tokens=False)
    assert ids[: len(pref_ids)] == pref_ids
    return len(pref_ids)


def make_batch_layer_hook(pos, vec_batch_t):
    def hook_fn(module, inputs, output):
        if isinstance(output, tuple):
            hs = output[0].clone()
            hs[:, pos, :] = vec_batch_t
            return (hs,) + output[1:]
        else:
            hs = output.clone()
            hs[:, pos, :] = vec_batch_t
            return hs
    return hook_fn


@torch.inference_mode()
def score_mcq_batched(model, tok, prompt_str, letter_ids, layer_idx, vecs_np, batch_size=80):
    """Score (N, K) logits for a single prompt template with N injected vectors.
    layer_idx: None (null, returns (K,)), -1 (embed_tokens), 0..27 (model.model.layers[layer_idx]).
    """
    ids = tok.encode(prompt_str, add_special_tokens=False)
    pos = find_placeholder_pos(tok, ids)
    letter_t = torch.tensor(letter_ids, dtype=torch.long, device=model.device)

    if layer_idx is None:
        inp = torch.tensor([ids], dtype=torch.long, device=model.device)
        out = model(input_ids=inp, use_cache=False)
        return out.logits[0, -1, letter_t].float().cpu().numpy().astype(np.float64)

    N = vecs_np.shape[0]
    K = len(letter_ids)
    scores = np.zeros((N, K), dtype=np.float64)
    base_inp = torch.tensor(ids, dtype=torch.long, device=model.device)
    emb_layer = model.get_input_embeddings()

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        B = end - start
        inp = base_inp.unsqueeze(0).expand(B, -1)
        vec_t = torch.tensor(vecs_np[start:end], dtype=model.dtype, device=model.device)

        if layer_idx == -1:
            embeds = emb_layer(inp).clone()
            embeds[:, pos, :] = vec_t
            out = model(inputs_embeds=embeds, use_cache=False)
        else:
            handle = model.model.layers[layer_idx].register_forward_hook(make_batch_layer_hook(pos, vec_t))
            try:
                out = model(input_ids=inp, use_cache=False)
            finally:
                handle.remove()

        scores[start:end] = out.logits[:, -1, letter_t].float().cpu().numpy().astype(np.float64)
    return scores


def fit_ridge_raw(X_tr, Y_tr, lam):
    mu_x = X_tr.mean(axis=0)
    mu_y = Y_tr.mean(axis=0)
    Xc = X_tr - mu_x
    Yc = Y_tr - mu_y
    A = Xc.T @ Xc + lam * np.eye(Xc.shape[1])
    W = np.linalg.solve(A, Xc.T @ Yc)
    return mu_x, mu_y, W


def fit_procrustes_raw(X_tr, Y_tr):
    mu_x = X_tr.mean(axis=0)
    mu_y = Y_tr.mean(axis=0)
    Xc = X_tr - mu_x
    Yc = Y_tr - mu_y
    u, s, vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    rk = int(np.sum(s > 1e-9 * s[0]))
    scale = float(np.sum(s[:rk]) / max(np.sum(Xc ** 2), 1e-12))
    W = (u[:, :rk] @ vt[:rk, :]) * scale
    return mu_x, mu_y, W


def reconstruct_vectors(Y_hat_c, mu_y, med_total_norm, med_dev_norm, recipe):
    if recipe == "raw":
        return mu_y[None, :] + Y_hat_c
    elif recipe == "norm_match":
        return l2_norm(mu_y[None, :] + Y_hat_c) * med_total_norm
    elif recipe.startswith("radial_s") and not recipe.endswith("_norm"):
        s = float(recipe.split("radial_s")[1])
        return mu_y[None, :] + s * Y_hat_c
    elif recipe.startswith("radial_s") and recipe.endswith("_norm"):
        s = float(recipe.split("radial_s")[1].replace("_norm", ""))
        return l2_norm(mu_y[None, :] + s * Y_hat_c) * med_total_norm
    elif recipe == "dev_match":
        return mu_y[None, :] + l2_norm(Y_hat_c) * med_dev_norm
    elif recipe == "dev_match_norm":
        return l2_norm(mu_y[None, :] + l2_norm(Y_hat_c) * med_dev_norm) * med_total_norm
    elif recipe.startswith("dev_s") and recipe.endswith("_norm"):
        s = float(recipe.split("dev_s")[1].replace("_norm", ""))
        return l2_norm(mu_y[None, :] + l2_norm(Y_hat_c) * (s * med_dev_norm)) * med_total_norm
    elif recipe.startswith("zeromean_s"):
        s = float(recipe.split("zeromean_s")[1])
        return l2_norm(Y_hat_c) * (s * med_total_norm)
    else:
        raise ValueError(f"Unknown recipe: {recipe}")


# ==============================================================================
# PART A: Per-Split Seen-Oracle Readable Pool Verification (all 5 splits x 29 layers)
# ==============================================================================
def verify_per_split_seen_oracle_pools(model, tok, classes, splits, reps_29, layer_names, letter10_ids, null10_cache):
    t0 = time.time()
    print("\n[Part A] Verifying seen-Oracle MCQ readable pool (>=80% cal) independently for each split s=0..4...", flush=True)
    oracle_by_split = {}
    readable_pools = []

    for s, sp in enumerate(splits):
        # Strictly inside split s's 40 seen classes: inner fold 0 (10 stratified seen classes, 2/cat)
        eval_cls = sp["inner_folds"][0]
        c2base = {int(c): i for i, c in enumerate(eval_cls)}
        # 10 rotations per class = 100 clips total; clip i of class c gets rot = i % 10
        eval_y = np.repeat(eval_cls, 10)
        rots = np.tile(np.arange(10), 10)
        true_base = np.array([c2base[int(c)] for c in eval_y], dtype=np.int64)

        curve_s = {}
        pool_s = []
        for li in range(29):
            lname = layer_names[li]
            layer_idx = -1 if li == 0 else li - 1
            vecs = reps_29[li, eval_y]
            raw_al = np.zeros((100, 10), dtype=np.float64)
            cal_al = np.zeros((100, 10), dtype=np.float64)
            for rot in range(10):
                idx = np.flatnonzero(rots == rot)
                rot_cls = eval_cls[rot:] + eval_cls[:rot]
                rot_names = [classes[c] for c in rot_cls]
                pstr = build_prompt_10way(rot_names)
                ckey = tuple(rot_cls)
                if ckey not in null10_cache:
                    null10_cache[ckey] = score_mcq_batched(model, tok, pstr, letter10_ids, None, None)
                ns = null10_cache[ckey]
                sc = score_mcq_batched(model, tok, pstr, letter10_ids, layer_idx, vecs[idx], batch_size=40)
                sc_cal = sc - ns[None, :]
                for r_pos, c in enumerate(rot_cls):
                    bp = c2base[c]
                    raw_al[idx, bp] = sc[:, r_pos]
                    cal_al[idx, bp] = sc_cal[:, r_pos]
            ra = float(np.mean(np.argmax(raw_al, axis=1) == true_base))
            ca = float(np.mean(np.argmax(cal_al, axis=1) == true_base))
            curve_s[lname] = dict(raw=ra, cal=ca)
            if ca >= 0.80:
                pool_s.append(li)

        readable_pools.append(pool_s)
        oracle_by_split[f"split_{s}"] = dict(
            seen_eval_classes=eval_cls,
            readable_indices=pool_s,
            readable_names=[layer_names[i] for i in pool_s],
            curve=curve_s,
        )
        print(
            f"  Split {s}: readable (>=80% cal) = {layer_names[pool_s[0]]}..{layer_names[pool_s[-1]]} "
            f"(count={len(pool_s)}, L14={curve_s['L14']['cal']*100:.0f}%, L15={curve_s['L15']['cal']*100:.0f}%)",
            flush=True,
        )

    print(f"[Part A] Done in {time.time()-t0:.1f}s", flush=True)
    return oracle_by_split, readable_pools


# ==============================================================================
# PART B: Per-Split Nested Seen-Only Qwen CV (Layer + Scaling Recipe)
# ==============================================================================
def eval_recipes_on_inner_folds(model, tok, classes, inner_fold_data, tv_raw, layer_idx, method, lam, recipes, letter10_ids, null10_cache, X, y):
    """Evaluate ALL recipes in `recipes` across 4 inner seen folds (400 clips total, 10/class)
    batching all recipes together per (fold, rot) for 6x speedup with identical outputs!
    """
    R = len(recipes)
    raw_hits_by_rec = [[] for _ in range(R)]
    cal_hits_by_rec = [[] for _ in range(R)]

    for tr_cls, val_cls, tr_idx, val_idx in inner_fold_data:
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[val_idx], y[val_idx]
        Y_tr = tv_raw[y_tr]
        if method == "ridge":
            mu_x, mu_y, W = fit_ridge_raw(X_tr, Y_tr, lam)
        else:
            mu_x, mu_y, W = fit_procrustes_raw(X_tr, Y_tr)

        Y_hat_c = (X_va - mu_x) @ W
        seen_tr_vecs = tv_raw[tr_cls]
        med_tot = float(np.median(np.linalg.norm(seen_tr_vecs, axis=1)))
        med_dev = float(np.median(np.linalg.norm(seen_tr_vecs - mu_y[None, :], axis=1)))
        rec_vecs = [reconstruct_vectors(Y_hat_c, mu_y, med_tot, med_dev, rec) for rec in recipes]

        N = len(val_idx)  # 100
        c2base = {int(c): i for i, c in enumerate(val_cls)}
        per_c = {int(c): 0 for c in val_cls}
        rots = np.zeros(N, dtype=np.int64)
        for i in range(N):
            c = int(y_va[i])
            rots[i] = per_c[c] % 10
            per_c[c] += 1

        raw_al = np.zeros((R, N, 10), dtype=np.float64)
        cal_al = np.zeros((R, N, 10), dtype=np.float64)

        for rot in range(10):
            idx = np.flatnonzero(rots == rot)
            M = len(idx)  # 10
            rot_cls = val_cls[rot:] + val_cls[:rot]
            rot_names = [classes[c] for c in rot_cls]
            pstr = build_prompt_10way(rot_names)
            ckey = tuple(rot_cls)
            if ckey not in null10_cache:
                null10_cache[ckey] = score_mcq_batched(model, tok, pstr, letter10_ids, None, None)
            ns = null10_cache[ckey]

            stacked = np.concatenate([rv[idx] for rv in rec_vecs], axis=0)  # (R*M, 3584)
            sc_all = score_mcq_batched(model, tok, pstr, letter10_ids, layer_idx, stacked, batch_size=max(80, R * M))
            sc_all = sc_all.reshape(R, M, 10)
            sc_cal_all = sc_all - ns[None, None, :]

            for r_pos, c in enumerate(rot_cls):
                bp = c2base[c]
                raw_al[:, idx, bp] = sc_all[:, :, r_pos]
                cal_al[:, idx, bp] = sc_cal_all[:, :, r_pos]

        true_base = np.array([c2base[int(c)] for c in y_va], dtype=np.int64)
        for r in range(R):
            raw_hits_by_rec[r].append(float(np.mean(np.argmax(raw_al[r], axis=1) == true_base)))
            cal_hits_by_rec[r].append(float(np.mean(np.argmax(cal_al[r], axis=1) == true_base)))

    out = {}
    for r, rec in enumerate(recipes):
        out[rec] = dict(raw=float(np.mean(raw_hits_by_rec[r])), cal=float(np.mean(cal_hits_by_rec[r])))
    return out


def run_per_split_nested_qwen_cv(model, tok, classes, splits, X_dict, y, reps_29, layer_names, step1_sum, readable_pools, letter10_ids, null10_cache):
    t0 = time.time()
    print("\n[Part B] Running strictly per-split nested seen-only Qwen CV (both encoders, all 5 splits)...", flush=True)
    cv_results = {}

    # Pre-build deterministic inner fold index tuples per split (10 clips/seen class = 400 clips/split)
    inner_data_by_split = []
    for s, sp in enumerate(splits):
        fd = []
        for f in range(4):
            val_cls = sp["inner_folds"][f]
            tr_cls = [c for c in sp["seen_classes"] if c not in val_cls]
            tr_idx = np.flatnonzero(np.isin(y, tr_cls))
            val_idx = np.concatenate([np.flatnonzero(y == c)[:10] for c in val_cls])
            fd.append((tr_cls, val_cls, tr_idx, val_idx))
        inner_data_by_split.append(fd)

    for enc_name in ["dasheng", "songmae"]:
        X = X_dict[enc_name]
        s1_enc = step1_sum["encoders"][enc_name]
        best_lam_mat = np.array(s1_enc["best_lam_by_split_layer"], dtype=np.float64)
        inner_r_mat = np.array(s1_enc["inner_ridge_cv_by_split_layer"], dtype=np.float64)
        inner_p_mat = np.array(s1_enc["inner_proc_cv_by_split_layer"], dtype=np.float64)

        enc_cv = dict(splits=[])
        for s in range(5):
            ts = time.time()
            pool_s = readable_pools[s]
            # Rank strictly inside split s's own verified readable pool
            r_top3 = sorted(pool_s, key=lambda i: -inner_r_mat[s, i])[:3]
            p_top3 = sorted(pool_s, key=lambda i: -inner_p_mat[s, i])[:3]

            # 1) Ridge: sweep top-3 readable layers x HIDDEN_RECIPES + embed_tokens x EMBED_RECIPES
            r_cand_res = {}
            for li in r_top3:
                ln = layer_names[li]
                lidx = -1 if li == 0 else li - 1
                lam = float(best_lam_mat[s, li])
                recs = EMBED_RECIPES if li == 0 else HIDDEN_RECIPES
                r_cand_res[ln] = dict(
                    li=li, lam=lam, cpu_inner_cv=float(inner_r_mat[s, li]),
                    recipes=eval_recipes_on_inner_folds(
                        model, tok, classes, inner_data_by_split[s], reps_29[li], lidx, "ridge", lam, recs, letter10_ids, null10_cache, X, y
                    ),
                )
            r_emb_res = eval_recipes_on_inner_folds(
                model, tok, classes, inner_data_by_split[s], reps_29[0], -1, "ridge", float(best_lam_mat[s, 0]), EMBED_RECIPES, letter10_ids, null10_cache, X, y
            )

            # Pick best (L*, recipe*) for nested_qwen_ridge across top3_read(s) x recipes
            best_r_tuple = None
            for ln, d in r_cand_res.items():
                for rec, sc in d["recipes"].items():
                    key = (sc["cal"], sc["raw"], d["cpu_inner_cv"])
                    if best_r_tuple is None or key > best_r_tuple[0]:
                        best_r_tuple = (key, dict(layer_name=ln, li=d["li"], lam=d["lam"], recipe=rec, qwen_inner_cal=sc["cal"], qwen_inner_raw=sc["raw"], cpu_inner_cv=d["cpu_inner_cv"]))
            nested_r_choice = best_r_tuple[1]

            # Also pick best recipe at CPU #1 readable layer (nested_qwen_cpuL1_ridge)
            ln_r1 = layer_names[r_top3[0]]
            d_r1 = r_cand_res[ln_r1]
            best_r1_rec = max(d_r1["recipes"].items(), key=lambda kv: (kv[1]["cal"], kv[1]["raw"]))
            cpuL1_r_choice = dict(layer_name=ln_r1, li=d_r1["li"], lam=d_r1["lam"], recipe=best_r1_rec[0], qwen_inner_cal=best_r1_rec[1]["cal"], qwen_inner_raw=best_r1_rec[1]["raw"], cpu_inner_cv=d_r1["cpu_inner_cv"])

            # Best recipe for embed_tokens Ridge strictly on split s
            best_remb = max(r_emb_res.items(), key=lambda kv: (kv[1]["cal"], kv[1]["raw"]))
            emb_r_choice = dict(layer_name="embed_tokens", li=0, lam=float(best_lam_mat[s, 0]), recipe=best_remb[0], qwen_inner_cal=best_remb[1]["cal"], qwen_inner_raw=best_remb[1]["raw"])

            # 2) Procrustes: sweep top-3 readable layers x HIDDEN_RECIPES + embed_tokens x EMBED_RECIPES
            p_cand_res = {}
            for li in p_top3:
                ln = layer_names[li]
                lidx = -1 if li == 0 else li - 1
                recs = EMBED_RECIPES if li == 0 else HIDDEN_RECIPES
                p_cand_res[ln] = dict(
                    li=li, cpu_inner_cv=float(inner_p_mat[s, li]),
                    recipes=eval_recipes_on_inner_folds(
                        model, tok, classes, inner_data_by_split[s], reps_29[li], lidx, "procrustes", None, recs, letter10_ids, null10_cache, X, y
                    ),
                )
            p_emb_res = eval_recipes_on_inner_folds(
                model, tok, classes, inner_data_by_split[s], reps_29[0], -1, "procrustes", None, EMBED_RECIPES, letter10_ids, null10_cache, X, y
            )

            best_p_tuple = None
            for ln, d in p_cand_res.items():
                for rec, sc in d["recipes"].items():
                    key = (sc["cal"], sc["raw"], d["cpu_inner_cv"])
                    if best_p_tuple is None or key > best_p_tuple[0]:
                        best_p_tuple = (key, dict(layer_name=ln, li=d["li"], lam=None, recipe=rec, qwen_inner_cal=sc["cal"], qwen_inner_raw=sc["raw"], cpu_inner_cv=d["cpu_inner_cv"]))
            nested_p_choice = best_p_tuple[1]

            best_pemb = max(p_emb_res.items(), key=lambda kv: (kv[1]["cal"], kv[1]["raw"]))
            emb_p_choice = dict(layer_name="embed_tokens", li=0, lam=None, recipe=best_pemb[0], qwen_inner_cal=best_pemb[1]["cal"], qwen_inner_raw=best_pemb[1]["raw"])

            enc_cv["splits"].append(
                dict(
                    split=s,
                    ridge_top3_candidates=r_cand_res,
                    ridge_embed_candidates=r_emb_res,
                    nested_qwen_ridge=nested_r_choice,
                    nested_qwen_cpuL1_ridge=cpuL1_r_choice,
                    qwen_embed_ridge=emb_r_choice,
                    proc_top3_candidates=p_cand_res,
                    proc_embed_candidates=p_emb_res,
                    nested_qwen_procrustes=nested_p_choice,
                    qwen_embed_procrustes=emb_p_choice,
                )
            )
            print(
                f"  [{enc_name:7s}] Split {s} ({time.time()-ts:.1f}s) | "
                f"Ridge nested=({nested_r_choice['layer_name']}, lam={nested_r_choice['lam']}, {nested_r_choice['recipe']}, inner_cal={nested_r_choice['qwen_inner_cal']*100:.1f}%) "
                f"cpuL1=({cpuL1_r_choice['layer_name']}, {cpuL1_r_choice['recipe']}, {cpuL1_r_choice['qwen_inner_cal']*100:.1f}%) "
                f"emb=({emb_r_choice['recipe']}, {emb_r_choice['qwen_inner_cal']*100:.1f}%) | "
                f"Proc nested=({nested_p_choice['layer_name']}, {nested_p_choice['recipe']}, {nested_p_choice['qwen_inner_cal']*100:.1f}%)",
                flush=True,
            )
        cv_results[enc_name] = enc_cv

    print(f"[Part B] Done in {time.time()-t0:.1f}s", flush=True)
    return cv_results


# ==============================================================================
# Helper: Build mapped vectors for all 5 splits from per-split choices
# ==============================================================================
def build_vectors_per_split(X, y, splits, reps_29, method, choice_by_split, shuffle_seed=None):
    """choice_by_split: list of 5 dicts with keys li, lam, recipe."""
    vecs_by_split = []
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    for s, sp in enumerate(splits):
        ch = choice_by_split[s]
        tv_raw = reps_29[ch["li"]]
        X_tr = X[sp["seen_idx"]]
        y_tr = y[sp["seen_idx"]]
        X_te = X[sp["unseen_idx"]]

        if rng is not None:
            seen_arr = np.array(sp["seen_classes"], dtype=np.int64)
            shuf = rng.permutation(seen_arr)
            cmap = {int(o): int(f) for o, f in zip(seen_arr, shuf)}
            y_tr_fit = np.array([cmap[int(c)] for c in y_tr], dtype=np.int64)
        else:
            y_tr_fit = y_tr

        Y_tr = tv_raw[y_tr_fit]
        if method == "ridge":
            mu_x, mu_y, W = fit_ridge_raw(X_tr, Y_tr, float(ch["lam"]))
        else:
            mu_x, mu_y, W = fit_procrustes_raw(X_tr, Y_tr)

        Y_hat_c = (X_te - mu_x) @ W
        seen_vecs = tv_raw[sp["seen_classes"]]
        med_tot = float(np.median(np.linalg.norm(seen_vecs, axis=1)))
        med_dev = float(np.median(np.linalg.norm(seen_vecs - mu_y[None, :], axis=1)))
        vecs_by_split.append(reconstruct_vectors(Y_hat_c, mu_y, med_tot, med_dev, ch["recipe"]))
    return vecs_by_split


# ==============================================================================
# PART C: Full 10-Way Unseen Evaluation (returns exact (2000, 10) raw & cal arrays!)
# ==============================================================================
def eval_10way_per_split_layers(model, tok, classes, splits, y, vecs_by_split, layer_idx_by_split, letter10_ids, null10_cache):
    """Evaluate across all 5 splits where each split s can have its own layer_idx_by_split[s].
    Returns raw_scores_2000 (2000, 10) and cal_scores_2000 (2000, 10), columns aligned to clip's split unseen_classes!
    """
    raw_2000 = np.zeros((2000, 10), dtype=np.float64)
    cal_2000 = np.zeros((2000, 10), dtype=np.float64)

    for s, sp in enumerate(splits):
        eval_cls = sp["unseen_classes"]
        c2base = {int(c): i for i, c in enumerate(eval_cls)}
        unseen_idx = sp["unseen_idx"]
        eval_y = y[unseen_idx]
        N = len(eval_y)
        lidx = layer_idx_by_split[s]

        per_c = {int(c): 0 for c in eval_cls}
        rots = np.zeros(N, dtype=np.int64)
        for i in range(N):
            c = int(eval_y[i])
            rots[i] = per_c[c] % 10
            per_c[c] += 1

        raw_al = np.zeros((N, 10), dtype=np.float64)
        cal_al = np.zeros((N, 10), dtype=np.float64)

        for rot in range(10):
            idx = np.flatnonzero(rots == rot)
            rot_cls = eval_cls[rot:] + eval_cls[:rot]
            rot_names = [classes[c] for c in rot_cls]
            pstr = build_prompt_10way(rot_names)
            ckey = tuple(rot_cls)
            if ckey not in null10_cache:
                null10_cache[ckey] = score_mcq_batched(model, tok, pstr, letter10_ids, None, None)
            ns = null10_cache[ckey]

            if lidx is None:
                sc = np.tile(ns[None, :], (len(idx), 1))
            else:
                sc = score_mcq_batched(model, tok, pstr, letter10_ids, lidx, vecs_by_split[s][idx], batch_size=40)
            sc_cal = sc - ns[None, :]

            for r_pos, c in enumerate(rot_cls):
                bp = c2base[c]
                raw_al[idx, bp] = sc[:, r_pos]
                cal_al[idx, bp] = sc_cal[:, r_pos]

        raw_2000[unseen_idx] = raw_al
        cal_2000[unseen_idx] = cal_al

    return raw_2000, cal_2000


def eval_10way_5shuffles_batched(model, tok, classes, splits, X, y, reps_29, method, choice_by_split, letter10_ids, null10_cache, base_seed):
    """Run 5 independent seen-label shuffles across all 5 splits, batching all 5 shuffles together per (split, rot)!"""
    vecs_5 = [build_vectors_per_split(X, y, splits, reps_29, method, choice_by_split, shuffle_seed=base_seed + r * 31) for r in range(5)]
    raw_5 = np.zeros((5, 2000, 10), dtype=np.float64)
    cal_5 = np.zeros((5, 2000, 10), dtype=np.float64)

    for s, sp in enumerate(splits):
        eval_cls = sp["unseen_classes"]
        c2base = {int(c): i for i, c in enumerate(eval_cls)}
        unseen_idx = sp["unseen_idx"]
        eval_y = y[unseen_idx]
        N = len(eval_y)
        li = choice_by_split[s]["li"]
        lidx = -1 if li == 0 else li - 1

        per_c = {int(c): 0 for c in eval_cls}
        rots = np.zeros(N, dtype=np.int64)
        for i in range(N):
            c = int(eval_y[i])
            rots[i] = per_c[c] % 10
            per_c[c] += 1

        raw_al = np.zeros((5, N, 10), dtype=np.float64)
        cal_al = np.zeros((5, N, 10), dtype=np.float64)

        for rot in range(10):
            idx = np.flatnonzero(rots == rot)
            M = len(idx)  # 40
            rot_cls = eval_cls[rot:] + eval_cls[:rot]
            rot_names = [classes[c] for c in rot_cls]
            pstr = build_prompt_10way(rot_names)
            ckey = tuple(rot_cls)
            if ckey not in null10_cache:
                null10_cache[ckey] = score_mcq_batched(model, tok, pstr, letter10_ids, None, None)
            ns = null10_cache[ckey]

            stacked = np.concatenate([vecs_5[r][s][idx] for r in range(5)], axis=0)  # (200, 3584)
            sc_all = score_mcq_batched(model, tok, pstr, letter10_ids, lidx, stacked, batch_size=100).reshape(5, M, 10)
            sc_cal = sc_all - ns[None, None, :]

            for r_pos, c in enumerate(rot_cls):
                bp = c2base[c]
                raw_al[:, idx, bp] = sc_all[:, :, r_pos]
                cal_al[:, idx, bp] = sc_cal[:, :, r_pos]

        raw_5[:, unseen_idx, :] = raw_al
        cal_5[:, unseen_idx, :] = cal_al

    return raw_5, cal_5


# ==============================================================================
# PART D: Dedicated 2-Way Pair-Alone Qwen Evaluation (all 25 pairs, AB & BA orders!)
# ==============================================================================
def eval_2way_pairs_alone(model, tok, classes, splits, y, vecs_by_split, layer_idx_by_split, letter2_ids, null2_cache):
    """Evaluate all 25 same-category pairs (80 clips/pair = 2,000 clips total) on BOTH orders (AB and BA).
    Returns dict of (2000,) arrays (sign convention: positive favors c1 = smaller class id in pair, negative favors c2):
      - d_AB: logit(A) - logit(B) under order (A=c1, B=c2)
      - d_BA: logit(B) - logit(A) under order (A=c2, B=c1)
      - raw_bal: 0.5 * (d_AB + d_BA)
      - cal_bal: raw_bal - null_bias  (where null_bias = 0.5 * (d_AB_null + d_BA_null))
      - null_bias: per-clip null bias of its pair
    """
    d_AB_2000 = np.zeros(2000, dtype=np.float64)
    d_BA_2000 = np.zeros(2000, dtype=np.float64)
    raw_bal_2000 = np.zeros(2000, dtype=np.float64)
    cal_bal_2000 = np.zeros(2000, dtype=np.float64)
    null_bias_2000 = np.zeros(2000, dtype=np.float64)

    for s, sp in enumerate(splits):
        unseen_idx = sp["unseen_idx"]
        eval_y = y[unseen_idx]
        lidx = layer_idx_by_split[s]

        for g, (c1, c2) in enumerate(sp["pairs"]):
            local_mask = np.isin(eval_y, [c1, c2])
            local_pos = np.flatnonzero(local_mask)
            global_idx = unseen_idx[local_pos]
            assert len(global_idx) == 80

            n1, n2 = classes[c1], classes[c2]
            p_AB = build_prompt_2way(n1, n2)
            p_BA = build_prompt_2way(n2, n1)

            for key, pstr in [((c1, c2), p_AB), ((c2, c1), p_BA)]:
                if key not in null2_cache:
                    null2_cache[key] = score_mcq_batched(model, tok, pstr, letter2_ids, None, None)

            ns_AB = null2_cache[(c1, c2)]  # [logitA(c1), logitB(c2)]
            ns_BA = null2_cache[(c2, c1)]  # [logitA(c2), logitB(c1)]
            d_AB_null = float(ns_AB[0] - ns_AB[1])
            d_BA_null = float(ns_BA[1] - ns_BA[0])
            nb = 0.5 * (d_AB_null + d_BA_null)

            if lidx is None:
                d_AB = np.full(80, d_AB_null, dtype=np.float64)
                d_BA = np.full(80, d_BA_null, dtype=np.float64)
            else:
                vecs_pair = vecs_by_split[s][local_pos]
                sc_AB = score_mcq_batched(model, tok, p_AB, letter2_ids, lidx, vecs_pair, batch_size=80)
                sc_BA = score_mcq_batched(model, tok, p_BA, letter2_ids, lidx, vecs_pair, batch_size=80)
                d_AB = sc_AB[:, 0] - sc_AB[:, 1]
                d_BA = sc_BA[:, 1] - sc_BA[:, 0]

            rb = 0.5 * (d_AB + d_BA)
            cb = rb - nb
            d_AB_2000[global_idx] = d_AB
            d_BA_2000[global_idx] = d_BA
            raw_bal_2000[global_idx] = rb
            cal_bal_2000[global_idx] = cb
            null_bias_2000[global_idx] = nb

    return dict(d_AB=d_AB_2000, d_BA=d_BA_2000, raw_bal=raw_bal_2000, cal_bal=cal_bal_2000, null_bias=null_bias_2000)


def eval_2way_5shuffles_batched(model, tok, classes, splits, X, y, reps_29, method, choice_by_split, letter2_ids, null2_cache, base_seed):
    """Run 5 independent shuffles on all 25 pairs (AB & BA orders), batching all 5 shuffles together (400 clips/pair-order)!"""
    vecs_5 = [build_vectors_per_split(X, y, splits, reps_29, method, choice_by_split, shuffle_seed=base_seed + r * 31) for r in range(5)]
    d_AB_5 = np.zeros((5, 2000), dtype=np.float64)
    d_BA_5 = np.zeros((5, 2000), dtype=np.float64)
    raw_5 = np.zeros((5, 2000), dtype=np.float64)
    cal_5 = np.zeros((5, 2000), dtype=np.float64)

    for s, sp in enumerate(splits):
        unseen_idx = sp["unseen_idx"]
        eval_y = y[unseen_idx]
        li = choice_by_split[s]["li"]
        lidx = -1 if li == 0 else li - 1

        for g, (c1, c2) in enumerate(sp["pairs"]):
            local_pos = np.flatnonzero(np.isin(eval_y, [c1, c2]))
            global_idx = unseen_idx[local_pos]
            n1, n2 = classes[c1], classes[c2]
            p_AB = build_prompt_2way(n1, n2)
            p_BA = build_prompt_2way(n2, n1)

            for key, pstr in [((c1, c2), p_AB), ((c2, c1), p_BA)]:
                if key not in null2_cache:
                    null2_cache[key] = score_mcq_batched(model, tok, pstr, letter2_ids, None, None)
            ns_AB = null2_cache[(c1, c2)]
            ns_BA = null2_cache[(c2, c1)]
            nb = 0.5 * ((ns_AB[0] - ns_AB[1]) + (ns_BA[1] - ns_BA[0]))

            stacked = np.concatenate([vecs_5[r][s][local_pos] for r in range(5)], axis=0)  # (400, 3584)
            sc_AB = score_mcq_batched(model, tok, p_AB, letter2_ids, lidx, stacked, batch_size=160).reshape(5, 80, 2)
            sc_BA = score_mcq_batched(model, tok, p_BA, letter2_ids, lidx, stacked, batch_size=160).reshape(5, 80, 2)
            d_AB = sc_AB[:, :, 0] - sc_AB[:, :, 1]
            d_BA = sc_BA[:, :, 1] - sc_BA[:, :, 0]
            rb = 0.5 * (d_AB + d_BA)
            cb = rb - nb

            d_AB_5[:, global_idx] = d_AB
            d_BA_5[:, global_idx] = d_BA
            raw_5[:, global_idx] = rb
            cal_5[:, global_idx] = cb

    return dict(d_AB=d_AB_5, d_BA=d_BA_5, raw_bal=raw_5, cal_bal=cal_5)


def quick_10w_acc(scores_2000, y, splits):
    hits = []
    for sp in splits:
        unseen = sp["unseen_classes"]
        c2l = {int(c): i for i, c in enumerate(unseen)}
        idx = sp["unseen_idx"]
        tl = np.array([c2l[int(c)] for c in y[idx]])
        hits.append(float(np.mean(np.argmax(scores_2000[idx], axis=1) == tl)))
    return float(np.mean(hits))


def quick_2w_acc(score_2000, y, splits):
    """score_2000 > 0 favors c1 (y % 10 < 5), < 0 favors c2 (y % 10 >= 5)."""
    is_c1 = (y % 10) < 5
    correct = np.where(score_2000 > 0, is_c1, np.where(score_2000 < 0, ~is_c1, 0.5)).astype(np.float64)
    return float(np.mean(correct))


def main():
    t0 = time.time()
    X_dict, y, classes = load_esc50()
    splits = make_5_splits(y)
    reps_npz = np.load(REPS_PATH, allow_pickle=True)
    reps_29 = reps_npz["prompt_ctx"].astype(np.float64)
    layer_names = [str(x) for x in reps_npz["layer_names"]]
    step1_sum = json.loads(STEP1_SUMMARY_PATH.read_text())

    print(f"[step2] Loading {MODEL_REPO} in bfloat16 on CUDA (offline cache)...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_REPO)
    model = AutoModelForCausalLM.from_pretrained(MODEL_REPO, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    letter10_ids = [tok.encode(L, add_special_tokens=False)[0] for L in "ABCDEFGHIJ"]
    letter2_ids = [tok.encode(L, add_special_tokens=False)[0] for L in "AB"]
    null10_cache = {}
    null2_cache = {}

    # Part A: Verify per-split seen-Oracle readable pool
    oracle_by_split, readable_pools = verify_per_split_seen_oracle_pools(
        model, tok, classes, splits, reps_29, layer_names, letter10_ids, null10_cache
    )

    # Part B: Per-split nested seen-only Qwen CV
    cv_results = run_per_split_nested_qwen_cv(
        model, tok, classes, splits, X_dict, y, reps_29, layer_names, step1_sum, readable_pools, letter10_ids, null10_cache
    )

    # Save Part A & B immediately as checkpoint before Part C & D!
    meta_out = dict(
        per_split_seen_oracle=oracle_by_split,
        per_split_nested_qwen_cv=cv_results,
    )
    (OUT_DIR / "step2_nested_selection.json").write_text(json.dumps(meta_out, indent=2) + "\n")
    print(f"[step2] Saved checkpoint step2_nested_selection.json", flush=True)

    # Part C & D: Evaluate 10-way unseen AND 2-way pair-alone across all 5 splits (2,000 clips)
    scores_10w = {}
    scores_2w = {}

    # 1) Shared controls: Null audio, Oracle embed, Oracle at Dasheng nested L*(s), Oracle at SongMAE nested L*(s)
    print("\n[Part C & D] Evaluating Shared Null Audio & Oracle Controls (10-way & 2-way pair-alone)...", flush=True)
    r10, c10 = eval_10way_per_split_layers(model, tok, classes, splits, y, None, [None] * 5, letter10_ids, null10_cache)
    scores_10w["shared__qwen_null_audio__raw"] = r10.astype(np.float32)
    scores_10w["shared__qwen_null_audio__cal"] = c10.astype(np.float32)
    d2_null = eval_2way_pairs_alone(model, tok, classes, splits, y, None, [None] * 5, letter2_ids, null2_cache)
    for k, arr in d2_null.items():
        scores_2w[f"shared__qwen_null_audio__{k}"] = arr.astype(np.float32)
    print(
        f"  [shared null_audio] 10w: raw={quick_10w_acc(r10,y,splits)*100:.2f}% cal={quick_10w_acc(c10,y,splits)*100:.2f}% | "
        f"2w: AB={quick_2w_acc(d2_null['d_AB'],y,splits)*100:.2f}% BA={quick_2w_acc(d2_null['d_BA'],y,splits)*100:.2f}% "
        f"raw_bal={quick_2w_acc(d2_null['raw_bal'],y,splits)*100:.2f}% cal_bal={quick_2w_acc(d2_null['cal_bal'],y,splits)*100:.2f}%",
        flush=True,
    )

    oracle_layer_sets = [
        ("qwen_oracle_embed", [0] * 5),
        ("qwen_oracle_dasheng_nested", [cv_results["dasheng"]["splits"][s]["nested_qwen_ridge"]["li"] for s in range(5)]),
        ("qwen_oracle_songmae_nested", [cv_results["songmae"]["splits"][s]["nested_qwen_ridge"]["li"] for s in range(5)]),
    ]
    for oname, li_list in oracle_layer_sets:
        lidx_list = [-1 if li == 0 else li - 1 for li in li_list]
        ovecs = [reps_29[li_list[s], y[splits[s]["unseen_idx"]]] for s in range(5)]
        r10, c10 = eval_10way_per_split_layers(model, tok, classes, splits, y, ovecs, lidx_list, letter10_ids, null10_cache)
        scores_10w[f"shared__{oname}__raw"] = r10.astype(np.float32)
        scores_10w[f"shared__{oname}__cal"] = c10.astype(np.float32)
        d2 = eval_2way_pairs_alone(model, tok, classes, splits, y, ovecs, lidx_list, letter2_ids, null2_cache)
        for k, arr in d2.items():
            scores_2w[f"shared__{oname}__{k}"] = arr.astype(np.float32)
        print(
            f"  [shared {oname:26s}] 10w: raw={quick_10w_acc(r10,y,splits)*100:.2f}% cal={quick_10w_acc(c10,y,splits)*100:.2f}% | "
            f"2w: raw_bal={quick_2w_acc(d2['raw_bal'],y,splits)*100:.2f}% cal_bal={quick_2w_acc(d2['cal_bal'],y,splits)*100:.2f}%",
            flush=True,
        )

    # 2) Real arms + 5-shuffle controls for BOTH Dasheng and SongMAE
    for enc_name in ["dasheng", "songmae"]:
        t_enc = time.time()
        X = X_dict[enc_name]
        s1_enc = step1_sum["encoders"][enc_name]
        cv_sp = cv_results[enc_name]["splits"]
        best_lam_mat = np.array(s1_enc["best_lam_by_split_layer"], dtype=np.float64)
        gl_name = s1_enc["global_Lstar_name"]
        gl_li = layer_names.index(gl_name)

        choices_nested_r = [cv_sp[s]["nested_qwen_ridge"] for s in range(5)]
        choices_nested_p = [cv_sp[s]["nested_qwen_procrustes"] for s in range(5)]
        choices_cpuL1_r = [cv_sp[s]["nested_qwen_cpuL1_ridge"] for s in range(5)]
        choices_emb_r = [cv_sp[s]["qwen_embed_ridge"] for s in range(5)]
        choices_emb_p = [cv_sp[s]["qwen_embed_procrustes"] for s in range(5)]
        choices_global_r = [
            dict(layer_name=gl_name, li=gl_li, lam=float(best_lam_mat[s, gl_li]), recipe="radial_s2.0_norm")
            for s in range(5)
        ]

        arm_configs = [
            ("nested_qwen_ridge", "ridge", choices_nested_r),
            ("nested_qwen_procrustes", "procrustes", choices_nested_p),
            ("nested_qwen_cpuL1_ridge", "ridge", choices_cpuL1_r),
            (f"qwen_global_{gl_name}_ridge", "ridge", choices_global_r),
            ("qwen_embed_ridge", "ridge", choices_emb_r),
            ("qwen_embed_procrustes", "procrustes", choices_emb_p),
        ]

        print(f"\n[Part C & D] === {enc_name.upper()} (10-way unseen + 2-way pair-alone, 2,000 clips) ===", flush=True)
        for aname, meth, ch_list in arm_configs:
            lidx_list = [-1 if ch["li"] == 0 else ch["li"] - 1 for ch in ch_list]
            vecs = build_vectors_per_split(X, y, splits, reps_29, meth, ch_list, shuffle_seed=None)

            r10, c10 = eval_10way_per_split_layers(model, tok, classes, splits, y, vecs, lidx_list, letter10_ids, null10_cache)
            scores_10w[f"{enc_name}__{aname}__raw"] = r10.astype(np.float32)
            scores_10w[f"{enc_name}__{aname}__cal"] = c10.astype(np.float32)

            d2 = eval_2way_pairs_alone(model, tok, classes, splits, y, vecs, lidx_list, letter2_ids, null2_cache)
            for k, arr in d2.items():
                scores_2w[f"{enc_name}__{aname}__{k}"] = arr.astype(np.float32)

            print(
                f"  {aname:26s} | 10w: raw={quick_10w_acc(r10,y,splits)*100:5.2f}% cal={quick_10w_acc(c10,y,splits)*100:5.2f}% | "
                f"2w-alone: raw_bal={quick_2w_acc(d2['raw_bal'],y,splits)*100:5.2f}% cal_bal={quick_2w_acc(d2['cal_bal'],y,splits)*100:5.2f}% "
                f"(AB={quick_2w_acc(d2['d_AB'],y,splits)*100:5.2f}% BA={quick_2w_acc(d2['d_BA'],y,splits)*100:5.2f}%)",
                flush=True,
            )

        # 5-shuffle controls for nested_qwen_ridge AND qwen_embed_ridge (10-way AND 2-way pair-alone!)
        for sname, ch_list, bseed in [
            ("shuffled_nested_qwen_ridge", choices_nested_r, 61001 if enc_name == "dasheng" else 71001),
            ("shuffled_qwen_embed_ridge", choices_emb_r, 62001 if enc_name == "dasheng" else 72001),
        ]:
            r10_5, c10_5 = eval_10way_5shuffles_batched(model, tok, classes, splits, X, y, reps_29, "ridge", ch_list, letter10_ids, null10_cache, bseed)
            scores_10w[f"{enc_name}__{sname}__raw"] = r10_5.astype(np.float32)
            scores_10w[f"{enc_name}__{sname}__cal"] = c10_5.astype(np.float32)

            d2_5 = eval_2way_5shuffles_batched(model, tok, classes, splits, X, y, reps_29, "ridge", ch_list, letter2_ids, null2_cache, bseed)
            for k, arr in d2_5.items():
                scores_2w[f"{enc_name}__{sname}__{k}"] = arr.astype(np.float32)

            m10_c = np.mean([quick_10w_acc(c10_5[r], y, splits) for r in range(5)])
            m2_rb = np.mean([quick_2w_acc(d2_5["raw_bal"][r], y, splits) for r in range(5)])
            m2_cb = np.mean([quick_2w_acc(d2_5["cal_bal"][r], y, splits) for r in range(5)])
            print(
                f"  {sname:26s} (5x) | 10w cal={m10_c*100:5.2f}% | 2w-alone: raw_bal={m2_rb*100:5.2f}% cal_bal={m2_cb*100:5.2f}%",
                flush=True,
            )
        print(f"[{enc_name}] Finished Part C & D in {time.time()-t_enc:.1f}s", flush=True)

    np.savez_compressed(OUT_DIR / "step2_qwen_10way_scores.npz", **scores_10w)
    np.savez_compressed(OUT_DIR / "step2_qwen_2way_scores.npz", **scores_2w)
    print(f"\n[step2] All done in {time.time()-t0:.1f}s -> saved step2_qwen_10way_scores.npz & step2_qwen_2way_scores.npz!", flush=True)


if __name__ == "__main__":
    main()
