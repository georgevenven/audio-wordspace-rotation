"""Stage 4 (Single Frozen Qwen2.5-7B-Instruct Run at the Best Strictly Synthetic-CV Operating Point):
- Selects (encoder, M*, layer L*, lambda*, radial scaling recipe*) STRICTLY via held-out SYNTHETIC concept
  validation (ZERO peeking at real ESC-50 labels or audio!).
- Fits the single closed-form Ridge map on M* audited non-ESC-50 AudioLDM2 concepts (ZERO real training audio!).
- Evaluates frozen Qwen2.5-7B-Instruct ONCE on real ESC-50 (leakage-free separate centering using
  mu_real_unlabeled = mean(X_real[other_40_classes]) per split):
    1. 5 canonical rotating 10-way unseen ESC-50 splits (2,000 real clips, 10-way / 5-way / 2-way sliced)
    2. Dedicated 2-way pair-alone on all 25 same-category pairs (2,000 real clips, AB + BA balanced & null-calibrated)
    3. Matched 5-shuffle synthetic control (same M* synthetic concepts with shuffled concept names)
    4. Null / Zero-Audio baseline
- Saves:
    - stage4_qwen_best_point.json
    - predictions_stage4_10way_per_clip.csv
    - predictions_stage4_2way_per_clip.csv
"""
import csv
import json
import os
import time
from pathlib import Path

BASE_DIR = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT_DIR = BASE_DIR / "beans_bridge" / "concept_scaling_tta"
QWEN_CACHE = BASE_DIR / "beans_bridge" / "icl_alignment" / "_hf_cache"
REAL_QWEN_REF_PATH = BASE_DIR / "beans_bridge" / "zero_example_align" / "nested_and_decomp_results.json"

os.environ["HF_HOME"] = str(QWEN_CACHE)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common_scaling import (
    CAT_NAMES,
    READABLE_INDICES,
    decompose_10way_scores,
    fit_ridge_svd,
    l2_norm,
    load_esc50,
    make_5_splits,
    paired_wilcoxon,
    save_json,
    summarize_decomp,
    unit_stats,
    wilcoxon_vs_const,
)

MODEL_REPO = "Qwen/Qwen2.5-7B-Instruct"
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


def select_best_layer_and_recipe_strictly_synthetic(
    model, tok, X_synth, synth_cid, concepts_300, synth_reps_16, read_names, top3_candidates, letter10_ids
):
    """Strictly ZERO-PEEKING selection of (L*, lam*, recipe*) using held-out SYNTHETIC concepts ONLY!
    Holds out 50 synthetic concepts (5 disjoint 10-way MCQ groups, 4 clips/concept = 200 synthetic val clips),
    fits Ridge on the remaining 250 synthetic concepts, and evaluates frozen Qwen across top-3 synthetic-CV layers
    x scaling recipes (batching all recipes together per group+rotation).
    """
    t0 = time.time()
    rng = np.random.default_rng(20261223)
    perm = rng.permutation(300)
    val_cids = perm[:50]
    tr_cids = perm[50:]
    val_groups = [sorted(int(c) for c in val_cids[g * 10 : (g + 1) * 10]) for g in range(5)]

    tr_mask = np.isin(synth_cid, tr_cids)
    X_tr = X_synth[tr_mask]
    c_tr = synth_cid[tr_mask]

    null_cache = {}
    sweep_log = {}
    best_key = None
    best_cfg = None

    print(
        f"[Stage 4 Synth-Only Selection] Sweeping top-3 synthetic-CV layers {[c['layer_name'] for c in top3_candidates]} "
        f"on 50 held-out synthetic concepts (200 clips, 5 x 10-way groups)...",
        flush=True,
    )

    for cand in top3_candidates:
        li = cand["li"]
        ln = cand["layer_name"]
        lam = float(cand["lam"])
        lidx = -1 if li == 0 else li - 1
        recipes = EMBED_RECIPES if li == 0 else HIDDEN_RECIPES

        tv_raw = synth_reps_16[li]  # (300, 3584)
        mu_x, mu_y, W = fit_ridge_svd(X_tr, tv_raw[c_tr], lam)
        tr_vecs = tv_raw[tr_cids]
        med_tot = float(np.median(np.linalg.norm(tr_vecs, axis=1)))
        med_dev = float(np.median(np.linalg.norm(tr_vecs - mu_y[None, :], axis=1)))

        R = len(recipes)
        raw_hits = [[] for _ in range(R)]
        cal_hits = [[] for _ in range(R)]

        for grp in val_groups:
            g_mask = np.isin(synth_cid, grp)
            X_va = X_synth[g_mask]
            c_va = synth_cid[g_mask]
            Y_hat_c = (X_va - mu_x) @ W
            rec_vecs = [reconstruct_vectors(Y_hat_c, mu_y, med_tot, med_dev, rec) for rec in recipes]

            c2base = {int(c): i for i, c in enumerate(grp)}
            # 4 clips per concept -> assign rotations 0, 2, 5, 7 deterministically
            rot_slots = [0, 2, 5, 7]
            per_c = {int(c): 0 for c in grp}
            rots = np.zeros(len(c_va), dtype=np.int64)
            for i, c in enumerate(c_va):
                rots[i] = rot_slots[per_c[int(c)] % 4]
                per_c[int(c)] += 1

            raw_al = np.zeros((R, len(c_va), 10), dtype=np.float64)
            cal_al = np.zeros((R, len(c_va), 10), dtype=np.float64)

            for rot in rot_slots:
                idx = np.flatnonzero(rots == rot)
                M = len(idx)
                rot_cids = grp[rot:] + grp[:rot]
                rot_names = [concepts_300[c] for c in rot_cids]
                pstr = build_prompt_10way(rot_names)
                ckey = tuple(rot_cids)
                if ckey not in null_cache:
                    null_cache[ckey] = score_mcq_batched(model, tok, pstr, letter10_ids, None, None)
                ns = null_cache[ckey]
                stacked = np.concatenate([rv[idx] for rv in rec_vecs], axis=0)
                sc_all = score_mcq_batched(model, tok, pstr, letter10_ids, lidx, stacked, batch_size=max(80, R * M)).reshape(R, M, 10)
                sc_cal = sc_all - ns[None, None, :]
                for r_pos, c in enumerate(rot_cids):
                    bp = c2base[c]
                    raw_al[:, idx, bp] = sc_all[:, :, r_pos]
                    cal_al[:, idx, bp] = sc_cal[:, :, r_pos]

            true_base = np.array([c2base[int(c)] for c in c_va], dtype=np.int64)
            for r in range(R):
                raw_hits[r].append(float(np.mean(np.argmax(raw_al[r], axis=1) == true_base)))
                cal_hits[r].append(float(np.mean(np.argmax(cal_al[r], axis=1) == true_base)))

        rec_scores = {}
        for r, rec in enumerate(recipes):
            ra = float(np.mean(raw_hits[r]))
            ca = float(np.mean(cal_hits[r]))
            rec_scores[rec] = dict(synth_val_10w_raw=ra, synth_val_10w_cal=ca)
            key = (ca, ra, cand["inner_synth_cv_acc"])
            if best_key is None or key > best_key:
                best_key = key
                best_cfg = dict(
                    layer_name=ln,
                    li=li,
                    layer_idx=lidx,
                    lam=lam,
                    recipe=rec,
                    synth_val_10w_cal=ca,
                    synth_val_10w_raw=ra,
                    inner_synth_cv_acc=cand["inner_synth_cv_acc"],
                    inner_synth_cv_marg=cand["inner_synth_cv_marg"],
                )
        sweep_log[ln] = dict(lam=lam, inner_synth_cv_acc=cand["inner_synth_cv_acc"], recipes=rec_scores)
        best_r_l = max(rec_scores.items(), key=lambda kv: (kv[1]["synth_val_10w_cal"], kv[1]["synth_val_10w_raw"]))
        print(
            f"  Layer {ln:4s} (lam={lam}, cpu_synth_cv={cand['inner_synth_cv_acc']*100:.2f}%): "
            f"best recipe={best_r_l[0]} -> synth-val 10w cal={best_r_l[1]['synth_val_10w_cal']*100:.1f}% "
            f"(raw={best_r_l[1]['synth_val_10w_raw']*100:.1f}%)",
            flush=True,
        )

    print(
        f"[Stage 4 Synth-Only Selection] WINNER ({time.time()-t0:.1f}s): "
        f"L*={best_cfg['layer_name']}, lam*={best_cfg['lam']}, recipe*={best_cfg['recipe']} "
        f"(held-out synth 10w cal={best_cfg['synth_val_10w_cal']*100:.1f}%, raw={best_cfg['synth_val_10w_raw']*100:.1f}%)",
        flush=True,
    )
    return best_cfg, sweep_log


def build_real_esc_injected_vectors(X_synth, synth_cid, synth_reps_L, X_real, splits, lam, recipe, shuffle_seed=None):
    """Fit single Ridge map on all 300 synthetic concepts (1,200 clips) and map real ESC-50 clips
    per split using strictly leakage-free separate centering (mu_real_unlabeled = mean(X_real[other_40_classes])).
    """
    if shuffle_seed is not None:
        rng = np.random.default_rng(shuffle_seed)
        perm = rng.permutation(300)
        y_fit_cid = perm[synth_cid]
    else:
        y_fit_cid = synth_cid

    mu_synth, mu_y, W = fit_ridge_svd(X_synth, synth_reps_L[y_fit_cid], float(lam))
    med_tot = float(np.median(np.linalg.norm(synth_reps_L, axis=1)))
    med_dev = float(np.median(np.linalg.norm(synth_reps_L - mu_y[None, :], axis=1)))

    vecs_by_split = []
    for sp in splits:
        mu_real_unlabeled = X_real[sp["seen_idx"]].mean(axis=0)  # ZERO unseen test clips!
        Y_hat_c = (X_real[sp["unseen_idx"]] - mu_real_unlabeled) @ W
        vecs_by_split.append(reconstruct_vectors(Y_hat_c, mu_y, med_tot, med_dev, recipe))
    return vecs_by_split


def eval_10way_esc50(model, tok, classes, splits, y_real, vecs_by_split, layer_idx, letter10_ids, null10_cache):
    raw_2000 = np.zeros((2000, 10), dtype=np.float64)
    cal_2000 = np.zeros((2000, 10), dtype=np.float64)

    for s, sp in enumerate(splits):
        eval_cls = sp["unseen_classes"]
        c2base = {int(c): i for i, c in enumerate(eval_cls)}
        unseen_idx = sp["unseen_idx"]
        eval_y = y_real[unseen_idx]
        N = len(eval_y)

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

            if layer_idx is None:
                sc = np.tile(ns[None, :], (len(idx), 1))
            else:
                sc = score_mcq_batched(model, tok, pstr, letter10_ids, layer_idx, vecs_by_split[s][idx], batch_size=40)
            sc_cal = sc - ns[None, :]
            for r_pos, c in enumerate(rot_cls):
                bp = c2base[c]
                raw_al[idx, bp] = sc[:, r_pos]
                cal_al[idx, bp] = sc_cal[:, r_pos]

        raw_2000[unseen_idx] = raw_al
        cal_2000[unseen_idx] = cal_al
    return raw_2000, cal_2000


def eval_2way_esc50(model, tok, classes, splits, y_real, vecs_by_split, layer_idx, letter2_ids, null2_cache):
    d_AB_2000 = np.zeros(2000, dtype=np.float64)
    d_BA_2000 = np.zeros(2000, dtype=np.float64)
    raw_bal_2000 = np.zeros(2000, dtype=np.float64)
    cal_bal_2000 = np.zeros(2000, dtype=np.float64)
    null_bias_2000 = np.zeros(2000, dtype=np.float64)

    for s, sp in enumerate(splits):
        unseen_idx = sp["unseen_idx"]
        eval_y = y_real[unseen_idx]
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
            d_AB_null = float(ns_AB[0] - ns_AB[1])
            d_BA_null = float(ns_BA[1] - ns_BA[0])
            nb = 0.5 * (d_AB_null + d_BA_null)

            if layer_idx is None:
                d_AB = np.full(80, d_AB_null, dtype=np.float64)
                d_BA = np.full(80, d_BA_null, dtype=np.float64)
            else:
                vecs_pair = vecs_by_split[s][local_pos]
                sc_AB = score_mcq_batched(model, tok, p_AB, letter2_ids, layer_idx, vecs_pair, batch_size=80)
                sc_BA = score_mcq_batched(model, tok, p_BA, letter2_ids, layer_idx, vecs_pair, batch_size=80)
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


def summarize_2way_pair_alone(d2, y_real, splits):
    is_c1 = (y_real % 10) < 5
    out = {}
    pair_vecs = {}
    for key in ["d_AB", "d_BA", "raw_bal", "cal_bal"]:
        sc = d2[key]
        hits = np.where(sc > 0, is_c1, np.where(sc < 0, ~is_c1, 0.5)).astype(np.float64)
        pair_acc = np.zeros(25, dtype=np.float64)
        cls_acc = np.zeros(50, dtype=np.float64)
        for c in range(50):
            cls_acc[c] = float(np.mean(hits[y_real == c]))
        for s, sp in enumerate(splits):
            for g, (c1, c2) in enumerate(sp["pairs"]):
                pair_acc[s * 5 + g] = float(np.mean(hits[np.isin(y_real, [c1, c2])]))
        st25 = unit_stats(pair_acc, seed=44)
        st25["p_vs_50"] = wilcoxon_vs_const(pair_acc, 0.5)
        st50 = unit_stats(cls_acc, seed=55)
        out[key] = dict(n25=st25, n50=st50, per_pair=[float(x) for x in pair_acc])
        pair_vecs[key] = pair_acc
    return out, pair_vecs


def main():
    t0 = time.time()
    s3 = json.loads((OUT_DIR / "stage3_synth300_scaling.json").read_text())
    X_real_dict, y_real, fold_real, files_real, classes = load_esc50()
    splits = make_5_splits(y_real)

    f300 = np.load(OUT_DIR / "audioldm2_300concepts_feats.npz", allow_pickle=True)
    synth_cid = f300["concept_id"].astype(np.int64)
    concepts_300 = [str(c) for c in f300["concepts"]]
    q300 = np.load(OUT_DIR / "qwen_300concepts_reps.npz", allow_pickle=True)
    synth_reps_16 = q300["prompt_ctx"].astype(np.float64)
    read_names = [str(x) for x in q300["layer_names"]]

    # 1. Strictly zero-peeking encoder selection from Stage 3 synthetic-only 5-fold CV at M=300!
    enc_synth_cv = {}
    for enc_name in ["dasheng", "songmae"]:
        ms = s3["encoders"][enc_name]["by_M"]["M300"]["m300_selected"]
        enc_synth_cv[enc_name] = dict(
            inner_acc=ms["ridge_nested_inner_acc"],
            inner_marg=ms["ridge_nested_inner_marg"],
            top_layer=ms["ridge_nested_layer"],
        )
    best_enc = max(["dasheng", "songmae"], key=lambda e: (enc_synth_cv[e]["inner_acc"], enc_synth_cv[e]["inner_marg"]))
    print(f"[Stage 4] Strictly synthetic-CV encoder comparison at M=300: {enc_synth_cv} -> WINNER: {best_enc.upper()}", flush=True)

    # Top-3 readable layers strictly ranked by M=300 synthetic-only 5-fold CV (ZERO ESC-50 peeking!)
    lc = s3["encoders"][best_enc]["m300_layer_curve"]
    ranked_layers = sorted(
        [
            dict(
                li=read_names.index(ln),
                layer_name=ln,
                lam=float(d["best_lam"]),
                inner_synth_cv_acc=float(d["inner_synth_cv_acc"]),
                inner_synth_cv_marg=float(d["inner_synth_cv_marg"]),
            )
            for ln, d in lc.items()
        ],
        key=lambda x: -(x["inner_synth_cv_acc"] + 0.05 * x["inner_synth_cv_marg"]),
    )
    top3_candidates = ranked_layers[:3]

    X_synth = f300[best_enc].astype(np.float64)
    X_real = X_real_dict[best_enc]

    # 2. Load frozen Qwen2.5-7B-Instruct ONCE (offline cache)
    print(f"[Stage 4] Loading {MODEL_REPO} in bfloat16 on CUDA (offline cache)...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_REPO)
    model = AutoModelForCausalLM.from_pretrained(MODEL_REPO, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    letter10_ids = [tok.encode(L, add_special_tokens=False)[0] for L in "ABCDEFGHIJ"]
    letter2_ids = [tok.encode(L, add_special_tokens=False)[0] for L in "AB"]

    # 3. Strictly synthetic-only Qwen validation for (L*, lam*, recipe*)
    best_cfg, synth_val_sweep = select_best_layer_and_recipe_strictly_synthetic(
        model, tok, X_synth, synth_cid, concepts_300, synth_reps_16, read_names, top3_candidates, letter10_ids
    )

    li_star = best_cfg["li"]
    lidx_star = best_cfg["layer_idx"]
    lam_star = best_cfg["lam"]
    recipe_star = best_cfg["recipe"]
    synth_reps_L = synth_reps_16[li_star]

    null10_cache = {}
    null2_cache = {}

    # 4. Evaluate Null / Zero-Audio baseline on ESC-50 (10-way & 2-way pair-alone)
    print("\n[Stage 4] Evaluating Null / Zero-Audio baseline on real ESC-50 (2,000 clips)...", flush=True)
    r10_null, c10_null = eval_10way_esc50(model, tok, classes, splits, y_real, None, None, letter10_ids, null10_cache)
    d2_null = eval_2way_esc50(model, tok, classes, splits, y_real, None, None, letter2_ids, null2_cache)
    dec10_null_raw = decompose_10way_scores(r10_null, y_real, splits, catsum_mode="softmax")
    dec10_null_cal = decompose_10way_scores(c10_null, y_real, splits, catsum_mode="softmax")
    s2_null, _ = summarize_2way_pair_alone(d2_null, y_real, splits)

    # 5. Evaluate BEST SYNTHETIC POINT (M*=300, ZERO real training audio!) on real ESC-50
    print(
        f"[Stage 4] Evaluating SINGLE BEST SYNTHETIC POINT ({best_enc}, M=300, {best_cfg['layer_name']}, "
        f"lam={lam_star}, {recipe_star}) on real ESC-50 (10-way & 2-way pair-alone)...",
        flush=True,
    )
    vecs_best = build_real_esc_injected_vectors(X_synth, synth_cid, synth_reps_L, X_real, splits, lam_star, recipe_star, shuffle_seed=None)
    r10_best, c10_best = eval_10way_esc50(model, tok, classes, splits, y_real, vecs_best, lidx_star, letter10_ids, null10_cache)
    d2_best = eval_2way_esc50(model, tok, classes, splits, y_real, vecs_best, lidx_star, letter2_ids, null2_cache)

    dec10_best_raw = decompose_10way_scores(r10_best, y_real, splits, catsum_mode="softmax")
    dec10_best_cal = decompose_10way_scores(c10_best, y_real, splits, catsum_mode="softmax")
    s2_best, pv2_best = summarize_2way_pair_alone(d2_best, y_real, splits)

    print(
        f"  [BEST SYNTH M=300] 10w: cal={dec10_best_cal['acc10_cls'].mean()*100:.2f}% (raw={dec10_best_raw['acc10_cls'].mean()*100:.2f}%) | "
        f"5w(pred/sum): cal={dec10_best_cal['cat5_pred_cls'].mean()*100:.2f}%/{dec10_best_cal['cat5_sum_cls'].mean()*100:.2f}% | "
        f"2w-sliced: cal={dec10_best_cal['acc2_pair'].mean()*100:.2f}% | "
        f"2w-pair-alone: cal_bal={s2_best['cal_bal']['n25']['mean']*100:.2f}% raw_bal={s2_best['raw_bal']['n25']['mean']*100:.2f}% "
        f"(AB={s2_best['d_AB']['n25']['mean']*100:.2f}% BA={s2_best['d_BA']['n25']['mean']*100:.2f}%)",
        flush=True,
    )

    # 6. Evaluate Matched 5-Shuffle Synthetic Control (same M=300 synthetic concepts, shuffled names)
    print("[Stage 4] Evaluating Matched 5-Shuffle Synthetic Control (10-way & 2-way pair-alone)...", flush=True)
    shuf_10_cal_cls = np.zeros((5, 50), dtype=np.float64)
    shuf_10_raw_cls = np.zeros((5, 50), dtype=np.float64)
    shuf_5_cal_cls = np.zeros((5, 50), dtype=np.float64)
    shuf_2s_cal_pair = np.zeros((5, 25), dtype=np.float64)
    shuf_2a_cal_pair = np.zeros((5, 25), dtype=np.float64)
    shuf_2a_raw_pair = np.zeros((5, 25), dtype=np.float64)

    for k in range(5):
        vecs_s = build_real_esc_injected_vectors(
            X_synth, synth_cid, synth_reps_L, X_real, splits, lam_star, recipe_star, shuffle_seed=81001 + k * 37
        )
        r10_s, c10_s = eval_10way_esc50(model, tok, classes, splits, y_real, vecs_s, lidx_star, letter10_ids, null10_cache)
        d2_s = eval_2way_esc50(model, tok, classes, splits, y_real, vecs_s, lidx_star, letter2_ids, null2_cache)
        dr = decompose_10way_scores(r10_s, y_real, splits, catsum_mode="softmax")
        dc = decompose_10way_scores(c10_s, y_real, splits, catsum_mode="softmax")
        _, pv2_s = summarize_2way_pair_alone(d2_s, y_real, splits)
        shuf_10_raw_cls[k] = dr["acc10_cls"]
        shuf_10_cal_cls[k] = dc["acc10_cls"]
        shuf_5_cal_cls[k] = dc["cat5_pred_cls"]
        shuf_2s_cal_pair[k] = dc["acc2_pair"]
        shuf_2a_cal_pair[k] = pv2_s["cal_bal"]
        shuf_2a_raw_pair[k] = pv2_s["raw_bal"]

    shuf_summary = dict(
        n_shuffles=5,
        top1_10way_cal=unit_stats(shuf_10_cal_cls.mean(axis=0), seed=11),
        top1_10way_raw=unit_stats(shuf_10_raw_cls.mean(axis=0), seed=12),
        cat5_pred_cal=unit_stats(shuf_5_cal_cls.mean(axis=0), seed=22),
        way2_sliced_cal_n25=unit_stats(shuf_2s_cal_pair.mean(axis=0), seed=33),
        way2_pair_alone_cal_n25=unit_stats(shuf_2a_cal_pair.mean(axis=0), seed=44),
        way2_pair_alone_raw_n25=unit_stats(shuf_2a_raw_pair.mean(axis=0), seed=45),
    )
    print(
        f"  [5-SHUFFLE SYNTH] 10w cal={shuf_summary['top1_10way_cal']['mean']*100:.2f}% | "
        f"5w cal={shuf_summary['cat5_pred_cal']['mean']*100:.2f}% | "
        f"2w-sliced={shuf_summary['way2_sliced_cal_n25']['mean']*100:.2f}% | "
        f"2w-pair-alone cal={shuf_summary['way2_pair_alone_cal_n25']['mean']*100:.2f}%",
        flush=True,
    )

    # 7. Paired Wilcoxon tests vs 5-shuffle synthetic control & vs chance
    vs_shuf_tests = dict(
        top1_10way_cal_delta=float(np.mean(dec10_best_cal["acc10_cls"] - shuf_10_cal_cls.mean(axis=0))),
        top1_10way_cal_p_n50=paired_wilcoxon(dec10_best_cal["acc10_cls"], shuf_10_cal_cls.mean(axis=0)),
        top1_10way_raw_delta=float(np.mean(dec10_best_raw["acc10_cls"] - shuf_10_raw_cls.mean(axis=0))),
        top1_10way_raw_p_n50=paired_wilcoxon(dec10_best_raw["acc10_cls"], shuf_10_raw_cls.mean(axis=0)),
        cat5_pred_cal_delta=float(np.mean(dec10_best_cal["cat5_pred_cls"] - shuf_5_cal_cls.mean(axis=0))),
        cat5_pred_cal_p_n50=paired_wilcoxon(dec10_best_cal["cat5_pred_cls"], shuf_5_cal_cls.mean(axis=0)),
        way2_sliced_cal_delta=float(np.mean(dec10_best_cal["acc2_pair"] - shuf_2s_cal_pair.mean(axis=0))),
        way2_sliced_cal_p_n25=paired_wilcoxon(dec10_best_cal["acc2_pair"], shuf_2s_cal_pair.mean(axis=0)),
        way2_pair_alone_cal_delta=float(np.mean(pv2_best["cal_bal"] - shuf_2a_cal_pair.mean(axis=0))),
        way2_pair_alone_cal_p_n25=paired_wilcoxon(pv2_best["cal_bal"], shuf_2a_cal_pair.mean(axis=0)),
        way2_pair_alone_raw_delta=float(np.mean(pv2_best["raw_bal"] - shuf_2a_raw_pair.mean(axis=0))),
        way2_pair_alone_raw_p_n25=paired_wilcoxon(pv2_best["raw_bal"], shuf_2a_raw_pair.mean(axis=0)),
    )

    # 8. Load Real-Audio 40-class Qwen headline reference for direct side-by-side comparison
    real_ref = {}
    vs_real_ref_tests = {}
    if REAL_QWEN_REF_PATH.exists():
        rr = json.loads(REAL_QWEN_REF_PATH.read_text())
        for en in ["dasheng", "songmae"]:
            e10 = rr["encoders"][en]["qwen_10way"]["nested_qwen_ridge"]
            e2 = rr["encoders"][en]["qwen_2way_alone"]["nested_qwen_ridge"]
            real_ref[en] = dict(
                top1_10way_cal=e10["cal"]["top1_10way"]["mean"],
                top1_10way_cal_se=e10["cal"]["top1_10way"]["se"],
                top1_10way_cal_ci95=e10["cal"]["top1_10way"]["ci95"],
                top1_10way_raw=e10["raw"]["top1_10way"]["mean"],
                cat5_pred_cal=e10["cal"]["cat5_from_pred"]["mean"],
                cat5_pred_cal_se=e10["cal"]["cat5_from_pred"]["se"],
                way2_sliced_cal=e10["cal"]["way2_from_10way_n25"]["mean"],
                way2_sliced_cal_se=e10["cal"]["way2_from_10way_n25"]["se"],
                way2_pair_alone_cal=e2["cal_bal"]["n25"]["mean"],
                way2_pair_alone_cal_se=e2["cal_bal"]["n25"]["se"],
                way2_pair_alone_cal_ci95=e2["cal_bal"]["n25"]["ci95"],
                way2_pair_alone_raw=e2["raw_bal"]["n25"]["mean"],
                way2_pair_alone_raw_se=e2["raw_bal"]["n25"]["se"],
            )
            if en == best_enc:
                r10_vals = np.array(e10["cal"]["top1_10way"]["values"], dtype=np.float64)
                r5_vals = np.array(e10["cal"]["cat5_from_pred"]["values"], dtype=np.float64)
                r2s_vals = np.array(e10["cal"]["way2_from_10way_n25"]["values"], dtype=np.float64)
                r2a_cal_vals = np.array(e2["cal_bal"]["n25"]["values"], dtype=np.float64)
                r2a_raw_vals = np.array(e2["raw_bal"]["n25"]["values"], dtype=np.float64)
                vs_real_ref_tests = dict(
                    vs_encoder=en,
                    delta_10way_cal=float(np.mean(dec10_best_cal["acc10_cls"] - r10_vals)),
                    p_10way_cal_n50=paired_wilcoxon(dec10_best_cal["acc10_cls"], r10_vals),
                    delta_5way_cal=float(np.mean(dec10_best_cal["cat5_pred_cls"] - r5_vals)),
                    p_5way_cal_n50=paired_wilcoxon(dec10_best_cal["cat5_pred_cls"], r5_vals),
                    delta_2way_sliced_cal=float(np.mean(dec10_best_cal["acc2_pair"] - r2s_vals)),
                    p_2way_sliced_cal_n25=paired_wilcoxon(dec10_best_cal["acc2_pair"], r2s_vals),
                    delta_2way_pair_alone_cal=float(np.mean(pv2_best["cal_bal"] - r2a_cal_vals)),
                    p_2way_pair_alone_cal_n25=paired_wilcoxon(pv2_best["cal_bal"], r2a_cal_vals),
                    delta_2way_pair_alone_raw=float(np.mean(pv2_best["raw_bal"] - r2a_raw_vals)),
                    p_2way_pair_alone_raw_n25=paired_wilcoxon(pv2_best["raw_bal"], r2a_raw_vals),
                )

    # 9. Save per-clip CSVs (predictions_stage4_10way_per_clip.csv & predictions_stage4_2way_per_clip.csv)
    csv10_path = OUT_DIR / "predictions_stage4_10way_per_clip.csv"
    with csv10_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "condition", "clip_idx", "file", "split", "true_class_id", "true_class_name", "true_cat_id", "true_cat_name",
            "unseen_classes", "pred_10w_raw", "hit_10w_raw", "pred_10w_cal", "hit_10w_cal",
            "hit_5w_pred_cal", "hit_2w_sliced_cal", "raw_scores_10", "cal_scores_10",
        ])
        for cond_name, r10, c10 in [
            (f"synth300_{best_enc}_{best_cfg['layer_name']}", r10_best, c10_best),
            ("null_zero_audio", r10_null, c10_null),
        ]:
            for s, sp in enumerate(splits):
                unseen = sp["unseen_classes"]
                c2l = {int(c): i for i, c in enumerate(unseen)}
                for idx in sp["unseen_idx"]:
                    tc = int(y_real[idx])
                    tl = c2l[tc]
                    twin_l = tl ^ 1
                    sr = r10[idx]
                    sc = c10[idx]
                    pr_l = int(np.argmax(sr))
                    pc_l = int(np.argmax(sc))
                    m2 = sc[tl] - sc[twin_l]
                    h2 = 1.0 if m2 > 0 else (0.0 if m2 < 0 else 0.5)
                    w.writerow([
                        cond_name, int(idx), files_real[idx], s, tc, classes[tc], tc // 10, CAT_NAMES[tc // 10],
                        "|".join(classes[c] for c in unseen),
                        classes[unseen[pr_l]], int(pr_l == tl),
                        classes[unseen[pc_l]], int(pc_l == tl),
                        int((unseen[pc_l] // 10) == (tc // 10)),
                        h2,
                        " ".join(f"{x:.4f}" for x in sr),
                        " ".join(f"{x:.4f}" for x in sc),
                    ])

    csv2_path = OUT_DIR / "predictions_stage4_2way_per_clip.csv"
    with csv2_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "condition", "clip_idx", "file", "split", "pair_id", "category_name", "c1_name", "c2_name",
            "true_class_name", "true_is_c1", "d_AB", "d_BA", "raw_bal", "null_bias", "cal_bal",
            "hit_raw_bal", "hit_cal_bal",
        ])
        for cond_name, d2 in [
            (f"synth300_{best_enc}_{best_cfg['layer_name']}", d2_best),
            ("null_zero_audio", d2_null),
        ]:
            for s, sp in enumerate(splits):
                for g, (c1, c2) in enumerate(sp["pairs"]):
                    pid = s * 5 + g
                    for idx in np.flatnonzero(np.isin(y_real, [c1, c2])):
                        tc = int(y_real[idx])
                        is_c1 = int(tc == c1)
                        rb = float(d2["raw_bal"][idx])
                        cb = float(d2["cal_bal"][idx])
                        hr = 1.0 if (rb > 0 and is_c1) or (rb < 0 and not is_c1) else (0.5 if rb == 0 else 0.0)
                        hc = 1.0 if (cb > 0 and is_c1) or (cb < 0 and not is_c1) else (0.5 if cb == 0 else 0.0)
                        w.writerow([
                            cond_name, int(idx), files_real[idx], s, pid, CAT_NAMES[g], classes[c1], classes[c2],
                            classes[tc], is_c1, f"{d2['d_AB'][idx]:.4f}", f"{d2['d_BA'][idx]:.4f}",
                            f"{rb:.4f}", f"{d2['null_bias'][idx]:.4f}", f"{cb:.4f}", hr, hc,
                        ])

    # Pair-level breakdown table for Stage 4
    pairs_breakdown = []
    for s, sp in enumerate(splits):
        for g, (c1, c2) in enumerate(sp["pairs"]):
            pid = s * 5 + g
            pairs_breakdown.append(
                dict(
                    pair_id=pid,
                    split=s,
                    category=CAT_NAMES[g],
                    pair_label=f"{classes[c1]} vs {classes[c2]}",
                    way2_sliced_cal=float(dec10_best_cal["acc2_pair"][pid]),
                    way2_pair_alone_raw_bal=float(pv2_best["raw_bal"][pid]),
                    way2_pair_alone_cal_bal=float(pv2_best["cal_bal"][pid]),
                    null_bias=float(d2_best["null_bias"][np.flatnonzero(y_real == c1)[0]]),
                )
            )

    out = dict(
        description="Stage 4: Single Frozen Qwen2.5-7B-Instruct Run at Strictly Synthetic-CV Selected Best Operating Point (ZERO real training audio!)",
        selection=dict(
            encoder_synth_cv_at_M300=enc_synth_cv,
            selected_encoder=best_enc,
            M_star=300,
            top3_synth_cpu_layers=top3_candidates,
            best_operating_point=best_cfg,
            synth_only_qwen_validation_sweep=synth_val_sweep,
        ),
        best_synthetic_point=dict(
            qwen_10way_cal=summarize_decomp(dec10_best_cal),
            qwen_10way_raw=summarize_decomp(dec10_best_raw),
            qwen_2way_pair_alone=s2_best,
            pairs_25_breakdown=pairs_breakdown,
        ),
        shuffled_5x_synthetic_control=shuf_summary,
        null_zero_audio=dict(
            qwen_10way_cal=summarize_decomp(dec10_null_cal),
            qwen_10way_raw=summarize_decomp(dec10_null_raw),
            qwen_2way_pair_alone=s2_null,
        ),
        paired_tests_best_vs_5shuffle=vs_shuf_tests,
        paired_tests_best_vs_real_audio_40class=vs_real_ref_tests,
        real_audio_40class_qwen_reference=real_ref,
        elapsed_seconds=round(time.time() - t0, 1),
    )
    save_json(OUT_DIR / "stage4_qwen_best_point.json", out)
    print(f"\n[Stage 4 DONE] Saved stage4_qwen_best_point.json & CSVs in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
