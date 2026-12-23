"""Phase 3:
1) All-29-layer Qwen Oracle text-injection read-out curve on Split 0's 10 SEEN classes.
2) Strictly SEEN-CLASS-ONLY selection of injection hyperparameters (prompt format A vs B,
   and scaling / norm_match / radial scale / zero-mean recipe) on Split 0's 40 SEEN classes
   via inner 4-fold seen-class CV (ZERO unseen peeking!).
"""
import json
import os
import time
from pathlib import Path

BASE_DIR = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT_DIR = BASE_DIR / "beans_bridge" / "zero_example_align"
HF_CACHE = BASE_DIR / "beans_bridge" / "icl_alignment" / "_hf_cache"

os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

MODEL_REPO = "Qwen/Qwen2.5-7B-Instruct"
FEATS_PATH = BASE_DIR / "esc" / "feats.npz"
REPS_PATH = OUT_DIR / "all_layers_class_reps.npz"
PHASE2_PATH = OUT_DIR / "phase2_cpu_results.json"

PREFIX_STR = "You hear a single sound:"
PLACEHOLDER = " something"


def l2_norm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def load_data(encoder="dasheng"):
    z = np.load(FEATS_PATH, allow_pickle=True)
    raw = z[encoder].astype(np.float64).mean(axis=1)
    X = l2_norm(raw)
    y = z["target"].astype(np.int64)
    classes = [str(c).replace("_", " ") for c in z["classes"]]
    return X, y, classes


def build_prompt_a(option_names, suffix="Answer with only the letter:\n"):
    letters = "ABCDEFGHIJ"
    opts = "\n".join(f"{letters[i]}. {name}" for i, name in enumerate(option_names))
    return (
        f"{PREFIX_STR}{PLACEHOLDER}.\n"
        f"Which of the following 10 sounds is this?\n"
        f"{opts}\n"
        f"{suffix}"
    )


def build_prompt_b_prefix(option_names):
    opts = ", ".join(option_names)
    return (
        f"{PREFIX_STR}{PLACEHOLDER}.\n"
        f"Possible sounds: {opts}.\n"
        f"The sound is"
    )


def find_placeholder_pos(tok, ids):
    pref_ids = tok.encode(PREFIX_STR, add_special_tokens=False)
    assert ids[: len(pref_ids)] == pref_ids
    return len(pref_ids)


def make_batch_layer_hook(pos, vec_batch_t):
    """Hook for model.model.layers[L]; replaces hidden state at token `pos` with vec_batch_t (B, D)."""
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


def clone_dynamic_cache(cache):
    """Create a fresh DynamicCache cloning key/value tensors so continuation calls don't mutate it."""
    new_cache = DynamicCache()
    # transformers 4.57 DynamicCache stores .layers[i].keys / .values OR .key_cache / .value_cache
    if hasattr(cache, "key_cache") and len(cache.key_cache) > 0:
        for l_idx in range(len(cache.key_cache)):
            new_cache.update(cache.key_cache[l_idx].clone(), cache.value_cache[l_idx].clone(), l_idx)
    else:
        for l_idx, layer in enumerate(cache.layers):
            new_cache.update(layer.keys.clone(), layer.values.clone(), l_idx)
    return new_cache


@torch.no_grad()
def score_prompt_a_batched(model, tok, prompt_str, letter_ids, layer_idx, vecs_np, batch_size=40):
    """Score (N, 10) logits for a single prompt template with N injected vectors.
    layer_idx: None (null, returns (10,)), -1 (embed_tokens), 0..27 (model.model.layers[layer_idx]).
    """
    ids = tok.encode(prompt_str, add_special_tokens=False)
    pos = find_placeholder_pos(tok, ids)
    letter_t = torch.tensor(letter_ids, dtype=torch.long, device=model.device)

    if layer_idx is None:
        inp = torch.tensor([ids], dtype=torch.long, device=model.device)
        out = model(input_ids=inp, use_cache=False)
        return out.logits[0, -1, letter_t].float().cpu().numpy().astype(np.float64)

    N = vecs_np.shape[0]
    scores = np.zeros((N, 10), dtype=np.float64)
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


@torch.no_grad()
def score_prompt_b_batched(model, tok, pref_str, option_names, layer_idx, vecs_np, batch_size=40):
    """Score (N, 10) length-normalized log-probs of ' ' + option_names for a single prefix template."""
    pref_ids = tok.encode(pref_str, add_special_tokens=False)
    pos = find_placeholder_pos(tok, pref_ids)
    cont_ids_list = []
    for cname in option_names:
        full_ids = tok.encode(f"{pref_str} {cname}", add_special_tokens=False)
        assert full_ids[: len(pref_ids)] == pref_ids
        cont_ids_list.append(full_ids[len(pref_ids) :])

    def _run_batch(B, vec_t):
        inp_pref = torch.tensor(pref_ids, dtype=torch.long, device=model.device).unsqueeze(0).expand(B, -1)
        if layer_idx is None:
            pref_out = model(input_ids=inp_pref, use_cache=True)
        elif layer_idx == -1:
            embeds = model.get_input_embeddings()(inp_pref).clone()
            embeds[:, pos, :] = vec_t
            pref_out = model(inputs_embeds=embeds, use_cache=True)
        else:
            handle = model.model.layers[layer_idx].register_forward_hook(make_batch_layer_hook(pos, vec_t))
            try:
                pref_out = model(input_ids=inp_pref, use_cache=True)
            finally:
                handle.remove()

        lp0 = torch.log_softmax(pref_out.logits[:, -1, :].float(), dim=-1)  # (B, V)
        batch_scores = np.zeros((B, len(option_names)), dtype=np.float64)
        for oi, cids in enumerate(cont_ids_list):
            if len(cids) == 1:
                batch_scores[:, oi] = lp0[:, cids[0]].cpu().numpy()
            else:
                kv = clone_dynamic_cache(pref_out.past_key_values)
                cont_inp = torch.tensor(cids[:-1], dtype=torch.long, device=model.device).unsqueeze(0).expand(B, -1)
                cont_out = model(input_ids=cont_inp, past_key_values=kv, use_cache=False)
                lp_sum = lp0[:, cids[0]].clone()
                for j in range(len(cids) - 1):
                    lp_j = torch.log_softmax(cont_out.logits[:, j, :].float(), dim=-1)
                    lp_sum += lp_j[:, cids[j + 1]]
                batch_scores[:, oi] = (lp_sum / len(cids)).cpu().numpy()
        return batch_scores

    if layer_idx is None:
        return _run_batch(1, None)[0]

    N = vecs_np.shape[0]
    scores = np.zeros((N, len(option_names)), dtype=np.float64)
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        vec_t = torch.tensor(vecs_np[start:end], dtype=model.dtype, device=model.device)
        scores[start:end] = _run_batch(end - start, vec_t)
    return scores


def eval_10way_with_rotations(model, tok, classes, eval_classes, eval_vecs, eval_y, layer_idx, prompt_kind, letter_ids, null_cache):
    """Evaluate N clips from `eval_classes` (10 classes) with perfectly balanced cyclic rotations (rot = rank_in_class % 10)."""
    N = len(eval_y)
    eval_classes = list(eval_classes)
    c2base = {int(c): i for i, c in enumerate(eval_classes)}

    # Assign each clip a deterministic cyclic rotation so every class appears equally at every position 0..9
    per_class_counter = {int(c): 0 for c in eval_classes}
    rots = np.zeros(N, dtype=np.int64)
    for i in range(N):
        c = int(eval_y[i])
        rots[i] = per_class_counter[c] % 10
        per_class_counter[c] += 1

    raw_scores_aligned = np.zeros((N, 10), dtype=np.float64)  # columns ordered by eval_classes
    cal_scores_aligned = np.zeros((N, 10), dtype=np.float64)

    for rot in range(10):
        idx = np.flatnonzero(rots == rot)
        if len(idx) == 0:
            continue
        rot_classes = eval_classes[rot:] + eval_classes[:rot]
        rot_names = [classes[c] for c in rot_classes]
        cache_key = (prompt_kind, tuple(rot_classes))

        if prompt_kind == "A":
            pstr = build_prompt_a(rot_names)
            if cache_key not in null_cache:
                null_cache[cache_key] = score_prompt_a_batched(model, tok, pstr, letter_ids, None, None)
            sc = score_prompt_a_batched(model, tok, pstr, letter_ids, layer_idx, eval_vecs[idx])
        else:
            pstr = build_prompt_b_prefix(rot_names)
            if cache_key not in null_cache:
                null_cache[cache_key] = score_prompt_b_batched(model, tok, pstr, rot_names, None, None)
            sc = score_prompt_b_batched(model, tok, pstr, rot_names, layer_idx, eval_vecs[idx])

        ns = null_cache[cache_key]
        sc_cal = sc - ns[None, :]

        # Map rotated columns back to canonical eval_classes order
        for r_pos, c in enumerate(rot_classes):
            base_pos = c2base[c]
            raw_scores_aligned[idx, base_pos] = sc[:, r_pos]
            cal_scores_aligned[idx, base_pos] = sc_cal[:, r_pos]

    true_base = np.array([c2base[int(c)] for c in eval_y], dtype=np.int64)
    raw_acc = float(np.mean(np.argmax(raw_scores_aligned, axis=1) == true_base))
    cal_acc = float(np.mean(np.argmax(cal_scores_aligned, axis=1) == true_base))
    return raw_acc, cal_acc


def run_29layer_oracle_curve(model, tok, classes, reps_29, layer_names, letter_ids):
    """Map Oracle text-injection accuracy across ALL 29 layers on Split 0's 10 SEEN classes."""
    t0 = time.time()
    seen_s0 = [c for c in range(50) if c % 5 != 0]
    # Pick 10 stratified seen classes (2 from each coarse category, same as inner fold 0 of Split 0)
    oracle_cls = []
    for g in range(5):
        cat_seen = [c for c in seen_s0 if 10 * g <= c < 10 * (g + 1)]
        oracle_cls.extend([cat_seen[0], cat_seen[4]])
    oracle_cls = sorted(oracle_cls)
    # Replicate each class 10 times so each class is tested at ALL 10 cyclic option positions!
    eval_y = np.repeat(oracle_cls, 10)

    null_cache = {}
    curve = {}
    print(f"[oracle29] Evaluating 29-layer Oracle read-out on 10 Split-0 SEEN classes (10 rotations each)...", flush=True)
    for li in range(29):
        lname = layer_names[li]
        layer_idx = -1 if li == 0 else li - 1
        vecs = reps_29[li, eval_y].astype(np.float64)
        ra, ca = eval_10way_with_rotations(model, tok, classes, oracle_cls, vecs, eval_y, layer_idx, "A", letter_ids, null_cache)
        rb, cb = eval_10way_with_rotations(model, tok, classes, oracle_cls, vecs, eval_y, layer_idx, "B", letter_ids, null_cache)
        curve[lname] = dict(prompt_A_raw=ra, prompt_A_cal=ca, prompt_B_raw=rb, prompt_B_cal=cb)
    print(f"[oracle29] Done in {time.time()-t0:.1f}s:", flush=True)
    for ln in layer_names:
        c = curve[ln]
        print(f"  {ln:12s} | Prompt A raw={c['prompt_A_raw']*100:5.1f}% cal={c['prompt_A_cal']*100:5.1f}% | Prompt B raw={c['prompt_B_raw']*100:5.1f}% cal={c['prompt_B_cal']*100:5.1f}%", flush=True)
    return curve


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
    """Apply an injection reconstruction recipe using ONLY seen-training statistics."""
    if recipe == "raw":
        return mu_y[None, :] + Y_hat_c
    elif recipe == "norm_match":
        y = mu_y[None, :] + Y_hat_c
        return l2_norm(y) * med_total_norm
    elif recipe.startswith("radial_s") and not recipe.endswith("_norm"):
        s = float(recipe.split("radial_s")[1])
        return mu_y[None, :] + s * Y_hat_c
    elif recipe.startswith("radial_s") and recipe.endswith("_norm"):
        s = float(recipe.split("radial_s")[1].replace("_norm", ""))
        y = mu_y[None, :] + s * Y_hat_c
        return l2_norm(y) * med_total_norm
    elif recipe == "dev_match":
        return mu_y[None, :] + l2_norm(Y_hat_c) * med_dev_norm
    elif recipe == "dev_match_norm":
        y = mu_y[None, :] + l2_norm(Y_hat_c) * med_dev_norm
        return l2_norm(y) * med_total_norm
    elif recipe.startswith("dev_s") and recipe.endswith("_norm"):
        s = float(recipe.split("dev_s")[1].replace("_norm", ""))
        y = mu_y[None, :] + l2_norm(Y_hat_c) * (s * med_dev_norm)
        return l2_norm(y) * med_total_norm
    elif recipe.startswith("zeromean_s"):
        s = float(recipe.split("zeromean_s")[1])
        return l2_norm(Y_hat_c) * (s * med_total_norm)
    else:
        raise ValueError(f"Unknown recipe: {recipe}")


def main():
    t0 = time.time()
    reps_npz = np.load(REPS_PATH, allow_pickle=True)
    reps_29 = reps_npz["prompt_ctx"].astype(np.float64)
    layer_names = [str(x) for x in reps_npz["layer_names"]]
    p2 = json.loads(PHASE2_PATH.read_text())

    X_da, y, classes = load_data("dasheng")
    # Split 0 seen classes ONLY (c % 5 != 0)
    seen_s0 = [c for c in range(50) if c % 5 != 0]
    inner_folds = [[] for _ in range(4)]
    for g in range(5):
        cat_seen = [c for c in seen_s0 if 10 * g <= c < 10 * (g + 1)]
        for f in range(4):
            inner_folds[f].extend([cat_seen[f], cat_seen[f + 4]])
    inner_folds = [sorted(f) for f in inner_folds]

    # Use 10 deterministic clips per held-out seen class across ALL 4 inner folds of Split 0 (400 clips total, 40 seen classes!)
    # That gives 4x better class-level reliability at identical runtime, with ZERO unseen classes touched!
    fold_data = []
    for f in range(4):
        val_cls = inner_folds[f]
        tr_cls = [c for c in seen_s0 if c not in val_cls]
        tr_idx = np.flatnonzero(np.isin(y, tr_cls))
        val_idx_list = []
        for c in val_cls:
            c_idx = np.flatnonzero(y == c)[:10]  # 10 clips per seen class -> 100 clips/fold x 4 folds = 400 clips
            val_idx_list.append(c_idx)
        val_idx = np.concatenate(val_idx_list)
        fold_data.append((tr_cls, val_cls, tr_idx, val_idx))

    print(f"[phase3] Loading {MODEL_REPO} in bfloat16 on CUDA...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_REPO)
    model = AutoModelForCausalLM.from_pretrained(MODEL_REPO, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    letter_ids = [tok.encode(L, add_special_tokens=False)[0] for L in "ABCDEFGHIJ"]

    # Step 1: 29-layer Oracle read-out curve (on Split 0 SEEN classes only)
    oracle29 = run_29layer_oracle_curve(model, tok, classes, reps_29, layer_names, letter_ids)

    # Step 2: Seen-only hyperparameter selection on Split 0's 4 inner seen folds
    # Seen-selected L* for Dasheng from Phase 2:
    Lstar_name = p2["reps"]["prompt_ctx"]["dasheng"]["selection"]["ridge_global_Lstar_name"]
    Lstar_li = layer_names.index(Lstar_name)  # e.g. 9 for L8
    print(f"\n[phase3] Dasheng seen-selected L* = {Lstar_name} (reps index {Lstar_li}); also testing embed_tokens & L14", flush=True)

    # Get Split 0's inner-CV-selected lambda from Phase 2
    lam_embed = p2["reps"]["prompt_ctx"]["dasheng"]["layers"]["embed_tokens"]["ridge"]["best_lam_by_split"][0]
    lam_Lstar = p2["reps"]["prompt_ctx"]["dasheng"]["layers"][Lstar_name]["ridge"]["best_lam_by_split"][0]
    lam_L14 = p2["reps"]["prompt_ctx"]["dasheng"]["layers"]["L14"]["ridge"]["best_lam_by_split"][0]
    print(f"[phase3] Split-0 seen-CV lambdas: embed_tokens={lam_embed}, {Lstar_name}={lam_Lstar}, L14={lam_L14}", flush=True)

    arms = [
        ("ridge_embed", "ridge", 0, -1, lam_embed),
        ("procrustes_embed", "procrustes", 0, -1, None),
        (f"ridge_{Lstar_name}", "ridge", Lstar_li, Lstar_li - 1, lam_Lstar),
        (f"procrustes_{Lstar_name}", "procrustes", Lstar_li, Lstar_li - 1, None),
        ("ridge_L14", "ridge", 15, 14, lam_L14),
        ("procrustes_L14", "procrustes", 15, 14, None),
    ]

    base_recipes = [
        "raw",
        "norm_match",
        "radial_s0.5",
        "radial_s1.5",
        "radial_s2.0",
        "radial_s3.0",
        "radial_s5.0",
        "radial_s2.0_norm",
        "radial_s3.0_norm",
        "radial_s5.0_norm",
        "dev_match",
        "dev_match_norm",
        "dev_s1.5_norm",
        "dev_s2.0_norm",
    ]
    embed_extra = ["zeromean_s0.5", "zeromean_s1.0", "zeromean_s2.0", "zeromean_s3.0"]

    null_cache = {}
    sweep_results = {}

    for arm_name, method, rep_li, layer_idx, lam in arms:
        t_arm = time.time()
        tv_raw = reps_29[rep_li]  # (50, 3584) native scale!
        recipes = base_recipes + (embed_extra if layer_idx == -1 else [])

        # Precompute fitted maps & predictions on the 4 inner seen folds
        fold_preds = []
        for f, (tr_cls, val_cls, tr_idx, val_idx) in enumerate(fold_data):
            X_tr, y_tr = X_da[tr_idx], y[tr_idx]
            X_va, y_va = X_da[val_idx], y[val_idx]
            Y_tr = tv_raw[y_tr]
            if method == "ridge":
                mu_x, mu_y, W = fit_ridge_raw(X_tr, Y_tr, lam)
            else:
                mu_x, mu_y, W = fit_procrustes_raw(X_tr, Y_tr)
            Y_hat_c = (X_va - mu_x) @ W
            seen_tr_vecs = tv_raw[tr_cls]
            med_total_norm = float(np.median(np.linalg.norm(seen_tr_vecs, axis=1)))
            med_dev_norm = float(np.median(np.linalg.norm(seen_tr_vecs - mu_y[None, :], axis=1)))
            fold_preds.append((val_cls, y_va, Y_hat_c, mu_y, med_total_norm, med_dev_norm))

        arm_res = {"prompt_A": {}, "prompt_B": {}}
        # Test all recipes on Prompt A (super fast!) and also test top/core recipes on Prompt B
        for pkind in ["A", "B"]:
            pkey = f"prompt_{pkind}"
            rec_list = recipes if pkind == "A" else [
                "raw", "norm_match", "radial_s2.0", "radial_s3.0", "radial_s5.0",
                "radial_s2.0_norm", "radial_s3.0_norm", "dev_match_norm", "dev_s1.5_norm", "dev_s2.0_norm"
            ] + (["zeromean_s1.0", "zeromean_s2.0"] if layer_idx == -1 else [])

            for rec in rec_list:
                ra_list, ca_list = [], []
                for (val_cls, y_va, Y_hat_c, mu_y, med_tot, med_dev) in fold_preds:
                    inj_vecs = reconstruct_vectors(Y_hat_c, mu_y, med_tot, med_dev, rec)
                    ra, ca = eval_10way_with_rotations(
                        model, tok, classes, val_cls, inj_vecs, y_va, layer_idx, pkind, letter_ids, null_cache
                    )
                    ra_list.append(ra)
                    ca_list.append(ca)
                arm_res[pkey][rec] = dict(
                    raw_top1=float(np.mean(ra_list)),
                    cal_top1=float(np.mean(ca_list)),
                )

        # Pick best recipe per prompt strictly on seen-class inner CV (by cal_top1, tiebreak raw_top1)
        best_A = max(arm_res["prompt_A"].items(), key=lambda kv: (kv[1]["cal_top1"], kv[1]["raw_top1"]))
        best_B = max(arm_res["prompt_B"].items(), key=lambda kv: (kv[1]["cal_top1"], kv[1]["raw_top1"]))
        best_A_raw = max(arm_res["prompt_A"].items(), key=lambda kv: (kv[1]["raw_top1"], kv[1]["cal_top1"]))
        best_B_raw = max(arm_res["prompt_B"].items(), key=lambda kv: (kv[1]["raw_top1"], kv[1]["cal_top1"]))

        sweep_results[arm_name] = dict(
            method=method,
            layer_name=layer_names[rep_li],
            layer_idx=layer_idx,
            lam=lam,
            results=arm_res,
            best_A_by_cal=dict(recipe=best_A[0], **best_A[1]),
            best_A_by_raw=dict(recipe=best_A_raw[0], **best_A_raw[1]),
            best_B_by_cal=dict(recipe=best_B[0], **best_B[1]),
            best_B_by_raw=dict(recipe=best_B_raw[0], **best_B_raw[1]),
        )
        print(
            f"[phase3] {arm_name:18s} ({time.time()-t_arm:.1f}s) | "
            f"Prompt A best_cal: {best_A[0]:16s} cal={best_A[1]['cal_top1']*100:5.2f}% raw={best_A[1]['raw_top1']*100:5.2f}% "
            f"(best_raw: {best_A_raw[0]} raw={best_A_raw[1]['raw_top1']*100:5.2f}%) | "
            f"Prompt B best_cal: {best_B[0]:16s} cal={best_B[1]['cal_top1']*100:5.2f}% raw={best_B[1]['raw_top1']*100:5.2f}%",
            flush=True,
        )

    out = dict(
        elapsed_sec=round(time.time() - t0, 2),
        Lstar_name=Lstar_name,
        oracle_29layers_seen=oracle29,
        seen_only_sweep=sweep_results,
    )
    out_path = OUT_DIR / "phase3_seen_hyperparams.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[phase3] Saved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
