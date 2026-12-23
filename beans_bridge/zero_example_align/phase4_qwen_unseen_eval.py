"""Phase 4: Frozen Qwen2.5-7B-Instruct Zero-Example Unseen Evaluation
across ALL 5 canonical rotating 40/10 splits (2,000 clips, n=50 classes) for Dasheng & SongMAE.
Uses strictly seen-only locked Prompt A + Phase-3 recipes (ZERO unseen peeking!).
Produces the unified results.json combining Phases 1-4 with strict n=50 class-level statistics.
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
from scipy import stats
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_REPO = "Qwen/Qwen2.5-7B-Instruct"
FEATS_PATH = BASE_DIR / "esc" / "feats.npz"
REPS_PATH = OUT_DIR / "all_layers_class_reps.npz"
PHASE1_PATH = OUT_DIR / "phase1_oracle.json"
PHASE2_PATH = OUT_DIR / "phase2_cpu_results.json"
PHASE3_PATH = OUT_DIR / "phase3_seen_hyperparams.json"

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


def make_5_splits(y):
    splits = []
    for s in range(5):
        unseen = [c for c in range(50) if c % 5 == s]
        seen = [c for c in range(50) if c % 5 != s]
        seen_idx = np.flatnonzero(np.isin(y, seen))
        unseen_idx = np.flatnonzero(np.isin(y, unseen))
        splits.append(dict(split_id=s, seen_classes=seen, unseen_classes=unseen, seen_idx=seen_idx, unseen_idx=unseen_idx))
    return splits


def build_prompt_a(option_names):
    letters = "ABCDEFGHIJ"
    opts = "\n".join(f"{letters[i]}. {name}" for i, name in enumerate(option_names))
    return (
        f"{PREFIX_STR}{PLACEHOLDER}.\n"
        f"Which of the following 10 sounds is this?\n"
        f"{opts}\n"
        f"Answer with only the letter:\n"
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


@torch.no_grad()
def score_prompt_a_batched(model, tok, prompt_str, letter_ids, layer_idx, vecs_np, batch_size=40):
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


def class_level_stats(acc50, n_boot=10000, seed=42):
    a = np.asarray(acc50, dtype=np.float64)
    assert a.shape == (50,)
    mean = float(np.mean(a))
    sd = float(np.std(a, ddof=1))
    se = float(sd / np.sqrt(50))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, 50, size=(n_boot, 50))
    boot_means = a[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return dict(mean=mean, sd=sd, se=se, ci95=[float(ci_lo), float(ci_hi)], acc50=[float(x) for x in a])


def paired_class_tests(acc50_a, acc50_b, n_perm=10000, seed=123):
    a = np.asarray(acc50_a, dtype=np.float64)
    b = np.asarray(acc50_b, dtype=np.float64)
    diff = a - b
    mean_diff = float(np.mean(diff))
    se_diff = float(np.std(diff, ddof=1) / np.sqrt(50))
    if np.allclose(diff, 0.0):
        return dict(mean_diff=0.0, se_diff=0.0, wilcoxon_p=1.0, perm_p=1.0)
    try:
        wilcox_p = float(stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
    except Exception:
        wilcox_p = 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, 50))
    perm_means = (signs * diff[None, :]).mean(axis=1)
    perm_p = float((np.sum(np.abs(perm_means) >= abs(mean_diff) - 1e-12) + 1) / (n_perm + 1))
    return dict(mean_diff=mean_diff, se_diff=se_diff, wilcoxon_p=wilcox_p, perm_p=perm_p)


def summarize_score_matrix(scores, true_base, eval_classes):
    M, C = scores.shape
    order = np.argsort(-scores, axis=1)
    preds = order[:, 0]
    hits1 = (preds == true_base).astype(np.float64)
    hits3 = np.any(order[:, :3] == true_base[:, None], axis=1).astype(np.float64)
    ranks = np.array([int(np.flatnonzero(order[i] == true_base[i])[0]) + 1 for i in range(M)], dtype=np.float64)
    per_class = {int(c): float(np.mean(hits1[true_base == i])) for i, c in enumerate(eval_classes)}

    counts = np.bincount(preds, minlength=C)
    probs = counts / M
    nz = probs[probs > 0]
    entropy = float(-np.sum(nz * np.log2(nz)))
    return dict(
        top1=float(np.mean(hits1)),
        top3=float(np.mean(hits3)),
        mean_rank=float(np.mean(ranks)),
        unique_pred=int(np.sum(counts > 0)),
        max_pred_share=float(counts.max() / M),
        pred_entropy=entropy,
        per_class=per_class,
    )


def eval_arm_all_5_splits(model, tok, classes, splits, y, eval_vecs_by_split, layer_idx, letter_ids, null_cache, seed=42):
    """Evaluate an arm across all 5 splits (2,000 unseen clips) with perfectly balanced cyclic option rotations."""
    raw_acc50 = np.zeros(50, dtype=np.float64)
    cal_acc50 = np.zeros(50, dtype=np.float64)
    raw_splits, cal_splits = [], []

    for s, sp in enumerate(splits):
        eval_classes = sp["unseen_classes"]
        c2base = {int(c): i for i, c in enumerate(eval_classes)}
        eval_y = y[sp["unseen_idx"]]
        N = len(eval_y)
        assert N == 400

        # Deterministic perfectly balanced cyclic rotation: clip k of class c -> rot = k % 10
        per_class_cnt = {int(c): 0 for c in eval_classes}
        rots = np.zeros(N, dtype=np.int64)
        for i in range(N):
            c = int(eval_y[i])
            rots[i] = per_class_cnt[c] % 10
            per_class_cnt[c] += 1

        raw_aligned = np.zeros((N, 10), dtype=np.float64)
        cal_aligned = np.zeros((N, 10), dtype=np.float64)

        for rot in range(10):
            idx = np.flatnonzero(rots == rot)
            assert len(idx) == 40
            rot_classes = eval_classes[rot:] + eval_classes[:rot]
            rot_names = [classes[c] for c in rot_classes]
            pstr = build_prompt_a(rot_names)
            ckey = tuple(rot_classes)
            if ckey not in null_cache:
                null_cache[ckey] = score_prompt_a_batched(model, tok, pstr, letter_ids, None, None)
            ns = null_cache[ckey]

            if layer_idx is None:
                sc = np.tile(ns[None, :], (len(idx), 1))
            else:
                sc = score_prompt_a_batched(model, tok, pstr, letter_ids, layer_idx, eval_vecs_by_split[s][idx])
            sc_cal = sc - ns[None, :]

            for r_pos, c in enumerate(rot_classes):
                bp = c2base[c]
                raw_aligned[idx, bp] = sc[:, r_pos]
                cal_aligned[idx, bp] = sc_cal[:, r_pos]

        true_base = np.array([c2base[int(c)] for c in eval_y], dtype=np.int64)
        mr = summarize_score_matrix(raw_aligned, true_base, eval_classes)
        mc = summarize_score_matrix(cal_aligned, true_base, eval_classes)
        for c, acc in mr["per_class"].items():
            raw_acc50[c] = acc
        for c, acc in mc["per_class"].items():
            cal_acc50[c] = acc
        raw_splits.append(mr)
        cal_splits.append(mc)

    def _agg(acc50, slist, sd_seed):
        st = class_level_stats(acc50, seed=sd_seed)
        st["top3"] = float(np.mean([x["top3"] for x in slist]))
        st["mean_rank"] = float(np.mean([x["mean_rank"] for x in slist]))
        st["unique_pred"] = float(np.mean([x["unique_pred"] for x in slist]))
        st["max_pred_share"] = float(np.mean([x["max_pred_share"] for x in slist]))
        st["pred_entropy"] = float(np.mean([x["pred_entropy"] for x in slist]))
        st["split_top1s"] = [float(x["top1"]) for x in slist]
        return st

    return dict(
        raw=_agg(raw_acc50, raw_splits, seed),
        cal=_agg(cal_acc50, cal_splits, seed + 1000),
    )


def build_mapped_vecs_5splits(X, y, splits, tv_raw, method, lam_by_split, recipe, shuffle_seed=None):
    """Fit map on 40 seen classes per split (optionally with shuffled seen labels) and reconstruct unseen vectors."""
    vecs_by_split = []
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    for s, sp in enumerate(splits):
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
            mu_x, mu_y, W = fit_ridge_raw(X_tr, Y_tr, float(lam_by_split[s]))
        else:
            mu_x, mu_y, W = fit_procrustes_raw(X_tr, Y_tr)

        Y_hat_c = (X_te - mu_x) @ W
        seen_vecs = tv_raw[sp["seen_classes"]]
        med_tot = float(np.median(np.linalg.norm(seen_vecs, axis=1)))
        med_dev = float(np.median(np.linalg.norm(seen_vecs - mu_y[None, :], axis=1)))
        inj = reconstruct_vectors(Y_hat_c, mu_y, med_tot, med_dev, recipe)
        vecs_by_split.append(inj)
    return vecs_by_split


def eval_5_shuffles(model, tok, classes, splits, X, y, tv_raw, method, lam_by_split, recipe, layer_idx, letter_ids, null_cache, base_seed):
    """Run 5 independent random seen-label shuffles across all 5 splits and aggregate."""
    runs = []
    raw_acc50_mat = np.zeros((5, 50), dtype=np.float64)
    cal_acc50_mat = np.zeros((5, 50), dtype=np.float64)
    for r in range(5):
        vecs = build_mapped_vecs_5splits(X, y, splits, tv_raw, method, lam_by_split, recipe, shuffle_seed=base_seed + r * 31)
        res = eval_arm_all_5_splits(model, tok, classes, splits, y, vecs, layer_idx, letter_ids, null_cache, seed=base_seed + r)
        runs.append(res)
        raw_acc50_mat[r] = res["raw"]["acc50"]
        cal_acc50_mat[r] = res["cal"]["acc50"]

    def _agg_shuf(mat, key):
        run_means = mat.mean(axis=1)
        mean_acc50 = mat.mean(axis=0)
        st = class_level_stats(mean_acc50, seed=base_seed + 555)
        st["per_shuffle_means"] = [float(x) for x in run_means]
        st["shuffle_sd"] = float(np.std(run_means, ddof=1))
        st["top3"] = float(np.mean([rr[key]["top3"] for rr in runs]))
        st["mean_rank"] = float(np.mean([rr[key]["mean_rank"] for rr in runs]))
        st["unique_pred"] = float(np.mean([rr[key]["unique_pred"] for rr in runs]))
        st["max_pred_share"] = float(np.mean([rr[key]["max_pred_share"] for rr in runs]))
        st["pred_entropy"] = float(np.mean([rr[key]["pred_entropy"] for rr in runs]))
        st["first_shuffle_acc50"] = [float(x) for x in mat[0]]
        return st

    return dict(raw=_agg_shuf(raw_acc50_mat, "raw"), cal=_agg_shuf(cal_acc50_mat, "cal"))


def main():
    t0 = time.time()
    reps_npz = np.load(REPS_PATH, allow_pickle=True)
    reps_29 = reps_npz["prompt_ctx"].astype(np.float64)
    layer_names = [str(x) for x in reps_npz["layer_names"]]

    p1 = json.loads(PHASE1_PATH.read_text())
    p2 = json.loads(PHASE2_PATH.read_text())
    p3 = json.loads(PHASE3_PATH.read_text())

    X_da, y, classes = load_data("dasheng")
    X_sm, y_sm, _ = load_data("songmae")
    assert np.array_equal(y, y_sm)
    splits = make_5_splits(y)

    # Strictly seen-only locked recipes from Phase 3 (by Prompt A cal_top1 on Split 0 seen classes!)
    sw = p3["seen_only_sweep"]
    Lstar_da = p2["reps"]["prompt_ctx"]["dasheng"]["selection"]["ridge_global_Lstar_name"]  # L8
    Lstar_sm = p2["reps"]["prompt_ctx"]["songmae"]["selection"]["ridge_global_Lstar_name"]  # L10
    rec_ridge_emb = sw["ridge_embed"]["best_A_by_cal"]["recipe"]
    rec_proc_emb = sw["procrustes_embed"]["best_A_by_cal"]["recipe"]
    rec_ridge_Lstar = sw[f"ridge_{Lstar_da}"]["best_A_by_cal"]["recipe"]
    rec_proc_Lstar = sw[f"procrustes_{Lstar_da}"]["best_A_by_cal"]["recipe"]
    rec_ridge_L14 = sw["ridge_L14"]["best_A_by_cal"]["recipe"]
    rec_proc_L14 = sw["procrustes_L14"]["best_A_by_cal"]["recipe"]

    print(
        f"[phase4] Locked seen-only recipes (Prompt A):\n"
        f"  ridge_embed={rec_ridge_emb}, procrustes_embed={rec_proc_emb}\n"
        f"  ridge_L* ({Lstar_da}/{Lstar_sm})={rec_ridge_Lstar}, procrustes_L*={rec_proc_Lstar}\n"
        f"  ridge_L14={rec_ridge_L14}, procrustes_L14={rec_proc_L14}",
        flush=True,
    )

    print(f"[phase4] Loading {MODEL_REPO} in bfloat16 on CUDA...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_REPO)
    model = AutoModelForCausalLM.from_pretrained(MODEL_REPO, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    letter_ids = [tok.encode(L, add_special_tokens=False)[0] for L in "ABCDEFGHIJ"]
    null_cache = {}

    qwen_out = dict(
        prompt_format="Prompt A (10-way MCQ, 'Answer with only the letter:\\n', balanced 10-way cyclic option rotations)",
        target_rep="prompt_ctx ('You hear a single sound: <class>', last token)",
        locked_recipes=dict(
            ridge_embed=rec_ridge_emb,
            procrustes_embed=rec_proc_emb,
            ridge_Lstar=rec_ridge_Lstar,
            procrustes_Lstar=rec_proc_Lstar,
            ridge_L14=rec_ridge_L14,
            procrustes_L14=rec_proc_L14,
        ),
        shared={},
        encoders={},
    )

    # 1) Shared Null / Zero-audio baseline & Oracle Text Injection on the 50 unseen classes
    print("[phase4] Running Null/Zero-audio baseline & Unseen Oracle Text Injection...", flush=True)
    qwen_out["shared"]["null_audio"] = eval_arm_all_5_splits(
        model, tok, classes, splits, y, None, None, letter_ids, null_cache, seed=9001
    )
    qwen_out["shared"]["oracle"] = {}
    for ln in ["embed_tokens", Lstar_da, Lstar_sm, "L14"]:
        if ln in qwen_out["shared"]["oracle"]:
            continue
        rep_li = layer_names.index(ln)
        layer_idx = -1 if rep_li == 0 else rep_li - 1
        oracle_vecs = [reps_29[rep_li, y[sp["unseen_idx"]]] for sp in splits]
        qwen_out["shared"]["oracle"][ln] = eval_arm_all_5_splits(
            model, tok, classes, splits, y, oracle_vecs, layer_idx, letter_ids, null_cache, seed=9100 + rep_li
        )
        o = qwen_out["shared"]["oracle"][ln]
        print(
            f"  [oracle {ln:12s}] raw={o['raw']['mean']*100:5.2f}±{o['raw']['se']*100:4.2f}% | "
            f"cal={o['cal']['mean']*100:5.2f}±{o['cal']['se']*100:4.2f}% | "
            f"uniq={o['cal']['unique_pred']:.1f}/10",
            flush=True,
        )
    na = qwen_out["shared"]["null_audio"]
    print(f"  [null_audio      ] raw={na['raw']['mean']*100:5.2f}±{na['raw']['se']*100:4.2f}% | cal={na['cal']['mean']*100:5.2f}%", flush=True)

    # 2) Run all arms for Dasheng AND SongMAE!
    enc_specs = [
        ("dasheng", X_da, Lstar_da, True),
        ("songmae", X_sm, Lstar_sm, False),
    ]

    for enc_name, X, Lstar_name, run_L14_shuf in enc_specs:
        t_enc = time.time()
        p2_enc = p2["reps"]["prompt_ctx"][enc_name]
        Lstar_li = layer_names.index(Lstar_name)
        Lstar_layer_idx = Lstar_li - 1

        lam_emb = p2_enc["layers"]["embed_tokens"]["ridge"]["best_lam_by_split"]
        lam_Lstar = p2_enc["layers"][Lstar_name]["ridge"]["best_lam_by_split"]
        lam_L14 = p2_enc["layers"]["L14"]["ridge"]["best_lam_by_split"]

        arms_res = {}
        real_configs = [
            ("ridge_embed", "ridge", 0, -1, lam_emb, rec_ridge_emb, 1001),
            ("procrustes_embed", "procrustes", 0, -1, None, rec_proc_emb, 1002),
            (f"ridge_{Lstar_name}", "ridge", Lstar_li, Lstar_layer_idx, lam_Lstar, rec_ridge_Lstar, 1003),
            (f"procrustes_{Lstar_name}", "procrustes", Lstar_li, Lstar_layer_idx, None, rec_proc_Lstar, 1004),
            ("ridge_L14", "ridge", 15, 14, lam_L14, rec_ridge_L14, 1005),
            ("procrustes_L14", "procrustes", 15, 14, None, rec_proc_L14, 1006),
        ]

        print(f"\n[phase4] === Evaluating {enc_name.upper()} (L*={Lstar_name}) across all 5 splits (2,000 unseen clips) ===", flush=True)
        for aname, meth, rep_li, lidx, lams, rec, sd in real_configs:
            vecs = build_mapped_vecs_5splits(X, y, splits, reps_29[rep_li], meth, lams, rec, shuffle_seed=None)
            res = eval_arm_all_5_splits(model, tok, classes, splits, y, vecs, lidx, letter_ids, null_cache, seed=sd)
            res["recipe"] = rec
            res["layer_name"] = layer_names[rep_li]
            res["method"] = meth
            arms_res[aname] = res
            print(
                f"  {aname:18s} ({rec:16s}) | "
                f"raw={res['raw']['mean']*100:5.2f}±{res['raw']['se']*100:4.2f}% "
                f"[{res['raw']['ci95'][0]*100:4.1f},{res['raw']['ci95'][1]*100:4.1f}] | "
                f"cal={res['cal']['mean']*100:5.2f}±{res['cal']['se']*100:4.2f}% "
                f"[{res['cal']['ci95'][0]*100:4.1f},{res['cal']['ci95'][1]*100:4.1f}] | "
                f"T3={res['cal']['top3']*100:4.1f}% Rk={res['cal']['mean_rank']:4.2f} "
                f"H={res['cal']['pred_entropy']:.2f} uniq={res['cal']['unique_pred']:.1f}/10",
                flush=True,
            )

        # Also check raw (unscaled) ridge_L* as an ablation so we can report the exact radial-scaling gain!
        vecs_raw_Lstar = build_mapped_vecs_5splits(X, y, splits, reps_29[Lstar_li], "ridge", lam_Lstar, "raw", shuffle_seed=None)
        res_raw_Lstar = eval_arm_all_5_splits(model, tok, classes, splits, y, vecs_raw_Lstar, Lstar_layer_idx, letter_ids, null_cache, seed=1099)
        res_raw_Lstar["recipe"] = "raw"
        res_raw_Lstar["layer_name"] = Lstar_name
        arms_res[f"ridge_{Lstar_name}_unscaled_raw"] = res_raw_Lstar
        print(
            f"  {'ridge_'+Lstar_name+'_raw':18s} ({'raw':16s}) | "
            f"raw={res_raw_Lstar['raw']['mean']*100:5.2f}±{res_raw_Lstar['raw']['se']*100:4.2f}% | "
            f"cal={res_raw_Lstar['cal']['mean']*100:5.2f}±{res_raw_Lstar['cal']['se']*100:4.2f}%",
            flush=True,
        )

        # Shuffled-names controls (5 independent random seen-label shuffles each!)
        shuf_res = {}
        shuf_specs = [
            ("shuffled_ridge_embed", 0, -1, lam_emb, rec_ridge_emb, 5001),
            (f"shuffled_ridge_{Lstar_name}", Lstar_li, Lstar_layer_idx, lam_Lstar, rec_ridge_Lstar, 6001),
        ]
        if run_L14_shuf:
            shuf_specs.append(("shuffled_ridge_L14", 15, 14, lam_L14, rec_ridge_L14, 7001))

        for sname, rep_li, lidx, lams, rec, sd in shuf_specs:
            sr = eval_5_shuffles(model, tok, classes, splits, X, y, reps_29[rep_li], "ridge", lams, rec, lidx, letter_ids, null_cache, sd)
            shuf_res[sname] = sr
            print(
                f"  {sname:22s} (5 shuf)   | "
                f"raw={sr['raw']['mean']*100:5.2f}% (sd={sr['raw']['shuffle_sd']*100:4.2f}%) | "
                f"cal={sr['cal']['mean']*100:5.2f}% (sd={sr['cal']['shuffle_sd']*100:4.2f}%) | "
                f"uniq={sr['cal']['unique_pred']:.1f}/10",
                flush=True,
            )

        # Paired n=50 class-level statistical tests (both cal and raw!)
        cpu_emb_acc50 = p2_enc["layers"]["embed_tokens"]["ridge"]["unseen_centered"]["acc50"]
        cpu_Lstar_acc50 = p2_enc["layers"][Lstar_name]["ridge"]["unseen_centered"]["acc50"]
        cpu_L14_acc50 = p2_enc["layers"]["L14"]["ridge"]["unseen_centered"]["acc50"]
        cpu_proc_emb_acc50 = p2_enc["layers"]["embed_tokens"]["procrustes"]["unseen_centered"]["acc50"]
        cpu_proc_Lstar_acc50 = p2_enc["layers"][Lstar_name]["procrustes"]["unseen_centered"]["acc50"]

        paired = {}
        for mode in ["cal", "raw"]:
            r_emb = arms_res["ridge_embed"][mode]["acc50"]
            p_emb = arms_res["procrustes_embed"][mode]["acc50"]
            r_Ls = arms_res[f"ridge_{Lstar_name}"][mode]["acc50"]
            p_Ls = arms_res[f"procrustes_{Lstar_name}"][mode]["acc50"]
            r_14 = arms_res["ridge_L14"][mode]["acc50"]
            s_emb = shuf_res["shuffled_ridge_embed"][mode]["acc50"]
            s_Ls = shuf_res[f"shuffled_ridge_{Lstar_name}"][mode]["acc50"]
            s_emb_1 = shuf_res["shuffled_ridge_embed"][mode]["first_shuffle_acc50"]
            s_Ls_1 = shuf_res[f"shuffled_ridge_{Lstar_name}"][mode]["first_shuffle_acc50"]
            null50 = qwen_out["shared"]["null_audio"][mode]["acc50"]

            paired[mode] = dict(
                ridge_embed_vs_shuf5=paired_class_tests(r_emb, s_emb, seed=101),
                ridge_embed_vs_shuf1=paired_class_tests(r_emb, s_emb_1, seed=102),
                ridge_Lstar_vs_shuf5=paired_class_tests(r_Ls, s_Ls, seed=103),
                ridge_Lstar_vs_shuf1=paired_class_tests(r_Ls, s_Ls_1, seed=104),
                procrustes_embed_vs_shuf5=paired_class_tests(p_emb, s_emb, seed=105),
                procrustes_Lstar_vs_shuf5=paired_class_tests(p_Ls, s_Ls, seed=106),
                ridge_Lstar_vs_null=paired_class_tests(r_Ls, null50, seed=107),
                ridge_embed_vs_null=paired_class_tests(r_emb, null50, seed=108),
                ridge_Lstar_vs_ridge_embed=paired_class_tests(r_Ls, r_emb, seed=109),
                procrustes_Lstar_vs_procrustes_embed=paired_class_tests(p_Ls, p_emb, seed=110),
                ridge_Lstar_vs_procrustes_Lstar=paired_class_tests(r_Ls, p_Ls, seed=111),
                ridge_embed_vs_procrustes_embed=paired_class_tests(r_emb, p_emb, seed=112),
                ridge_Lstar_vs_ridge_L14=paired_class_tests(r_Ls, r_14, seed=113),
                qwen_ridge_Lstar_vs_cpu_Lstar=paired_class_tests(r_Ls, cpu_Lstar_acc50, seed=114),
                qwen_ridge_embed_vs_cpu_embed=paired_class_tests(r_emb, cpu_emb_acc50, seed=115),
                qwen_ridge_L14_vs_cpu_L14=paired_class_tests(r_14, cpu_L14_acc50, seed=116),
                qwen_proc_Lstar_vs_cpu_proc_Lstar=paired_class_tests(p_Ls, cpu_proc_Lstar_acc50, seed=117),
                qwen_proc_embed_vs_cpu_proc_embed=paired_class_tests(p_emb, cpu_proc_emb_acc50, seed=118),
            )
            if run_L14_shuf:
                s_14 = shuf_res["shuffled_ridge_L14"][mode]["acc50"]
                paired[mode]["ridge_L14_vs_shuf5"] = paired_class_tests(r_14, s_14, seed=119)

        qwen_out["encoders"][enc_name] = dict(
            Lstar_name=Lstar_name,
            arms=arms_res,
            shuffled_controls=shuf_res,
            paired_tests=paired,
        )
        print(f"[phase4] {enc_name} done in {time.time()-t_enc:.1f}s", flush=True)

    # Print key paired p-values for Dasheng & SongMAE
    for enc_name in ["dasheng", "songmae"]:
        print(f"\n=== Paired n=50 Class-Level Tests ({enc_name.upper()}, calibrated) ===")
        for k, v in qwen_out["encoders"][enc_name]["paired_tests"]["cal"].items():
            print(f"  {k:38s}: diff={v['mean_diff']*100:+6.2f}±{v['se_diff']*100:4.2f}% | wilcox_p={v['wilcoxon_p']:.3e} | perm_p={v['perm_p']:.4f}")
        print(f"=== Paired n=50 Class-Level Tests ({enc_name.upper()}, raw uncalibrated) ===")
        for k in ["ridge_embed_vs_shuf5", "ridge_Lstar_vs_shuf5", "ridge_Lstar_vs_ridge_embed", "qwen_ridge_Lstar_vs_cpu_Lstar", "ridge_Lstar_vs_procrustes_Lstar"]:
            v = qwen_out["encoders"][enc_name]["paired_tests"]["raw"][k]
            print(f"  {k:38s}: diff={v['mean_diff']*100:+6.2f}±{v['se_diff']*100:4.2f}% | wilcox_p={v['wilcoxon_p']:.3e} | perm_p={v['perm_p']:.4f}")

    # Assemble unified results.json
    unified = dict(
        meta=dict(
            experiment="Zero-Example Real-Audio Alignment into Frozen Qwen2.5-7B-Instruct on ESC-50",
            model=MODEL_REPO,
            split_scheme="canonical_5_rotating_stratified_40_10 (c % 5 == split_id, 2000 clips, n=50 classes)",
            statistical_unit="n=50 ESC-50 classes (40 clips/class when in unseen fold)",
            elapsed_phase4_sec=round(time.time() - t0, 2),
        ),
        phase1_parity_and_oracle=p1,
        phase2_cpu_29layers=p2,
        phase3_seen_only_selection=p3,
        phase4_qwen_unseen=qwen_out,
    )
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(unified, indent=2) + "\n")
    print(f"\n[phase4] Saved unified {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
