"""Pure-CPU real-audio fitted-map baselines across 5 canonical rotating 40/10 splits.

ZERO GPU usage (CUDA_VISIBLE_DEVICES="" enforced before importing torch).
Extracts Qwen2.5-7B-Instruct class text representations once on CPU from local _hf_cache
and caches them to qwen_class_reps.npz, then evaluates Procrustes & Ridge (with LOCO CV
strictly on the 40 seen classes, plus leakage-free unlabeled-seen-pool centering and
shuffled-label sanity controls) for BOTH Dasheng and SongMAE.
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
OUT_DIR = Path(__file__).resolve().parent
HF_CACHE = OUT_DIR / "_hf_cache"
os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
from scipy import stats

sys.path.insert(0, str(OUT_DIR))
from experiment_core import (  # noqa: E402
    eval_linear_10way,
    fit_procrustes,
    fit_ridge_loco_cv,
    load_esc50_encoder,
    make_splits,
)

MODEL_REPO = "Qwen/Qwen2.5-7B-Instruct"
LAYERS_NEEDED = [0, 4, 8, 12, 14, 16, 20, 24, 27]
REPS_CACHE = OUT_DIR / "qwen_class_reps.npz"


def get_or_extract_qwen_text_reps_cpu(classes):
    """Extract Qwen2.5-7B-Instruct class text representations on CPU ONLY and cache to disk."""
    if REPS_CACHE.exists():
        z = np.load(REPS_CACHE)
        reps = dict(embed_tokens=z["embed_tokens"], hidden_by_layer={})
        for l in LAYERS_NEEDED:
            reps["hidden_by_layer"][l] = z[f"hidden_l{l}"]
        print(f"[cpu_reps] Loaded cached {REPS_CACHE}", flush=True)
        return reps

    t0 = time.time()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert not torch.cuda.is_available(), "CUDA must be disabled for CPU-only run!"
    print(f"[cpu_reps] Loading {MODEL_REPO} on CPU (bfloat16) from {HF_CACHE}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_REPO)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_REPO, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True
    )
    model.eval()
    E_cpu = model.get_input_embeddings().weight.detach().float().numpy()

    ctx_base = tok.encode("Sounds\n lake =", add_special_tokens=False)
    embed_vecs = []
    for cname in classes:
        full = tok.encode(f"Sounds\n lake = {cname}", add_special_tokens=False)
        assert full[: len(ctx_base)] == ctx_base
        toks = full[len(ctx_base) :]
        embed_vecs.append(E_cpu[toks].astype(np.float64).mean(axis=0))
    embed_tokens = np.stack(embed_vecs, axis=0)

    hidden_by_layer = {l: [] for l in LAYERS_NEEDED}
    with torch.no_grad():
        for ci, cname in enumerate(classes):
            ids = tok.encode(f"The sound of {cname}", add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long)
            out = model(input_ids=inp, output_hidden_states=True, use_cache=False)
            for l in LAYERS_NEEDED:
                vec = out.hidden_states[l + 1][0, -1, :].float().numpy().astype(np.float64)
                hidden_by_layer[l].append(vec)
            del out
            if (ci + 1) % 10 == 0:
                print(f"  extracted {ci + 1}/50 classes ({time.time() - t0:.1f}s)", flush=True)

    hidden_by_layer = {l: np.stack(v, axis=0) for l, v in hidden_by_layer.items()}
    save_dict = dict(embed_tokens=embed_tokens)
    for l in LAYERS_NEEDED:
        save_dict[f"hidden_l{l}"] = hidden_by_layer[l]
    np.savez(REPS_CACHE, **save_dict)

    del model, E_cpu
    gc.collect()
    print(f"[cpu_reps] Saved {REPS_CACHE} in {time.time() - t0:.1f}s", flush=True)
    return dict(embed_tokens=embed_tokens, hidden_by_layer=hidden_by_layer)


def _mean_se(vals):
    a = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(a))
    sd = float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
    se = sd / np.sqrt(len(a)) if len(a) > 1 else 0.0
    return dict(mean=m, sd=sd, se=se, vals=[float(x) for x in a])


def main():
    t0 = time.time()
    X_da, y, classes = load_esc50_encoder("dasheng")
    X_sm, y_sm, _ = load_esc50_encoder("songmae")
    assert np.array_equal(y, y_sm)
    splits = make_splits(y, classes)

    reps = get_or_extract_qwen_text_reps_cpu(classes)
    spaces = {
        "embed_tokens": reps["embed_tokens"],
        "hidden_l14": reps["hidden_by_layer"][14],
        "hidden_l27": reps["hidden_by_layer"][27],
    }

    encoders = {"dasheng": X_da, "songmae": X_sm}
    n_counts = [40, 200, 400, 1600]

    out = dict(
        meta=dict(
            split_scheme="canonical_5_rotating_stratified_40_10 (c % 5 == split_id)",
            splits={
                sp["split_id"]: dict(
                    is_random_cv=sp["is_random_cv"],
                    unseen_indices=sp["unseen_classes"],
                    unseen_names=[classes[c] for c in sp["unseen_classes"]],
                    seen_indices=sp["seen_classes"],
                )
                for sp in splits
            },
            centering_variants=[
                "train_only (mu_x from N seen training clips, mu_y from N seen training labels)",
                "unlabeled_seen_pool (mu_x from all 1,600 unlabeled clips outside the 10 unseen classes, mu_y from 40 seen class text vectors; zero unseen leakage)",
            ],
        ),
        encoders={},
    )

    for enc_name, X in encoders.items():
        t_enc = time.time()
        enc_res = {}
        for sp in splits:
            sid = sp["split_id"]
            enc_res[sid] = {}
            X_unseen = X[sp["unseen_idx"]]
            y_unseen = y[sp["unseen_idx"]]
            # Leakage-free unlabeled audio mean from ALL 1,600 seen-class clips (strictly outside test fold!)
            mu_x_seen_pool = X[sp["all_seen_idx"]].mean(axis=0)

            for space_name, text_vecs in spaces.items():
                enc_res[sid][space_name] = {}
                tv_unit = text_vecs / np.maximum(np.linalg.norm(text_vecs, axis=1, keepdims=True), 1e-12)
                mu_y_seen_40 = tv_unit[sp["seen_classes"]].mean(axis=0)

                for N in n_counts:
                    if N == 1600:
                        demo_idx = sp["all_seen_idx"]
                    else:
                        demo_idx = sp["demos_by_n"][N]
                    X_tr = X[demo_idx]
                    y_tr = y[demo_idx]
                    y_tr_shuf = np.array([sp["shuffled_class_map"][int(c)] for c in y_tr], dtype=np.int64)

                    # 1) Standard train-only centering
                    mx_p, my_p, W_p = fit_procrustes(X_tr, tv_unit[y_tr])
                    m_proc = eval_linear_10way(X_unseen, y_unseen, sp["unseen_classes"], text_vecs, mx_p, my_p, W_p)

                    mx_r, my_r, W_r, lam_r, cv_r = fit_ridge_loco_cv(
                        X_tr, y_tr, sp["seen_classes"], text_vecs, lambdas=(0.1, 1.0, 10.0, 100.0)
                    )
                    m_ridge = eval_linear_10way(X_unseen, y_unseen, sp["unseen_classes"], text_vecs, mx_r, my_r, W_r)
                    m_ridge["best_lambda"] = lam_r

                    # 2) Separate leakage-free unlabeled seen-pool centering (mu_x from all 1,600 seen clips)
                    mx_pp, my_pp, W_pp = fit_procrustes(
                        X_tr, tv_unit[y_tr], mu_x_override=mu_x_seen_pool, mu_y_override=mu_y_seen_40
                    )
                    m_proc_pool = eval_linear_10way(
                        X_unseen, y_unseen, sp["unseen_classes"], text_vecs, mx_pp, my_pp, W_pp
                    )

                    mx_rp, my_rp, W_rp, lam_rp, _ = fit_ridge_loco_cv(
                        X_tr,
                        y_tr,
                        sp["seen_classes"],
                        text_vecs,
                        lambdas=(0.1, 1.0, 10.0, 100.0),
                        mu_x_override=mu_x_seen_pool,
                    )
                    m_ridge_pool = eval_linear_10way(
                        X_unseen, y_unseen, sp["unseen_classes"], text_vecs, mx_rp, my_rp, W_rp
                    )
                    m_ridge_pool["best_lambda"] = lam_rp

                    # 3) Shuffled-label sanity control (same X_tr, deranged seen labels)
                    mx_ps, my_ps, W_ps = fit_procrustes(X_tr, tv_unit[y_tr_shuf])
                    m_proc_shuf = eval_linear_10way(
                        X_unseen, y_unseen, sp["unseen_classes"], text_vecs, mx_ps, my_ps, W_ps
                    )
                    mx_rs, my_rs, W_rs, lam_rs, _ = fit_ridge_loco_cv(
                        X_tr, y_tr_shuf, sp["seen_classes"], text_vecs, lambdas=(0.1, 1.0, 10.0, 100.0)
                    )
                    m_ridge_shuf = eval_linear_10way(
                        X_unseen, y_unseen, sp["unseen_classes"], text_vecs, mx_rs, my_rs, W_rs
                    )
                    m_ridge_shuf["best_lambda"] = lam_rs

                    enc_res[sid][space_name][str(N)] = dict(
                        fitted_procrustes=m_proc,
                        fitted_ridge=m_ridge,
                        fitted_procrustes_seen_pool_center=m_proc_pool,
                        fitted_ridge_seen_pool_center=m_ridge_pool,
                        shuffled_procrustes=m_proc_shuf,
                        shuffled_ridge=m_ridge_shuf,
                    )

        # Aggregate across the 5 canonical rotating splits
        rot5 = [f"split_{i}" for i in range(5)]
        agg = {}
        for space_name in spaces:
            agg[space_name] = {}
            for N in n_counts:
                agg[space_name][str(N)] = {}
                for method in [
                    "fitted_procrustes",
                    "fitted_ridge",
                    "fitted_procrustes_seen_pool_center",
                    "fitted_ridge_seen_pool_center",
                    "shuffled_procrustes",
                    "shuffled_ridge",
                ]:
                    dlist = [enc_res[s][space_name][str(N)][method] for s in rot5]
                    agg[space_name][str(N)][method] = dict(
                        top1=_mean_se([d["top1"] for d in dlist]),
                        top3=_mean_se([d["top3"] for d in dlist]),
                        top5=_mean_se([d["top5"] for d in dlist]),
                        mean_rank=_mean_se([d["mean_rank"] for d in dlist]),
                        raw_top1=_mean_se([d["raw_top1"] for d in dlist]),
                        margin=_mean_se([d["margin"] for d in dlist]),
                    )
        out["encoders"][enc_name] = dict(splits=enc_res, rotating_5split_summary=agg)
        print(f"[done] {enc_name} computed across all 6 splits in {time.time() - t_enc:.1f}s", flush=True)

    # Save clean fitted_maps.json
    out_path = OUT_DIR / "fitted_maps.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[saved] {out_path} (total {time.time() - t0:.1f}s)\n", flush=True)

    # Print comprehensive summary table
    for enc_name in ["dasheng", "songmae"]:
        print(f"================ {enc_name.upper()} — 5 CANONICAL ROTATING 40/10 SPLITS (2,000 UNSEEN CLIPS; CHANCE=10.0%) ================")
        agg = out["encoders"][enc_name]["rotating_5split_summary"]
        for space_name in ["embed_tokens", "hidden_l14", "hidden_l27"]:
            print(f"\n  Target Space: {space_name}")
            for N in n_counts:
                for method in [
                    "fitted_procrustes",
                    "fitted_ridge",
                    "fitted_procrustes_seen_pool_center",
                    "fitted_ridge_seen_pool_center",
                    "shuffled_procrustes",
                    "shuffled_ridge",
                ]:
                    a = agg[space_name][str(N)][method]
                    sb = out["encoders"][enc_name]["splits"]["semantic_bridge"][space_name][str(N)][method]
                    print(
                        f"    N={N:4d} {method:34s} | "
                        f"Top1={a['top1']['mean']*100:5.2f}±{a['top1']['se']*100:4.2f}% "
                        f"Top3={a['top3']['mean']*100:5.2f}% Top5={a['top5']['mean']*100:5.2f}% "
                        f"Rank={a['mean_rank']['mean']:4.2f} RawT1={a['raw_top1']['mean']*100:5.2f}% | "
                        f"SB_T1={sb['top1']*100:5.1f}%"
                    )


if __name__ == "__main__":
    main()
