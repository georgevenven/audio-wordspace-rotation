"""Step 6 (beans_bridge/fix_dec23 — EXPLORATORY ONLY!):
Explain the drop on ESC-50 with Qwen2.5-7B-Instruct via a clean 2x2 factorial on the EXACT SAME
873 clean synthetic concepts (Dasheng):
    {Ridge, Procrustes} x {old buggy settings, fixed settings}

Where:
  - "old buggy settings" = Job 6's buggy-selected Qwen M=873 setting (L9 + radial_s3.0_norm,
    with mean norms as in run_job4_llm.py; also check Job 4's L8 + radial_s3.0_norm for reference!)
  - "fixed settings" = Step 2's fixed-selection best Qwen settings per method:
      - Procrustes fixed = step2_selection_qwen25_7b.json["best_mid_procrustes"]
      - Ridge fixed      = step2_selection_qwen25_7b.json["best_mid_ridge"]
      (AND also test the single overall locked_mid layer+recipe on both methods for clean orthogonal 2x2!)

Evaluates both Mode (b) cross-dataset unlabeled centering and Mode (c) synthetic-only centering,
plus CPU cosine lookup for every cell, saving per-clip CSVs. Explicitly labeled EXPLORATORY ONLY.
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT = BASE / "beans_bridge" / "fix_dec23"
sys.path.insert(0, str(OUT))

from eval_core import (
    LLM_CONFIGS,
    SEED,
    LLMInjector,
    cpu_cosine_scores,
    eval_10way_group_balanced,
    fit_map,
    l2_norm,
    load_873_clean_dasheng_and_qwen,
    paired_stat,
    project_for_injection,
    summarize_10way_from_scores,
    tie_aware_hits,
)


def main():
    t0 = time.time()
    sel_q = json.loads((OUT / "step2_selection_qwen25_7b.json").read_text())
    locked_mid = sel_q["locked_mid"]
    best_proc = sel_q["best_mid_procrustes"]
    best_ridge = sel_q["best_mid_ridge"]
    lam_l9 = float(sel_q["cpu_cv_by_layer"]["L9"]["ridge_best_lam"])
    lam_locked = float(sel_q["cpu_cv_by_layer"][locked_mid["layer"]]["ridge_best_lam"])

    # Load 873 clean concepts & ESC-50 real audio + FSD50K unlabeled mean
    _, _, X_873, Y_873 = load_873_clean_dasheng_and_qwen()
    esc_real = np.load(BASE / "esc" / "feats.npz", allow_pickle=True)
    X_esc = l2_norm(np.asarray(esc_real["dasheng"], dtype=np.float64).mean(axis=1))
    y_esc = np.asarray(esc_real["target"], dtype=np.int64)
    esc_classes = [str(c) for c in esc_real["classes"]]
    esc_files = [str(f) for f in esc_real["files"]]
    Y_esc = np.asarray(np.load(BASE / "beans_bridge" / "zero_example_align" / "all_layers_class_reps.npz", allow_pickle=True)["prompt_ctx"], dtype=np.float64)[:16].transpose(1, 0, 2)

    fsd_eval = np.load(BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "fsd50k_eval_feats.npz", allow_pickle=True)
    mu_fsd = l2_norm(np.asarray(fsd_eval["dasheng"], dtype=np.float64)).mean(axis=0)

    # Define the exact 2x2 cells (strictly shared layer/recipe for clean 2x2, PLUS per-method best fixed!):
    # Old buggy Job 6 Qwen setting on M=873 was L9 (li=10, hook_l=9) + radial_s3.0_norm (mean norms)
    cells = [
        {
            "cell_id": "procrustes__old_buggy",
            "factor_method": "procrustes",
            "factor_settings": "old_buggy_L9_radial_s3.0_norm",
            "li": 10, "layer": "L9", "hook_l": 9, "method": "procrustes", "lam": None,
            "recipe": "radial_s3.0_norm", "use_mean_norms": True,
        },
        {
            "cell_id": "ridge__old_buggy",
            "factor_method": "ridge",
            "factor_settings": "old_buggy_L9_radial_s3.0_norm",
            "li": 10, "layer": "L9", "hook_l": 9, "method": "ridge", "lam": lam_l9,
            "recipe": "radial_s3.0_norm", "use_mean_norms": True,
        },
        {
            "cell_id": "procrustes__fixed_shared",
            "factor_method": "procrustes",
            "factor_settings": f"fixed_locked_{locked_mid['layer']}_{locked_mid['recipe']}",
            "li": int(locked_mid["li"]), "layer": locked_mid["layer"], "hook_l": int(locked_mid["hook_l"]),
            "method": "procrustes", "lam": None, "recipe": locked_mid["recipe"], "use_mean_norms": False,
        },
        {
            "cell_id": "ridge__fixed_shared",
            "factor_method": "ridge",
            "factor_settings": f"fixed_locked_{locked_mid['layer']}_{locked_mid['recipe']}",
            "li": int(locked_mid["li"]), "layer": locked_mid["layer"], "hook_l": int(locked_mid["hook_l"]),
            "method": "ridge", "lam": lam_locked, "recipe": locked_mid["recipe"], "use_mean_norms": False,
        },
        {
            "cell_id": "procrustes__fixed_best_proc",
            "factor_method": "procrustes",
            "factor_settings": f"fixed_best_proc_{best_proc['layer']}_{best_proc['recipe']}",
            "li": int(best_proc["li"]), "layer": best_proc["layer"], "hook_l": int(best_proc["hook_l"]),
            "method": "procrustes", "lam": None, "recipe": best_proc["recipe"], "use_mean_norms": False,
        },
        {
            "cell_id": "ridge__fixed_best_ridge",
            "factor_method": "ridge",
            "factor_settings": f"fixed_best_ridge_{best_ridge['layer']}_{best_ridge['recipe']}",
            "li": int(best_ridge["li"]), "layer": best_ridge["layer"], "hook_l": int(best_ridge["hook_l"]),
            "method": "ridge", "lam": float(best_ridge["lam"]), "recipe": best_ridge["recipe"], "use_mean_norms": False,
        },
    ]

    cfg = LLM_CONFIGS["qwen25_7b"]
    tok = AutoTokenizer.from_pretrained(cfg["repo"], cache_dir=cfg["cache_dir"], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(cfg["repo"], dtype=torch.bfloat16, device_map="cuda", cache_dir=cfg["cache_dir"], local_files_only=True).eval()
    inj = LLMInjector(model, tok, use_chat_template=False)

    null_cache = {}
    results = {}
    csv_cols = {}
    y_local_all = np.zeros(len(y_esc), dtype=np.int64)
    tlet_all = np.zeros(len(y_esc), dtype=np.int64)

    print("\n================ [Step 6 — EXPLORATORY ONLY] 2x2 ESC-50 Drop Check (Qwen2.5-7B, M=873) ================", flush=True)
    for cell in cells:
        cid = cell["cell_id"]
        li = cell["li"]
        hook_l = cell["hook_l"]
        fit = fit_map(X_873, Y_873[:, li, :], cell["method"], lam=cell["lam"])

        raw_b = np.zeros((len(y_esc), 10), dtype=np.float64)
        cal_b = np.zeros((len(y_esc), 10), dtype=np.float64)
        raw_c = np.zeros((len(y_esc), 10), dtype=np.float64)
        cal_c = np.zeros((len(y_esc), 10), dtype=np.float64)
        cpu_b = np.zeros((len(y_esc), 10), dtype=np.float64)
        cpu_c = np.zeros((len(y_esc), 10), dtype=np.float64)

        for s in range(5):
            cids = [c for c in range(50) if c % 5 == s]
            opt_names = [esc_classes[c] for c in cids]
            tidx = np.flatnonzero(np.isin(y_esc, cids))
            c2l = {c: j for j, c in enumerate(cids)}
            yloc = np.array([c2l[int(y_esc[i])] for i in tidx], dtype=np.int64)
            y_local_all[tidx] = yloc

            Xc_b = X_esc[tidx] - mu_fsd
            Xc_c = X_esc[tidx] - fit["mu_x"]
            v_b = project_for_injection(Xc_b, fit, cell["recipe"], use_mean_norms=cell["use_mean_norms"])
            v_c = project_for_injection(Xc_c, fit, cell["recipe"], use_mean_norms=cell["use_mean_norms"])

            rb, cb, _, tl = eval_10way_group_balanced(inj.score_10way, inj.build_10way_prompt, opt_names, v_b, yloc, hook_l, batch_size=64, null_cache=null_cache)
            rc, cc, _, _ = eval_10way_group_balanced(inj.score_10way, inj.build_10way_prompt, opt_names, v_c, yloc, hook_l, batch_size=64, null_cache=null_cache)
            raw_b[tidx], cal_b[tidx] = rb, cb
            raw_c[tidx], cal_c[tidx] = rc, cc
            tlet_all[tidx] = tl

            cpu_b[tidx] = cpu_cosine_scores(Xc_b, fit, Y_esc[cids, li, :])
            cpu_c[tidx] = cpu_cosine_scores(Xc_c, fit, Y_esc[cids, li, :])

        sb = summarize_10way_from_scores(raw_b, cal_b, y_local_all, y_esc, 50, true_letters=tlet_all)
        sc = summarize_10way_from_scores(raw_c, cal_c, y_local_all, y_esc, 50, true_letters=tlet_all)
        scpu_b = summarize_10way_from_scores(cpu_b, cpu_b, y_local_all, y_esc, 50, true_letters=tlet_all)
        scpu_c = summarize_10way_from_scores(cpu_c, cpu_c, y_local_all, y_esc, 50, true_letters=tlet_all)

        results[cid] = {
            **cell,
            "mode_b": sb,
            "mode_c_zero_real": sc,
            "cpu_mode_b": scpu_b["cal"],
            "cpu_mode_c_zero_real": scpu_c["cal"],
        }
        csv_cols[cid] = (
            tie_aware_hits(raw_b, y_local_all),
            tie_aware_hits(cal_b, y_local_all),
            tie_aware_hits(cal_c, y_local_all),
            tie_aware_hits(cpu_b, y_local_all),
        )
        print(
            f"  {cid:30s} ({cell['layer']}/{cell['recipe']:16s}) | "
            f"Mode(b) raw={sb['raw']['mean']*100:5.2f}% cal={sb['cal']['mean']*100:5.2f}% {np.round(np.array(sb['cal']['ci95'])*100,1).tolist()} | "
            f"Mode(c) cal={sc['cal']['mean']*100:5.2f}% | CPU(b)={scpu_b['cal']['mean']*100:5.2f}%",
            flush=True,
        )

    # Paired contrasts decomposing the drop!
    contrasts = {
        "fixed_effect_procrustes (proc_fixed_shared - proc_old_buggy)": paired_stat(
            results["procrustes__fixed_shared"]["mode_b"]["cal"]["per_class"],
            results["procrustes__old_buggy"]["mode_b"]["cal"]["per_class"],
        ),
        "fixed_effect_procrustes_best (proc_best - proc_old_buggy)": paired_stat(
            results["procrustes__fixed_best_proc"]["mode_b"]["cal"]["per_class"],
            results["procrustes__old_buggy"]["mode_b"]["cal"]["per_class"],
        ),
        "fixed_effect_ridge (ridge_fixed_shared - ridge_old_buggy)": paired_stat(
            results["ridge__fixed_shared"]["mode_b"]["cal"]["per_class"],
            results["ridge__old_buggy"]["mode_b"]["cal"]["per_class"],
        ),
        "method_effect_old_buggy (ridge_old - proc_old)": paired_stat(
            results["ridge__old_buggy"]["mode_b"]["cal"]["per_class"],
            results["procrustes__old_buggy"]["mode_b"]["cal"]["per_class"],
        ),
        "method_effect_fixed_shared (ridge_fixed - proc_fixed)": paired_stat(
            results["ridge__fixed_shared"]["mode_b"]["cal"]["per_class"],
            results["procrustes__fixed_shared"]["mode_b"]["cal"]["per_class"],
        ),
        "method_effect_best_each (ridge_best - proc_best)": paired_stat(
            results["ridge__fixed_best_ridge"]["mode_b"]["cal"]["per_class"],
            results["procrustes__fixed_best_proc"]["mode_b"]["cal"]["per_class"],
        ),
        "total_jump (ridge_best - proc_old_buggy)": paired_stat(
            results["ridge__fixed_best_ridge"]["mode_b"]["cal"]["per_class"],
            results["procrustes__old_buggy"]["mode_b"]["cal"]["per_class"],
        ),
    }

    # Save per-clip CSV for Step 6
    cids_order = [c["cell_id"] for c in cells]
    hdr = "clip_idx,file,true_class,true_name," + ",".join(f"{c}_b_raw,{c}_b_cal,{c}_c_cal,{c}_cpu_b" for c in cids_order)
    rows = [hdr]
    for i in range(len(y_esc)):
        tc = int(y_esc[i])
        parts = [str(i), esc_files[i], str(tc), esc_classes[tc]]
        for c in cids_order:
            rb, cb, cc, cpub = csv_cols[c]
            parts.extend([f"{rb[i]:.4f}", f"{cb[i]:.4f}", f"{cc[i]:.4f}", f"{cpub[i]:.4f}"])
        rows.append(",".join(parts))
    (OUT / "per_clip_step6_2x2_esc50_qwen.csv").write_text("\n".join(rows) + "\n")

    out = {
        "role": "exploratory_only",
        "description": "2x2 factorial on ESC-50 (n=50 classes) with Qwen2.5-7B-Instruct on the same 873 clean concepts: {Ridge, Procrustes} x {old buggy settings, fixed settings}",
        "cells": results,
        "contrasts_mode_b_cal": contrasts,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT / "step6_explain_drop_2x2.json").write_text(json.dumps(out, indent=2))
    print(f"\n[Step 6] COMPLETE in {out['elapsed_sec']}s", flush=True)

    del model, tok, inj
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
