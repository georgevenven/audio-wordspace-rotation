"""Step 3a (beans_bridge/fix_dec23 — PURE TEXT ONLY, ZERO REAL AUDIO!):
Runs IMMEDIATELY after Step 2 finishes and BEFORE the Step 3 pre-registration push and BEFORE
any real-audio scoring:
  1. Assembles chosen_settings.json from step2_selection_qwen25_7b.json and
     step2_selection_llama31_8b.json (explicitly marking Step 2 scores as SELECTION SCORES,
     and logging synthetic-only Ridge lambdas).
  2. For BOTH Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct, runs the FIXED all-10-rotation
     text-only Oracle at BOTH the locked hidden layer AND embed_tokens on the exact 10-way
     text class groups of:
       - esc50 (5 groups, 50 class names)
       - fsd50k_eval (9 groups, 90 class names)
       - fsd50k_dev (10 groups, 100 class names)
  3. Identifies and locks (from text ONLY, BEFORE any real-audio scoring!):
       - classes whose true-name vector is read correctly at BOTH locked hidden AND embed_tokens
         on at least 8 of 10 rotations (>= 0.80, calibrated; also logs raw >= 0.80)
       - single-token class names (len(tok.encode(" " + name, add_special_tokens=False)) == 1)
         so they are reported separately whenever n >= 20.
  4. Saves both_layers_readable_classes.json for commit & push in Step 3!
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
    LLMInjector,
    eval_10way_all_rotations,
)


def build_dataset_text_groups():
    esc_real = np.load(BASE / "esc" / "feats.npz", allow_pickle=True)
    esc_classes = [str(c) for c in esc_real["classes"]]
    esc_groups = [[c for c in range(50) if c % 5 == s] for s in range(5)]

    fsd_eval = np.load(BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "fsd50k_eval_feats.npz", allow_pickle=True)
    fev_names = [str(c) for c in fsd_eval["prompt_names"]]
    fev_groups = [list(range(g * 10, (g + 1) * 10)) for g in range(9)]

    locked_dev = json.loads((OUT / "fsd50k_dev_groups_locked.json").read_text())
    fdv_names = [c["prompt_name"] for g in locked_dev["groups"] for c in g["classes"]]
    fdv_groups = [list(range(g * 10, (g + 1) * 10)) for g in range(locked_dev["n_groups"])]

    return {
        "esc50": (esc_classes, esc_groups),
        "fsd50k_eval": (fev_names, fev_groups),
        "fsd50k_dev": (fdv_names, fdv_groups),
    }


def main():
    t0 = time.time()
    sel_q = json.loads((OUT / "step2_selection_qwen25_7b.json").read_text())
    sel_l = json.loads((OUT / "step2_selection_llama31_8b.json").read_text())

    # 1. Assemble locked chosen_settings.json (explicitly flagging selection scores!)
    chosen = {
        "note": "ALL Step 2 scores below are SELECTION SCORES on 200 held-out synthetic concepts (x10 rotations), NEVER test results. Ridge lambdas were selected strictly via 5-fold synthetic CPU CV. Settings are FROZEN upon Step 3 push and MUST NOT be changed after any real-audio test.",
        "n_clean_concepts": 873,
        "n_heldout_synth_concepts": 200,
        "n_rotations_per_concept": 10,
        "llms": {},
    }
    for tag, sel in [("qwen25_7b", sel_q), ("llama31_8b", sel_l)]:
        lm = dict(sel["locked_mid"])
        li = dict(sel["locked_input"])
        chosen["llms"][tag] = {
            "repo": sel["repo"],
            "readable_layers": sel["readable_layers"],
            "oracle_by_layer_synth20": sel["oracle_by_layer"],
            "ridge_lambdas_by_layer_synth_cv": {k: v["ridge_best_lam"] for k, v in sel["cpu_cv_by_layer"].items()},
            "locked_mid": lm,
            "locked_input": li,
            "best_mid_procrustes_selection": sel["best_mid_procrustes"],
            "best_mid_ridge_selection": sel["best_mid_ridge"],
        }
    (OUT / "chosen_settings.json").write_text(json.dumps(chosen, indent=2))
    print("Saved chosen_settings.json!", flush=True)

    # 2. Pure text-only all-10-rotation Oracle check at locked_mid AND embed_tokens for both LLMs
    ds_text = build_dataset_text_groups()
    subsets_out = {
        "note": "Computed STRICTLY from class text names (ZERO real audio) BEFORE any real-audio scoring. Threshold: class true-name vector read correctly on >= 8 of 10 rotations (>= 0.80) at BOTH the locked hidden layer AND embed_tokens.",
        "threshold_rotations": 8,
        "llms": {},
    }

    for llm_tag in ["qwen25_7b", "llama31_8b"]:
        cfg = LLM_CONFIGS[llm_tag]
        max_l = cfg["max_scan_layer"]
        lm = chosen["llms"][llm_tag]["locked_mid"]
        li_m, hook_m = int(lm["li"]), int(lm["hook_l"])

        local_only = True if Path(cfg["cache_dir"]).exists() and any(Path(cfg["cache_dir"]).iterdir()) else cfg["local_only"]
        print(f"\n[Step 3 Text-Only Oracle Subset] {llm_tag}: mid={lm['layer']} (li={li_m}) vs embed_tokens (li=0)...", flush=True)
        tok = AutoTokenizer.from_pretrained(cfg["repo"], cache_dir=cfg["cache_dir"], local_files_only=local_only)
        model = AutoModelForCausalLM.from_pretrained(
            cfg["repo"], dtype=torch.bfloat16, device_map="cuda", cache_dir=cfg["cache_dir"], local_files_only=local_only
        ).eval()
        inj = LLMInjector(model, tok, use_chat_template=cfg["use_chat_template"])

        if llm_tag == "qwen25_7b":
            Y_by_ds = {
                "esc50": np.asarray(np.load(BASE / "beans_bridge" / "zero_example_align" / "all_layers_class_reps.npz", allow_pickle=True)["prompt_ctx"], dtype=np.float64)[:max_l].transpose(1, 0, 2),
                "fsd50k_eval": np.asarray(np.load(BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "qwen_fsd50k_reps.npz", allow_pickle=True)["prompt_ctx"], dtype=np.float64)[:max_l].transpose(1, 0, 2),
                "fsd50k_dev": np.asarray(np.load(OUT / "qwen_fsd50k_dev_reps.npz", allow_pickle=True)["prompt_ctx"], dtype=np.float64)[:max_l].transpose(1, 0, 2),
            }
        else:
            z = np.load(OUT / f"{llm_tag}_all_text_reps.npz", allow_pickle=True)
            Y_by_ds = {
                "esc50": np.asarray(z["Y_esc"], dtype=np.float64),
                "fsd50k_eval": np.asarray(z["Y_fsd_eval"], dtype=np.float64),
                "fsd50k_dev": np.asarray(z["Y_fsd_dev"], dtype=np.float64),
            }

        null_cache = {}
        llm_ds_out = {}
        for ds_name, (names, groups) in ds_text.items():
            Y_ds = Y_by_ds[ds_name]
            n_cls = len(names)
            mid_raw = np.zeros(n_cls, dtype=np.float64)
            mid_cal = np.zeros(n_cls, dtype=np.float64)
            inp_raw = np.zeros(n_cls, dtype=np.float64)
            inp_cal = np.zeros(n_cls, dtype=np.float64)

            for cids in groups:
                opt_names = [names[c] for c in cids]
                res_m = eval_10way_all_rotations(
                    inj.score_10way, inj.build_10way_prompt, opt_names, Y_ds[cids, li_m, :], np.arange(10), hook_m, batch_size=10, null_cache=null_cache
                )
                res_i = eval_10way_all_rotations(
                    inj.score_10way, inj.build_10way_prompt, opt_names, Y_ds[cids, 0, :], np.arange(10), -1, batch_size=10, null_cache=null_cache
                )
                for j, c in enumerate(cids):
                    mid_raw[c] = res_m["item_raw_acc"][j]
                    mid_cal[c] = res_m["item_cal_acc"][j]
                    inp_raw[c] = res_i["item_raw_acc"][j]
                    inp_cal[c] = res_i["item_cal_acc"][j]

            tok_lens = [len(tok.encode(" " + nm, add_special_tokens=False)) for nm in names]
            single_tok_ids = [c for c, tl in enumerate(tok_lens) if tl == 1]
            both_cal_ge8 = [c for c in range(n_cls) if mid_cal[c] >= 0.8 - 1e-9 and inp_cal[c] >= 0.8 - 1e-9]
            both_raw_ge8 = [c for c in range(n_cls) if mid_raw[c] >= 0.8 - 1e-9 and inp_raw[c] >= 0.8 - 1e-9]

            llm_ds_out[ds_name] = {
                "n_total_classes": n_cls,
                "mid_layer": lm["layer"],
                "oracle_mid_raw_mean": float(mid_raw.mean()),
                "oracle_mid_cal_mean": float(mid_cal.mean()),
                "oracle_input_raw_mean": float(inp_raw.mean()),
                "oracle_input_cal_mean": float(inp_cal.mean()),
                "both_readable_cal_ge8_count": len(both_cal_ge8),
                "both_readable_cal_ge8_ids": both_cal_ge8,
                "both_readable_cal_ge8_names": [names[c] for c in both_cal_ge8],
                "both_readable_raw_ge8_count": len(both_raw_ge8),
                "both_readable_raw_ge8_ids": both_raw_ge8,
                "single_token_count": len(single_tok_ids),
                "single_token_report_separately_ge20": len(single_tok_ids) >= 20,
                "single_token_ids": single_tok_ids,
                "single_token_names": [names[c] for c in single_tok_ids],
                "per_class": [
                    {
                        "class_id": c,
                        "name": names[c],
                        "n_tokens": tok_lens[c],
                        "mid_raw": round(float(mid_raw[c]), 4),
                        "mid_cal": round(float(mid_cal[c]), 4),
                        "inp_raw": round(float(inp_raw[c]), 4),
                        "inp_cal": round(float(inp_cal[c]), 4),
                    }
                    for c in range(n_cls)
                ],
            }
            print(
                f"  {llm_tag:10s} | {ds_name:11s} (n={n_cls:3d}): "
                f"Ora mid cal={mid_cal.mean()*100:5.1f}% inp cal={inp_cal.mean()*100:5.1f}% | "
                f"BOTH>=8/10(cal)={len(both_cal_ge8):2d}/{n_cls} (raw={len(both_raw_ge8):2d}) | "
                f"single-tok={len(single_tok_ids):2d} ({'REPORT' if len(single_tok_ids)>=20 else '<20'})",
                flush=True,
            )

        subsets_out["llms"][llm_tag] = llm_ds_out
        del model, tok, inj
        gc.collect()
        torch.cuda.empty_cache()

    (OUT / "both_layers_readable_classes.json").write_text(json.dumps(subsets_out, indent=2))
    print(f"\nSaved both_layers_readable_classes.json in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
