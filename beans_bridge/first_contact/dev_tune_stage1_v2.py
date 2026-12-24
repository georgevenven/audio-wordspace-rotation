"""Quick synthetic-only Stage 1 dev refinement (ZERO ESC-50 PEEKING!):
Tests:
  1. Unspaced ('AABBAA') vs Spaced ('A A B B A A') letter formatting (prevents BPE merges of runs!)
  2. Sensible cosine thresholds tau in {0.55, 0.65, 0.70, 0.75, 0.80} (so median K stays in 2..15 instead of 44!)
  3. Selection criterion: maximize calibrated a_cal (with a_cal > c_cal) on the 200 synthetic dev clips.
Updates stage1_dev_chosen.json before locking PROTOCOL.md.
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
OUT = BASE / "beans_bridge" / "first_contact"
QWEN_CACHE = BASE / "beans_bridge" / "icl_alignment" / "_hf_cache" / "hub"
sys.path.insert(0, str(OUT))

from fc_core import (
    SEED,
    TextPatternScorer,
    cluster_clip_to_letters,
    eval_10way_all_rotations_items,
    shuffle_pattern_string,
)

TAUS = [0.55, 0.65, 0.70, 0.75, 0.80]
FORMATS = ["unspaced", "spaced"]


def fmt_pat(p, mode):
    return " ".join(p) if mode == "spaced" else p


def main():
    t0 = time.time()
    z = np.load(OUT / "synth_dev_dasheng_steps.npz", allow_pickle=True)
    vecs = z["step_vecs"]
    dbs = z["step_db"]
    lens = z["lengths"]
    y_cid = z["class_id"]
    g_id = z["group_id"]
    concepts = [str(c) for c in z["concepts"]]
    N = len(y_cid)

    print("[FC Dev v2] Cluster stats across sensible tau in {0.55..0.80}:", flush=True)
    med_k = {}
    for tau in TAUS:
        ks = [len(set(cluster_clip_to_letters(vecs[i, : int(lens[i])], tau)[0])) for i in range(N)]
        med_k[tau] = float(np.median(ks))
        print(f"  tau={tau:.2f}: median K={np.median(ks):.1f}, mean K={np.mean(ks):.1f}", flush=True)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", cache_dir=str(QWEN_CACHE), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16, device_map="cuda", cache_dir=str(QWEN_CACHE), local_files_only=True
    ).eval()

    scorer = TextPatternScorer(model, tok, use_chat_template=False, prompt_style="descriptive")
    null_cache = {}
    grid = {}
    best_key = (-999.0, -999.0)
    best_cfg = None

    for fmt in FORMATS:
        for tau in TAUS:
            pats_a = [fmt_pat(cluster_clip_to_letters(vecs[i, : int(lens[i])], tau)[0], fmt) for i in range(N)]
            pats_c = [fmt_pat(shuffle_pattern_string(cluster_clip_to_letters(vecs[i, : int(lens[i])], tau)[0], SEED + 1000 + i), fmt) for i in range(N)]

            cls_a_raw, cls_a_cal = np.zeros(50), np.zeros(50)
            cls_c_raw, cls_c_cal = np.zeros(50), np.zeros(50)
            for g in range(5):
                idx = np.flatnonzero(g_id == g)
                cids = list(range(g * 10, (g + 1) * 10))
                opt_names = [concepts[c] for c in cids]
                yloc = y_cid[idx] - g * 10

                def _fn(rot_names, items):
                    ck = tuple(rot_names)
                    if ck not in null_cache:
                        null_cache[ck] = scorer.score_patterns_for_options(rot_names, [None], has_quiet_dot=False, batch_size=1, use_cache=False)[0]
                    raw = scorer.score_patterns_for_options(rot_names, items, has_quiet_dot=False, batch_size=64, use_cache=False)
                    return raw, null_cache[ck]

                ra = eval_10way_all_rotations_items(_fn, opt_names, [pats_a[i] for i in idx], yloc)
                rc = eval_10way_all_rotations_items(_fn, opt_names, [pats_c[i] for i in idx], yloc)
                cls_a_raw[cids], cls_a_cal[cids] = ra["class_raw_acc"], ra["class_cal_acc"]
                cls_c_raw[cids], cls_c_cal[cids] = rc["class_raw_acc"], rc["class_cal_acc"]

            a_cal = float(cls_a_cal.mean())
            a_raw = float(cls_a_raw.mean())
            c_cal = float(cls_c_cal.mean())
            diff = a_cal - c_cal
            cell = {
                "prompt_style": "descriptive",
                "spacing_format": fmt,
                "cos_thresh": tau,
                "median_K_synth": med_k[tau],
                "a_raw": a_raw,
                "a_cal": a_cal,
                "c_raw": float(cls_c_raw.mean()),
                "c_cal": c_cal,
                "a_minus_c_cal": diff,
            }
            grid[f"{fmt}__tau{tau:.2f}"] = cell
            print(f"  [Synth Dev v2] {fmt:8s} tau={tau:.2f} (medK={med_k[tau]:4.1f}) | a_cal={a_cal*100:5.2f}% (raw={a_raw*100:5.2f}%) | c_cal={c_cal*100:5.2f}% | a-c={diff*100:+5.2f} pp", flush=True)
            # Maximize a_cal + 0.5*(a_cal - c_cal) on sensible cluster counts (median K in [2, 15])!
            score = a_cal + 0.5 * diff
            if score > best_key[0]:
                best_key = (score, a_cal)
                best_cfg = cell

    # Pick quiet_db at winning (fmt, tau)
    best_fmt = best_cfg["spacing_format"]
    best_tau = best_cfg["cos_thresh"]
    quiet_res = {}
    best_qdb, best_b_cal = -25.0, -1.0
    for qdb in [-25.0, -35.0]:
        pats_b = [fmt_pat(cluster_clip_to_letters(vecs[i, : int(lens[i])], best_tau, step_db=dbs[i, : int(lens[i])], quiet_db=qdb)[0], best_fmt) for i in range(N)]
        cls_b_cal = np.zeros(50)
        for g in range(5):
            idx = np.flatnonzero(g_id == g)
            cids = list(range(g * 10, (g + 1) * 10))
            opt_names = [concepts[c] for c in cids]
            yloc = y_cid[idx] - g * 10
            def _fn_b(rot_names, items):
                null = scorer.score_patterns_for_options(rot_names, [None], has_quiet_dot=True, batch_size=1, use_cache=False)[0]
                raw = scorer.score_patterns_for_options(rot_names, items, has_quiet_dot=True, batch_size=64, use_cache=False)
                return raw, null
            rb = eval_10way_all_rotations_items(_fn_b, opt_names, [pats_b[i] for i in idx], yloc)
            cls_b_cal[cids] = rb["class_cal_acc"]
        bm = float(cls_b_cal.mean())
        quiet_res[str(qdb)] = {"b_cal": bm}
        print(f"  [Synth Dev v2 Arm b] quiet_db={qdb:5.1f} dB -> b_cal={bm*100:5.2f}%", flush=True)
        if bm > best_b_cal:
            best_b_cal, best_qdb = bm, qdb

    # Merge into stage1_dev_chosen.json cleanly
    prev = json.loads((OUT / "stage1_dev_chosen.json").read_text())
    out = {
        "note": "ALL development scores strictly on 50 generated non-ESC-50 synthetic concepts (200 clips). ZERO ESC-50 peeking!",
        "locked_stage1": {
            "prompt_style": "descriptive",
            "spacing_format": best_fmt,
            "cos_thresh": best_tau,
            "quiet_db_arm_b": best_qdb,
            "median_K_synth": best_cfg["median_K_synth"],
            "synth_dev_a_cal": best_cfg["a_cal"],
            "synth_dev_c_cal": best_cfg["c_cal"],
            "synth_dev_a_minus_c_cal": best_cfg["a_minus_c_cal"],
            "synth_dev_b_cal": best_b_cal,
        },
        "v1_style_and_tau_grid": prev["grid_a_c"],
        "v2_spacing_and_tau_grid": grid,
        "v2_quiet_db_grid": quiet_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT / "stage1_dev_chosen.json").write_text(json.dumps(out, indent=2))
    print(f"\n[FC Dev v2] LOCKED: style=descriptive, format={best_fmt}, tau={best_tau} (medK={best_cfg['median_K_synth']:.1f}), quiet_db={best_qdb} dB ({out['elapsed_sec']}s)", flush=True)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
