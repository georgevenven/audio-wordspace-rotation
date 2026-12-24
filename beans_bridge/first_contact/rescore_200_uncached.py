"""Rescore 200 ESC-50 clips (4/class x 50 classes) completely WITHOUT KV cache AND unpadded
(batch_size=1) vs padded batch_size=48 on Qwen2.5-7B-Instruct to verify zero caching/padding
distortion on beans_bridge/first_contact/ Stage 1!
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
    bootstrap_ci,
    cluster_clip_to_letters,
    eval_10way_all_rotations_items,
    paired_stat,
    shuffle_pattern_string,
)


def main():
    t0 = time.time()
    locked = json.loads((OUT / "stage1_dev_chosen.json").read_text())["locked_stage1"]
    tau = float(locked["cos_thresh"])
    style = locked["prompt_style"]

    z = np.load(OUT / "esc50_trimmed_dasheng_steps.npz", allow_pickle=True)
    vecs, lens, y = z["step_vecs"], z["lengths"], z["target"].astype(np.int64)
    classes = [str(c) for c in z["classes"]]

    # Deterministically pick 4 clips per class = 200 clips (40 per 10-way split)
    sel_idx = np.concatenate([np.flatnonzero(y == c)[:4] for c in range(50)])
    assert len(sel_idx) == 200

    pats_a = [cluster_clip_to_letters(vecs[i, : int(lens[i])].astype(np.float64), tau)[0] for i in sel_idx]
    pats_c = [shuffle_pattern_string(pats_a[k], seed=SEED + 2000 + int(sel_idx[k])) for k in range(200)]

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", cache_dir=str(QWEN_CACHE), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16, device_map="cuda", cache_dir=str(QWEN_CACHE), local_files_only=True
    ).eval()
    scorer = TextPatternScorer(model, tok, use_chat_template=False, prompt_style=style)

    # Compare strict uncached unpadded (batch_size=1) vs uncached batched (batch_size=48) on 200 clips!
    out_modes = {}
    for mode_name, bs in [("uncached_unpadded_bs1", 1), ("uncached_batched_bs48", 48)]:
        cls_a_cal, cls_c_cal = np.zeros(50), np.zeros(50)
        cls_a_raw, cls_c_raw = np.zeros(50), np.zeros(50)
        for s in range(5):
            cids = [c for c in range(50) if c % 5 == s]
            opt_names = [classes[c] for c in cids]
            loc_mask = np.isin(y[sel_idx], cids)
            loc_pos = np.flatnonzero(loc_mask)
            c2l = {c: j for j, c in enumerate(cids)}
            yloc = np.array([c2l[int(y[sel_idx[p]])] for p in loc_pos], dtype=np.int64)
            def _fn(rot_names, items, _bs=bs):
                nl = scorer.score_patterns_for_options(rot_names, [None], has_quiet_dot=False, batch_size=1, use_cache=False)[0]
                rw = scorer.score_patterns_for_options(rot_names, items, has_quiet_dot=False, batch_size=_bs, use_cache=False)
                return rw, nl
            ra = eval_10way_all_rotations_items(_fn, opt_names, [pats_a[p] for p in loc_pos], yloc)
            rc = eval_10way_all_rotations_items(_fn, opt_names, [pats_c[p] for p in loc_pos], yloc)
            for j, c in enumerate(cids):
                cls_a_raw[c], cls_a_cal[c] = ra["class_raw_acc"][j], ra["class_cal_acc"][j]
                cls_c_raw[c], cls_c_cal[c] = rc["class_raw_acc"][j], rc["class_cal_acc"][j]
        am, _, aci = bootstrap_ci(cls_a_cal)
        cm, _, cci = bootstrap_ci(cls_c_cal)
        diff = paired_stat(cls_a_cal, cls_c_cal)
        out_modes[mode_name] = {
            "a_raw": float(cls_a_raw.mean()), "a_cal": am, "a_cal_ci95": aci,
            "c_raw": float(cls_c_raw.mean()), "c_cal": cm, "c_cal_ci95": cci,
            "a_minus_c_cal": diff,
        }
        print(f"  [200-clip {mode_name:22s}] a_cal={am*100:.2f}% | c_cal={cm*100:.2f}% | a-c={diff['diff']*100:+.2f} pp [{diff['ci95'][0]*100:+.2f},{diff['ci95'][1]*100:+.2f}]", flush=True)

    # Also verify exact match vs saved per_clip_stage1_qwen25_7b_esc50.csv on those exact 200 clips!
    import csv
    with (OUT / "per_clip_stage1_qwen25_7b_esc50.csv").open() as f:
        rows = {int(r["clip_idx"]): r for r in csv.DictReader(f)}
    saved_a = np.mean([float(rows[int(i)]["a_letters_only_cal"]) for i in sel_idx])
    saved_c = np.mean([float(rows[int(i)]["c_shuffled_letters_cal"]) for i in sel_idx])
    max_diff_vs_saved = max(abs(saved_a - out_modes["uncached_unpadded_bs1"]["a_cal"]), abs(saved_c - out_modes["uncached_unpadded_bs1"]["c_cal"]))
    res = {
        "n_clips": 200,
        "note": "Stage 1 ESC-50 runs already automatically fell back to use_cache=False because KV-cache parity diff (0.25-0.50) exceeded 0.15. This rescores 200 clips strictly uncached & unpadded (bs=1) vs uncached batched (bs=48) and vs saved CSV.",
        "modes": out_modes,
        "saved_csv_200_a_cal": float(saved_a),
        "saved_csv_200_c_cal": float(saved_c),
        "max_abs_diff_bs1_vs_saved_csv": float(max_diff_vs_saved),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT / "rescore_200_uncached_audit.json").write_text(json.dumps(res, indent=2))
    print(f"  Saved rescore_200_uncached_audit.json | max_diff(bs1 vs saved CSV) = {max_diff_vs_saved:.6f} ({res['elapsed_sec']}s)", flush=True)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
