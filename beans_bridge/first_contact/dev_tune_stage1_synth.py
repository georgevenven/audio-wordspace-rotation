"""First Contact Stage 1 Development (SYNTHETIC CLIPS ONLY — ZERO ESC-50 PEEKING!):
Tunes the ONE fixed within-clip cosine threshold tau in {0.70, 0.75, 0.80, 0.85, 0.90},
prompt wording in {"concise", "descriptive"}, and quiet-step dB threshold for Arm b in {-25, -35}
strictly on the 50 generated synthetic concepts (200 clips, 5 disjoint 10-way groups) scored under
ALL 10 rotations on frozen Qwen2.5-7B-Instruct.

Locks the best (tau, prompt_style, quiet_db) maximizing calibrated (a - c) (tie-break: calibrated a)
into stage1_dev_chosen.json for pre-registration in PROTOCOL.md BEFORE any ESC-50 test!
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

TAUS = [0.70, 0.75, 0.80, 0.85, 0.90]
STYLES = ["concise", "descriptive"]
QUIET_DBS = [-25.0, -35.0]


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

    # Print cluster count stats across TAUS first
    print("[FC Dev] Within-clip cluster stats on 200 synthetic clips:", flush=True)
    for tau in TAUS:
        ks = []
        for i in range(N):
            T = int(lens[i])
            pat, _ = cluster_clip_to_letters(vecs[i, :T], tau)
            ks.append(len(set(pat)))
        print(f"  tau={tau:.2f}: median K={np.median(ks):.1f}, mean K={np.mean(ks):.1f}, min/max={min(ks)}/{max(ks)}", flush=True)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", cache_dir=str(QWEN_CACHE), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16, device_map="cuda", cache_dir=str(QWEN_CACHE), local_files_only=True
    ).eval()

    grid = {}
    best_key = (-999.0, -999.0)
    best_cfg = None

    for style in STYLES:
        scorer = TextPatternScorer(model, tok, use_chat_template=False, prompt_style=style)
        use_cache, kv_diff = scorer.verify_kv_cache_parity()
        null_cache = {}

        for tau in TAUS:
            pats_a = []
            pats_c = []
            for i in range(N):
                T = int(lens[i])
                pa, _ = cluster_clip_to_letters(vecs[i, :T], tau)
                pc = shuffle_pattern_string(pa, seed=SEED + 1000 + i)
                pats_a.append(pa)
                pats_c.append(pc)

            cls_a_raw, cls_a_cal = np.zeros(50), np.zeros(50)
            cls_c_raw, cls_c_cal = np.zeros(50), np.zeros(50)

            for g in range(5):
                idx = np.flatnonzero(g_id == g)
                cids = list(range(g * 10, (g + 1) * 10))
                opt_names = [concepts[c] for c in cids]
                yloc = y_cid[idx] - g * 10

                def make_fn(items_list):
                    def _fn(rot_names, items):
                        ck = (style, tuple(rot_names))
                        if ck not in null_cache:
                            null_cache[ck] = scorer.score_patterns_for_options(rot_names, [None], has_quiet_dot=False, batch_size=1, use_cache=False)[0]
                        raw = scorer.score_patterns_for_options(rot_names, items, has_quiet_dot=False, batch_size=64, use_cache=use_cache)
                        return raw, null_cache[ck]
                    return _fn

                sub_a = [pats_a[i] for i in idx]
                sub_c = [pats_c[i] for i in idx]
                ra = eval_10way_all_rotations_items(make_fn(sub_a), opt_names, sub_a, yloc)
                rc = eval_10way_all_rotations_items(make_fn(sub_c), opt_names, sub_c, yloc)
                cls_a_raw[cids] = ra["class_raw_acc"]
                cls_a_cal[cids] = ra["class_cal_acc"]
                cls_c_raw[cids] = rc["class_raw_acc"]
                cls_c_cal[cids] = rc["class_cal_acc"]

            a_cal = float(cls_a_cal.mean())
            a_raw = float(cls_a_raw.mean())
            c_cal = float(cls_c_cal.mean())
            diff_ac = a_cal - c_cal
            cell = {
                "prompt_style": style,
                "cos_thresh": tau,
                "kv_cache_parity_diff": kv_diff,
                "a_raw": a_raw,
                "a_cal": a_cal,
                "c_raw": float(cls_c_raw.mean()),
                "c_cal": c_cal,
                "a_minus_c_cal": diff_ac,
            }
            grid[f"{style}__tau{tau:.2f}"] = cell
            print(f"  [Synth Dev] {style:11s} tau={tau:.2f} | a_cal={a_cal*100:5.2f}% (raw={a_raw*100:5.2f}%) | c_cal={c_cal*100:5.2f}% | a-c={diff_ac*100:+5.2f} pp", flush=True)
            k_sel = (diff_ac, a_cal)
            if k_sel > best_key:
                best_key = k_sel
                best_cfg = cell

    # Pick quiet_db for Arm b at the locked (prompt_style, cos_thresh) strictly on synthetic dev!
    best_style = best_cfg["prompt_style"]
    best_tau = best_cfg["cos_thresh"]
    scorer = TextPatternScorer(model, tok, use_chat_template=False, prompt_style=best_style)
    use_cache, _ = scorer.verify_kv_cache_parity()
    quiet_res = {}
    best_qdb, best_b_cal = QUIET_DBS[0], -1.0
    for qdb in QUIET_DBS:
        pats_b = [cluster_clip_to_letters(vecs[i, : int(lens[i])], best_tau, step_db=dbs[i, : int(lens[i])], quiet_db=qdb)[0] for i in range(N)]
        dot_frac = float(np.mean([p.count(".") / max(len(p), 1) for p in pats_b]))
        cls_b_cal = np.zeros(50)
        for g in range(5):
            idx = np.flatnonzero(g_id == g)
            cids = list(range(g * 10, (g + 1) * 10))
            opt_names = [concepts[c] for c in cids]
            yloc = y_cid[idx] - g * 10
            def _fn_b(rot_names, items):
                null = scorer.score_patterns_for_options(rot_names, [None], has_quiet_dot=True, batch_size=1, use_cache=False)[0]
                raw = scorer.score_patterns_for_options(rot_names, items, has_quiet_dot=True, batch_size=64, use_cache=use_cache)
                return raw, null
            rb = eval_10way_all_rotations_items(_fn_b, opt_names, [pats_b[i] for i in idx], yloc)
            cls_b_cal[cids] = rb["class_cal_acc"]
        bm = float(cls_b_cal.mean())
        quiet_res[str(qdb)] = {"b_cal": bm, "mean_dot_frac": dot_frac}
        print(f"  [Synth Dev Arm b] quiet_db={qdb:5.1f} dB -> b_cal={bm*100:5.2f}% (dot_frac={dot_frac*100:.1f}%)", flush=True)
        if bm > best_b_cal:
            best_b_cal, best_qdb = bm, qdb

    out = {
        "note": "ALL development scores strictly on 50 generated non-ESC-50 synthetic concepts (200 clips). ZERO ESC-50 peeking!",
        "locked_stage1": {
            "prompt_style": best_style,
            "cos_thresh": best_tau,
            "quiet_db_arm_b": best_qdb,
            "synth_dev_a_cal": best_cfg["a_cal"],
            "synth_dev_c_cal": best_cfg["c_cal"],
            "synth_dev_a_minus_c_cal": best_cfg["a_minus_c_cal"],
            "synth_dev_b_cal": best_b_cal,
        },
        "grid_a_c": grid,
        "grid_quiet_db": quiet_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT / "stage1_dev_chosen.json").write_text(json.dumps(out, indent=2))
    print(f"\n[FC Dev] LOCKED Stage 1 settings: style={best_style}, tau={best_tau}, quiet_db={best_qdb} dB ({out['elapsed_sec']}s)", flush=True)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
