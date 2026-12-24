"""Stage 1 ESC-50 Test (PROJECT: First Contact — RUN ONCE AFTER PROTOCOL.md IS PUSHED!):
Evaluates frozen text-only LLM (Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, or optional 4-bit larger LLM)
on all 2,000 trimmed ESC-50 clips (5 fixed disjoint 10-way groups, n=50 classes) scored under
ALL 10 answer rotations!

Arms (all scored under all 10 rotations, raw & calibrated minus Arm e no-pattern):
  a. letters_only          (PRIMARY)
  b. letters_quiet_dot     (extra loudness info: '.' for quiet steps)
  c. shuffled_letters      (same letters as a in shuffled order)
  d. other_class_string    (Arm a string from a clip of another class in the same 10-way group)
  e. no_pattern            (no pattern string; calibration baseline)

Also runs the 60-string Reading Check ("steady, regularly repeating, or one-off?" x 6 perms),
computes GATE 1 primary test (a - c calibrated, 95% CI, Wilcoxon p), logs 5 best & 5 worst classes
with example strings, and saves complete per-clip CSVs!
"""
import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT = BASE / "beans_bridge" / "first_contact"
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
from stage1_ceiling_and_reading_check import run_reading_check_for_model

MODELS = {
    "qwen25_7b": {
        "repo": "Qwen/Qwen2.5-7B-Instruct",
        "cache_dir": str(BASE / "beans_bridge" / "icl_alignment" / "_hf_cache" / "hub"),
        "local_only": True,
        "cleanup_cache": False,
        "use_chat_template": False,
        "load_4bit": False,
    },
    "llama31_8b": {
        "repo": "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "cache_dir": str(OUT / "_tmp_llama_cache"),
        "local_only": False,
        "cleanup_cache": False,  # Keep until Stage 2 gate is decided, then clean!
        "use_chat_template": True,
        "load_4bit": False,
    },
    "qwen25_32b_4bit": {
        "repo": "unsloth/Qwen2.5-32B-Instruct-bnb-4bit",
        "cache_dir": str(OUT / "_tmp_qwen32b_cache"),
        "local_only": False,
        "cleanup_cache": True,
        "use_chat_template": False,
        "load_4bit": True,
    },
    "qwen25_14b_4bit": {
        "repo": "unsloth/Qwen2.5-14B-Instruct-bnb-4bit",
        "cache_dir": str(OUT / "_tmp_qwen14b_cache"),
        "local_only": False,
        "cleanup_cache": True,
        "use_chat_template": False,
        "load_4bit": True,
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--cleanup-cache", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    cfg = MODELS[args.llm]
    locked = json.loads((OUT / "stage1_dev_chosen.json").read_text())["locked_stage1"]
    tau = float(locked["cos_thresh"])
    qdb = float(locked["quiet_db_arm_b"])
    style = locked["prompt_style"]
    spacing_fmt = locked.get("spacing_format", "unspaced")
    def _fmt(p):
        return " ".join(p) if spacing_fmt == "spaced" else p

    z = np.load(OUT / "esc50_trimmed_dasheng_steps.npz", allow_pickle=True)
    vecs = z["step_vecs"]
    dbs = z["step_db"]
    lens = z["lengths"]
    y = z["target"].astype(np.int64)
    files = [str(f) for f in z["files"]]
    classes = [str(c) for c in z["classes"]]
    N = len(y)

    # Precompute all 5 arms' strings deterministically (ZERO cross-clip symbols!)
    pats_a_raw, pats_b_raw = [], []
    pats_a, pats_b, pats_c = [], [], []
    for i in range(N):
        T = int(lens[i])
        sv = vecs[i, :T].astype(np.float64)
        pa, _ = cluster_clip_to_letters(sv, tau)
        pb, _ = cluster_clip_to_letters(sv, tau, step_db=dbs[i, :T], quiet_db=qdb)
        pc = shuffle_pattern_string(pa, seed=SEED + 2000 + i)
        pats_a_raw.append(pa)
        pats_b_raw.append(pb)
        pats_a.append(_fmt(pa))
        pats_b.append(_fmt(pb))
        pats_c.append(_fmt(pc))

    # Arm d: string from a clip of ANOTHER class in the same 10-way group
    pats_d = [""] * N
    donor_cls_d = np.zeros(N, dtype=np.int64)
    for s in range(5):
        cids = [c for c in range(50) if c % 5 == s]
        by_c = {c: np.flatnonzero(y == c) for c in cids}
        for ci_loc, c in enumerate(cids):
            donor_c = cids[(ci_loc + 1) % 10]  # deterministic different class in same 10-way group!
            for k, idx_i in enumerate(by_c[c]):
                donor_idx = by_c[donor_c][k % len(by_c[donor_c])]
                pats_d[idx_i] = pats_a[donor_idx]
                donor_cls_d[idx_i] = donor_c

    # Load LLM
    Path(cfg["cache_dir"]).mkdir(parents=True, exist_ok=True)
    local_only = True if (cfg["local_only"] or (Path(cfg["cache_dir"]).exists() and any(Path(cfg["cache_dir"]).iterdir()))) else False
    print(f"\n================ [Stage 1 ESC-50] {args.llm} ({cfg['repo']}, local_only={local_only}) ================", flush=True)
    print(f"  Locked settings: style={style}, tau={tau}, quiet_db={qdb} dB", flush=True)
    tok = AutoTokenizer.from_pretrained(cfg["repo"], cache_dir=cfg["cache_dir"], local_files_only=local_only)
    if cfg["load_4bit"]:
        model = AutoModelForCausalLM.from_pretrained(
            cfg["repo"], device_map="cuda", cache_dir=cfg["cache_dir"], local_files_only=local_only
        ).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            cfg["repo"], dtype=torch.bfloat16, device_map="cuda", cache_dir=cfg["cache_dir"], local_files_only=local_only
        ).eval()

    # 1. Reading check (60 made-up strings x 6 perms)
    print("  [1/2] Running 60-string Reading Check ('steady, regularly repeating, or one-off?' x 6 perms)...", flush=True)
    rc = run_reading_check_for_model(model, tok, use_chat_template=cfg["use_chat_template"])
    print(
        f"    Reading Check (chance=33.3%): raw={rc['overall_raw']['mean']*100:.2f}% {np.round(np.array(rc['overall_raw']['ci95'])*100,1).tolist()} | "
        f"cal={rc['overall_cal']['mean']*100:.2f}% {np.round(np.array(rc['overall_cal']['ci95'])*100,1).tolist()} | "
        f"by_cat={ {k: round(v['cal']*100,1) for k,v in rc['by_category'].items()} }",
        flush=True,
    )

    # 2. ESC-50 5 fixed 10-way groups x ALL 10 rotations x ALL 5 arms
    scorer = TextPatternScorer(model, tok, use_chat_template=cfg["use_chat_template"], prompt_style=style)
    use_cache, kv_diff = scorer.verify_kv_cache_parity()

    arm_specs = [
        ("a_letters_only", pats_a, False),
        ("b_letters_quiet_dot", pats_b, True),
        ("c_shuffled_letters", pats_c, False),
        ("d_other_class_string", pats_d, False),
        ("e_no_pattern", [None] * N, False),
    ]
    item_raw = {a: np.zeros(N, dtype=np.float64) for a, _, _ in arm_specs}
    item_cal = {a: np.zeros(N, dtype=np.float64) for a, _, _ in arm_specs}
    cls_raw = {a: np.zeros(50, dtype=np.float64) for a, _, _ in arm_specs}
    cls_cal = {a: np.zeros(50, dtype=np.float64) for a, _, _ in arm_specs}

    null_cache = {}
    print("  [2/2] Running ESC-50 5 x 10-way groups under ALL 10 rotations across all 5 arms...", flush=True)
    for s in range(5):
        t_s = time.time()
        cids = [c for c in range(50) if c % 5 == s]
        opt_names = [classes[c] for c in cids]
        tidx = np.flatnonzero(np.isin(y, cids))
        c2l = {c: j for j, c in enumerate(cids)}
        yloc = np.array([c2l[int(y[i])] for i in tidx], dtype=np.int64)

        for a_key, pats_all, has_dot in arm_specs:
            sub_pats = [pats_all[i] for i in tidx]
            if a_key == "e_no_pattern":
                def _score_e(rot_names, items, _hd=has_dot):
                    ck = (_hd, tuple(rot_names))
                    if ck not in null_cache:
                        null_cache[ck] = scorer.score_patterns_for_options(rot_names, [None], has_quiet_dot=_hd, batch_size=1, use_cache=False)[0]
                    nl = null_cache[ck]
                    return np.tile(nl[None, :], (len(items), 1)), nl
                res = eval_10way_all_rotations_items(_score_e, opt_names, sub_pats, yloc)
            else:
                def _score_a(rot_names, items, _hd=has_dot):
                    ck = (_hd, tuple(rot_names))
                    if ck not in null_cache:
                        null_cache[ck] = scorer.score_patterns_for_options(rot_names, [None], has_quiet_dot=_hd, batch_size=1, use_cache=False)[0]
                    raw = scorer.score_patterns_for_options(rot_names, items, has_quiet_dot=_hd, batch_size=args.batch_size, use_cache=use_cache)
                    return raw, null_cache[ck]
                res = eval_10way_all_rotations_items(_score_a, opt_names, sub_pats, yloc)

            item_raw[a_key][tidx] = res["item_raw_acc"]
            item_cal[a_key][tidx] = res["item_cal_acc"]
            for j, c in enumerate(cids):
                cls_raw[a_key][c] = res["class_raw_acc"][j]
                cls_cal[a_key][c] = res["class_cal_acc"][j]
        print(
            f"    Split {s} ({time.time()-t_s:.1f}s) | a_cal={cls_cal['a_letters_only'][cids].mean()*100:5.2f}% | "
            f"b_cal={cls_cal['b_letters_quiet_dot'][cids].mean()*100:5.2f}% | "
            f"c_cal={cls_cal['c_shuffled_letters'][cids].mean()*100:5.2f}% | "
            f"d_cal={cls_cal['d_other_class_string'][cids].mean()*100:5.2f}%",
            flush=True,
        )

    # Summarize all arms (n = 50 classes, 95% bootstrap CIs)
    arms_summary = {}
    print(f"\n  === STAGE 1 ESC-50 SUMMARY: {args.llm} (n=50 classes, ALL 10 rotations, chance=10.0%) ===", flush=True)
    for a_key, _, _ in arm_specs:
        rm, rse, rci = bootstrap_ci(cls_raw[a_key])
        cm, cse, cci = bootstrap_ci(cls_cal[a_key])
        arms_summary[a_key] = {
            "raw": {"mean": rm, "se": rse, "ci95": rci, "n": 50, "per_class": cls_raw[a_key].tolist()},
            "cal": {"mean": cm, "se": cse, "ci95": cci, "n": 50, "per_class": cls_cal[a_key].tolist()},
        }
        print(f"    {a_key:22s} | raw={rm*100:5.2f}% [{rci[0]*100:4.1f},{rci[1]*100:4.1f}] | cal={cm*100:5.2f}% [{cci[0]*100:4.1f},{cci[1]*100:4.1f}]", flush=True)

    # Gate 1 primary contrast: (a) - (c) calibrated!
    contrasts = {
        "GATE1_a_minus_c_cal": paired_stat(cls_cal["a_letters_only"], cls_cal["c_shuffled_letters"]),
        "a_minus_c_raw": paired_stat(cls_raw["a_letters_only"], cls_raw["c_shuffled_letters"]),
        "a_minus_d_cal": paired_stat(cls_cal["a_letters_only"], cls_cal["d_other_class_string"]),
        "b_minus_c_cal": paired_stat(cls_cal["b_letters_quiet_dot"], cls_cal["c_shuffled_letters"]),
        "b_minus_a_cal": paired_stat(cls_cal["b_letters_quiet_dot"], cls_cal["a_letters_only"]),
        "c_minus_d_cal": paired_stat(cls_cal["c_shuffled_letters"], cls_cal["d_other_class_string"]),
    }
    g1 = contrasts["GATE1_a_minus_c_cal"]
    gate1_pass = bool(g1["ci95"][0] > 0.0)
    print(f"\n  >>> GATE 1 [{args.llm}] (a - c cal): {g1['diff']*100:+.2f} pp [{g1['ci95'][0]*100:+.2f}, {g1['ci95'][1]*100:+.2f}] (p={g1['wilcoxon_p']:.4g}) -> PASS={gate1_pass}", flush=True)

    # 5 best and 5 worst classes on Arm a calibrated, with representative example string!
    order_cls = np.argsort(cls_cal["a_letters_only"])
    def make_cls_ex(cid):
        idx_c = np.flatnonzero(y == cid)
        # Pick the clip with median length in that class
        med_i = idx_c[int(np.argsort(lens[idx_c])[len(idx_c) // 2])]
        return {
            "class_id": int(cid),
            "class_name": classes[int(cid)],
            "a_cal": float(cls_cal["a_letters_only"][cid]),
            "c_cal": float(cls_cal["c_shuffled_letters"][cid]),
            "b_cal": float(cls_cal["b_letters_quiet_dot"][cid]),
            "example_file": files[int(med_i)],
            "example_len_steps": int(lens[int(med_i)]),
            "example_pattern_a": pats_a_raw[int(med_i)],
            "example_pattern_b": pats_b_raw[int(med_i)],
        }
    best5 = [make_cls_ex(c) for c in order_cls[::-1][:5]]
    worst5 = [make_cls_ex(c) for c in order_cls[:5]]

    # Save complete per-clip CSV
    akeys = [a for a, _, _ in arm_specs]
    hdr = "clip_idx,file,true_class,true_name,trim_steps,pattern_a,pattern_b," + ",".join(f"{a}_raw,{a}_cal" for a in akeys)
    rows = [hdr]
    for i in range(N):
        tc = int(y[i])
        parts = [str(i), files[i], str(tc), classes[tc], str(int(lens[i])), pats_a_raw[i], pats_b_raw[i]]
        for a in akeys:
            parts.extend([f"{item_raw[a][i]:.6f}", f"{item_cal[a][i]:.6f}"])
        rows.append(",".join(parts))
    (OUT / f"per_clip_stage1_{args.llm}_esc50.csv").write_text("\n".join(rows) + "\n")

    out = {
        "llm": args.llm,
        "repo": cfg["repo"],
        "locked_stage1": locked,
        "kv_cache_used": use_cache,
        "kv_cache_parity_diff": kv_diff,
        "reading_check": rc,
        "arms_10way": arms_summary,
        "contrasts": contrasts,
        "gate1_pass": gate1_pass,
        "best5_classes": best5,
        "worst5_classes": worst5,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT / f"stage1_esc50_{args.llm}.json").write_text(json.dumps(out, indent=2))
    print(f"[Stage 1 ESC-50] {args.llm} COMPLETE in {out['elapsed_sec']}s", flush=True)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    if cfg["cleanup_cache"] or args.cleanup_cache:
        shutil.rmtree(cfg["cache_dir"], ignore_errors=True)
        print(f"  Cleaned cache {cfg['cache_dir']}", flush=True)


if __name__ == "__main__":
    main()
