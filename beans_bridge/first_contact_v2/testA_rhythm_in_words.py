"""TEST A (EXPLORATORY, beans_bridge/first_contact_v2/): RHYTHM IN WORDS on ESC-50 (n=50, 2,000 clips).
Runs ONLY AFTER beans_bridge/first_contact_v2/PROTOCOL.md is pushed!
  1. Reading Check on plain-English rhythm descriptions (60 items x 6 perms, chance=33.3%) — MUST PASS!
  2. Forward 10-way on ESC-50 (ALL 10 rotations, raw & calibrated):
       a. true_description        (PRIMARY)
       b. other_class_description (description from a clip of another class in same 10-way group)
       c. no_description          (calibration baseline)
  3. Reverse: give LLM ONLY each ESC-50 class NAME (zero audio, zero examples), ask for its typical
     rhythm using the EXACT same structured fields, match measured ESC-50 clips to the 10 LLM profiles
     on CPU within each 10-way group, and compare against 5 independent name shuffles!
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
V2_DIR = BASE / "beans_bridge" / "first_contact_v2"
FC_DIR = BASE / "beans_bridge" / "first_contact"
sys.path.insert(0, str(V2_DIR))
sys.path.insert(1, str(FC_DIR))

from dev_tune_v2_synth import LLM_CFGS, V2Scorer, run_sentence_reading_check
from fc_core import eval_10way_all_rotations_items
from v2_core import (
    LETTERS_10,
    SEED,
    bootstrap_ci,
    extract_rhythm_fields,
    fields_to_numeric_vec,
    l2_norm,
    paired_stat,
    parse_llm_reverse_profile,
    rhythm_fields_to_sentence,
    tie_aware_hits,
)


@torch.no_grad()
def query_llm_reverse_profiles(scorer, class_names):
    """Give the LLM ONLY each sound's NAME (zero audio!) and ask for its typical rhythm fields."""
    profiles = {}
    raw_texts = {}
    for nm in class_names:
        body = (
            f"Describe the typical temporal rhythm of a 5-second recording of the sound: \"{nm}\".\n"
            f"Answer using ONLY these exact 6 lines (replace bracketed values):\n"
            f"pattern_type: [one of: steady, regularly repeating, irregular bursts, one-off, changing continuous]\n"
            f"active_duration: [seconds between 0.2 and 5.0]\n"
            f"events: [typical number of separate events in 5 seconds, 1 to 25]\n"
            f"event_duration: [typical duration of one event in seconds, 0.1 to 5.0]\n"
            f"gap_duration: [typical silent gap between events in seconds, 0.0 if continuous]\n"
            f"regularity: [one of: very regular, somewhat regular, irregular, not pulsed]\n"
            f"steadiness: [one of: steady, moderately varying, strongly changing]"
        )
        prompt = scorer._wrap_chat(body, "Output only those 7 labeled lines.")
        ids = torch.tensor([scorer.tok.encode(prompt, add_special_tokens=scorer.add_sp)], device="cuda")
        gen = scorer.model.generate(
            input_ids=ids, max_new_tokens=96, do_sample=False,
            pad_token_id=scorer.pad_id,
        )
        txt = scorer.tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip()
        raw_texts[nm] = txt
        profiles[nm] = parse_llm_reverse_profile(txt)
    return profiles, raw_texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True, choices=["qwen25_7b", "llama31_8b"])
    ap.add_argument("--batch-size", type=int, default=48)
    args = ap.parse_args()

    t0 = time.time()
    dev = json.loads((V2_DIR / "v2_dev_chosen.json").read_text())
    qdb = float(dev["testA"]["locked_rule_params"]["quiet_db"])
    scos = float(dev["testA"]["locked_rule_params"]["steady_cos"])

    ze = np.load(FC_DIR / "esc50_trimmed_dasheng_steps.npz", allow_pickle=True)
    vecs, dbs, lens = ze["step_vecs"], ze["step_db"], ze["lengths"]
    y = ze["target"].astype(np.int64)
    files = [str(f) for f in ze["files"]]
    classes = [str(c) for c in ze["classes"]]
    N = len(y)

    # Extract fixed class-free rhythm fields & plain-English sentences for all 2,000 ESC-50 clips
    fields_all = [extract_rhythm_fields(vecs[i, : int(lens[i])], dbs[i, : int(lens[i])], quiet_db=qdb, steady_cos_thresh=scos) for i in range(N)]
    sents_a = [rhythm_fields_to_sentence(f) for f in fields_all]
    X_meas = np.stack([fields_to_numeric_vec(f) for f in fields_all], axis=0)  # (2000, 9)

    # Control b: description from another class in the same 10-way group
    sents_b = [""] * N
    for s in range(5):
        cids = [c for c in range(50) if c % 5 == s]
        by_c = {c: np.flatnonzero(y == c) for c in cids}
        for ci_loc, c in enumerate(cids):
            donor_c = cids[(ci_loc + 1) % 10]
            for k, idx_i in enumerate(by_c[c]):
                sents_b[idx_i] = sents_a[by_c[donor_c][k % len(by_c[donor_c])]]

    # Load LLM
    cfg = LLM_CFGS[args.llm]
    local_only = True if (cfg["local_only"] or any(Path(cfg["cache_dir"]).iterdir())) else False
    print(f"\n================ [V2 TEST A: Rhythm in Words] {args.llm} (quiet_db={qdb}, steady_cos={scos}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(cfg["repo"], cache_dir=cfg["cache_dir"], local_files_only=local_only)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["repo"], dtype=torch.bfloat16, device_map="cuda", cache_dir=cfg["cache_dir"], local_files_only=local_only
    ).eval()
    scorer = V2Scorer(model, tok, use_chat_template=cfg["use_chat_template"])

    # 1. Reading check on plain-English descriptions (MUST PASS!)
    rc = run_sentence_reading_check(scorer)
    print(f"  [1/3 Reading Check on Descriptions] raw={rc['raw']*100:.1f}% | cal={rc['cal']*100:.1f}% | by_cat={rc['by_cat_cal']}", flush=True)

    # 2. Forward 10-way on ESC-50 (ALL 10 rotations!)
    arm_specs = [
        ("a_true_description", sents_a),
        ("b_other_class_description", sents_b),
        ("c_no_description", [None] * N),
    ]
    item_raw = {a: np.zeros(N) for a, _ in arm_specs}
    item_cal = {a: np.zeros(N) for a, _ in arm_specs}
    cls_raw = {a: np.zeros(50) for a, _ in arm_specs}
    cls_cal = {a: np.zeros(50) for a, _ in arm_specs}
    null_cache = {}

    print("  [2/3 Forward 10-way ESC-50 (ALL 10 rotations)]...", flush=True)
    for s in range(5):
        cids = [c for c in range(50) if c % 5 == s]
        opt_names = [classes[c] for c in cids]
        tidx = np.flatnonzero(np.isin(y, cids))
        c2l = {c: j for j, c in enumerate(cids)}
        yloc = np.array([c2l[int(y[i])] for i in tidx], dtype=np.int64)
        for a_key, s_all in arm_specs:
            sub_s = [s_all[i] for i in tidx]
            def _fn(rot_names, items, _is_null=(a_key == "c_no_description")):
                opts = "\n".join(f"{ch}. {nm}" for ch, nm in zip(LETTERS_10, rot_names))
                def _mkp(st):
                    body = (
                        f"Which of these 10 sounds best matches this temporal rhythm description?\n"
                        f"{opts}\n"
                        f"Description: {'(none provided)' if st is None else st}"
                    )
                    return scorer._wrap_chat(body, "Reply with only the single letter (A-J).")
                ck = tuple(rot_names)
                if ck not in null_cache:
                    null_cache[ck] = scorer.score_texts([_mkp(None)], scorer.l10_ids, batch_size=1)[0]
                nl = null_cache[ck]
                if _is_null:
                    return np.tile(nl[None, :], (len(items), 1)), nl
                rl = scorer.score_texts([_mkp(st) for st in items], scorer.l10_ids, batch_size=args.batch_size)
                return rl, nl
            r = eval_10way_all_rotations_items(_fn, opt_names, sub_s, yloc)
            item_raw[a_key][tidx], item_cal[a_key][tidx] = r["item_raw_acc"], r["item_cal_acc"]
            for j, c in enumerate(cids):
                cls_raw[a_key][c], cls_cal[a_key][c] = r["class_raw_acc"][j], r["class_cal_acc"][j]

    fwd_arms = {}
    for a_key, _ in arm_specs:
        rm, rse, rci = bootstrap_ci(cls_raw[a_key])
        cm, cse, cci = bootstrap_ci(cls_cal[a_key])
        fwd_arms[a_key] = {
            "raw": {"mean": rm, "se": rse, "ci95": rci, "n": 50, "per_class": cls_raw[a_key].tolist()},
            "cal": {"mean": cm, "se": cse, "ci95": cci, "n": 50, "per_class": cls_cal[a_key].tolist()},
        }
        print(f"    {a_key:26s} | raw={rm*100:5.2f}% [{rci[0]*100:4.1f},{rci[1]*100:4.1f}] | cal={cm*100:5.2f}% [{cci[0]*100:4.1f},{cci[1]*100:4.1f}]", flush=True)
    fwd_diff = paired_stat(cls_cal["a_true_description"], cls_cal["b_other_class_description"])
    print(f"    Forward (a - b cal): {fwd_diff['diff']*100:+.2f} pp [{fwd_diff['ci95'][0]*100:+.1f},{fwd_diff['ci95'][1]*100:+.1f}] (p={fwd_diff['wilcoxon_p']:.4g})", flush=True)

    # 3. Reverse: Name-only LLM typical rhythm profiles -> CPU matching vs 5 name shuffles!
    print("  [3/3 Reverse: Querying LLM for 50 sound NAME rhythm profiles & matching measured clips on CPU]...", flush=True)
    rev_profiles, rev_raw_texts = query_llm_reverse_profiles(scorer, classes)
    P_llm = np.stack([fields_to_numeric_vec(rev_profiles[nm]) for nm in classes], axis=0)  # (50, 9)

    def match_cpu(P_mat):
        hits = np.zeros(N, dtype=np.float64)
        cls_m = np.zeros(50, dtype=np.float64)
        for s in range(5):
            cids = [c for c in range(50) if c % 5 == s]
            tidx = np.flatnonzero(np.isin(y, cids))
            c2l = {c: j for j, c in enumerate(cids)}
            yloc = np.array([c2l[int(y[i])] for i in tidx], dtype=np.int64)
            # Standardize measured clips & LLM profiles using ONLY unlabeled group means/stds (zero labels!)
            Xm = X_meas[tidx]
            Xm_z = (Xm - Xm.mean(axis=0)) / np.maximum(Xm.std(axis=0), 1e-6)
            Pm = P_mat[cids]
            Pm_z = (Pm - Pm.mean(axis=0)) / np.maximum(Pm.std(axis=0), 1e-6)
            sims = l2_norm(Xm_z) @ l2_norm(Pm_z).T
            h = tie_aware_hits(sims, yloc)
            hits[tidx] = h
            for j, c in enumerate(cids):
                cls_m[c] = float(h[yloc == j].mean())
        return hits, cls_m

    rev_hits, rev_cls = match_cpu(P_llm)
    rm, rse, rci = bootstrap_ci(rev_cls)
    shuf_cls_list = []
    shuf_hits_0 = None
    for k in range(5):
        perm = np.random.default_rng(SEED + 6000 + k).permutation(50)
        sh_h, sh_c = match_cpu(P_llm[perm])
        if k == 0:
            shuf_hits_0 = sh_h
        shuf_cls_list.append(sh_c)
    shuf_mean_cls = np.mean(shuf_cls_list, axis=0)
    sm, sse, sci = bootstrap_ci(shuf_mean_cls)
    rev_diff = paired_stat(rev_cls, shuf_mean_cls)
    print(f"    Reverse CPU match: {rm*100:5.2f}% [{rci[0]*100:4.1f},{rci[1]*100:4.1f}] vs 5-shuffle {sm*100:5.2f}% [{sci[0]*100:4.1f},{sci[1]*100:4.1f}] | diff={rev_diff['diff']*100:+.2f} pp [{rev_diff['ci95'][0]*100:+.1f},{rev_diff['ci95'][1]*100:+.1f}] (p={rev_diff['wilcoxon_p']:.4g})", flush=True)

    # Save per-clip CSV for Test A
    rows = ["clip_idx,file,true_class,true_name,a_raw,a_cal,b_raw,b_cal,c_raw,c_cal,reverse_cpu_hit,reverse_shuf0_hit,description"]
    for i in range(N):
        tc = int(y[i])
        desc_safe = sents_a[i].replace(",", ";")
        rows.append(
            f"{i},{files[i]},{tc},{classes[tc]},"
            f"{item_raw['a_true_description'][i]:.6f},{item_cal['a_true_description'][i]:.6f},"
            f"{item_raw['b_other_class_description'][i]:.6f},{item_cal['b_other_class_description'][i]:.6f},"
            f"{item_raw['c_no_description'][i]:.6f},{item_cal['c_no_description'][i]:.6f},"
            f"{rev_hits[i]:.6f},{shuf_hits_0[i]:.6f},{desc_safe}"
        )
    (V2_DIR / f"per_clip_testA_{args.llm}_esc50.csv").write_text("\n".join(rows) + "\n")

    out = {
        "llm": args.llm,
        "role": "exploratory_testA_rhythm_in_words",
        "locked_rule_params": {"quiet_db": qdb, "steady_cos": scos},
        "reading_check_descriptions": rc,
        "forward_10way": fwd_arms,
        "forward_a_minus_b_cal": fwd_diff,
        "reverse_cpu_match": {"mean": rm, "se": rse, "ci95": rci, "n": 50, "per_class": rev_cls.tolist()},
        "reverse_shuffled_5x": {"mean": sm, "se": sse, "ci95": sci, "n": 50, "per_class": shuf_mean_cls.tolist()},
        "reverse_minus_shuf5": rev_diff,
        "reverse_profiles_50": rev_profiles,
        "reverse_raw_texts_50": rev_raw_texts,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (V2_DIR / f"testA_{args.llm}_results.json").write_text(json.dumps(out, indent=2))
    print(f"[V2 TEST A] {args.llm} COMPLETE in {out['elapsed_sec']}s", flush=True)

    del model, tok, scorer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
