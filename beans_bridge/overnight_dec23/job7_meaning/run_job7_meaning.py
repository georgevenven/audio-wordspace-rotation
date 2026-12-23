"""Job 7 (overnight_dec23): Exploratory semantic meaning probes & free-form naming on Qwen2.5-7B-Instruct.
On unseen real ESC-50 clips (5 canonical splits, n=50 classes, 2,000 clips), inject a single audio vector
using our locked Job 4a primary recipe (Dasheng, centered orthogonal Procrustes, cleaned 163 concepts,
L8 + radial_s3.0_norm, Mode (b) cross-dataset unlabeled centering; plus Mode (c) zero-real-audio):
  - Ask 4 implied-meaning yes/no questions:
      1. living:    "Is this sound made by a living thing?"
      2. machine:   "Is this sound made by a machine?"
      3. indoors:   "Would you usually hear this sound indoors?"
      4. dangerous: "Is this sound usually dangerous or a warning of danger?"
  - Answer key: Qwen2.5-7B's OWN text-only answer when given the true class name as text.
  - Comparators:
      (a) CPU nearest-word lookup (over the 10 unseen classes OR over the 163 training concepts) -> ask Qwen about that predicted word as text
      (b) 5 independent name-shuffle maps
      (c) no-audio null baseline
      (d) text oracle at L8
  - Free-form naming: ask Qwen for a short free-form name for every clip (greedy decoding, max 12 tokens)
    and save EVERY raw answer to per_clip_job7_freeform.csv!
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT = BASE / "beans_bridge" / "overnight_dec23" / "job7_meaning"
OUT.mkdir(parents=True, exist_ok=True)
QWEN_CACHE = BASE / "beans_bridge" / "icl_alignment" / "_hf_cache" / "hub"

sys.path.insert(0, str(BASE / "beans_bridge" / "overnight_dec23" / "job4_main_test"))
from run_job4_llm import LLMInjector, bootstrap_ci, fit_procrustes, l2_norm, project_for_injection

SEED = 20261223
QUESTIONS = [
    ("living", "Is this sound made by a living thing? Answer with only Yes or No:\n"),
    ("machine", "Is this sound made by a machine? Answer with only Yes or No:\n"),
    ("indoors", "Would you usually hear this sound indoors? Answer with only Yes or No:\n"),
    ("dangerous", "Is this sound usually dangerous or a warning of danger? Answer with only Yes or No:\n"),
]


def eval_yesno_for_prompt(inj, q_suffix, inject_vecs, layer_idx, yes_id, no_id, batch_size=32):
    prompt = f"You hear a single sound: {inj.placeholder}.\n{q_suffix}"
    null_l = inj.score_batch_single_prompt(prompt, None, None, [yes_id, no_id])[0]
    null_diff = float(null_l[0] - null_l[1])
    if inject_vecs is None or layer_idx is None:
        return np.full(1, null_diff, dtype=np.float32), np.zeros(1, dtype=np.float32), null_diff
    lgs = inj.score_batch_single_prompt(prompt, inject_vecs, layer_idx, [yes_id, no_id], batch_size=batch_size)
    raw_diff = lgs[:, 0] - lgs[:, 1]
    cal_diff = raw_diff - null_diff
    return raw_diff, cal_diff, null_diff


@torch.no_grad()
def generate_freeform_names(inj, inject_vecs, layer_idx, batch_size=32, max_new_tokens=12):
    prompt = f"You hear a single sound: {inj.placeholder}.\nName this sound in 1 to 4 words:\n"
    full_ids, pos = inj._find_pos(prompt)
    base_ids = torch.tensor(full_ids, device="cuda", dtype=torch.long)
    N = len(inject_vecs)
    vecs_t = torch.from_numpy(np.asarray(inject_vecs, dtype=np.float32)).to(device="cuda", dtype=inj.model.dtype)
    answers = []
    eos_id = inj.tok.eos_token_id
    nl_ids = set(inj.tok.encode("\n", add_special_tokens=False))

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        bs = end - start
        b_ids = base_ids[None, :].expand(bs, -1)
        b_vecs = vecs_t[start:end]

        # Prefill with hook on the sound position, then greedy decode with past_key_values!
        if layer_idx == -1:
            embs = inj.E_layer(b_ids).clone()
            embs[:, pos, :] = b_vecs
            out = inj.model(inputs_embeds=embs, use_cache=True)
        else:
            def _hook(module, args, output, _pos=pos, _v=b_vecs):
                if isinstance(output, tuple):
                    hs = output[0].clone()
                    hs[:, _pos, :] = _v
                    return (hs,) + output[1:]
                hs = output.clone()
                hs[:, _pos, :] = _v
                return hs
            h = inj.model.model.layers[layer_idx].register_forward_hook(_hook)
            try:
                out = inj.model(input_ids=b_ids, use_cache=True)
            finally:
                h.remove()

        past = out.past_key_values
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)  # (bs, 1)
        gen_ids = [next_tok.cpu().numpy()[:, 0]]
        for _ in range(max_new_tokens - 1):
            out = inj.model(input_ids=next_tok, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            gen_ids.append(next_tok.cpu().numpy()[:, 0])
        gen_mat = np.stack(gen_ids, axis=1)  # (bs, max_new_tokens)
        for row in gen_mat:
            toks = []
            for tid in row:
                if int(tid) == eos_id or int(tid) in nl_ids:
                    break
                toks.append(int(tid))
            txt = inj.tok.decode(toks, skip_special_tokens=True).strip().replace("\n", " ").replace(",", ";")
            answers.append(txt)
    return answers


def main():
    t0 = time.time()
    print("[Job 7] Semantic meaning probes & free-form naming on Qwen2.5-7B-Instruct...", flush=True)

    # Load data & locked Job 4a Qwen Dasheng recipe
    j4_qwen = json.loads((BASE / "beans_bridge" / "overnight_dec23" / "job4_main_test" / "job4_qwen25_7b_results.json").read_text())
    sel_h = j4_qwen["encoders"]["dasheng"]["synthetic_selection"]["locked_hidden"]
    li_h, hook_h, rec_h = sel_h["li"], sel_h["hook_l"], sel_h["recipe"]
    print(f"  Using locked Job 4a Dasheng recipe: {sel_h['layer']} + {rec_h}", flush=True)

    clean_m = json.loads((BASE / "beans_bridge" / "overnight_dec23" / "job1_clean_concepts" / "cleaned_concepts_manifest.json").read_text())
    clean_idx = [r["orig_idx"] for r in clean_m["kept_concepts"]]

    f300 = np.load(BASE / "beans_bridge" / "concept_scaling_tta" / "audioldm2_300concepts_feats.npz", allow_pickle=True)
    q300 = np.load(BASE / "beans_bridge" / "concept_scaling_tta" / "qwen_300concepts_reps.npz", allow_pickle=True)
    qesc = np.load(BASE / "beans_bridge" / "zero_example_align" / "all_layers_class_reps.npz", allow_pickle=True)
    esc_real = np.load(BASE / "esc" / "feats.npz", allow_pickle=True)
    fsd_real = np.load(BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "fsd50k_eval_feats.npz", allow_pickle=True)

    X300 = l2_norm(np.array([f300["dasheng"][f300["concept_id"] == i].mean(axis=0) for i in range(300)], dtype=np.float64))
    concepts_300 = [str(c) for c in f300["concepts"]]
    Y300 = np.asarray(q300["prompt_ctx"], dtype=np.float64)[:16].transpose(1, 0, 2)
    Yesc = np.asarray(qesc["prompt_ctx"], dtype=np.float64)[:16].transpose(1, 0, 2)
    X_esc = l2_norm(np.asarray(esc_real["dasheng"], dtype=np.float64).mean(axis=1))
    X_fsd = l2_norm(np.asarray(fsd_real["dasheng"], dtype=np.float64))
    y_esc = np.asarray(esc_real["target"], dtype=np.int64)
    esc_classes = [str(c) for c in esc_real["classes"]]
    esc_files = [str(f) for f in esc_real["files"]]
    mu_fsd = X_fsd.mean(axis=0)

    # Fit locked Procrustes on clean_163 + 5 shuffles
    fit_clean = fit_procrustes(X300[clean_idx], Y300[clean_idx, li_h, :])
    Xc_b = X_esc - mu_fsd
    Xc_c = X_esc - fit_clean["mu_x"]
    vecs_b = project_for_injection(Xc_b, fit_clean, rec_h)
    vecs_c = project_for_injection(Xc_c, fit_clean, rec_h)

    shuf_vecs = []
    for k in range(5):
        rng_s = np.random.default_rng(SEED + 9000 + k)
        perm = rng_s.permutation(len(clean_idx))
        fit_s = fit_procrustes(X300[clean_idx], Y300[np.array(clean_idx)[perm], li_h, :])
        shuf_vecs.append(project_for_injection(Xc_b, fit_s, rec_h))

    # CPU nearest-word lookup over (i) the 10 unseen ESC-50 classes in each split, and (ii) the 163 clean training concepts (open-vocab nearest word!)
    pred_esc10_cpu = np.zeros(len(y_esc), dtype=np.int64)
    for s in range(5):
        unseen = [c for c in range(50) if c % 5 == s]
        tidx = np.where(np.isin(y_esc, unseen))[0]
        sims = l2_norm(Xc_b[tidx] @ fit_clean["R"]) @ l2_norm(Yesc[unseen, li_h, :] - fit_clean["mu_y"]).T
        pred_esc10_cpu[tidx] = np.array([unseen[i] for i in np.argmax(sims, axis=1)], dtype=np.int64)

    sims_163 = l2_norm(Xc_b @ fit_clean["R"]) @ l2_norm(Y300[clean_idx, li_h, :] - fit_clean["mu_y"]).T
    pred_clean163_cpu = np.argmax(sims_163, axis=1)  # index into clean_idx

    # Load Qwen2.5-7B-Instruct
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", cache_dir=str(QWEN_CACHE), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16, device_map="cuda", cache_dir=str(QWEN_CACHE), local_files_only=True).eval()
    inj = LLMInjector(model, tok)

    yes_id = tok.encode("Yes", add_special_tokens=False)[0]
    no_id = tok.encode("No", add_special_tokens=False)[0]
    print(f"  Yes id={yes_id} ({tok.decode([yes_id])!r}), No id={no_id} ({tok.decode([no_id])!r})", flush=True)

    # 1. Build ground-truth answer key: Qwen's OWN text-only answer for all 50 ESC-50 class names AND all 163 clean concepts!
    @torch.no_grad()
    def ask_text_yesno(names, q_suffix):
        ans = np.zeros(len(names), dtype=np.int64)
        diffs = np.zeros(len(names), dtype=np.float32)
        for i, name in enumerate(names):
            p = f"You hear a single sound: {name}.\n{q_suffix}"
            ids = torch.tensor([tok.encode(p, add_special_tokens=True)], device="cuda")
            lg = model(input_ids=ids).logits[0, -1, [yes_id, no_id]].float().cpu().numpy()
            diffs[i] = float(lg[0] - lg[1])
            ans[i] = 1 if diffs[i] > 0 else 0
        return ans, diffs

    clean_names = [concepts_300[i] for i in clean_idx]
    q_results = {}
    csv_q_cols = {}
    for q_key, q_suf in QUESTIONS:
        key_esc, key_esc_diff = ask_text_yesno(esc_classes, q_suf)
        key_c163, _ = ask_text_yesno(clean_names, q_suf)
        pos_rate = float(key_esc.mean())
        maj_chance = max(pos_rate, 1.0 - pos_rate)
        y_key_clip = key_esc[y_esc]  # (2000,)

        # Evaluate Qwen audio injection (Mode b, Mode c, Oracle, Shuf5, Null)
        r_b, c_b, ndiff = eval_yesno_for_prompt(inj, q_suf, vecs_b, hook_h, yes_id, no_id)
        r_c, c_c, _ = eval_yesno_for_prompt(inj, q_suf, vecs_c, hook_h, yes_id, no_id)
        r_ora, c_ora, _ = eval_yesno_for_prompt(inj, q_suf, Yesc[y_esc, li_h, :], hook_h, yes_id, no_id)
        shuf_r = []
        shuf_c = []
        for k in range(5):
            rs, cs, _ = eval_yesno_for_prompt(inj, q_suf, shuf_vecs[k], hook_h, yes_id, no_id)
            shuf_r.append(rs)
            shuf_c.append(cs)

        # (a) CPU nearest-word -> Qwen text answer (both 10-way unseen lookup AND open 163-concept lookup!)
        pred_cpu_esc10 = key_esc[pred_esc10_cpu]
        pred_cpu_c163 = key_c163[pred_clean163_cpu]

        def score_binary_preds(pred_bin):
            # Per-class accuracy (n=50 classes), plus balanced accuracy across Yes-classes & No-classes!
            cls_acc = np.array([float(np.mean(pred_bin[y_esc == c] == key_esc[c])) for c in range(50)], dtype=np.float64)
            m, se, ci = bootstrap_ci(cls_acc)
            # Balanced acc (mean of acc on Yes-key classes and No-key classes)
            yes_m = key_esc == 1
            no_m = key_esc == 0
            bal = float(0.5 * (cls_acc[yes_m].mean() + cls_acc[no_m].mean())) if (yes_m.any() and no_m.any()) else m
            return {"acc": m, "se": se, "ci95": ci, "bal_acc": bal, "n": 50, "per_class": cls_acc.tolist()}

        # Compute balanced accuracy & raw/cal accuracy for every arm
        # Note: null-calibrated binary prediction uses cal_diff > 0 (which shifts threshold to balance prior!)
        s_b_raw = score_binary_preds((r_b > 0).astype(np.int64))
        s_b_cal = score_binary_preds((c_b > 0).astype(np.int64))
        s_c_raw = score_binary_preds((r_c > 0).astype(np.int64))
        s_c_cal = score_binary_preds((c_c > 0).astype(np.int64))
        s_ora_raw = score_binary_preds((r_ora > 0).astype(np.int64))
        s_ora_cal = score_binary_preds((c_ora > 0).astype(np.int64))
        s_null = score_binary_preds(np.full(len(y_esc), 1 if ndiff > 0 else 0, dtype=np.int64))
        s_cpu_esc10 = score_binary_preds(pred_cpu_esc10)
        s_cpu_c163 = score_binary_preds(pred_cpu_c163)

        shuf_cal_cls = np.mean([score_binary_preds((cs > 0).astype(np.int64))["per_class"] for cs in shuf_c], axis=0)
        shuf_raw_cls = np.mean([score_binary_preds((rs > 0).astype(np.int64))["per_class"] for rs in shuf_r], axis=0)
        shuf_bal = float(np.mean([score_binary_preds((cs > 0).astype(np.int64))["bal_acc"] for cs in shuf_c]))
        s_shuf_cal = {"acc": bootstrap_ci(shuf_cal_cls)[0], "se": bootstrap_ci(shuf_cal_cls)[1], "ci95": bootstrap_ci(shuf_cal_cls)[2], "bal_acc": shuf_bal, "n": 50}
        s_shuf_raw = {"acc": bootstrap_ci(shuf_raw_cls)[0], "se": bootstrap_ci(shuf_raw_cls)[1], "ci95": bootstrap_ci(shuf_raw_cls)[2], "n": 50}

        q_results[q_key] = {
            "question": q_suf.strip(),
            "key_yes_classes": int(key_esc.sum()),
            "key_no_classes": int((1 - key_esc).sum()),
            "majority_baseline": maj_chance,
            "qwen_audio_mode_b_raw": s_b_raw,
            "qwen_audio_mode_b_cal": s_b_cal,
            "qwen_audio_mode_c_zero_real_cal": s_c_cal,
            "qwen_audio_mode_c_zero_real_raw": s_c_raw,
            "cpu_lookup_10way_then_qwen_text": s_cpu_esc10,
            "cpu_lookup_163open_then_qwen_text": s_cpu_c163,
            "shuffled_5x_cal": s_shuf_cal,
            "shuffled_5x_raw": s_shuf_raw,
            "no_audio_null": s_null,
            "text_oracle_raw": s_ora_raw,
            "text_oracle_cal": s_ora_cal,
            "key_per_class": {esc_classes[c]: int(key_esc[c]) for c in range(50)},
        }
        csv_q_cols[q_key] = (y_key_clip, (r_b > 0).astype(int), (c_b > 0).astype(int), (c_c > 0).astype(int), pred_cpu_esc10, pred_cpu_c163)
        print(
            f"  [Q:{q_key:9s}] key={int(key_esc.sum()):2d}Y/{int(50-key_esc.sum()):2d}N | "
            f"Qwen(b) raw={s_b_raw['acc']*100:5.1f}% (bal={s_b_raw['bal_acc']*100:4.1f}%) cal={s_b_cal['acc']*100:5.1f}% (bal={s_b_cal['bal_acc']*100:4.1f}%) {np.round(np.array(s_b_cal['ci95'])*100,1).tolist()} | "
            f"CPU10->txt={s_cpu_esc10['acc']*100:5.1f}% (bal={s_cpu_esc10['bal_acc']*100:4.1f}%) | "
            f"CPU163->txt={s_cpu_c163['acc']*100:5.1f}% (bal={s_cpu_c163['bal_acc']*100:4.1f}%) | "
            f"Shuf5 cal={s_shuf_cal['acc']*100:5.1f}% (bal={s_shuf_cal['bal_acc']*100:4.1f}%) | Ora={s_ora_raw['acc']*100:5.1f}%",
            flush=True,
        )

    # Save per-clip yes/no CSV
    rows_q = ["clip_idx,file,true_class,true_name," + ",".join(f"{qk}_key,{qk}_qwen_b_raw,{qk}_qwen_b_cal,{qk}_qwen_c_cal,{qk}_cpu10_txt,{qk}_cpu163_txt" for qk, _ in QUESTIONS)]
    for i in range(len(y_esc)):
        tc = int(y_esc[i])
        vals = [str(i), esc_files[i], str(tc), esc_classes[tc]]
        for qk, _ in QUESTIONS:
            arrs = csv_q_cols[qk]
            vals.extend(str(int(a[i])) for a in arrs)
        rows_q.append(",".join(vals))
    (OUT / "per_clip_job7_yesno.csv").write_text("\n".join(rows_q) + "\n")

    # 2. Free-form open-ended naming for EVERY clip (2,000 clips, Mode b + Shuf0 + Oracle sample)
    print("\n  [Job 7] Generating free-form names for all 2,000 real ESC-50 clips (Mode b & Shuf0)...", flush=True)
    ff_b = generate_freeform_names(inj, vecs_b, hook_h, batch_size=32, max_new_tokens=12)
    ff_c = generate_freeform_names(inj, vecs_c, hook_h, batch_size=32, max_new_tokens=12)
    ff_shuf0 = generate_freeform_names(inj, shuf_vecs[0], hook_h, batch_size=32, max_new_tokens=12)
    ff_ora = generate_freeform_names(inj, Yesc[:, li_h, :], hook_h, batch_size=32, max_new_tokens=12)  # 50 classes

    # Simple lexical exact/substring match rate (exploratory)
    def match_rate(preds):
        cls_hit = np.zeros(50)
        for c in range(50):
            cname = esc_classes[c].lower()
            words = [w for w in cname.split() if len(w) >= 3]
            idx = np.where(y_esc == c)[0]
            hits = []
            for i in idx:
                pl = preds[i].lower()
                hits.append(1.0 if (cname in pl or any(w in pl for w in words)) else 0.0)
            cls_hit[c] = float(np.mean(hits))
        m, se, ci = bootstrap_ci(cls_hit)
        return {"token_overlap_rate": m, "se": se, "ci95": ci, "n": 50}

    ff_stats = {
        "mode_b": match_rate(ff_b),
        "mode_c_zero_real": match_rate(ff_c),
        "shuf0": match_rate(ff_shuf0),
        "unique_outputs_mode_b": len(set(ff_b)),
        "unique_outputs_shuf0": len(set(ff_shuf0)),
        "sample_mode_b_first20": [(esc_classes[int(y_esc[i])], ff_b[i], concepts_300[clean_idx[pred_clean163_cpu[i]]]) for i in range(0, 2000, 100)],
        "oracle_50_classes": {esc_classes[c]: ff_ora[c] for c in range(50)},
    }
    print(f"  [Free-form] token_overlap: Mode(b)={ff_stats['mode_b']['token_overlap_rate']*100:.2f}% (uniq={ff_stats['unique_outputs_mode_b']}) | Mode(c)={ff_stats['mode_c_zero_real']['token_overlap_rate']*100:.2f}% | Shuf0={ff_stats['shuf0']['token_overlap_rate']*100:.2f}% (uniq={ff_stats['unique_outputs_shuf0']})", flush=True)

    rows_ff = ["clip_idx,file,true_class,true_name,freeform_mode_b,freeform_mode_c,freeform_shuf0,cpu_nearest_clean163"]
    for i in range(len(y_esc)):
        tc = int(y_esc[i])
        nn163 = concepts_300[clean_idx[pred_clean163_cpu[i]]]
        rows_ff.append(f"{i},{esc_files[i]},{tc},{esc_classes[tc]},{ff_b[i]},{ff_c[i]},{ff_shuf0[i]},{nn163}")
    (OUT / "per_clip_job7_freeform.csv").write_text("\n".join(rows_ff) + "\n")

    out = {
        "locked_recipe": sel_h,
        "yesno_probes": q_results,
        "freeform": ff_stats,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT / "job7_meaning_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n[Job 7] COMPLETE in {out['elapsed_sec']}s!", flush=True)

    del model, tok, inj
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
