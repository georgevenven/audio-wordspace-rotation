"""Step 7 (beans_bridge/fix_dec23): Rerun Job 7 semantic meaning probes & free-form naming on
Qwen2.5-7B-Instruct using the FIXED Step 2 locked settings and all 873 clean concepts.
DROPS the "dangerous" question (which only had 2 Yes classes).
Questions kept: living, machine, indoors (3 questions) + free-form open-ended naming (2,000 clips).
Saves complete per-clip CSVs for every arm (Mode b, Mode c zero-real, CPU 10-way -> Qwen text,
CPU 873-open -> Qwen text, 5 shuffles, no-audio null, text oracle).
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
    bootstrap_ci,
    cpu_cosine_scores,
    fit_map,
    l2_norm,
    load_873_clean_dasheng_and_qwen,
    paired_stat,
    project_for_injection,
)

# Dropped "dangerous" (only 2 Yes classes)!
QUESTIONS = [
    ("living", "Is this sound made by a living thing? Answer with only Yes or No:\n"),
    ("machine", "Is this sound made by a machine? Answer with only Yes or No:\n"),
    ("indoors", "Would you usually hear this sound indoors? Answer with only Yes or No:\n"),
]


def eval_yesno(inj, q_suffix, inject_vecs, layer_idx, yes_id, no_id, batch_size=64):
    prompt = f"You hear a single sound: {inj.placeholder}.\n{q_suffix}"
    null_l = inj.score_batch_single_prompt(prompt, None, None, [yes_id, no_id])[0]
    null_diff = float(null_l[0] - null_l[1])
    if inject_vecs is None or layer_idx is None:
        return np.full(1, null_diff, dtype=np.float64), np.zeros(1, dtype=np.float64), null_diff
    lgs = inj.score_batch_single_prompt(prompt, inject_vecs, layer_idx, [yes_id, no_id], batch_size=batch_size)
    raw_diff = lgs[:, 0] - lgs[:, 1]
    cal_diff = raw_diff - null_diff
    return raw_diff, cal_diff, null_diff


@torch.no_grad()
def generate_freeform_names(inj, inject_vecs, layer_idx, batch_size=64, max_new_tokens=12):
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
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        gen_ids = [next_tok.cpu().numpy()[:, 0]]
        for _ in range(max_new_tokens - 1):
            out = inj.model(input_ids=next_tok, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            gen_ids.append(next_tok.cpu().numpy()[:, 0])
        gen_mat = np.stack(gen_ids, axis=1)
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
    chosen = json.loads((OUT / "chosen_settings.json").read_text())
    lm = chosen["llms"]["qwen25_7b"]["locked_mid"]
    li_m, hook_m, meth_m, lam_m, rec_m = int(lm["li"]), int(lm["hook_l"]), lm["method"], lm["lam"], lm["recipe"]
    print(f"[Step 7] Semantic meaning probes (living, machine, indoors) & free-form naming on Qwen2.5-7B", flush=True)
    print(f"         Using FIXED Step 2 locked settings: {lm['layer']} | {meth_m} (lam={lam_m}) | {rec_m} | M=873", flush=True)

    names_873, _, X_873, Y_873 = load_873_clean_dasheng_and_qwen()
    esc_real = np.load(BASE / "esc" / "feats.npz", allow_pickle=True)
    fsd_eval = np.load(BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "fsd50k_eval_feats.npz", allow_pickle=True)
    Y_esc = np.asarray(np.load(BASE / "beans_bridge" / "zero_example_align" / "all_layers_class_reps.npz", allow_pickle=True)["prompt_ctx"], dtype=np.float64)[:16].transpose(1, 0, 2)

    X_esc = l2_norm(np.asarray(esc_real["dasheng"], dtype=np.float64).mean(axis=1))
    y_esc = np.asarray(esc_real["target"], dtype=np.int64)
    esc_classes = [str(c) for c in esc_real["classes"]]
    esc_files = [str(f) for f in esc_real["files"]]
    mu_fsd = l2_norm(np.asarray(fsd_eval["dasheng"], dtype=np.float64)).mean(axis=0)

    # Fit locked map on all 873 clean concepts + 5 shuffles
    fit_clean = fit_map(X_873, Y_873[:, li_m, :], meth_m, lam=lam_m)
    Xc_b = X_esc - mu_fsd
    Xc_c = X_esc - fit_clean["mu_x"]
    vecs_b = project_for_injection(Xc_b, fit_clean, rec_m)
    vecs_c = project_for_injection(Xc_c, fit_clean, rec_m)

    shuf_vecs = []
    for k in range(5):
        rng_s = np.random.default_rng(SEED + 9000 + k)
        perm = rng_s.permutation(873)
        fit_s = fit_map(X_873, Y_873[perm, li_m, :], meth_m, lam=lam_m)
        shuf_vecs.append(project_for_injection(Xc_b, fit_s, rec_m))

    # CPU nearest-word lookup over (i) 10 unseen ESC-50 classes in each split, (ii) 873 clean concepts (open vocab)
    pred_esc10_cpu = np.zeros(len(y_esc), dtype=np.int64)
    for s in range(5):
        unseen = [c for c in range(50) if c % 5 == s]
        tidx = np.flatnonzero(np.isin(y_esc, unseen))
        sims = cpu_cosine_scores(Xc_b[tidx], fit_clean, Y_esc[unseen, li_m, :])
        pred_esc10_cpu[tidx] = np.array([unseen[i] for i in np.argmax(sims, axis=1)], dtype=np.int64)

    sims_873 = cpu_cosine_scores(Xc_b, fit_clean, Y_873[:, li_m, :])
    pred_873_cpu = np.argmax(sims_873, axis=1)

    cfg = LLM_CONFIGS["qwen25_7b"]
    tok = AutoTokenizer.from_pretrained(cfg["repo"], cache_dir=cfg["cache_dir"], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(cfg["repo"], dtype=torch.bfloat16, device_map="cuda", cache_dir=cfg["cache_dir"], local_files_only=True).eval()
    inj = LLMInjector(model, tok, use_chat_template=False)

    yes_id = tok.encode("Yes", add_special_tokens=False)[0]
    no_id = tok.encode("No", add_special_tokens=False)[0]

    @torch.no_grad()
    def ask_text_yesno(names, q_suffix):
        ans = np.zeros(len(names), dtype=np.int64)
        for i, name in enumerate(names):
            p = f"You hear a single sound: {name}.\n{q_suffix}"
            ids = torch.tensor([tok.encode(p, add_special_tokens=True)], device="cuda")
            lg = model(input_ids=ids).logits[0, -1, [yes_id, no_id]].float().cpu().numpy()
            ans[i] = 1 if (lg[0] - lg[1]) > 0 else 0
        return ans

    q_results = {}
    csv_q_cols = {}
    for q_key, q_suf in QUESTIONS:
        key_esc = ask_text_yesno(esc_classes, q_suf)
        key_873 = ask_text_yesno(names_873, q_suf)
        pos_rate = float(key_esc.mean())
        maj_chance = max(pos_rate, 1.0 - pos_rate)
        y_key_clip = key_esc[y_esc]

        r_b, c_b, ndiff = eval_yesno(inj, q_suf, vecs_b, hook_m, yes_id, no_id)
        r_c, c_c, _ = eval_yesno(inj, q_suf, vecs_c, hook_m, yes_id, no_id)
        r_ora, c_ora, _ = eval_yesno(inj, q_suf, Y_esc[y_esc, li_m, :], hook_m, yes_id, no_id)
        shuf_r, shuf_c = [], []
        for k in range(5):
            rs, cs, _ = eval_yesno(inj, q_suf, shuf_vecs[k], hook_m, yes_id, no_id)
            shuf_r.append(rs)
            shuf_c.append(cs)

        pred_cpu_esc10 = key_esc[pred_esc10_cpu]
        pred_cpu_873 = key_873[pred_873_cpu]

        def score_bin(pred_bin):
            cls_acc = np.array([float(np.mean(pred_bin[y_esc == c] == key_esc[c])) for c in range(50)], dtype=np.float64)
            m, se, ci = bootstrap_ci(cls_acc)
            yes_m = key_esc == 1
            no_m = key_esc == 0
            bal = float(0.5 * (cls_acc[yes_m].mean() + cls_acc[no_m].mean()))
            return {"acc": m, "se": se, "ci95": ci, "bal_acc": bal, "n": 50, "per_class": cls_acc.tolist()}

        s_b_raw = score_bin((r_b > 0).astype(np.int64))
        s_b_cal = score_bin((c_b > 0).astype(np.int64))
        s_c_raw = score_bin((r_c > 0).astype(np.int64))
        s_c_cal = score_bin((c_c > 0).astype(np.int64))
        s_ora_raw = score_bin((r_ora > 0).astype(np.int64))
        s_ora_cal = score_bin((c_ora > 0).astype(np.int64))
        s_null = score_bin(np.full(len(y_esc), 1 if ndiff > 0 else 0, dtype=np.int64))
        s_cpu10 = score_bin(pred_cpu_esc10)
        s_cpu873 = score_bin(pred_cpu_873)

        sh_cal_cls = np.mean([score_bin((cs > 0).astype(np.int64))["per_class"] for cs in shuf_c], axis=0)
        sh_raw_cls = np.mean([score_bin((rs > 0).astype(np.int64))["per_class"] for rs in shuf_r], axis=0)
        sh_bal_cal = float(np.mean([score_bin((cs > 0).astype(np.int64))["bal_acc"] for cs in shuf_c]))
        sh_bal_raw = float(np.mean([score_bin((rs > 0).astype(np.int64))["bal_acc"] for rs in shuf_r]))
        s_shuf_cal = {"acc": bootstrap_ci(sh_cal_cls)[0], "se": bootstrap_ci(sh_cal_cls)[1], "ci95": bootstrap_ci(sh_cal_cls)[2], "bal_acc": sh_bal_cal, "n": 50, "per_class": sh_cal_cls.tolist()}
        s_shuf_raw = {"acc": bootstrap_ci(sh_raw_cls)[0], "se": bootstrap_ci(sh_raw_cls)[1], "ci95": bootstrap_ci(sh_raw_cls)[2], "bal_acc": sh_bal_raw, "n": 50, "per_class": sh_raw_cls.tolist()}

        q_results[q_key] = {
            "question": q_suf.strip(),
            "key_yes_classes": int(key_esc.sum()),
            "key_no_classes": int((1 - key_esc).sum()),
            "majority_baseline": maj_chance,
            "qwen_audio_mode_b_raw": s_b_raw,
            "qwen_audio_mode_b_cal": s_b_cal,
            "qwen_audio_mode_c_zero_real_raw": s_c_raw,
            "qwen_audio_mode_c_zero_real_cal": s_c_cal,
            "cpu_lookup_10way_then_qwen_text": s_cpu10,
            "cpu_lookup_873open_then_qwen_text": s_cpu873,
            "shuffled_5x_raw": s_shuf_raw,
            "shuffled_5x_cal": s_shuf_cal,
            "no_audio_null": s_null,
            "text_oracle_raw": s_ora_raw,
            "text_oracle_cal": s_ora_cal,
            "contrast_qwen_b_cal_minus_shuf5_cal": paired_stat(s_b_cal["per_class"], sh_cal_cls),
            "contrast_qwen_b_cal_minus_cpu873": paired_stat(s_b_cal["per_class"], s_cpu873["per_class"]),
            "contrast_qwen_b_cal_minus_cpu10": paired_stat(s_b_cal["per_class"], s_cpu10["per_class"]),
        }
        csv_q_cols[q_key] = (
            y_key_clip, (r_b > 0).astype(int), (c_b > 0).astype(int), (r_c > 0).astype(int), (c_c > 0).astype(int),
            pred_cpu_esc10, pred_cpu_873, (shuf_c[0] > 0).astype(int), (r_ora > 0).astype(int),
        )
        print(
            f"  [Q:{q_key:7s}] key={int(key_esc.sum()):2d}Y/{int(50-key_esc.sum()):2d}N | "
            f"Qwen(b) raw={s_b_raw['acc']*100:5.1f}% (bal={s_b_raw['bal_acc']*100:4.1f}%) cal={s_b_cal['acc']*100:5.1f}% (bal={s_b_cal['bal_acc']*100:4.1f}%) {np.round(np.array(s_b_cal['ci95'])*100,1).tolist()} | "
            f"Qwen(c) cal={s_c_cal['acc']*100:5.1f}% (bal={s_c_cal['bal_acc']*100:4.1f}%) | "
            f"CPU10->txt={s_cpu10['acc']*100:5.1f}% | CPU873->txt={s_cpu873['acc']*100:5.1f}% | Shuf5 cal={s_shuf_cal['acc']*100:5.1f}% | Ora={s_ora_raw['acc']*100:5.1f}%",
            flush=True,
        )

    rows_q = ["clip_idx,file,true_class,true_name," + ",".join(
        f"{qk}_key,{qk}_qwen_b_raw,{qk}_qwen_b_cal,{qk}_qwen_c_raw,{qk}_qwen_c_cal,{qk}_cpu10_txt,{qk}_cpu873_txt,{qk}_shuf0_cal,{qk}_ora_raw"
        for qk, _ in QUESTIONS
    )]
    for i in range(len(y_esc)):
        tc = int(y_esc[i])
        vals = [str(i), esc_files[i], str(tc), esc_classes[tc]]
        for qk, _ in QUESTIONS:
            vals.extend(str(int(a[i])) for a in csv_q_cols[qk])
        rows_q.append(",".join(vals))
    (OUT / "per_clip_step7_yesno.csv").write_text("\n".join(rows_q) + "\n")

    # Free-form open-ended naming for EVERY clip (2,000 clips)
    print("\n  [Step 7] Generating free-form names for all 2,000 real ESC-50 clips...", flush=True)
    ff_b = generate_freeform_names(inj, vecs_b, hook_m, batch_size=64, max_new_tokens=12)
    ff_c = generate_freeform_names(inj, vecs_c, hook_m, batch_size=64, max_new_tokens=12)
    ff_shuf0 = generate_freeform_names(inj, shuf_vecs[0], hook_m, batch_size=64, max_new_tokens=12)
    ff_ora = generate_freeform_names(inj, Y_esc[:, li_m, :], hook_m, batch_size=50, max_new_tokens=12)

    def match_rate(preds):
        cls_hit = np.zeros(50)
        for c in range(50):
            cname = esc_classes[c].lower()
            words = [w for w in cname.split() if len(w) >= 3]
            idx = np.flatnonzero(y_esc == c)
            hits = [1.0 if (cname in preds[i].lower() or any(w in preds[i].lower() for w in words)) else 0.0 for i in idx]
            cls_hit[c] = float(np.mean(hits))
        m, se, ci = bootstrap_ci(cls_hit)
        return {"token_overlap_rate": m, "se": se, "ci95": ci, "n": 50}

    ff_stats = {
        "mode_b": match_rate(ff_b),
        "mode_c_zero_real": match_rate(ff_c),
        "shuf0": match_rate(ff_shuf0),
        "unique_outputs_mode_b": len(set(ff_b)),
        "unique_outputs_mode_c": len(set(ff_c)),
        "unique_outputs_shuf0": len(set(ff_shuf0)),
        "sample_mode_b_every100": [(esc_classes[int(y_esc[i])], ff_b[i], names_873[pred_873_cpu[i]]) for i in range(0, 2000, 100)],
        "oracle_50_classes": {esc_classes[c]: ff_ora[c] for c in range(50)},
    }
    print(
        f"  [Free-form] token_overlap: Mode(b)={ff_stats['mode_b']['token_overlap_rate']*100:.2f}% (uniq={ff_stats['unique_outputs_mode_b']}) | "
        f"Mode(c)={ff_stats['mode_c_zero_real']['token_overlap_rate']*100:.2f}% (uniq={ff_stats['unique_outputs_mode_c']}) | "
        f"Shuf0={ff_stats['shuf0']['token_overlap_rate']*100:.2f}% (uniq={ff_stats['unique_outputs_shuf0']})",
        flush=True,
    )

    rows_ff = ["clip_idx,file,true_class,true_name,freeform_mode_b,freeform_mode_c,freeform_shuf0,cpu_nearest_873"]
    for i in range(len(y_esc)):
        tc = int(y_esc[i])
        rows_ff.append(f"{i},{esc_files[i]},{tc},{esc_classes[tc]},{ff_b[i]},{ff_c[i]},{ff_shuf0[i]},{names_873[pred_873_cpu[i]]}")
    (OUT / "per_clip_step7_freeform.csv").write_text("\n".join(rows_ff) + "\n")

    out = {
        "locked_settings": lm,
        "dropped_question": "dangerous (only 2 Yes classes)",
        "yesno_probes": q_results,
        "freeform": ff_stats,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT / "step7_meaning_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n[Step 7] COMPLETE in {out['elapsed_sec']}s", flush=True)

    del model, tok, inj
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
