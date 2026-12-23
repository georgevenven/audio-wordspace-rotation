"""Job 5 (overnight_dec23): Reference comparators on the EXACT same ESC-50 (n=50 classes,
25 pairs) and FSD50K (n=90 classes, 16 pairs) questions:
  1. CLAP zero-shot (laion/larger_clap_general) on both ESC-50 and FSD50K.
  2. Real-labeled-audio fitted orthogonal Procrustes map (fit on held-out real classes:
     other 40 classes on ESC-50; other 80 classes on FSD50K) — evaluated via CPU lookup
     AND via frozen Qwen2.5-7B-Instruct using the locked Job 4a recipe.
Saves per-clip CSVs and cleans up temporary ESC-50 zip/WAVs and _clap_cache.
"""
import gc
import json
import os
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, ClapModel, ClapProcessor

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT = BASE / "beans_bridge" / "overnight_dec23" / "job5_references"
OUT.mkdir(parents=True, exist_ok=True)
CLAP_CACHE = BASE / "beans_bridge" / "overnight_dec23" / "_clap_cache"
QWEN_CACHE = BASE / "beans_bridge" / "icl_alignment" / "_hf_cache" / "hub"

sys.path.insert(0, str(BASE / "beans_bridge" / "overnight_dec23" / "job4_main_test"))
from run_job4_llm import LLMInjector, bootstrap_ci, fit_procrustes, l2_norm, project_for_injection

SEED = 20261223
SR_48K = 48000
CLIP_S = 5.0


def load_5s_48k(path):
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR_48K:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR_48K)
    tlen = int(CLIP_S * SR_48K)
    if len(y) < tlen:
        y = np.pad(y, (0, tlen - len(y)))
    else:
        y = y[:tlen]
    return y.astype(np.float32)


@torch.no_grad()
def encode_clap_esc50(esc_files, esc_classes):
    out_npz = OUT / "esc50_clap_feats.npz"
    if out_npz.exists():
        return np.load(out_npz, allow_pickle=True)

    tmp_dir = OUT / "_tmp_esc50"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    zip_path = tmp_dir / "esc50.zip"
    url = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
    print(f"[Job 5] Downloading ESC-50 WAVs from {url}...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "python"})
    with urllib.request.urlopen(req, timeout=300) as r, open(zip_path, "wb") as f:
        shutil.copyfileobj(r, f, length=1024 * 1024)
    print(f"  Downloaded {zip_path.stat().st_size/1e6:.1f} MB; extracting audio/...", flush=True)
    audio_dir = tmp_dir / "audio"
    audio_dir.mkdir(exist_ok=True)
    wanted = set(esc_files)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for m in zf.namelist():
            name = Path(m).name
            if name in wanted:
                with zf.open(m) as src, open(audio_dir / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    zip_path.unlink()

    paths = [audio_dir / fn for fn in esc_files]
    assert all(p.exists() for p in paths), "Missing extracted ESC-50 WAV files!"

    CLAP_CACHE.mkdir(parents=True, exist_ok=True)
    repo = "laion/larger_clap_general"
    print(f"  [CLAP] Loading {repo}...", flush=True)
    proc = ClapProcessor.from_pretrained(repo, cache_dir=str(CLAP_CACHE))
    model = ClapModel.from_pretrained(repo, cache_dir=str(CLAP_CACHE)).cuda().eval()

    t_embs = []
    for tmpl in ["The sound of {}", "A recording of {}"]:
        texts = [tmpl.format(n) for n in esc_classes]
        t_in = proc(text=texts, return_tensors="pt", padding=True).to("cuda")
        t_embs.append(l2_norm(model.get_text_features(**t_in).float().cpu().numpy()))
    text_vecs = l2_norm(np.mean(t_embs, axis=0)).astype(np.float32)

    audio_vecs = np.zeros((len(paths), text_vecs.shape[1]), dtype=np.float32)
    bs = 32
    for s in range(0, len(paths), bs):
        wavs = [load_5s_48k(p) for p in paths[s : s + bs]]
        a_in = proc(audio=wavs, sampling_rate=SR_48K, return_tensors="pt", padding=True).to("cuda")
        ae = model.get_audio_features(**a_in).float().cpu().numpy()
        audio_vecs[s : s + bs] = l2_norm(ae).astype(np.float32)

    del model, proc
    gc.collect()
    torch.cuda.empty_cache()
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print("  Deleted temporary ESC-50 WAVs cleanly.", flush=True)

    np.savez_compressed(out_npz, audio=audio_vecs, text=text_vecs, files=np.array(esc_files), classes=np.array(esc_classes))
    return np.load(out_npz, allow_pickle=True)


def eval_clap_on_groups(audio_vecs, text_vecs, y_true, files, names, groups_spec, ds_name):
    n_classes = len(names)
    N = len(y_true)
    acc10_cls = np.zeros(n_classes)
    acc5_cls = np.zeros(n_classes) if ds_name == "esc50" else None
    pair_accs = []
    rows10 = ["clip_idx,file,group_id,true_class,true_name,pred_clap,ok_clap"]
    rows2 = ["clip_idx,file,group_id,pair_id,true_class,true_name,c0,c1,pred_clap,ok_clap"]

    for g in groups_spec:
        gid = g["group_id"]
        cids = g["class_ids"]
        tidx = np.where(np.isin(y_true, cids))[0]
        sims = l2_norm(audio_vecs[tidx].astype(np.float64)) @ l2_norm(text_vecs[cids].astype(np.float64)).T
        ploc = np.argmax(sims, axis=1)
        pglob = np.array([cids[i] for i in ploc], dtype=np.int64)
        yt = y_true[tidx]
        for c in cids:
            m = yt == c
            acc10_cls[c] = float(np.mean(pglob[m] == c))
            if acc5_cls is not None:
                acc5_cls[c] = float(np.mean((pglob[m] // 10) == (c // 10)))
        for j, ci in enumerate(tidx):
            tc, pc = int(y_true[ci]), int(pglob[j])
            rows10.append(f"{int(ci)},{files[ci]},{gid},{tc},{names[tc]},{pc},{int(pc==tc)}")

        cid_to_loc = {c: j for j, c in enumerate(cids)}
        for pr in g["pairs"]:
            pid = len(pair_accs)
            c0, c1 = pr["c0_id"], pr["c1_id"]
            i0, i1 = cid_to_loc[c0], cid_to_loc[c1]
            m0, m1 = yt == c0, yt == c1
            ok0 = sims[m0, i0] > sims[m0, i1]
            ok1 = sims[m1, i1] > sims[m1, i0]
            pair_accs.append(float(0.5 * (np.mean(ok0) + np.mean(ok1))))
            for j_idx, ok_arr, tc in [(tidx[m0], ok0, c0), (tidx[m1], ok1, c1)]:
                for k_i, ci in enumerate(j_idx):
                    pc = tc if ok_arr[k_i] else (c1 if tc == c0 else c0)
                    rows2.append(f"{int(ci)},{files[ci]},{gid},{pid},{tc},{names[tc]},{c0},{c1},{pc},{int(pc==tc)}")

    (OUT / f"per_clip_clap_{ds_name}_10way.csv").write_text("\n".join(rows10) + "\n")
    (OUT / f"per_clip_clap_{ds_name}_2way.csv").write_text("\n".join(rows2) + "\n")
    m10, se10, ci10 = bootstrap_ci(acc10_cls)
    m2, se2, ci2 = bootstrap_ci(pair_accs)
    out = {
        "way10": {"mean": m10, "se": se10, "ci95": ci10, "n": n_classes, "per_class": acc10_cls.tolist()},
        "way2": {"mean": m2, "se": se2, "ci95": ci2, "n": len(pair_accs), "per_pair": pair_accs},
    }
    if acc5_cls is not None:
        m5, se5, ci5 = bootstrap_ci(acc5_cls)
        out["way5"] = {"mean": m5, "se": se5, "ci95": ci5, "n": n_classes}
    print(f"  [CLAP {ds_name:6s}] 10w(n={n_classes})={m10*100:5.2f}% CI{[round(x*100,1) for x in ci10]} | 2w(n={len(pair_accs)})={m2*100:5.2f}% CI{[round(x*100,1) for x in ci2]}", flush=True)
    return out


def eval_real_fitted_procrustes(inj, X, y, Y_all, files, names, groups_spec, ds_name, enc_name, locked_sel):
    """Fit centered orthogonal Procrustes on REAL labeled clips from OTHER groups (strictly unseen test classes!),
    evaluate CPU lookup + frozen Qwen2.5-7B at locked Job 4a layer/recipe (no retuning!)."""
    n_classes = len(names)
    N = len(y)
    li = locked_sel["li"]
    hook_l = locked_sel["hook_l"]
    rec = locked_sel["recipe"]

    cpu_cls = np.zeros(n_classes)
    qwen_raw_cls = np.zeros(n_classes)
    qwen_cal_cls = np.zeros(n_classes)
    cpu_pair = []
    qwen_pair_raw = []
    qwen_pair_cal = []
    rows10 = ["clip_idx,file,group_id,true_class,true_name,pred_cpu,ok_cpu,pred_qwen_raw,ok_qwen_raw,pred_qwen_cal,ok_qwen_cal"]
    rows2 = ["clip_idx,file,group_id,pair_id,true_class,true_name,c0,c1,pred_cpu,ok_cpu,pred_qwen_raw,ok_qwen_raw,pred_qwen_cal,ok_qwen_cal"]

    for g in groups_spec:
        gid = g["group_id"]
        cids = g["class_ids"]
        opt_names = [names[c] for c in cids]
        tmask = np.isin(y, cids)
        tidx = np.where(tmask)[0]
        tr_mask = ~tmask
        # Real class prototypes from OTHER classes only (zero unseen class leakage!)
        seen_cids = sorted(set(int(c) for c in y[tr_mask]))
        X_tr_proto = l2_norm(np.array([X[y == c].mean(axis=0) for c in seen_cids], dtype=np.float64))
        Y_tr_proto = Y_all[seen_cids, li, :]
        fit = fit_procrustes(X_tr_proto, Y_tr_proto)

        Xc = X[tidx] - X[tr_mask].mean(axis=0)
        # CPU lookup
        Yc = Y_all[cids, li, :] - fit["mu_y"]
        sims_cpu = l2_norm(Xc @ fit["R"]) @ l2_norm(Yc).T
        p_cpu = np.array([cids[i] for i in np.argmax(sims_cpu, axis=1)], dtype=np.int64)

        # Qwen GPU
        vecs = project_for_injection(Xc, fit, rec)
        rc, cc = inj.eval_10way_group(opt_names, vecs, hook_l)
        p_qr = np.array([cids[i] for i in np.argmax(rc, axis=1)], dtype=np.int64)
        p_qc = np.array([cids[i] for i in np.argmax(cc, axis=1)], dtype=np.int64)

        yt = y[tidx]
        for c in cids:
            m = yt == c
            cpu_cls[c] = float(np.mean(p_cpu[m] == c))
            qwen_raw_cls[c] = float(np.mean(p_qr[m] == c))
            qwen_cal_cls[c] = float(np.mean(p_qc[m] == c))
        for j, ci in enumerate(tidx):
            tc = int(y[ci])
            rows10.append(f"{int(ci)},{files[ci]},{gid},{tc},{names[tc]},{int(p_cpu[j])},{int(p_cpu[j]==tc)},{int(p_qr[j])},{int(p_qr[j]==tc)},{int(p_qc[j])},{int(p_qc[j]==tc)}")

        cid_to_loc = {c: j for j, c in enumerate(cids)}
        for pr in g["pairs"]:
            pid = len(cpu_pair)
            c0, c1 = pr["c0_id"], pr["c1_id"]
            i0, i1 = cid_to_loc[c0], cid_to_loc[c1]
            pmask = (yt == c0) | (yt == c1)
            p_tidx = tidx[pmask]
            p_y0 = (y[p_tidx] == c0)
            s_p = sims_cpu[pmask]
            cdiff = s_p[:, i0] - s_p[:, i1]
            cpu_pair.append(float(0.5 * (np.mean(cdiff[p_y0] > 0) + np.mean(cdiff[~p_y0] < 0))))

            d2 = inj.eval_2way_pair(names[c0], names[c1], vecs[pmask], hook_l)
            qwen_pair_raw.append(float(0.5 * (np.mean(d2["raw_bal"][p_y0] > 0) + np.mean(d2["raw_bal"][~p_y0] < 0))))
            qwen_pair_cal.append(float(0.5 * (np.mean(d2["cal_bal"][p_y0] > 0) + np.mean(d2["cal_bal"][~p_y0] < 0))))
            for j_c, ci in enumerate(p_tidx):
                tc = int(y[ci])
                pc = c0 if cdiff[j_c] > 0 else c1
                pqr = c0 if d2["raw_bal"][j_c] > 0 else c1
                pqc = c0 if d2["cal_bal"][j_c] > 0 else c1
                rows2.append(f"{int(ci)},{files[ci]},{gid},{pid},{tc},{names[tc]},{c0},{c1},{pc},{int(pc==tc)},{pqr},{int(pqr==tc)},{pqc},{int(pqc==tc)}")

    (OUT / f"per_clip_realmap_{enc_name}_{ds_name}_10way.csv").write_text("\n".join(rows10) + "\n")
    (OUT / f"per_clip_realmap_{enc_name}_{ds_name}_2way.csv").write_text("\n".join(rows2) + "\n")

    mc, sec, cic = bootstrap_ci(cpu_cls)
    mqr, seqr, ciqr = bootstrap_ci(qwen_raw_cls)
    mqc, seqc, ciqc = bootstrap_ci(qwen_cal_cls)
    p_mc, p_sec, p_cic = bootstrap_ci(cpu_pair)
    p_qr, p_seqr, p_ciqr = bootstrap_ci(qwen_pair_raw)
    p_qc, p_seqc, p_ciqc = bootstrap_ci(qwen_pair_cal)

    print(f"  [RealMap {enc_name:7s} {ds_name:6s} @ {locked_sel['layer']}] CPU 10w={mc*100:5.2f}% {[round(x*100,1) for x in cic]} | Qwen raw={mqr*100:5.2f}% cal={mqc*100:5.2f}% {[round(x*100,1) for x in ciqc]} | 2w CPU={p_mc*100:5.1f}% Qwen cal={p_qc*100:5.1f}%", flush=True)
    return {
        "layer": locked_sel["layer"],
        "recipe": rec,
        "way10_cpu": {"mean": mc, "se": sec, "ci95": cic, "n": n_classes, "per_class": cpu_cls.tolist()},
        "way10_qwen_raw": {"mean": mqr, "se": seqr, "ci95": ciqr, "n": n_classes, "per_class": qwen_raw_cls.tolist()},
        "way10_qwen_cal": {"mean": mqc, "se": seqc, "ci95": ciqc, "n": n_classes, "per_class": qwen_cal_cls.tolist()},
        "way2_cpu": {"mean": p_mc, "se": p_sec, "ci95": p_cic, "n": len(cpu_pair)},
        "way2_qwen_raw": {"mean": p_qr, "se": p_seqr, "ci95": p_ciqr, "n": len(qwen_pair_raw)},
        "way2_qwen_cal": {"mean": p_qc, "se": p_seqc, "ci95": p_ciqc, "n": len(qwen_pair_cal)},
    }


def main():
    t0 = time.time()
    esc_real = np.load(BASE / "esc" / "feats.npz", allow_pickle=True)
    fsd_real = np.load(BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "fsd50k_eval_feats.npz", allow_pickle=True)
    fsd_clap = np.load(BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "fsd50k_clap_feats.npz", allow_pickle=True)
    locked_fsd = json.loads((BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "fsd50k_groups_locked.json").read_text())
    qwen_j4 = json.loads((BASE / "beans_bridge" / "overnight_dec23" / "job4_main_test" / "job4_qwen25_7b_results.json").read_text())

    esc_files = [str(f) for f in esc_real["files"]]
    esc_classes = [str(c) for c in esc_real["classes"]]
    y_esc = np.asarray(esc_real["target"], dtype=np.int64)
    fsd_files = [str(f) for f in fsd_real["fnames"]]
    fsd_names = [str(c) for c in fsd_real["prompt_names"]]
    y_fsd = np.asarray(fsd_real["class_id"], dtype=np.int64)

    esc_groups = []
    for s in range(5):
        cids = [c for c in range(50) if c % 5 == s]
        pairs = [{"c0_id": [c for c in cids if c // 10 == cat][0], "c1_id": [c for c in cids if c // 10 == cat][1]} for cat in range(5)]
        esc_groups.append({"group_id": s, "class_ids": cids, "pairs": pairs})

    fsd_groups = []
    for g in range(9):
        cids = list(range(g * 10, (g + 1) * 10))
        raw_to_cid = {locked_fsd["groups"][g]["classes"][k]["raw_label"]: cids[k] for k in range(10)}
        pairs = [{"c0_id": raw_to_cid[pr["c0"]], "c1_id": raw_to_cid[pr["c1"]]} for pr in locked_fsd["groups"][g]["same_parent_pairs"]]
        fsd_groups.append({"group_id": g, "class_ids": cids, "pairs": pairs})

    # 1. CLAP zero-shot
    esc_clap = encode_clap_esc50(esc_files, esc_classes)
    clap_esc_res = eval_clap_on_groups(esc_clap["audio"], esc_clap["text"], y_esc, esc_files, esc_classes, esc_groups, "esc50")
    clap_fsd_res = eval_clap_on_groups(fsd_clap["audio"], fsd_clap["text"], y_fsd, fsd_files, fsd_names, fsd_groups, "fsd50k")

    # Wipe _clap_cache now that both ESC-50 and FSD50K CLAP features are saved!
    shutil.rmtree(CLAP_CACHE, ignore_errors=True)
    print("  Cleaned _clap_cache.", flush=True)

    # 2. Real-labeled-audio fitted Procrustes (CPU + Qwen2.5-7B at locked Job 4a layer/recipe)
    qesc = np.load(BASE / "beans_bridge" / "zero_example_align" / "all_layers_class_reps.npz", allow_pickle=True)
    qfsd = np.load(BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "qwen_fsd50k_reps.npz", allow_pickle=True)
    Yesc = np.asarray(qesc["prompt_ctx"], dtype=np.float64)[:16].transpose(1, 0, 2)
    Yfsd = np.asarray(qfsd["prompt_ctx"], dtype=np.float64)[:16].transpose(1, 0, 2)

    Xesc = {
        "dasheng": l2_norm(np.asarray(esc_real["dasheng"], dtype=np.float64).mean(axis=1)),
        "songmae": l2_norm(np.asarray(esc_real["songmae"], dtype=np.float64).mean(axis=1)),
    }
    Xfsd = {
        "dasheng": l2_norm(np.asarray(fsd_real["dasheng"], dtype=np.float64)),
        "songmae": l2_norm(np.asarray(fsd_real["songmae"], dtype=np.float64)),
    }

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", cache_dir=str(QWEN_CACHE), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16, device_map="cuda", cache_dir=str(QWEN_CACHE), local_files_only=True).eval()
    inj = LLMInjector(model, tok)

    realmap_res = {}
    for enc in ["dasheng", "songmae"]:
        locked_h = qwen_j4["encoders"][enc]["synthetic_selection"]["locked_hidden"]
        realmap_res[enc] = {
            "esc50": eval_real_fitted_procrustes(inj, Xesc[enc], y_esc, Yesc, esc_files, esc_classes, esc_groups, "esc50", enc, locked_h),
            "fsd50k": eval_real_fitted_procrustes(inj, Xfsd[enc], y_fsd, Yfsd, fsd_files, fsd_names, fsd_groups, "fsd50k", enc, locked_h),
        }

    del model, tok, inj
    gc.collect()
    torch.cuda.empty_cache()

    out = {
        "clap_repo": "laion/larger_clap_general",
        "clap": {"esc50": clap_esc_res, "fsd50k": clap_fsd_res},
        "real_audio_procrustes_qwen25_7b": realmap_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT / "job5_references_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n[Job 5] COMPLETE in {out['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
