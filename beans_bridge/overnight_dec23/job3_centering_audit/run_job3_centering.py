"""Job 3 (overnight_dec23): Systematic CPU comparison of all three test-clip centering modes
on ESC-50 (n=50 classes, 25 pairs; Job 1 clean_163 concepts) and FSD50K (n=90 classes, 16 pairs;
Job 2 per-group cleaned concepts):
  (a) same_dataset_other: mean of unlabeled real clips from other classes in same dataset
  (b) cross_dataset_unlabeled (PRIMARY): mean of unlabeled real clips from the OTHER dataset
  (c) synth_only (STRICT ZERO REAL AUDIO): synthetic training mean only (no real audio at all)
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT = BASE / "beans_bridge" / "overnight_dec23" / "job3_centering_audit"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261223
READABLE_LAYERS = ["embed_tokens"] + [f"L{i}" for i in range(15)]


def l2_norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def bootstrap_ci(vals, n_boot=10000, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, dtype=np.float64)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(len(vals))), [float(lo), float(hi)]


def fit_procrustes(X_tr, Y_tr):
    mu_x = X_tr.mean(axis=0)
    mu_y = Y_tr.mean(axis=0)
    U, S, Vt = np.linalg.svd((X_tr - mu_x).T @ (Y_tr - mu_y), full_matrices=False)
    return mu_x, mu_y, U @ Vt


def paired_stat(a, b):
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    m, se, ci = bootstrap_ci(d)
    p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return {"diff": m, "se": se, "ci95": ci, "wilcoxon_p": p}


def eval_esc50_modes(X_synth, Y_synth, X_esc, y_esc, Y_esc, mu_other_ds):
    mu_x_s, mu_y_s, R = fit_procrustes(X_synth, Y_synth)
    out = {}
    for cmode in ["a_same_dataset", "b_cross_dataset_primary", "c_synth_only_zero_real"]:
        acc10 = np.zeros(50)
        acc5 = np.zeros(50)
        acc2 = np.zeros(25)
        pred10 = np.zeros(len(y_esc), dtype=np.int64)
        pi = 0
        for s in range(5):
            unseen = [c for c in range(50) if c % 5 == s]
            tmask = np.isin(y_esc, unseen)
            tidx = np.where(tmask)[0]
            if cmode == "a_same_dataset":
                Xc = X_esc[tidx] - X_esc[~tmask].mean(axis=0)
            elif cmode == "b_cross_dataset_primary":
                Xc = X_esc[tidx] - mu_other_ds
            else:
                Xc = X_esc[tidx] - mu_x_s
            sims = l2_norm(Xc @ R) @ l2_norm(Y_esc[unseen] - mu_y_s).T
            pg = np.array([unseen[i] for i in np.argmax(sims, axis=1)], dtype=np.int64)
            pred10[tidx] = pg
            yt = y_esc[tidx]
            for c in unseen:
                m = yt == c
                acc10[c] = float(np.mean(pg[m] == c))
                acc5[c] = float(np.mean((pg[m] // 10) == (c // 10)))
            for cat in range(5):
                cp = [c for c in unseen if c // 10 == cat]
                i0, i1 = unseen.index(cp[0]), unseen.index(cp[1])
                m0, m1 = yt == cp[0], yt == cp[1]
                acc2[pi] = 0.5 * (float(np.mean(sims[m0, i0] > sims[m0, i1])) + float(np.mean(sims[m1, i1] > sims[m1, i0])))
                pi += 1
        m10, se10, ci10 = bootstrap_ci(acc10)
        m5, se5, ci5 = bootstrap_ci(acc5)
        m2, se2, ci2 = bootstrap_ci(acc2)
        out[cmode] = {
            "way10": {"mean": m10, "se": se10, "ci95": ci10, "n": 50, "per_class": acc10.tolist()},
            "way5": {"mean": m5, "se": se5, "ci95": ci5, "n": 50},
            "way2": {"mean": m2, "se": se2, "ci95": ci2, "n": 25, "per_pair": acc2.tolist()},
            "pred10": pred10,
        }
    out["contrasts_10way"] = {
        "b_minus_a": paired_stat(out["b_cross_dataset_primary"]["way10"]["per_class"], out["a_same_dataset"]["way10"]["per_class"]),
        "c_minus_b": paired_stat(out["c_synth_only_zero_real"]["way10"]["per_class"], out["b_cross_dataset_primary"]["way10"]["per_class"]),
        "c_minus_a": paired_stat(out["c_synth_only_zero_real"]["way10"]["per_class"], out["a_same_dataset"]["way10"]["per_class"]),
    }
    return out


def eval_fsd50k_modes(X300, Y300, group_masks, X_fsd, y_fsd, g_fsd, Y_fsd, locked_fsd, mu_other_ds):
    out = {}
    for cmode in ["a_same_dataset", "b_cross_dataset_primary", "c_synth_only_zero_real"]:
        acc10 = np.zeros(90)
        pair_accs = []
        pred10 = np.zeros(len(y_fsd), dtype=np.int64)
        for gid in range(9):
            kept = group_masks[gid]["final_kept_idx"]
            mu_x_s, mu_y_s, R = fit_procrustes(X300[kept], Y300[kept])
            tmask = g_fsd == gid
            tidx = np.where(tmask)[0]
            if cmode == "a_same_dataset":
                Xc = X_fsd[tidx] - X_fsd[~tmask].mean(axis=0)
            elif cmode == "b_cross_dataset_primary":
                Xc = X_fsd[tidx] - mu_other_ds
            else:
                Xc = X_fsd[tidx] - mu_x_s
            cids = list(range(gid * 10, (gid + 1) * 10))
            sims = l2_norm(Xc @ R) @ l2_norm(Y_fsd[cids] - mu_y_s).T
            pg = np.array([cids[i] for i in np.argmax(sims, axis=1)], dtype=np.int64)
            pred10[tidx] = pg
            yt = y_fsd[tidx]
            for c in cids:
                m = yt == c
                acc10[c] = float(np.mean(pg[m] == c))
            raw_to_loc = {locked_fsd["groups"][gid]["classes"][k]["raw_label"]: k for k in range(10)}
            for pr in locked_fsd["groups"][gid]["same_parent_pairs"]:
                i0, i1 = raw_to_loc[pr["c0"]], raw_to_loc[pr["c1"]]
                m0, m1 = yt == cids[i0], yt == cids[i1]
                pair_accs.append(0.5 * (float(np.mean(sims[m0, i0] > sims[m0, i1])) + float(np.mean(sims[m1, i1] > sims[m1, i0]))))
        m10, se10, ci10 = bootstrap_ci(acc10)
        m2, se2, ci2 = bootstrap_ci(pair_accs)
        out[cmode] = {
            "way10": {"mean": m10, "se": se10, "ci95": ci10, "n": 90, "per_class": acc10.tolist()},
            "way2_same_parent": {"mean": m2, "se": se2, "ci95": ci2, "n": len(pair_accs), "per_pair": pair_accs},
            "pred10": pred10,
        }
    out["contrasts_10way"] = {
        "b_minus_a": paired_stat(out["b_cross_dataset_primary"]["way10"]["per_class"], out["a_same_dataset"]["way10"]["per_class"]),
        "c_minus_b": paired_stat(out["c_synth_only_zero_real"]["way10"]["per_class"], out["b_cross_dataset_primary"]["way10"]["per_class"]),
        "c_minus_a": paired_stat(out["c_synth_only_zero_real"]["way10"]["per_class"], out["a_same_dataset"]["way10"]["per_class"]),
    }
    return out


def main():
    t0 = time.time()
    f300 = np.load(BASE / "beans_bridge" / "concept_scaling_tta" / "audioldm2_300concepts_feats.npz", allow_pickle=True)
    q300 = np.load(BASE / "beans_bridge" / "concept_scaling_tta" / "qwen_300concepts_reps.npz", allow_pickle=True)
    qesc = np.load(BASE / "beans_bridge" / "zero_example_align" / "all_layers_class_reps.npz", allow_pickle=True)
    qfsd = np.load(BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "qwen_fsd50k_reps.npz", allow_pickle=True)
    esc_real = np.load(BASE / "esc" / "feats.npz", allow_pickle=True)
    fsd_real = np.load(BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "fsd50k_eval_feats.npz", allow_pickle=True)

    clean_manifest = json.loads((BASE / "beans_bridge" / "overnight_dec23" / "job1_clean_concepts" / "cleaned_concepts_manifest.json").read_text())
    esc_clean_idx = [r["orig_idx"] for r in clean_manifest["kept_concepts"]]
    fsd_masks = json.loads((BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "fsd50k_group_clean_masks.json").read_text())
    locked_fsd = json.loads((BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "fsd50k_groups_locked.json").read_text())

    X300 = {
        "dasheng": l2_norm(np.array([f300["dasheng"][f300["concept_id"] == i].mean(axis=0) for i in range(300)], dtype=np.float64)),
        "songmae": l2_norm(np.array([f300["songmae"][f300["concept_id"] == i].mean(axis=0) for i in range(300)], dtype=np.float64)),
    }
    Xesc = {
        "dasheng": l2_norm(np.asarray(esc_real["dasheng"], dtype=np.float64).mean(axis=1)),
        "songmae": l2_norm(np.asarray(esc_real["songmae"], dtype=np.float64).mean(axis=1)),
    }
    Xfsd = {
        "dasheng": l2_norm(np.asarray(fsd_real["dasheng"], dtype=np.float64)),
        "songmae": l2_norm(np.asarray(fsd_real["songmae"], dtype=np.float64)),
    }
    y_esc = np.asarray(esc_real["target"], dtype=np.int64)
    y_fsd = np.asarray(fsd_real["class_id"], dtype=np.int64)
    g_fsd = np.asarray(fsd_real["group_id"], dtype=np.int64)
    esc_files = [str(f) for f in esc_real["files"]]
    esc_classes = [str(c) for c in esc_real["classes"]]
    fsd_files = [str(f) for f in fsd_real["fnames"]]
    fsd_names = [str(c) for c in fsd_real["prompt_names"]]

    Y300 = np.asarray(q300["prompt_ctx"], dtype=np.float64)[:16].transpose(1, 0, 2)
    Yesc = np.asarray(qesc["prompt_ctx"], dtype=np.float64)[:16].transpose(1, 0, 2)
    Yfsd = np.asarray(qfsd["prompt_ctx"], dtype=np.float64)[:16].transpose(1, 0, 2)

    res = {"results": {}}
    md_lines = [
        "# Job 3 Summary — Real-Audio Centering Audit (CPU, Centered Orthogonal Procrustes)",
        "",
        "Comparing three test-clip centering modes:",
        "- **(a) `same_dataset_other`**: unlabeled real clips from other classes in the same dataset.",
        "- **(b) `cross_dataset_primary` (PRIMARY)**: unlabeled real clips from the **OTHER** dataset (FSD50K mean for ESC-50; ESC-50 mean for FSD50K; zero target-dataset audio).",
        "- **(c) `synth_only_zero_real` (STRICT ZERO REAL AUDIO)**: synthetic training mean only — the **only** mode labeled *zero real audio*.",
        "",
        "| Dataset | Encoder | Layer | (a) Same-DS (`95% CI`) | **(b) Cross-DS Primary (`95% CI`)** | **(c) Zero Real Audio (`95% CI`)** | `b − a` (`95% CI`) | `c − b` (`95% CI`) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]

    for enc, L_sel in [("dasheng", "L7"), ("songmae", "L9")]:
        res["results"][enc] = {}
        for L_name in [L_sel, "embed_tokens"]:
            li = READABLE_LAYERS.index(L_name)
            r_esc = eval_esc50_modes(X300[enc][esc_clean_idx], Y300[esc_clean_idx, li, :], Xesc[enc], y_esc, Yesc[:, li, :], Xfsd[enc].mean(axis=0))
            r_fsd = eval_fsd50k_modes(X300[enc], Y300[:, li, :], fsd_masks, Xfsd[enc], y_fsd, g_fsd, Yfsd[:, li, :], locked_fsd, Xesc[enc].mean(axis=0))

            # Save per-clip CSVs for primary Dasheng L7
            if enc == "dasheng" and L_name == L_sel:
                rows_e = ["clip_idx,file,true_class,true_name,pred_a,ok_a,pred_b_primary,ok_b_primary,pred_c_zero_real,ok_c_zero_real"]
                for i in range(len(y_esc)):
                    tc = int(y_esc[i])
                    pa, pb, pc = int(r_esc["a_same_dataset"]["pred10"][i]), int(r_esc["b_cross_dataset_primary"]["pred10"][i]), int(r_esc["c_synth_only_zero_real"]["pred10"][i])
                    rows_e.append(f"{i},{esc_files[i]},{tc},{esc_classes[tc]},{pa},{int(pa==tc)},{pb},{int(pb==tc)},{pc},{int(pc==tc)}")
                (OUT / "per_clip_esc50_centering_dasheng_L7.csv").write_text("\n".join(rows_e) + "\n")

                rows_f = ["clip_idx,fname,group_id,true_class,true_name,pred_a,ok_a,pred_b_primary,ok_b_primary,pred_c_zero_real,ok_c_zero_real"]
                for i in range(len(y_fsd)):
                    tc = int(y_fsd[i])
                    pa, pb, pc = int(r_fsd["a_same_dataset"]["pred10"][i]), int(r_fsd["b_cross_dataset_primary"]["pred10"][i]), int(r_fsd["c_synth_only_zero_real"]["pred10"][i])
                    rows_f.append(f"{i},{fsd_files[i]},{int(g_fsd[i])},{tc},{fsd_names[tc]},{pa},{int(pa==tc)},{pb},{int(pb==tc)},{pc},{int(pc==tc)}")
                (OUT / "per_clip_fsd50k_centering_dasheng_L7.csv").write_text("\n".join(rows_f) + "\n")

            # Strip pred10 numpy arrays before JSON dump
            for d_obj in (r_esc, r_fsd):
                for cm in ["a_same_dataset", "b_cross_dataset_primary", "c_synth_only_zero_real"]:
                    d_obj[cm].pop("pred10", None)

            res["results"][enc][L_name] = {"esc50": r_esc, "fsd50k": r_fsd}

            for ds_name, dobj in [("ESC-50 (`n=50`)", r_esc), ("FSD50K (`n=90`)", r_fsd)]:
                a = dobj["a_same_dataset"]["way10"]
                b = dobj["b_cross_dataset_primary"]["way10"]
                c = dobj["c_synth_only_zero_real"]["way10"]
                ba = dobj["contrasts_10way"]["b_minus_a"]
                cb = dobj["contrasts_10way"]["c_minus_b"]
                line = (
                    f"| {ds_name} | {enc} | `{L_name}` | "
                    f"{a['mean']*100:.2f}% `[{a['ci95'][0]*100:.1f},{a['ci95'][1]*100:.1f}]` | "
                    f"**{b['mean']*100:.2f}%** `[{b['ci95'][0]*100:.1f},{b['ci95'][1]*100:.1f}]` | "
                    f"**{c['mean']*100:.2f}%** `[{c['ci95'][0]*100:.1f},{c['ci95'][1]*100:.1f}]` | "
                    f"{ba['diff']*100:+.2f} `[{ba['ci95'][0]*100:+.1f},{ba['ci95'][1]*100:+.1f}]` | "
                    f"{cb['diff']*100:+.2f} `[{cb['ci95'][0]*100:+.1f},{cb['ci95'][1]*100:+.1f}]` |"
                )
                md_lines.append(line)
                print(line, flush=True)

    res["elapsed_sec"] = round(time.time() - t0, 2)
    (OUT / "job3_centering_results.json").write_text(json.dumps(res, indent=2))
    (OUT / "JOB3_SUMMARY.md").write_text("\n".join(md_lines) + "\n")
    print(f"\n[Job 3] DONE in {res['elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
