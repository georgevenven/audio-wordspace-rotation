"""Step 5b — Task 5: OTHER SENDERS, SAME RECEIVERS:
  Evaluates all 4 non-FSD50K senders (SongMAE birdsong 1536-D, DINOv2 CIFAR-100 768-D,
  BGE sentence encoder 768-D, UNTRAINED Dasheng ESC-50 768-D) on the same 4 frozen LLM receivers
  (Qwen2.5-7B, Llama-3.1-8B, Mistral-7B, Gemma-2-9B) using locked prompts & scale_mult from PROTOCOL.md!
  Reports LLM (ABX paired, single_raw, single_cal) and CPU cosine SIDE BY SIDE, with 95% class-level CIs,
  and saves EVERY per-trial logit to per_trial_task5_<model>.csv!
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

V3_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(V3_DIR))

from step2_3_4_fsd50k_dev import cpu_abx_metrics, run_abx_arm
from v3_core import (
    ABX_TEMPLATES,
    MODEL_ORDER,
    SEED,
    V3Injector,
    build_subspaces_v3,
    l2_norm,
    load_llm_v3,
    paired_stat,
    score_abx_both_orders_metrics,
    unload_llm_v3,
)

SENDERS = [
    ("songmae_birdsong", "sender_songmae_birdsong.npz"),
    ("dinov2_cifar100", "sender_dinov2_cifar100.npz"),
    ("bge_text", "sender_bge_text.npz"),
    ("untrained_dasheng_esc50", "sender_untrained_dasheng_esc50.npz"),
]


def build_sender_abx_trials(npz_path, seed_offset):
    d = np.load(npz_path, allow_pickle=True)
    X = l2_norm(d["X"])
    y = d["y"].astype(np.int64)
    class_names = [str(s) for s in d["class_names"]]
    file_ids = d["file_id"].astype(np.int64) if "file_id" in d else None
    n_c = len(class_names)
    rng = np.random.default_rng(SEED + seed_offset)
    by_c = {c: np.flatnonzero(y == c) for c in range(n_c)}

    out = {}
    for lv in ["L1_identical", "L3_same_class"]:
        trials = []
        for c in range(n_c):
            pool = rng.permutation(by_c[c])
            L_pool = len(pool)
            other_cs = [oc for oc in range(n_c) if oc != c]
            for t in range(10):
                i_x = int(pool[(2 * t) % L_pool])
                v_x = X[i_x]
                if lv == "L1_identical":
                    v_match = v_x.copy()
                else:
                    # Prefer a distinct recording (file_id) when available (SongMAE birdsong!)
                    i_m = None
                    if file_ids is not None:
                        diff_file = [int(idx) for idx in pool if file_ids[idx] != file_ids[i_x]]
                        if diff_file:
                            i_m = diff_file[t % len(diff_file)]
                    if i_m is None:
                        i_m = int(pool[(2 * t + 1) % L_pool])
                    assert i_m != i_x
                    v_match = X[i_m]

                fc = int(rng.choice(other_cs))
                v_foil = X[int(rng.choice(by_c[fc]))]

                rc0, rc1, rc2 = rng.choice(n_c, size=3, replace=False)
                d_x = X[int(rng.choice(by_c[int(rc0)]))]
                d_A = X[int(rng.choice(by_c[int(rc1)]))]
                d_B = X[int(rng.choice(by_c[int(rc2)]))]

                true_slot_o1 = t % 2
                if true_slot_o1 == 0:
                    candA, candB = v_match, v_foil
                else:
                    candA, candB = v_foil, v_match

                trials.append({
                    "trial_idx": len(trials),
                    "class_id": c,
                    "true_slot_o1": int(true_slot_o1),
                    "v_x": v_x,
                    "candA": candA,
                    "candB": candB,
                    "cos_x_candA": float(np.dot(v_x, candA)),
                    "cos_x_candB": float(np.dot(v_x, candB)),
                    "d_x": d_x,
                    "d_A": d_A,
                    "d_B": d_B,
                })
        out[lv] = trials
    meta = {
        "n_samples": int(X.shape[0]),
        "d_in": int(X.shape[1]),
        "n_classes": int(n_c),
        "dataset_name": str(d["dataset_name"]) if "dataset_name" in d else npz_path.stem,
    }
    return out, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODEL_ORDER)
    args = ap.parse_args()

    dev_cfg = json.loads((V3_DIR / "v3_dev_chosen.json").read_text())

    # Build trials & CPU baselines once across all 4 senders
    sender_data = {}
    cpu_refs = {}
    for si, (sname, fname) in enumerate(SENDERS):
        trs_by_lv, meta = build_sender_abx_trials(V3_DIR / fname, 5100 + si * 100)
        sender_data[sname] = (trs_by_lv, meta)
        cpu_refs[sname] = {lv: cpu_abx_metrics(trs)[0] for lv, trs in trs_by_lv.items()}
        print(
            f"[CPU {sname:24s}] d_in={meta['d_in']}, n_classes={meta['n_classes']} | "
            f"L1={cpu_refs[sname]['L1_identical']['mean']*100:.2f}% | "
            f"L3={cpu_refs[sname]['L3_same_class']['mean']*100:.2f}% "
            f"[{cpu_refs[sname]['L3_same_class']['ci95'][0]*100:.1f},{cpu_refs[sname]['L3_same_class']['ci95'][1]*100:.1f}]",
            flush=True,
        )

    for mk in args.models:
        t0 = time.time()
        mcfg = dev_cfg["models"][mk]
        abx_tpl = ABX_TEMPLATES[mcfg["chosen_abx_template"]]
        scale_mult = float(mcfg["chosen_scale_mult"])
        print(f"\n================ [Task 5: {mk}] scale={scale_mult} ================", flush=True)

        model, tok, spec = load_llm_v3(mk)
        try:
            inj = V3Injector(model, tok, placeholder=spec["placeholder"], batch_size=spec["batch_size"])
            abx_opts = abx_tpl["options"]
            ids_abx, pos_abx = inj.build_template_ids_and_slots(abx_tpl, 3)
            nosig_abx = inj.score_injected_batch(ids_abx, pos_abx, None, abx_opts)[0]

            E_np = model.model.embed_tokens.weight.detach().float().cpu().numpy()
            subs_by_dim = {}
            for d_in in sorted({meta["d_in"] for _, meta in sender_data.values()}):
                subs_by_dim[d_in] = build_subspaces_v3(E_np, d_in=d_in, seed=SEED)

            csv_rows = []
            res = {
                "model": mk,
                "chosen_abx_template": mcfg["chosen_abx_template"],
                "chosen_scale_mult": scale_mult,
                "nosig_abx_logits": nosig_abx.tolist(),
                "senders": {},
            }

            for si, (sname, _) in enumerate(SENDERS):
                trs_by_lv, meta = sender_data[sname]
                sub = subs_by_dim[meta["d_in"]]
                res["senders"][sname] = {"meta": meta, "levels": {}}

                for li, lv in enumerate(["L1_identical", "L3_same_class"]):
                    trs = trs_by_lv[lv]
                    m_w, lg1, lg2 = run_abx_arm(inj, ids_abx, pos_abx, sub, trs, scale_mult, nosig_abx, "word_with_mean", "word", True, False, 55000 + si * 200 + li * 20 + 1, opt_keys=abx_opts)
                    m_d, lg1_d, lg2_d = run_abx_arm(inj, ids_abx, pos_abx, sub, trs, scale_mult, nosig_abx, "destroyed", "word", True, True, 55000 + si * 200 + li * 20 + 2, opt_keys=abx_opts)
                    m_lo, lg1_lo, lg2_lo = run_abx_arm(inj, ids_abx, pos_abx, sub, trs, scale_mult, nosig_abx, "lowest_var_no_mean", "lowest_variance", False, False, 55000 + si * 200 + li * 20 + 3, opt_keys=abx_opts)

                    for arm_lbl, m_a, l1_a, l2_a in [
                        ("word_with_mean", m_w, lg1, lg2),
                        ("destroyed", m_d, lg1_d, lg2_d),
                        ("lowest_var_no_mean", m_lo, lg1_lo, lg2_lo),
                    ]:
                        for i, tr in enumerate(trs):
                            csv_rows.append([
                                mk, sname, lv, arm_lbl, tr["trial_idx"], tr["class_id"], tr["true_slot_o1"],
                                f"{tr['cos_x_candA']:.6f}", f"{tr['cos_x_candB']:.6f}",
                                f"{l1_a[i,0]:.6f}", f"{l1_a[i,1]:.6f}", f"{l2_a[i,0]:.6f}", f"{l2_a[i,1]:.6f}",
                                f"{nosig_abx[0]:.6f}", f"{nosig_abx[1]:.6f}",
                                f"{m_a['hits_paired'][i]:.4f}", f"{m_a['hits_single_raw'][i]:.4f}", f"{m_a['hits_single_cal'][i]:.4f}",
                            ])

                    res["senders"][sname]["levels"][lv] = {
                        "word_with_mean": {k: {kk: vv for kk, vv in m_w[k].items() if kk != "per_class"} for k in ["paired", "single_raw", "single_cal"]},
                        "destroyed": {k: {kk: vv for kk, vv in m_d[k].items() if kk != "per_class"} for k in ["paired", "single_raw", "single_cal"]},
                        "lowest_var_no_mean": {k: {kk: vv for kk, vv in m_lo[k].items() if kk != "per_class"} for k in ["paired", "single_raw", "single_cal"]},
                        "cpu_cosine": {k: v for k, v in cpu_refs[sname][lv].items() if k != "per_class"},
                        "word_vs_destroyed_paired": paired_stat(m_w["paired"]["per_class"], m_d["paired"]["per_class"]),
                    }
                    print(
                        f"  [{sname:24s} {lv:13s}] LLM={m_w['paired']['mean']*100:.2f}% "
                        f"[{m_w['paired']['ci95'][0]*100:.1f},{m_w['paired']['ci95'][1]*100:.1f}] "
                        f"| dest={m_d['paired']['mean']*100:.2f}% | low_no_mu={m_lo['paired']['mean']*100:.2f}% "
                        f"| CPU={cpu_refs[sname][lv]['mean']*100:.2f}%",
                        flush=True,
                    )

            with (V3_DIR / f"per_trial_task5_{mk}.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["model", "sender", "level", "arm", "trial_idx", "class_id", "true_slot_o1",
                            "cos_x_candA", "cos_x_candB", "l1_o1", "l2_o1", "l1_o2", "l2_o2",
                            "nosig_1", "nosig_2", "hit_paired", "hit_single_raw", "hit_single_cal"])
                w.writerows(csv_rows)

            res["elapsed_sec"] = round(time.time() - t0, 1)
            (V3_DIR / f"task5_{mk}.json").write_text(json.dumps(res, indent=2))
            print(f"  DONE Task 5 [{mk}] in {res['elapsed_sec']}s", flush=True)
        finally:
            unload_llm_v3(model, tok, mk, delete_temp_cache=True)


if __name__ == "__main__":
    main()
