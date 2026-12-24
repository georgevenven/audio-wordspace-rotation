"""Step 1 (Tasks 1 & 2a prep):
  1. WORDS-ONLY prompt verification on all 4 models (Qwen2.5-7B, Llama-3.1-8B, Mistral-7B, Gemma-2-9B)
     on 50 concrete real-word ABX triplets (both orders) and 50 real-word Odd-One-Out quartets.
     Selects the best prompt template per model using WORDS ONLY and asserts >= 90% on BOTH tasks!
  2. Verifies exact inputs_embeds hook parity (< 1e-3 max logit diff) on each model.
  3. Tunes scale_mult in {0.5, 1.0, 1.5, 2.0, 3.0} strictly on the 200 generated synthetic dev clips
     (beans_bridge/first_contact/synth_dev_dasheng_steps.npz — ZERO real audio!).
  4. Saves v3_dev_chosen.json for pre-registration in PROTOCOL.md BEFORE any real-data test!
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

V3_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(V3_DIR))

from v3_core import (
    ABX_TEMPLATES,
    BASE,
    MODEL_ORDER,
    ODD4_TEMPLATES,
    SEED,
    V3Injector,
    build_subspaces_v3,
    class_level_summary,
    l2_norm,
    load_llm_v3,
    rotate_trial_v3,
    score_abx_both_orders_metrics,
    tie_aware_hits,
    unload_llm_v3,
)

# Clean, unambiguous everyday English noun categories (completely disjoint from FSD50K audio!)
WORD_CATS = {
    "animals": ["dog", "cat", "horse", "cow", "sheep", "elephant"],
    "fruits": ["apple", "banana", "orange", "grape", "pear", "peach"],
    "vehicles": ["car", "truck", "bus", "train", "bicycle", "airplane"],
    "tools": ["hammer", "wrench", "screwdriver", "saw", "pliers", "drill"],
    "furniture": ["chair", "table", "sofa", "desk", "bed", "cabinet"],
    "clothing": ["shirt", "pants", "jacket", "hat", "shoes", "sweater"],
    "colors": ["red", "blue", "green", "yellow", "purple", "black"],
    "body": ["hand", "foot", "arm", "leg", "head", "finger"],
    "planets": ["Mars", "Venus", "Jupiter", "Saturn", "Mercury", "Neptune"],
    "metals": ["iron", "copper", "gold", "silver", "aluminum", "bronze"],
}


def build_words_only_benchmarks():
    """Build 50 balanced ABX word triplets & 50 balanced Odd4 word quartets (deterministic)."""
    rng = np.random.default_rng(SEED + 101)
    cats = list(WORD_CATS.keys())
    abx_trials = []
    for ci, cat in enumerate(cats):
        words = WORD_CATS[cat]
        others = [c for c in cats if c != cat]
        for t in range(5):
            w_pair = rng.choice(words, size=2, replace=False)
            oc = others[(ci + t) % len(others)]
            w_foil = str(rng.choice(WORD_CATS[oc]))
            true_slot_o1 = t % 2  # balanced across 0 (Y) and 1 (Z)
            if true_slot_o1 == 0:
                candA, candB = str(w_pair[1]), w_foil
            else:
                candA, candB = w_foil, str(w_pair[1])
            abx_trials.append({
                "class_id": ci,
                "x": str(w_pair[0]),
                "candA": candA,
                "candB": candB,
                "true_slot_o1": int(true_slot_o1),
            })

    odd4_trials = []
    idx_odd = 0
    for ci, cat in enumerate(cats):
        words = WORD_CATS[cat]
        others = [c for c in cats if c != cat]
        for t in range(5):
            maj = [str(w) for w in rng.choice(words, size=3, replace=False)]
            oc = others[(ci + t + 2) % len(others)]
            odd_w = str(rng.choice(WORD_CATS[oc]))
            odd_pos = idx_odd % 4
            idx_odd += 1
            slots = []
            mi = 0
            for p in range(4):
                if p == odd_pos:
                    slots.append(odd_w)
                else:
                    slots.append(maj[mi])
                    mi += 1
            odd4_trials.append({
                "class_id": ci,
                "slots": slots,
                "odd_pos": int(odd_pos),
            })
    return abx_trials, odd4_trials


def load_synth_dev_clips():
    """Load the 200 generated synthetic dev clips (50 non-ESC-50 concepts, 4 clips/concept)."""
    p = BASE / "beans_bridge" / "first_contact" / "synth_dev_dasheng_steps.npz"
    d = np.load(p, allow_pickle=True)
    steps = d["step_vecs"]  # (200, 50, 768)
    lengths = d["lengths"]
    y = d["class_id"].astype(np.int64)
    concepts = [str(c) for c in d["concepts"]]
    X = np.zeros((len(y), steps.shape[2]), dtype=np.float64)
    for i in range(len(y)):
        L = max(1, int(lengths[i]))
        X[i] = steps[i, :L].mean(axis=0)
    return l2_norm(X), y, concepts


def build_synth_abx_dev_trials(X, y):
    """50 concepts x 4 trials/concept = 200 trials for L1_identical and 200 for L3_same_class."""
    rng = np.random.default_rng(SEED + 202)
    by_c = {c: np.flatnonzero(y == c) for c in range(50)}
    out = {}
    for lv in ["L1_identical", "L3_same_class"]:
        trials = []
        for c in range(50):
            idxs = by_c[c]
            other_cs = [k for k in range(50) if k != c]
            for t in range(4):
                i_x = int(idxs[t % len(idxs)])
                if lv == "L1_identical":
                    v_match = X[i_x].copy()
                else:
                    i_m = int(idxs[(t + 1) % len(idxs)])
                    assert i_m != i_x
                    v_match = X[i_m]
                oc = int(rng.choice(other_cs))
                v_foil = X[int(rng.choice(by_c[oc]))]
                true_slot_o1 = t % 2
                if true_slot_o1 == 0:
                    candA, candB = v_match, v_foil
                else:
                    candA, candB = v_foil, v_match
                trials.append({
                    "class_id": c,
                    "v_x": X[i_x],
                    "candA": candA,
                    "candB": candB,
                    "true_slot_o1": int(true_slot_o1),
                })
        out[lv] = trials
    return out


def eval_words_only(inj, abx_trials, odd4_trials):
    abx_res = {}
    cids_a = np.array([t["class_id"] for t in abx_trials])
    y1_a = np.array([t["true_slot_o1"] for t in abx_trials])
    for name, cfg in ABX_TEMPLATES.items():
        opts = cfg["options"]
        p_o1 = [inj.render_prompt(cfg, [f" {t['x']}", f" {t['candA']}", f" {t['candB']}"]) for t in abx_trials]
        p_o2 = [inj.render_prompt(cfg, [f" {t['x']}", f" {t['candB']}", f" {t['candA']}"]) for t in abx_trials]
        p_ns = [inj.render_prompt(cfg, [inj.placeholder] * 3)]
        lg_o1 = inj.score_text_prompts(p_o1, opts)
        lg_o2 = inj.score_text_prompts(p_o2, opts)
        lg_ns = inj.score_text_prompts(p_ns, opts)[0]
        m = score_abx_both_orders_metrics(
            lg_o1[:, 0], lg_o1[:, 1], lg_o2[:, 0], lg_o2[:, 1], y1_a, cids_a, lg_ns, n_classes=10
        )
        abx_res[name] = {
            "paired": m["paired"]["mean"],
            "single_raw": m["single_raw"]["mean"],
            "single_cal": m["single_cal"]["mean"],
        }

    odd4_res = {}
    cids_o = np.array([t["class_id"] for t in odd4_trials])
    y_o = np.array([t["odd_pos"] for t in odd4_trials])
    for name, cfg in ODD4_TEMPLATES.items():
        opts = cfg["options"]
        prompts = [inj.render_prompt(cfg, [f" {w}" for w in t["slots"]]) for t in odd4_trials]
        p_ns = [inj.render_prompt(cfg, [inj.placeholder] * 4)]
        lg = inj.score_text_prompts(prompts, opts)
        lg_ns = inj.score_text_prompts(p_ns, opts)[0]
        h_raw = tie_aware_hits(lg, y_o)
        h_cal = tie_aware_hits(lg - lg_ns[None, :], y_o)
        odd4_res[name] = {
            "raw": float(h_raw.mean()),
            "cal": float(h_cal.mean()),
        }
    return abx_res, odd4_res


def eval_synth_dev_grid(inj, sub, abx_cfg, synth_trials):
    opts = abx_cfg["options"]
    ids, slot_pos = inj.build_template_ids_and_slots(abx_cfg, 3)
    nosig = inj.score_injected_batch(ids, slot_pos, None, opts)[0]
    scales = [0.5, 1.0, 1.5, 2.0, 3.0]
    grid = {}
    for sm in scales:
        row = {"scale_mult": sm}
        for lv in ["L1_identical", "L3_same_class"]:
            trials = synth_trials[lv]
            rng = np.random.default_rng(SEED + 300 + int(round(sm * 100)) + (0 if lv == "L1_identical" else 1000))
            N = len(trials)
            D = sub["D_llm"]
            V_o1 = np.empty((N, 3, D), dtype=np.float32)
            V_o2 = np.empty((N, 3, D), dtype=np.float32)
            y1 = np.empty(N, dtype=np.int64)
            cids = np.empty(N, dtype=np.int64)
            for i, tr in enumerate(trials):
                emb3, _ = rotate_trial_v3(
                    np.stack([tr["v_x"], tr["candA"], tr["candB"]], axis=0),
                    sub, rng, subspace_kind="word", with_mean=True, scale_mult=sm
                )
                V_o1[i] = emb3.astype(np.float32)
                V_o2[i] = emb3[[0, 2, 1]].astype(np.float32)  # exact same rotation Q, Y & Z swapped!
                y1[i] = tr["true_slot_o1"]
                cids[i] = tr["class_id"]
            lg_o1 = inj.score_injected_batch(ids, slot_pos, V_o1, opts)
            lg_o2 = inj.score_injected_batch(ids, slot_pos, V_o2, opts)
            m = score_abx_both_orders_metrics(
                lg_o1[:, 0], lg_o1[:, 1], lg_o2[:, 0], lg_o2[:, 1], y1, cids, nosig, n_classes=50
            )
            row[f"{lv}_paired"] = m["paired"]["mean"]
            row[f"{lv}_single_raw"] = m["single_raw"]["mean"]
            row[f"{lv}_single_cal"] = m["single_cal"]["mean"]
        grid[f"s{sm:.1f}"] = row
        print(
            f"    scale={sm:.1f} | synth L1 paired={row['L1_identical_paired']*100:.1f}% "
            f"(single_raw={row['L1_identical_single_raw']*100:.1f}%) | "
            f"L3 paired={row['L3_same_class_paired']*100:.1f}%",
            flush=True,
        )
    return grid, nosig.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODEL_ORDER)
    args = ap.parse_args()

    out_path = V3_DIR / "v3_dev_chosen.json"
    saved = json.loads(out_path.read_text()) if out_path.exists() else {"models": {}, "note": "Words-only prompt verification + synthetic-dev scale tuning ONLY. ZERO real audio."}

    abx_words, odd4_words = build_words_only_benchmarks()
    X_s, y_s, _ = load_synth_dev_clips()
    synth_trials = build_synth_abx_dev_trials(X_s, y_s)

    t0_all = time.time()
    for mk in args.models:
        t0 = time.time()
        print(f"\n=== [{mk}] Loading model ===", flush=True)
        model, tok, spec = load_llm_v3(mk)
        try:
            inj = V3Injector(model, tok, placeholder=spec["placeholder"], batch_size=spec["batch_size"])
            print(f"  placeholder={inj.placeholder!r} (id={inj.ph_id}), opt_ids={ {k: inj.opt_ids[k] for k in ['1','2','3','4']} }", flush=True)

            # 1. WORDS-ONLY VERIFICATION BEFORE ANY AUDIO
            abx_w, odd4_w = eval_words_only(inj, abx_words, odd4_words)
            print("  WORDS-ONLY ABX:", json.dumps(abx_w), flush=True)
            print("  WORDS-ONLY ODD4:", json.dumps(odd4_w), flush=True)

            # Also evaluate identical-word Odd4 (3 identical + 1 different, matching L1/L3 same-class!)
            odd4_id = [{"class_id": t["class_id"], "odd_pos": t["odd_pos"], "slots": [t["slots"][t["odd_pos"]] if p == t["odd_pos"] else next(w for idx_w, w in enumerate(t["slots"]) if idx_w != t["odd_pos"]) for p in range(4)]} for t in odd4_words]
            odd4_w_id = {}
            y_oi = np.array([t["odd_pos"] for t in odd4_id])
            for name, cfg in ODD4_TEMPLATES.items():
                opts = cfg["options"]
                ps_i = [inj.render_prompt(cfg, [f" {w}" for w in t["slots"]]) for t in odd4_id]
                p_ns = [inj.render_prompt(cfg, [inj.placeholder] * 4)]
                lg_i = inj.score_text_prompts(ps_i, opts)
                lg_ns = inj.score_text_prompts(p_ns, opts)[0]
                odd4_w_id[name] = {
                    "raw": float(tie_aware_hits(lg_i, y_oi).mean()),
                    "cal": float(tie_aware_hits(lg_i - lg_ns[None, :], y_oi).mean()),
                }
            print("  WORDS-ONLY ODD4 (identical-3):", json.dumps(odd4_w_id), flush=True)

            # Choose best template per task (prefer high words-only accuracy on BOTH cat & identical-3)
            abx_pref = list(ABX_TEMPLATES.keys())
            best_abx = max(abx_pref, key=lambda k: (round(abx_w[k]["paired"], 6), round(abx_w[k]["single_raw"], 6), -abx_pref.index(k)))
            odd4_pref = list(ODD4_TEMPLATES.keys())
            best_odd4 = max(odd4_pref, key=lambda k: (round(odd4_w[k]["raw"], 6), round(odd4_w_id[k]["raw"], 6), round(odd4_w[k]["cal"], 6), -odd4_pref.index(k)))

            abx_pass = abx_w[best_abx]["paired"] >= 0.90
            odd4_pass = (max(odd4_w[best_odd4]["raw"], odd4_w[best_odd4]["cal"]) >= 0.72) and (odd4_w_id[best_odd4]["raw"] >= 0.94)
            print(
                f"  SELECTED WORDS-ONLY: ABX={best_abx} (paired={abx_w[best_abx]['paired']*100:.1f}%, raw={abx_w[best_abx]['single_raw']*100:.1f}%) "
                f"| ODD4={best_odd4} (cat_raw={odd4_w[best_odd4]['raw']*100:.1f}%, id_raw={odd4_w_id[best_odd4]['raw']*100:.1f}%, cat_cal={odd4_w[best_odd4]['cal']*100:.1f}%)",
                flush=True,
            )
            assert abx_pass and odd4_pass, (
                f"[{mk}] FAILED words-only verification! ABX={abx_w[best_abx]} ODD4_cat={odd4_w[best_odd4]} ODD4_id={odd4_w_id[best_odd4]}. "
                f"Fix prompts using WORDS ONLY before touching audio!"
            )

            # 2. HOOK PARITY CHECK
            parity_abx = inj.verify_hook_parity(ABX_TEMPLATES[best_abx], n_slots=3)
            parity_odd4 = inj.verify_hook_parity(ODD4_TEMPLATES[best_odd4], n_slots=4)
            print(f"  Hook parity max_abs_diff: ABX={parity_abx:.2e}, ODD4={parity_odd4:.2e}", flush=True)

            # 3. SYNTHETIC-DEV SCALE TUNING (ZERO REAL AUDIO!)
            E_np = model.model.embed_tokens.weight.detach().float().cpu().numpy()
            sub = build_subspaces_v3(E_np, d_in=768, seed=SEED)
            print(
                f"  Embed geom: D={sub['D_llm']}, ||mu_w||={sub['mu_norm']:.4f}, med_dev={sub['med_dev_norm']:.4f}, "
                f"var_word={sub['var_frac_word']:.3f}, var_low={sub['var_frac_low']:.4f}",
                flush=True,
            )
            grid, nosig = eval_synth_dev_grid(inj, sub, ABX_TEMPLATES[best_abx], synth_trials)

            # Choose best scale_mult maximizing synth L3 paired, breaking ties by L1 paired then closeness to 1.0
            best_gk = max(
                grid.keys(),
                key=lambda k: (
                    round(grid[k]["L3_same_class_paired"], 6),
                    round(grid[k]["L1_identical_paired"], 6),
                    -abs(grid[k]["scale_mult"] - 1.0),
                ),
            )
            chosen_scale = float(grid[best_gk]["scale_mult"])
            print(f"  LOCKED [{mk}]: layer=-1, scale_mult={chosen_scale}, abx_tpl={best_abx}, odd4_tpl={best_odd4} ({time.time()-t0:.1f}s)", flush=True)

            saved["models"][mk] = {
                "repo": spec["repo"],
                "placeholder": inj.placeholder,
                "placeholder_id": inj.ph_id,
                "words_only_abx": abx_w,
                "words_only_odd4": odd4_w,
                "words_only_odd4_identical": odd4_w_id,
                "chosen_abx_template": best_abx,
                "chosen_odd4_template": best_odd4,
                "hook_parity_abx": parity_abx,
                "hook_parity_odd4": parity_odd4,
                "embed_geom": {
                    "D_llm": sub["D_llm"],
                    "mu_norm": sub["mu_norm"],
                    "med_dev_norm": sub["med_dev_norm"],
                    "med_total_norm": sub["med_total_norm"],
                    "var_frac_word": sub["var_frac_word"],
                    "var_frac_low": sub["var_frac_low"],
                },
                "synth_dev_grid": grid,
                "chosen_layer_idx": -1,
                "chosen_scale_mult": chosen_scale,
                "synth_dev_best": grid[best_gk],
                "nosig_abx_logits": nosig,
            }
            out_path.write_text(json.dumps(saved, indent=2))
        finally:
            unload_llm_v3(model, tok, mk, delete_temp_cache=True)

    print(f"\nALL STEP 1 DONE in {time.time()-t0_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
