"""Test 6 — MECHANISM IN GEMMA-2-9B (Causal X-Swap Activation Patching, Split-Half Classes):
  1. Deterministically split the 100 FSD50K dev classes into:
       - 50 discovery_classes (used ONLY to localize layers & rank all 42 x 16 = 672 heads)
       - 50 heldout_classes   (NEVER seen during head selection; used ONLY for validation!)
  2. Construct exact X-swap counterfactual pairs (clean, swap) where Y, Z, and the per-trial random
     orthogonal rotation Q are 100% IDENTICAL, and ONLY the X vector is swapped between class(Y) and class(Z).
  3. Stage A (Discovery, n=50 classes): Layer-by-layer residual stream patching (layers 0..41) at
     all positions, pos_X only, pos_YZ only, and pos_last (-1) only, pinpointing where comparison happens.
  4. Stage B (Discovery, n=50 classes): Head-by-head pre-o_proj causal patching across ALL 672 Gemma heads.
     Select top-20 causal heads strictly on the 50 discovery classes!
  5. Stage C (Held-Out, other 50 classes):
     - Sufficiency: Patch ONLY top-20 heads (swap -> clean) on 200 held-out X-swap pairs vs 10 draws of
       20 matched same-layer random heads.
     - Necessity: Zero-ablate top-20 heads vs 10 draws of 20 disjoint same-layer random heads on 500
       held-out FSD50K ABX trials (L3_same_class & L1_identical, both orders).
     - Ordinary text check: Verify normal text still works after zero-ablating top-20 vs 10 random draws
       on 50 real-word ABX (more/less/irrelevant) and 50 ordinary 4-way general-knowledge MCQs!
Saves all per-layer, per-head, and per-trial CSVs + fig_v4_gemma_mechanism.png, then deletes _tmp_gemma2_9b!
"""
import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

V4_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(V4_DIR))

from run_tests_1_to_5 import load_fsd50k_dev
from step1_words_check_v4 import build_word_abx_50, eval_word_abx_question
from v4_core import (
    BASE,
    SEED,
    TEST1_QUESTIONS,
    V4Injector,
    bootstrap_ci,
    build_abx_question_template,
    build_subspaces_v4,
    class_level_summary,
    load_llm_v4,
    paired_stat,
    rotate_trial_v4,
    score_abx_both_orders_metrics,
    tie_aware_hits,
    unload_llm_v4,
)

# Import the exact 50 ordinary text MCQs from v3 for consistent ordinary-text verification
sys.path.insert(1, str(BASE / "beans_bridge" / "first_contact_v3"))
from step6_mechanism_qwen import ORDINARY_MCQS


def split_classes_half(n_classes=100):
    rng = np.random.default_rng(SEED + 6000)
    perm = rng.permutation(n_classes)
    disc = sorted(int(c) for c in perm[:50])
    held = sorted(int(c) for c in perm[50:])
    return disc, held


def build_xswap_pairs(X, y, parents, class_subset, pairs_per_class, sub, scale_mult, seed_offset):
    """Build counterfactual X-swap pairs on class_subset where Y, Z, and rotation Q are IDENTICAL
    and ONLY X is swapped between a clip of class(Y) and a clip of class(Z)."""
    rng = np.random.default_rng(SEED + seed_offset)
    by_c = {c: np.flatnonzero(y == c) for c in range(100)}
    subset_set = set(class_subset)
    pairs = []
    D = sub["D_llm"]

    for c in class_subset:
        # Foil class from the SAME half (disjoint from the other half!) with different immediate_parent
        other_cs = [oc for oc in class_subset if oc != c and parents[oc] != parents[c]]
        pool_c = rng.permutation(by_c[c])
        for t in range(pairs_per_class):
            oc = int(rng.choice(other_cs))
            pool_o = rng.permutation(by_c[oc])
            # Draw 2 distinct clips from c and 2 distinct clips from oc
            c_x, c_ref = X[pool_c[(2 * t) % len(pool_c)]], X[pool_c[(2 * t + 1) % len(pool_c)]]
            o_x, o_ref = X[pool_o[0]], X[pool_o[1]]
            # Balance direction: half clean=Y-match (dir=-1 for swap), half clean=Z-match (dir=+1 for swap)
            if t % 2 == 0:
                vY, vZ = c_ref, o_ref
                x_clean, x_swap = c_x, o_x
                clean_target = 0  # Y (opt 1) -> swap target is Z (opt 2), so m_swap - m_clean < 0 -> dir = -1
                direction = -1.0
            else:
                vY, vZ = o_ref, c_ref
                x_clean, x_swap = c_x, o_x
                clean_target = 1  # Z (opt 2) -> swap target is Y (opt 1), so m_swap - m_clean > 0 -> dir = +1
                direction = +1.0

            # Rotate all 4 vectors (x_clean, x_swap, vY, vZ) with ONE shared trial rotation Q!
            emb4, _ = rotate_trial_v4(
                np.stack([x_clean, x_swap, vY, vZ], axis=0),
                sub, rng, subspace_kind="word", with_mean=True, scale_mult=scale_mult
            )
            emb_clean = emb4[[0, 2, 3]].astype(np.float32)  # (X_clean, Y, Z)
            emb_swap = emb4[[1, 2, 3]].astype(np.float32)   # (X_swap,  Y, Z)
            pairs.append({
                "pair_idx": len(pairs),
                "class_id": c,
                "foil_class": oc,
                "clean_target": int(clean_target),
                "direction": float(direction),
                "emb_clean": emb_clean,
                "emb_swap": emb_swap,
            })
    V_clean = np.stack([p["emb_clean"] for p in pairs], axis=0)
    V_swap = np.stack([p["emb_swap"] for p in pairs], axis=0)
    return pairs, V_clean, V_swap


def build_heldout_abx_trials(X, y, parents, heldout_classes, sub, scale_mult):
    rng = np.random.default_rng(SEED + 6500)
    by_c = {c: np.flatnonzero(y == c) for c in range(100)}
    D = sub["D_llm"]
    out = {}
    for li, lv in enumerate(["L3_same_class", "L1_identical"]):
        trials = []
        V1_list, V2_list = [], []
        for c in heldout_classes:
            other_cs = [oc for oc in heldout_classes if oc != c and parents[oc] != parents[c]]
            pool = rng.permutation(by_c[c])
            for t in range(10):
                i_x = int(pool[(2 * t) % len(pool)])
                i_m = int(pool[(2 * t + 1) % len(pool)])
                v_x = X[i_x]
                v_m = X[i_x].copy() if lv == "L1_identical" else X[i_m]
                oc = int(rng.choice(other_cs))
                v_f = X[int(rng.choice(by_c[oc]))]
                slot_o1 = t % 2
                candA, candB = (v_m, v_f) if slot_o1 == 0 else (v_f, v_m)
                emb3, _ = rotate_trial_v4(
                    np.stack([v_x, candA, candB], axis=0),
                    sub, rng, subspace_kind="word", with_mean=True, scale_mult=scale_mult
                )
                V1_list.append(emb3.astype(np.float32))
                V2_list.append(emb3[[0, 2, 1]].astype(np.float32))
                trials.append({"trial_idx": len(trials), "class_id": c, "true_slot_o1": int(slot_o1)})
        out[lv] = (trials, np.stack(V1_list, axis=0), np.stack(V2_list, axis=0))
    return out


@torch.inference_mode()
def run_batched_logits_with_hooks(inj, ids, slot_pos, V_arr, opt_keys, hook_builders_by_batch=None):
    """Run forward pass in batches of inj.batch_size, installing optional per-batch hooks.
    hook_builders_by_batch(s, e) -> list of hook handles to remove after batch (s:e).
    Returns float64 (N, K) logits.
    """
    opt_tids = torch.tensor([inj.opt_ids[k] for k in opt_keys], dtype=torch.long, device=inj.device)
    inp_1 = torch.tensor([ids], dtype=torch.long, device=inj.device)
    base_emb_1 = inj.model.model.embed_tokens(inp_1)
    N = V_arr.shape[0]
    out = np.empty((N, len(opt_keys)), dtype=np.float64)
    bs = inj.batch_size
    for s in range(0, N, bs):
        e = min(N, s + bs)
        B = e - s
        emb = base_emb_1.expand(B, -1, -1).clone()
        v_t = torch.as_tensor(V_arr[s:e], dtype=inj.dtype, device=inj.device)
        for j, p in enumerate(slot_pos):
            emb[:, p, :] = v_t[:, j, :]
        handles = hook_builders_by_batch(s, e) if hook_builders_by_batch is not None else []
        try:
            hs = inj.model.model(inputs_embeds=emb, use_cache=False).last_hidden_state
            out[s:e] = inj.model.lm_head(hs[:, -1, :])[:, opt_tids].float().cpu().numpy()
        finally:
            for hk in handles:
                hk.remove()
    return out


@torch.inference_mode()
def cache_layer_outputs(inj, ids, slot_pos, V_arr):
    """Cache post-layer residual outputs for all L layers on CPU (bf16 -> tiny ~50 MB total)."""
    n_layers = inj.model.config.num_hidden_layers
    inp_1 = torch.tensor([ids], dtype=torch.long, device=inj.device)
    base_emb_1 = inj.model.model.embed_tokens(inp_1)
    N = V_arr.shape[0]
    L_seq = len(ids)
    D = inj.model.config.hidden_size
    caches = [torch.empty((N, L_seq, D), dtype=inj.dtype, device="cpu") for _ in range(n_layers)]
    bs = inj.batch_size
    for s in range(0, N, bs):
        e = min(N, s + bs)
        B = e - s
        emb = base_emb_1.expand(B, -1, -1).clone()
        v_t = torch.as_tensor(V_arr[s:e], dtype=inj.dtype, device=inj.device)
        for j, p in enumerate(slot_pos):
            emb[:, p, :] = v_t[:, j, :]
        handles = []
        for l in range(n_layers):
            def _cap(_m, _in, out, ll=l, ss=s, ee=e):
                t = out[0] if isinstance(out, tuple) else out
                caches[ll][ss:ee] = t.detach().cpu()
            handles.append(inj.model.model.layers[l].register_forward_hook(_cap))
        try:
            inj.model.model(inputs_embeds=emb, use_cache=False)
        finally:
            for hk in handles:
                hk.remove()
    return caches


@torch.inference_mode()
def cache_oproj_inputs(inj, ids, slot_pos, V_arr, layer_indices):
    """Cache pre-o_proj attention outputs for specified layer_indices on CPU."""
    inp_1 = torch.tensor([ids], dtype=torch.long, device=inj.device)
    base_emb_1 = inj.model.model.embed_tokens(inp_1)
    N = V_arr.shape[0]
    L_seq = len(ids)
    n_heads = inj.model.config.num_attention_heads
    head_dim = getattr(inj.model.config, "head_dim", inj.model.config.hidden_size // n_heads)
    caches = {l: torch.empty((N, L_seq, n_heads * head_dim), dtype=inj.dtype, device="cpu") for l in layer_indices}
    bs = inj.batch_size
    for s in range(0, N, bs):
        e = min(N, s + bs)
        B = e - s
        emb = base_emb_1.expand(B, -1, -1).clone()
        v_t = torch.as_tensor(V_arr[s:e], dtype=inj.dtype, device=inj.device)
        for j, p in enumerate(slot_pos):
            emb[:, p, :] = v_t[:, j, :]
        handles = []
        for l in layer_indices:
            def _pre(_m, args, ll=l, ss=s, ee=e):
                caches[ll][ss:ee] = args[0].detach().cpu()
            handles.append(inj.model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(_pre))
        try:
            inj.model.model(inputs_embeds=emb, use_cache=False)
        finally:
            for hk in handles:
                hk.remove()
    return caches


def heads_list_to_map(heads):
    m = defaultdict(list)
    for l, h in heads:
        m[int(l)].append(int(h))
    return dict(m)


def build_mcq_prompts(inj):
    prompts, ans = [], []
    for q, opts, a in ORDINARY_MCQS:
        body = f"{q}\n1. {opts[0]}\n2. {opts[1]}\n3. {opts[2]}\n4. {opts[3]}\nAnswer with a single digit (1, 2, 3, or 4) only."
        prompts.append(inj.tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True))
        ans.append(a)
    return prompts, np.array(ans, dtype=np.int64)


def plot_gemma_mechanism(layer_rows, head_matrix, n_layers, n_heads):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=160, gridspec_kw={"width_ratios": [1.15, 1.0]})

    ls = np.arange(n_layers)
    styles = [
        ("all_pos", "All positions", "#111111", "-"),
        ("pos_X", "Only X slot", "#1f77b4", "-"),
        ("pos_YZ", "Only Y & Z slots", "#2ca02c", "-"),
        ("pos_last", "Only final decision token", "#d62728", "-"),
    ]
    for pkind, lbl, col, sty in styles:
        ys = [layer_rows[pkind][l]["norm_restore"] for l in range(n_layers)]
        ax1.plot(ls, ys, label=lbl, color=col, linestyle=sty, linewidth=2.0, marker="o", markersize=3.2)
    ax1.axhline(0.0, color="#aaaaaa", linestyle="--", linewidth=0.9)
    ax1.axhline(1.0, color="#aaaaaa", linestyle=":", linewidth=0.9)
    ax1.set_xlabel("Gemma-2-9B Layer (0..41)", fontsize=10.5)
    ax1.set_ylabel("Normalized X-Swap Effect (0 = clean, 1 = swap)", fontsize=10.5)
    ax1.set_title("Stage A: Residual Stream X-Swap Patching by Position (50 Discovery Classes)", fontsize=10.8)
    ax1.legend(loc="center right", fontsize=8.8, frameon=True)
    ax1.grid(True, alpha=0.25)

    vmax = max(abs(float(np.min(head_matrix))), abs(float(np.max(head_matrix))), 0.05)
    im = ax2.imshow(head_matrix.T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax2.set_xlabel("Layer (0..41)", fontsize=10.5)
    ax2.set_ylabel("Attention Head (0..15)", fontsize=10.5)
    ax2.set_title("Stage B: Head-by-Head X-Swap Causal Patching Effect (Logit Shift)", fontsize=10.8)
    cb = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cb.set_label("Signed Logit Shift Toward Swap", fontsize=9.5)

    fig.tight_layout()
    fig.savefig(V4_DIR / "fig_v4_gemma_mechanism.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-cache", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    wcfg = json.loads((V4_DIR / "v4_words_check.json").read_text())["models"]["gemma2_9b"]
    scale_mult = float(wcfg["locked_scale_mult"])
    abx_fam = "xyz_12"

    X_fsd, y_fsd, prompt_names, parents = load_fsd50k_dev()
    disc_classes, held_classes = split_classes_half(100)
    print(f"=== [Test 6: Gemma-2-9B Mechanism] disc={len(disc_classes)} classes, heldout={len(held_classes)} classes ===", flush=True)

    model, tok, spec = load_llm_v4("gemma2_9b")
    try:
        inj = V4Injector(model, tok, placeholder=spec["placeholder"], batch_size=spec["batch_size"])
        n_layers = model.config.num_hidden_layers
        n_heads = model.config.num_attention_heads
        head_dim = getattr(model.config, "head_dim", model.config.hidden_size // n_heads)
        print(f"  Gemma-2-9B arch: n_layers={n_layers}, n_heads={n_heads}, n_kv={model.config.num_key_value_heads}, head_dim={head_dim}, hidden={model.config.hidden_size}", flush=True)

        tpl = build_abx_question_template(abx_fam, TEST1_QUESTIONS["more_like"])
        ids, slot_pos = inj.build_template_ids_and_slots(tpl, 3)
        pos_X, pos_Y, pos_Z = slot_pos[0], slot_pos[1], slot_pos[2]
        pos_last = len(ids) - 1
        print(f"  Prompt len={len(ids)}, slot_pos=(X={pos_X}, Y={pos_Y}, Z={pos_Z}), last={pos_last}", flush=True)

        E_np = model.model.embed_tokens.weight.detach().float().cpu().numpy()
        sub = build_subspaces_v4(E_np, d_in=768, seed=SEED)

        # Build discovery & heldout X-swap pairs + heldout ABX benchmark
        disc_pairs, V_dc, V_ds = build_xswap_pairs(X_fsd, y_fsd, parents, disc_classes, pairs_per_class=2, sub=sub, scale_mult=scale_mult, seed_offset=6100)
        held_pairs, V_hc, V_hs = build_xswap_pairs(X_fsd, y_fsd, parents, held_classes, pairs_per_class=4, sub=sub, scale_mult=scale_mult, seed_offset=6200)
        held_abx = build_heldout_abx_trials(X_fsd, y_fsd, parents, held_classes, sub, scale_mult)

        dirs_d = np.array([p["direction"] for p in disc_pairs], dtype=np.float64)
        cids_d = np.array([p["class_id"] for p in disc_pairs], dtype=np.int64)
        dirs_h = np.array([p["direction"] for p in held_pairs], dtype=np.float64)
        cids_h = np.array([p["class_id"] for p in held_pairs], dtype=np.int64)

        # Baseline clean & swap margins on discovery pairs
        lg_dc = run_batched_logits_with_hooks(inj, ids, slot_pos, V_dc, tpl["options"])
        lg_ds = run_batched_logits_with_hooks(inj, ids, slot_pos, V_ds, tpl["options"])
        m_dc = lg_dc[:, 0] - lg_dc[:, 1]
        m_ds = lg_ds[:, 0] - lg_ds[:, 1]
        full_shift_d = float(np.mean((m_ds - m_dc) * dirs_d))
        print(f"  Discovery baseline (n=100 pairs): full signed X-swap logit shift = {full_shift_d:+.3f} "
              f"(clean_acc={np.mean((m_dc * (-dirs_d)) > 0)*100:.1f}%, swap_acc={np.mean((m_ds * dirs_d) > 0)*100:.1f}%)", flush=True)

        # ===================================================================
        # STAGE A: LAYER-BY-LAYER RESIDUAL STREAM PATCHING (50 DISCOVERY CLASSES)
        # ===================================================================
        print("\n--- Stage A: Layer-by-layer residual stream X-swap patching (42 layers x 4 pos groups) ---", flush=True)
        swap_res_caches = cache_layer_outputs(inj, ids, slot_pos, V_ds)
        pos_groups = {
            "all_pos": None,
            "pos_X": [pos_X],
            "pos_YZ": [pos_Y, pos_Z],
            "pos_last": [pos_last],
        }
        layer_rows = {pk: {} for pk in pos_groups}
        layer_csv_rows = []
        for l in range(n_layers):
            cache_l = swap_res_caches[l]
            for pk, p_list in pos_groups.items():
                def _mk_hooks(s, e, cl=cache_l, pl=p_list, ll=l):
                    src = cl[s:e].to(inj.device)
                    def _patch(_m, _in, out):
                        if isinstance(out, tuple):
                            t = out[0].clone()
                            if pl is None:
                                t[:] = src
                            else:
                                for pp in pl:
                                    t[:, pp, :] = src[:, pp, :]
                            return (t,) + out[1:]
                        else:
                            t = out.clone()
                            if pl is None:
                                t[:] = src
                            else:
                                for pp in pl:
                                    t[:, pp, :] = src[:, pp, :]
                            return t
                    return [inj.model.model.layers[ll].register_forward_hook(_patch)]
                lg_p = run_batched_logits_with_hooks(inj, ids, slot_pos, V_dc, tpl["options"], _mk_hooks)
                m_p = lg_p[:, 0] - lg_p[:, 1]
                shifts = (m_p - m_dc) * dirs_d
                mean_sh = float(np.mean(shifts))
                norm_r = mean_sh / max(full_shift_d, 1e-8)
                layer_rows[pk][l] = {"signed_shift": mean_sh, "norm_restore": norm_r}
                layer_csv_rows.append([l, pk, f"{mean_sh:.6f}", f"{norm_r:.6f}"])
            if l % 6 == 0 or l == n_layers - 1:
                print(
                    f"  L{l:02d}: all={layer_rows['all_pos'][l]['norm_restore']:+.3f} "
                    f"| X={layer_rows['pos_X'][l]['norm_restore']:+.3f} "
                    f"| YZ={layer_rows['pos_YZ'][l]['norm_restore']:+.3f} "
                    f"| last={layer_rows['pos_last'][l]['norm_restore']:+.3f}",
                    flush=True,
                )
        del swap_res_caches

        with (V4_DIR / "gemma_layer_patching_discovery.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["layer", "pos_group", "signed_logit_shift", "norm_restore"])
            w.writerows(layer_csv_rows)

        # ===================================================================
        # STAGE B: HEAD-BY-HEAD PRE-O_PROJ CAUSAL PATCHING (ALL 42 x 16 = 672 HEADS!)
        # ===================================================================
        print(f"\n--- Stage B: Head-by-head X-swap patching ({n_layers} x {n_heads} = {n_layers*n_heads} heads, 50 discovery classes) ---", flush=True)
        swap_oproj_caches = cache_oproj_inputs(inj, ids, slot_pos, V_ds, list(range(n_layers)))
        head_matrix = np.zeros((n_layers, n_heads), dtype=np.float64)
        head_rows = []
        t_b = time.time()
        for l in range(n_layers):
            cache_l = swap_oproj_caches[l]
            for h in range(n_heads):
                h0, h1 = h * head_dim, (h + 1) * head_dim
                def _mk_h(s, e, cl=cache_l, ll=l, a0=h0, a1=h1):
                    src = cl[s:e, :, a0:a1].to(inj.device)
                    def _pre(_m, args):
                        x = args[0].clone()
                        x[:, :, a0:a1] = src
                        return (x,) + args[1:]
                    return [inj.model.model.layers[ll].self_attn.o_proj.register_forward_pre_hook(_pre)]
                lg_p = run_batched_logits_with_hooks(inj, ids, slot_pos, V_dc, tpl["options"], _mk_h)
                m_p = lg_p[:, 0] - lg_p[:, 1]
                shifts = (m_p - m_dc) * dirs_d
                mean_sh = float(np.mean(shifts))
                norm_r = mean_sh / max(full_shift_d, 1e-8)
                head_matrix[l, h] = mean_sh
                head_rows.append({"layer": l, "head": h, "signed_shift": mean_sh, "norm_restore": norm_r})
            if (l + 1) % 7 == 0 or l == n_layers - 1:
                top_l = max(range(n_heads), key=lambda hh: head_matrix[l, hh])
                print(f"  Scanned layers 0..{l:02d} ({time.time()-t_b:.1f}s) | L{l:02d} best head=H{top_l} (shift={head_matrix[l, top_l]:+.3f})", flush=True)
        del swap_oproj_caches

        head_rows.sort(key=lambda r: r["signed_shift"], reverse=True)
        for rk, r in enumerate(head_rows, start=1):
            r["rank"] = rk
        with (V4_DIR / "gemma_head_patching_discovery.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["rank", "layer", "head", "signed_shift", "norm_restore"])
            w.writeheader()
            w.writerows(head_rows)

        plot_gemma_mechanism(layer_rows, head_matrix, n_layers, n_heads)

        top20 = [(r["layer"], r["head"]) for r in head_rows[:20]]
        layer_counts = Counter(l for l, _ in top20)
        print("  DISCOVERY Top-20 causal heads:", [(r["layer"], r["head"], round(r["signed_shift"], 3)) for r in head_rows[:20]], flush=True)
        print("  Top-20 layer counts:", dict(sorted(layer_counts.items())), flush=True)

        # Build 10 independent matched random-20 draws from the EXACT SAME layers (strictly disjoint from top20 where possible)
        rng_r = np.random.default_rng(SEED + 6900)
        top20_set = set(top20)
        rand_draws = []
        for _ in range(10):
            dr = []
            for l, cnt in sorted(layer_counts.items()):
                disjoint = [h for h in range(n_heads) if (l, h) not in top20_set]
                pool = disjoint if len(disjoint) >= cnt else list(range(n_heads))
                for h in sorted(int(x) for x in rng_r.choice(pool, size=cnt, replace=False)):
                    dr.append((int(l), h))
            rand_draws.append(dr)

        # ===================================================================
        # STAGE C: HELD-OUT VALIDATION (OTHER 50 CLASSES — ZERO LEAKAGE!)
        # ===================================================================
        print("\n--- Stage C: Held-out validation (50 unseen classes) + Matched Random + Ordinary Text ---", flush=True)
        # Baseline clean & swap on 200 held-out pairs
        lg_hc = run_batched_logits_with_hooks(inj, ids, slot_pos, V_hc, tpl["options"])
        lg_hs = run_batched_logits_with_hooks(inj, ids, slot_pos, V_hs, tpl["options"])
        m_hc = lg_hc[:, 0] - lg_hc[:, 1]
        m_hs = lg_hs[:, 0] - lg_hs[:, 1]
        full_shift_h = float(np.mean((m_hs - m_hc) * dirs_h))
        print(f"  Held-out baseline (n=200 pairs, 50 classes): full signed X-swap logit shift = {full_shift_h:+.3f} "
              f"(clean_acc={np.mean((m_hc * (-dirs_h)) > 0)*100:.1f}%, swap_acc={np.mean((m_hs * dirs_h) > 0)*100:.1f}%)", flush=True)

        # Cache swap pre-o_proj ONLY for layers present in layer_counts (very fast!)
        active_layers = sorted(layer_counts.keys())
        held_swap_oproj = cache_oproj_inputs(inj, ids, slot_pos, V_hs, active_layers)

        # Ordinary text prompt sets
        abx_words = build_word_abx_50()
        mcq_prompts, mcq_ans = build_mcq_prompts(inj)

        conditions = [("intact", None), ("top20_discovery", heads_list_to_map(top20))]
        for di, dr in enumerate(rand_draws):
            conditions.append((f"rand20_draw{di}", heads_list_to_map(dr)))

        held_patch_csv = []
        held_abx_csv = []
        held_mcq_csv = []
        cond_out = {}

        for cname, hmap in conditions:
            cres = {}
            # 1. Sufficiency: Patch ONLY hmap heads (swap -> clean) on 200 held-out pairs!
            if hmap is None:
                m_patch = m_hc
                lg_patch = lg_hc
            else:
                def _mk_multi_patch(s, e, hm=hmap):
                    handles = []
                    for ll, hlist in hm.items():
                        src_full = held_swap_oproj[ll][s:e].to(inj.device)
                        def _pre(_m, args, hs=tuple(hlist), sf=src_full):
                            x = args[0].clone()
                            for hh in hs:
                                x[:, :, hh * head_dim : (hh + 1) * head_dim] = sf[:, :, hh * head_dim : (hh + 1) * head_dim]
                            return (x,) + args[1:]
                        handles.append(inj.model.model.layers[ll].self_attn.o_proj.register_forward_pre_hook(_pre))
                    return handles
                lg_patch = run_batched_logits_with_hooks(inj, ids, slot_pos, V_hc, tpl["options"], _mk_multi_patch)
                m_patch = lg_patch[:, 0] - lg_patch[:, 1]

            shifts_h = (m_patch - m_hc) * dirs_h
            norm_h = shifts_h / max(full_shift_h, 1e-8)
            flips_h = ((m_patch * dirs_h) > 0).astype(np.float64)
            sh_sum = class_level_summary(shifts_h, cids_h)
            nr_sum = class_level_summary(norm_h, cids_h)
            fl_sum = class_level_summary(flips_h, cids_h)
            cres["heldout_patch_shift"] = {k: v for k, v in sh_sum.items() if k != "per_class"}
            cres["heldout_patch_norm_restore"] = {k: v for k, v in nr_sum.items() if k != "per_class"}
            cres["heldout_patch_swap_acc"] = {k: v for k, v in fl_sum.items() if k != "per_class"}
            cres["_pc_patch_norm"] = nr_sum["per_class"]
            for i, p in enumerate(held_pairs):
                held_patch_csv.append([cname, p["pair_idx"], p["class_id"], p["clean_target"],
                                       f"{lg_patch[i,0]:.6f}", f"{lg_patch[i,1]:.6f}",
                                       f"{shifts_h[i]:.6f}", f"{norm_h[i]:.6f}", f"{flips_h[i]:.4f}"])

            # 2. Necessity: Zero-ablate hmap on 500 held-out FSD50K ABX trials (L3 & L1, both orders!)
            ns_abx = inj.score_injected_batch(ids, slot_pos, None, tpl["options"], head_ablation_map=hmap)[0]
            for lv in ["L3_same_class", "L1_identical"]:
                trs, V1, V2 = held_abx[lv]
                y1 = np.array([t["true_slot_o1"] for t in trs], dtype=np.int64)
                cids_a = np.array([t["class_id"] for t in trs], dtype=np.int64)
                lg1 = inj.score_injected_batch(ids, slot_pos, V1, tpl["options"], head_ablation_map=hmap)
                lg2 = inj.score_injected_batch(ids, slot_pos, V2, tpl["options"], head_ablation_map=hmap)
                m = score_abx_both_orders_metrics(lg1[:, 0], lg1[:, 1], lg2[:, 0], lg2[:, 1], y1, cids_a, ns_abx)
                cres[f"heldout_ablate_abx_{lv}"] = {k: {kk: vv for kk, vv in m[k].items() if kk != "per_class"} for k in ["paired", "single_raw", "single_cal"]}
                cres[f"_pc_abx_{lv}"] = m["paired"]["per_class"]
                for i, tr in enumerate(trs):
                    held_abx_csv.append([cname, lv, tr["trial_idx"], tr["class_id"], tr["true_slot_o1"],
                                         f"{lg1[i,0]:.6f}", f"{lg1[i,1]:.6f}", f"{lg2[i,0]:.6f}", f"{lg2[i,1]:.6f}",
                                         f"{ns_abx[0]:.6f}", f"{ns_abx[1]:.6f}", f"{m['hits_paired'][i]:.4f}"])

            # 3. Ordinary text checks under zero-ablation (real-word ABX more/less/irrel + 50 ordinary MCQs!)
            lg_mcq = inj.score_text_prompts(mcq_prompts, ["1", "2", "3", "4"], head_ablation_map=hmap)
            h_mcq = tie_aware_hits(lg_mcq, mcq_ans)
            for qi in range(len(ORDINARY_MCQS)):
                held_mcq_csv.append([cname, qi, int(mcq_ans[qi]),
                                     f"{lg_mcq[qi,0]:.6f}", f"{lg_mcq[qi,1]:.6f}", f"{lg_mcq[qi,2]:.6f}", f"{lg_mcq[qi,3]:.6f}",
                                     f"{h_mcq[qi]:.4f}"])
            cres["text_mcq50"] = float(h_mcq.mean())

            for qk, flip_t in [("more_like", False), ("less_like", True)]:
                qtpl = build_abx_question_template(abx_fam, TEST1_QUESTIONS[qk])
                p1 = [inj.render_prompt(qtpl, [f" {t['x']}", f" {t['candA']}", f" {t['candB']}"]) for t in abx_words]
                p2 = [inj.render_prompt(qtpl, [f" {t['x']}", f" {t['candB']}", f" {t['candA']}"]) for t in abx_words]
                l1 = inj.score_text_prompts(p1, qtpl["options"], head_ablation_map=hmap)
                l2 = inj.score_text_prompts(p2, qtpl["options"], head_ablation_map=hmap)
                y_w = np.array([t["true_slot_o1"] for t in abx_words], dtype=np.int64)
                if flip_t:
                    y_w = 1 - y_w
                mw = score_abx_both_orders_metrics(l1[:, 0], l1[:, 1], l2[:, 0], l2[:, 1], y_w, np.array([t["class_id"] for t in abx_words]), ns_abx, n_classes=10)
                cres[f"text_rw_{qk}"] = mw["paired"]["mean"]

            cond_out[cname] = cres
            print(
                f"  [{cname:16s}] PatchRestore={cres['heldout_patch_norm_restore']['mean']*100:+6.1f}% "
                f"(swapAcc={cres['heldout_patch_swap_acc']['mean']*100:5.1f}%) "
                f"| Ablate ABX_L3={cres['heldout_ablate_abx_L3_same_class']['paired']['mean']*100:5.2f}% "
                f"L1={cres['heldout_ablate_abx_L1_identical']['paired']['mean']*100:5.2f}% "
                f"| Text: MCQ50={cres['text_mcq50']*100:5.1f}% RW_more={cres['text_rw_more_like']*100:5.1f}% RW_less={cres['text_rw_less_like']*100:5.1f}%",
                flush=True,
            )

        # Aggregate random-10 stats & paired top20 vs rand10 stats (n = 50 held-out classes!)
        rnames = [f"rand20_draw{di}" for di in range(10)]
        comp = {}
        for mkey, pckey, extract_fn in [
            ("heldout_patch_norm_restore", "_pc_patch_norm", lambda d: d["heldout_patch_norm_restore"]["mean"]),
            ("heldout_ablate_abx_L3", "_pc_abx_L3_same_class", lambda d: d["heldout_ablate_abx_L3_same_class"]["paired"]["mean"]),
            ("heldout_ablate_abx_L1", "_pc_abx_L1_identical", lambda d: d["heldout_ablate_abx_L1_identical"]["paired"]["mean"]),
        ]:
            vals = [extract_fn(cond_out[rn]) for rn in rnames]
            avg_rand_pc = np.mean([cond_out[rn][pckey] for rn in rnames], axis=0)
            top_pc = np.array(cond_out["top20_discovery"][pckey])
            int_pc = np.array(cond_out["intact"][pckey])
            comp[mkey] = {
                "intact": extract_fn(cond_out["intact"]),
                "top20": extract_fn(cond_out["top20_discovery"]),
                "rand10_mean": float(np.mean(vals)),
                "rand10_sd": float(np.std(vals, ddof=1)),
                "rand10_per_draw": vals,
                "top20_vs_intact": paired_stat(top_pc, int_pc),
                "rand10_vs_intact": paired_stat(avg_rand_pc, int_pc),
                "top20_vs_rand10": paired_stat(top_pc, avg_rand_pc),
            }
        for tk in ["text_mcq50", "text_rw_more_like", "text_rw_less_like"]:
            vals = [cond_out[rn][tk] for rn in rnames]
            comp[tk] = {
                "intact": cond_out["intact"][tk],
                "top20": cond_out["top20_discovery"][tk],
                "rand10_mean": float(np.mean(vals)),
                "rand10_sd": float(np.std(vals, ddof=1)),
                "per_draw": vals,
            }

        out = {
            "model": "gemma2_9b",
            "n_layers": n_layers,
            "n_heads": n_heads,
            "discovery_classes": disc_classes,
            "heldout_classes": held_classes,
            "discovery_full_xswap_shift": full_shift_d,
            "heldout_full_xswap_shift": full_shift_h,
            "layer_patching_discovery": layer_rows,
            "top20_discovery_heads": head_rows[:20],
            "top20_layer_counts": {str(k): int(v) for k, v in sorted(layer_counts.items())},
            "random_draws": rand_draws,
            "conditions": {cn: {k: v for k, v in d.items() if not k.startswith("_")} for cn, d in cond_out.items()},
            "heldout_comparisons": comp,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        (V4_DIR / "test6_gemma_mechanism.json").write_text(json.dumps(out, indent=2))

        with (V4_DIR / "per_trial_test6_heldout_patch_gemma.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["condition", "pair_idx", "class_id", "clean_target", "l1", "l2", "signed_shift", "norm_restore", "swap_acc"])
            w.writerows(held_patch_csv)
        with (V4_DIR / "per_trial_test6_heldout_ablate_abx_gemma.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["condition", "level", "trial_idx", "class_id", "true_slot_o1",
                        "l1_o1", "l2_o1", "l1_o2", "l2_o2", "ns1", "ns2", "hit_paired"])
            w.writerows(held_abx_csv)
        with (V4_DIR / "per_trial_test6_text_mcq_gemma.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["condition", "q_idx", "ans_idx", "l1", "l2", "l3", "l4", "hit"])
            w.writerows(held_mcq_csv)

        print(f"\n=== DONE Test 6 Gemma Mechanism in {out['elapsed_sec']}s ===", flush=True)
    finally:
        unload_llm_v4(model, tok, "gemma2_9b", delete_temp_cache=(not args.keep_cache))


if __name__ == "__main__":
    main()
