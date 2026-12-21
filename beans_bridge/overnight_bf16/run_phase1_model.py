"""Phase 1 Overnight Runner (Runs 1, 3, and 4) for ONE classic bf16 model.

Downloads the model into overnight_bf16/_hf_cache, runs:
  - Run 1: Head-to-Head vs. ICRL (Zero-Pad, RandProj, OT-Embed, OT-PCA) on
           BEANS-Next 5-Enc (n=600), ESC-50 SongMAE (n=600), ESC-50 Dasheng (n=600), CIFAR-10 DINOv2 (n=200)
  - Run 3: Readable Lexical Manifold Rank (U_k) Sweep (n=100 pairs, alpha=0.85) +
           Layerwise Attention Anatomy (n=64 BEANS-Next episodes, eager attention)
  - Run 4: Spoken Digits Arithmetic (n=500 single, n=400 add, n=400 compare) +
           Synthetic-TTS Capacity Curve (V = 4 -> 10 -> 20 -> 35 words)
Saves verified JSON to overnight_bf16/phase1/<tag>.json and wipes _hf_cache immediately!
"""
import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path

OVERNIGHT_DIR = Path(__file__).resolve().parent
ROOT = OVERNIGHT_DIR.parent
MULTIMODEL_DIR = ROOT / "multimodel"
HF_CACHE = OVERNIGHT_DIR / "_hf_cache"

os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from scipy.stats import binomtest
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(MULTIMODEL_DIR))
sys.path.insert(0, str(OVERNIGHT_DIR))

from common_overnight import (
    CAPACITY_WORDS_35,
    CMPS,
    DIGITS,
    SUMS,
    ICRLProjectors,
    load_beans_with_raw,
    load_esc50_balanced,
    load_vision_with_raw,
    polar_embed_words,
    sample_native_token_pool,
    wipe_hf_cache,
)
from data_loader import (
    MIX,
    PRIMARY_WORDS,
    SECOND_WORDS,
    align_refs_procrustes,
    build_episode_arms,
    load_subvoronoi_pairs,
    lowdin_orthonormalize,
    orth_to,
    summarize_metric,
    summarize_paired_contrast,
    unit64,
)
from run_model import (
    BatchedModelRunner,
    audit_subvoronoi_exhaustive,
    forward_last_logits,
    get_stop_ids,
    render_chat,
    resolve_in_context_token,
    resolve_word_list,
    run_preflight_audit,
    score_knn_arms,
)


def run1_icrl_comparison(runner, anchors_primary, anchors_second, median_norm, op_scale, tag):
    """Run 1: Direct Head-to-Head vs. ICRL (arXiv:2509.17552) across 4 datasets."""
    t0 = time.monotonic()
    E_pool = sample_native_token_pool(runner.E_cpu, n_pool=4096, seed=35188)

    pooled_eps, _, beans_bank = load_beans_with_raw()
    esc_data = load_esc50_balanced(n_per_encoder=600)
    vision_eps, vision_bank = load_vision_with_raw()

    datasets = [
        ("beans_5enc", pooled_eps, beans_bank, 20250917),
        ("esc50_songmae", esc_data["songmae"][0], esc_data["songmae"][1], 20250918),
        ("esc50_dasheng", esc_data["dasheng"][0], esc_data["dasheng"][1], 20250919),
        ("cifar10_dinov2", vision_eps, vision_bank, 20250920),
    ]

    report = {}
    arm_names = ("icrl_zeropad", "icrl_randproj", "icrl_ot_embed", "icrl_ot_pca", "random", "spun", "rigid")

    for dname, eps, bank, seed in datasets:
        dt0 = time.monotonic()
        icrl = ICRLProjectors(bank, E_pool, runner.D, median_norm, seed=seed)
        sc = op_scale * median_norm
        slots_by_arm = {a: [] for a in arm_names}
        orders = [e["order"] for e in eps]

        for ep in eps:
            icrl_arms = icrl.transform_all(ep["raw5"])
            for k in ("icrl_zeropad", "icrl_randproj", "icrl_ot_embed", "icrl_ot_pca"):
                slots_by_arm[k].append(icrl_arms[k])
            iso_arms = build_episode_arms(
                ep["coords3"], anchors_primary, anchors_second, runner.D, sc, f"{dname}:{ep['id']}", include_all=True
            )
            for k in ("random", "spun", "rigid"):
                slots_by_arm[k].append(iso_arms[k])

        arm_res = {a: runner.eval_knn_batch(orders, slots_by_arm[a], check_eos=False) for a in arm_names}
        scored = score_knn_arms(eps, arm_res, arm_names)

        # Also record rigid/spun/random at exact 1x native norm on BEANS-Next if op_scale != 1.0
        extra_1x = None
        if dname == "beans_5enc" and abs(op_scale - 1.0) > 1e-6:
            slots_1x = {a: [] for a in ("random", "spun", "rigid")}
            for ep in eps:
                iso_1x = build_episode_arms(
                    ep["coords3"], anchors_primary, anchors_second, runner.D, 1.0 * median_norm, f"{dname}:{ep['id']}", include_all=True
                )
                for k in ("random", "spun", "rigid"):
                    slots_1x[k].append(iso_1x[k])
            res_1x = {a: runner.eval_knn_batch(orders, slots_1x[a], check_eos=False) for a in ("random", "spun", "rigid")}
            extra_1x = score_knn_arms(eps, res_1x, ("random", "spun", "rigid"))

        report[dname] = dict(
            n=len(eps),
            d_in=int(bank.shape[1]),
            scale_mult=op_scale,
            metrics=scored,
        )
        if extra_1x is not None:
            report[dname]["native_1x_iso_metrics"] = extra_1x

        cos_acc = scored["cosine"]["mean"] * 100
        parts = [f"{a}={scored[a]['first_correct']['mean']*100:.2f}%" for a in arm_names]
        print(f"[RUN1 {tag} {dname:14s} n={len(eps):3d} in {time.monotonic()-dt0:.1f}s] cos={cos_acc:.2f}% | " + " ".join(parts), flush=True)

    report["elapsed_sec"] = time.monotonic() - t0
    return report


def run3_uk_and_layers(runner, tag, primary_info, second_info, median_norm, op_scale):
    """Run 3: Readable Lexical Manifold Rank (U_k) Sweep + Layerwise Attention Anatomy."""
    t0 = time.monotonic()
    SEED = 20261222
    sc = op_scale * median_norm
    E = runner.E_cpu
    V, D = E.shape
    row_norms = np.linalg.norm(E, axis=1)
    E_unit = (E / np.maximum(row_norms[:, None], 1e-12)).astype(np.float32)

    pairs = load_subvoronoi_pairs()
    lake_id = primary_info[0]["id"]
    srt_ids = np.array([primary_info[1]["id"], primary_info[2]["id"], primary_info[3]["id"]], dtype=np.int32)
    wood_id = second_info[1]["id"]
    moon_id = second_info[3]["id"]

    w_lake = unit64(E[lake_id])
    word3_raw = np.stack([unit64(E[i]) for i in srt_ids])
    w_wood = unit64(E[wood_id])
    w_moon = unit64(E[moon_id])

    sims_lake = E_unit @ w_lake.astype(np.float32)
    lake_order = np.argsort(-sims_lake)
    assert int(lake_order[0]) == lake_id
    top20_ids = lake_order[:20].astype(np.int32)

    B100 = np.linalg.svd(E_unit[lake_order[:100]].astype(np.float64), full_matrices=False)[2]
    e_wood = unit64(orth_to(w_wood, B100))
    e_moon = unit64(orth_to(w_moon, np.vstack([B100, e_wood[None, :]])))
    forbid_arm1 = np.vstack([B100, e_wood[None, :], e_moon[None, :]])
    assert np.allclose(forbid_arm1 @ forbid_arm1.T, np.eye(102), atol=1e-10)

    # Align the 100 pairs to THIS model's tetrahedron
    W4 = np.stack([w_lake, word3_raw[0], word3_raw[1], word3_raw[2]])
    Q_tmp = lowdin_orthonormalize(orth_to(word3_raw, w_lake))
    target_4 = unit64((W4 - W4.mean(axis=0)) @ Q_tmp.T)
    X3 = np.empty((len(pairs), 6, 3), dtype=np.float64)
    for i, p in enumerate(pairs):
        R = align_refs_procrustes(p["refs_3"], p["ref_stems"], target_4)
        pts = np.vstack([p["refs_3"], p["q1_3"][None, :], p["q2_3"][None, :]])
        X3[i] = pts @ R

    # Exact full eigendecomposition of centered unit-normalized native vocabulary matrix projected perp forbid_arm1
    # Chunked on GPU (16k rows/chunk -> ~0.25 GB peak VRAM even for 256k-vocab Gemma-2-9B!)
    valid_idx = np.flatnonzero(row_norms > 1e-6)
    F_gpu = torch.from_numpy(forbid_arm1.astype(np.float32)).to(device=runner.device)
    mean_gpu = torch.zeros(D, dtype=torch.float64, device=runner.device)
    chunk_sz = 16384
    for s in range(0, len(valid_idx), chunk_sz):
        c = torch.from_numpy(E_unit[valid_idx[s : s + chunk_sz]]).to(device=runner.device, dtype=torch.float32)
        mean_gpu += c.double().sum(dim=0)
    mean_f32 = (mean_gpu / len(valid_idx)).float()
    cov_gpu = torch.zeros((D, D), dtype=torch.float64, device=runner.device)
    for s in range(0, len(valid_idx), chunk_sz):
        c = torch.from_numpy(E_unit[valid_idx[s : s + chunk_sz]]).to(device=runner.device, dtype=torch.float32)
        c.sub_(mean_f32)
        c.sub_((c @ F_gpu.T) @ F_gpu)
        cov_gpu += (c.T @ c).double()
    evals_t, evecs_t = torch.linalg.eigh(cov_gpu)
    evals = evals_t.cpu().numpy()[::-1]  # descending (D,)
    U_full = evecs_t.cpu().numpy()[:, ::-1].T  # (D, D) rows are principal directions
    del F_gpu, mean_gpu, mean_f32, cov_gpu, evals_t, evecs_t
    torch.cuda.empty_cache()

    # Keep only the non-zero orthogonal complement dimensions (D - 102)
    eff_rank = int(np.sum(evals > 1e-6 * evals[0]))
    evals_eff = np.maximum(evals[:eff_rank], 0.0)
    total_var = float(evals_eff.sum())
    U_eff = U_full[:eff_rank]  # (eff_rank, D)
    print(f"[RUN3 {tag}] Native vocab PCA perp forbid_arm1: eff_rank={eff_rank}/{D}, top-64 var={evals_eff[:64].sum()/total_var*100:.1f}%", flush=True)

    alpha = 0.85

    def eval_Q(name, Q, k_val=None, var_frac=None):
        V64 = w_lake[None, None, :] + alpha * np.einsum("nid,dj->nij", X3, Q)
        V64 = unit64(V64) * sc
        for i, p in enumerate(pairs):
            others = [j for j in range(4) if j not in (p["a"], p["b"])]
            V64[i, others[0]] = sc * e_wood
            V64[i, others[1]] = sc * e_moon
        V32 = V64.astype(np.float32)
        aud = audit_subvoronoi_exhaustive(V32, pairs, E_unit, top20_ids, srt_ids, runner.tokenizer, sc)

        orders, slots_list = [], []
        for i, p in enumerate(pairs):
            refs = V32[i, :4]
            orders.append(p["order"])
            slots_list.append(np.vstack([refs, V32[i, 4:5]]))
            orders.append(p["order"])
            slots_list.append(np.vstack([refs, V32[i, 5:6]]))
        res = runner.eval_knn_batch(orders, slots_list, check_eos=False)

        both_right = 0
        both_flip = 0
        sq_hits = []
        deltas = []
        for i, p in enumerate(pairs):
            r1, r2 = res[2 * i], res[2 * i + 1]
            a, b = p["a"], p["b"]
            p1, p2 = r1["pred_first"], r2["pred_first"]
            sq_hits.extend([int(p1 == a), int(p2 == b)])
            if p1 == a and p2 == b:
                both_right += 1
            elif p1 == b and p2 == a:
                both_flip += 1
            z1, z2 = r1["logits_4"], r2["logits_4"]
            deltas.append((z1[a] - z1[b]) + (z2[b] - z2[a]))
        deltas_arr = np.array(deltas, dtype=np.float64)
        br_p = float(binomtest(both_right, both_right + both_flip, 0.5).pvalue) if (both_right + both_flip) > 0 else 1.0
        entry = dict(
            name=name,
            k=k_val,
            alpha=alpha,
            explained_var_frac=var_frac,
            single_query_acc=float(np.mean(sq_hits)),
            both_right=both_right,
            both_flipped=both_flip,
            both_right_vs_flip_p=br_p,
            paired_delta=summarize_paired_contrast(deltas_arr),
            audit=aud,
        )
        print(
            f"[RUN3 U_k {name:12s}] var={0 if var_frac is None else var_frac*100:5.1f}% | "
            f"T1={aud['pair_all_slots_top1_frac']*100:3.0f}% T20={aud['pair_all_slots_top20_frac']*100:3.0f}% "
            f"diff={aud['max_q1_q2_top20_score_diff']:.1e} | "
            f"BR={both_right:2d}/100 (flip={both_flip:2d}) Delta={deltas_arr.mean():+.3f} (%>0={np.mean(deltas_arr>0)*100:3.0f}%)",
            flush=True,
        )
        return entry, deltas_arr

    k_candidates = [4, 16, 64, 256, 512, 1024, 2048]
    k_list = [k for k in k_candidates if k < eff_rank] + [eff_rank]

    uk_results = []
    # Also average over 3 independent random 3D draws per k? Wait: to keep exact audit clean & low variance,
    # let's draw 3 deterministic 3D subspaces per k (3 * 200 = 600 forward passes -> ~3s per k!)
    # Actually, let's report the primary seed (s=0) with its exact audit AND mean across 3 seeds so variance at small k is ultra-clean!
    for k in k_list:
        Uk = U_eff[:k]
        var_frac = float(evals_eff[:k].sum() / total_var)
        label = f"U_{k}" if k < eff_rank else f"U_full({eff_rank})"
        seed_entries = []
        seed_deltas = []
        for s_idx in range(3):
            rng_k = np.random.default_rng(SEED + 1000 * k + s_idx)
            C = lowdin_orthonormalize(rng_k.standard_normal((3, k)))
            Q_k = lowdin_orthonormalize(orth_to(C @ Uk, forbid_arm1))
            if s_idx == 0:
                ent, d_arr = eval_Q(label, Q_k, k_val=k, var_frac=var_frac)
                seed_entries.append(ent)
                seed_deltas.append(d_arr)
            else:
                # Quietly evaluate seeds 1 & 2 for multi-draw stability
                V64 = w_lake[None, None, :] + alpha * np.einsum("nid,dj->nij", X3, Q_k)
                V64 = unit64(V64) * sc
                for i, p in enumerate(pairs):
                    others = [j for j in range(4) if j not in (p["a"], p["b"])]
                    V64[i, others[0]] = sc * e_wood
                    V64[i, others[1]] = sc * e_moon
                V32 = V64.astype(np.float32)
                orders, slots_list = [], []
                for i, p in enumerate(pairs):
                    refs = V32[i, :4]
                    orders.extend([p["order"], p["order"]])
                    slots_list.extend([np.vstack([refs, V32[i, 4:5]]), np.vstack([refs, V32[i, 5:6]])])
                res = runner.eval_knn_batch(orders, slots_list, check_eos=False)
                br = 0
                d_s = []
                for i, p in enumerate(pairs):
                    r1, r2 = res[2 * i], res[2 * i + 1]
                    a, b = p["a"], p["b"]
                    if r1["pred_first"] == a and r2["pred_first"] == b:
                        br += 1
                    d_s.append((r1["logits_4"][a] - r1["logits_4"][b]) + (r2["logits_4"][b] - r2["logits_4"][a]))
                seed_deltas.append(np.array(d_s, dtype=np.float64))
                seed_entries.append(dict(both_right=br, mean_delta=float(np.mean(d_s)), frac_pos=float(np.mean(np.array(d_s) > 0))))
        primary_ent = seed_entries[0]
        primary_ent["three_seed_mean_both_right"] = float(np.mean([primary_ent["both_right"], seed_entries[1]["both_right"], seed_entries[2]["both_right"]]))
        primary_ent["three_seed_mean_delta"] = float(np.mean([d.mean() for d in seed_deltas]))
        primary_ent["three_seed_mean_frac_pos"] = float(np.mean([np.mean(d > 0) for d in seed_deltas]))
        uk_results.append(primary_ent)

    # Exact isometric random_axes (perp forbid_arm1)
    rng_r = np.random.default_rng(SEED + 99999)
    Q_rand = lowdin_orthonormalize(orth_to(rng_r.standard_normal((3, D)), forbid_arm1))
    rand_entry, _ = eval_Q("random_axes", Q_rand, k_val=D, var_frac=1.0)
    uk_results.append(rand_entry)

    # ---- Part 3b: Layerwise Attention Anatomy (n=64 BEANS-Next episodes, eager attention) ----
    t_att = time.monotonic()
    pooled_eps, _, _ = load_beans_with_raw()
    by_dom = {"crow": [], "otter": [], "unseen": []}
    for ep in pooled_eps:
        by_dom[ep["domain"]].append(ep)
    sub64 = by_dom["crow"][:22] + by_dom["otter"][:21] + by_dom["unseen"][:21]
    assert len(sub64) == 64

    # Load pure-text-selected top-16 heads from multimodel/<tag>/patching.json
    patch_path = MULTIMODEL_DIR / tag / "patching.json"
    patch_json = json.loads(patch_path.read_text())
    sel_heads = [tuple(x) for x in patch_json["head_selection"]["heads"]["selected"]]
    assert len(sel_heads) == 16

    anchors_primary = E[[x["id"] for x in primary_info]].astype(np.float64)
    anchors_second = E[[x["id"] for x in second_info]].astype(np.float64)

    model = runner.model
    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_heads = int(cfg.num_attention_heads)

    layer_anatomy = {}
    model.set_attn_implementation("eager")
    try:
        bs = 4
        for arm in ("rigid", "spun", "random"):
            slots_list = [
                build_episode_arms(ep["coords3"], anchors_primary, anchors_second, D, sc, ep["id"], include_all=True)[arm]
                for ep in sub64
            ]
            # (64, L, H, 4) attention from final pos to 4 label pos and 4 ref slot pos
            attn_lbl = np.empty((64, n_layers, n_heads, 4), dtype=np.float32)
            attn_ref = np.empty((64, n_layers, n_heads, 4), dtype=np.float32)
            nearests = np.array([ep["nearest"] for ep in sub64], dtype=np.int64)

            for start in range(0, 64, bs):
                end = min(64, start + bs)
                B = end - start
                tpls = [runner.get_knn_template(sub64[i]["order"]) for i in range(start, end)]
                L_seq = len(tpls[0]["ids"])
                emb = torch.empty((B, L_seq, D), dtype=runner.dtype, device=runner.device)
                lp_batch, sp_batch = [], []
                for bi, idx in enumerate(range(start, end)):
                    t = tpls[bi]
                    emb[bi] = t["base_emb"]
                    emb[bi, t["slot_pos"], :] = torch.from_numpy(slots_list[idx]).to(device=runner.device, dtype=runner.dtype)
                    lp_batch.append(t["label_pos"])
                    sp_batch.append(t["slot_pos"][:4])
                with torch.no_grad():
                    out = model(inputs_embeds=emb, output_attentions=True, logits_to_keep=1, use_cache=False)
                    lp_t = torch.tensor(np.array(lp_batch), dtype=torch.long, device=runner.device).unsqueeze(1).expand(B, n_heads, 4)
                    sp_t = torch.tensor(np.array(sp_batch), dtype=torch.long, device=runner.device).unsqueeze(1).expand(B, n_heads, 4)
                    for l_idx, layer_attn in enumerate(out.attentions):
                        last_a = layer_attn[:, :, -1, :]  # (B, H, L_seq)
                        attn_lbl[start:end, l_idx] = last_a.gather(-1, lp_t).float().cpu().numpy()
                        attn_ref[start:end, l_idx] = last_a.gather(-1, sp_t).float().cpu().numpy()
                del out
            torch.cuda.empty_cache()

            eye4 = np.eye(4)[nearests, None, None]  # (64, 1, 1, 4)
            # Label contrast: match - mean(3 others)
            lbl_tot = attn_lbl.astype(np.float64).sum(axis=-1)
            lbl_hit = (attn_lbl.astype(np.float64) * eye4).sum(axis=-1)
            lbl_other = (lbl_tot - lbl_hit) / 3.0
            lbl_contrast_lh = (lbl_hit - lbl_other).mean(axis=0)  # (L, H)
            lbl_hit_lh = lbl_hit.mean(axis=0)
            lbl_other_lh = lbl_other.mean(axis=0)

            # Ref slot contrast: match ref slot - mean(3 other ref slots)
            ref_tot = attn_ref.astype(np.float64).sum(axis=-1)
            ref_hit = (attn_ref.astype(np.float64) * eye4).sum(axis=-1)
            ref_contrast_lh = (ref_hit - (ref_tot - ref_hit) / 3.0).mean(axis=0)  # (L, H)

            # Per-layer summaries
            sel_by_layer = {}
            for l_i, h_i in sel_heads:
                sel_by_layer.setdefault(l_i, []).append(h_i)

            top16_by_layer = []
            for l_i in range(n_layers):
                if l_i in sel_by_layer:
                    top16_by_layer.append(float(np.mean([lbl_contrast_lh[l_i, h_i] for h_i in sel_by_layer[l_i]])))
                else:
                    top16_by_layer.append(None)

            per_sel_head = [
                dict(layer=l_i, head=h_i, label_contrast=float(lbl_contrast_lh[l_i, h_i]), match_mass=float(lbl_hit_lh[l_i, h_i]))
                for l_i, h_i in sel_heads
            ]
            layer_anatomy[arm] = dict(
                all_heads_label_contrast_by_layer=lbl_contrast_lh.mean(axis=1).tolist(),
                all_heads_label_match_by_layer=lbl_hit_lh.mean(axis=1).tolist(),
                all_heads_label_other_by_layer=lbl_other_lh.mean(axis=1).tolist(),
                all_heads_ref_slot_contrast_by_layer=ref_contrast_lh.mean(axis=1).tolist(),
                top16_selected_label_contrast_by_layer=top16_by_layer,
                top16_selected_mean_contrast=float(np.mean([lbl_contrast_lh[l_i, h_i] for l_i, h_i in sel_heads])),
                top16_selected_per_head=per_sel_head,
                peak_all_heads_layer=int(np.argmax(lbl_contrast_lh.mean(axis=1))),
                peak_all_heads_contrast=float(np.max(lbl_contrast_lh.mean(axis=1))),
            )
            print(
                f"[RUN3 ATTN {tag} {arm:6s}] peak_layer={layer_anatomy[arm]['peak_all_heads_layer']:2d} "
                f"(all_heads={layer_anatomy[arm]['peak_all_heads_contrast']:+.4f}) | "
                f"top16_mean={layer_anatomy[arm]['top16_selected_mean_contrast']:+.4f}",
                flush=True,
            )
    finally:
        model.set_attn_implementation("sdpa")

    return dict(
        n_pairs=len(pairs),
        alpha=alpha,
        eff_vocab_rank=eff_rank,
        uk_sweep=uk_results,
        layer_anatomy=dict(
            n_episodes=64,
            num_layers=n_layers,
            num_heads=n_heads,
            selected_heads=sel_heads,
            arms=layer_anatomy,
            elapsed_sec=time.monotonic() - t_att,
        ),
        elapsed_sec=time.monotonic() - t0,
    )


def build_slot_chat_template(tokenizer, user_template, slot_a, slot_b, assistant_prefix, n_slots):
    """Build chat prompt and locate exact slot positions by diffing slot_a vs slot_b."""
    t_a = render_chat(tokenizer, user_template.replace("{SLOT}", slot_a), assistant_prefix=assistant_prefix)
    t_b = render_chat(tokenizer, user_template.replace("{SLOT}", slot_b), assistant_prefix=assistant_prefix)
    ids_a = np.array(tokenizer.encode(t_a, add_special_tokens=False), dtype=np.int64)
    ids_b = np.array(tokenizer.encode(t_b, add_special_tokens=False), dtype=np.int64)
    assert len(ids_a) == len(ids_b), f"slot len mismatch: {len(ids_a)} vs {len(ids_b)}"
    slot_pos = np.flatnonzero(ids_a != ids_b)
    assert len(slot_pos) == n_slots, f"expected {n_slots} slots, got {len(slot_pos)}: {slot_pos}"
    return dict(ids=ids_a, slot_pos=slot_pos, text=t_a)


@torch.no_grad()
def greedy_rollout_text(runner, tpl, slots_array, n_steps=2):
    """Run batched cache-free greedy rollout for n_steps tokens and return decoded strings + 1st-step logits."""
    N = len(slots_array)
    L = len(tpl["ids"])
    base_emb = tpl["base_emb"]
    slot_pos = tpl["slot_pos"]
    bs = runner.batch_size

    texts = []
    first_ids = []
    first_logits_list = []

    for start in range(0, N, bs):
        end = min(N, start + bs)
        B = end - start
        emb = base_emb.unsqueeze(0).expand(B, L, runner.D).clone()
        s_t = torch.from_numpy(np.ascontiguousarray(slots_array[start:end])).to(device=runner.device, dtype=runner.dtype)
        emb[:, slot_pos, :] = s_t

        cur_emb = emb
        step_ids = []
        for s in range(n_steps):
            logits = forward_last_logits(runner.model, cur_emb)
            if s == 0:
                first_logits_list.append(logits.cpu())
            nxt = logits.argmax(dim=-1)
            step_ids.append(nxt.cpu().tolist())
            if s + 1 < n_steps:
                cur_emb = torch.cat([cur_emb, runner.embed_layer(nxt).unsqueeze(1)], dim=1)
        for bi in range(B):
            toks = []
            for s in range(n_steps):
                tid = step_ids[s][bi]
                if tid in runner.stop_ids:
                    break
                toks.append(tid)
            first_ids.append(step_ids[0][bi])
            texts.append(runner.tokenizer.decode(toks))

    return texts, first_ids, torch.cat(first_logits_list, dim=0)


def resolve_option_tokens(tokenizer, base_text, options):
    """Resolve single-token option IDs immediately after base_text (trying bare then space-prefixed)."""
    base_ids = tokenizer.encode(base_text, add_special_tokens=False)
    bare = []
    space = []
    for opt in options:
        e1 = tokenizer.encode(base_text + opt, add_special_tokens=False)
        bare.append(int(e1[-1]) if (len(e1) == len(base_ids) + 1 and e1[:-1] == base_ids) else -1)
        e2 = tokenizer.encode(base_text + " " + opt, add_special_tokens=False)
        space.append(int(e2[-1]) if (len(e2) == len(base_ids) + 1 and e2[:-1] == base_ids) else -1)
    if all(x >= 0 for x in space) and base_text.endswith(":"):
        return space, "space"
    if all(x >= 0 for x in bare):
        return bare, "bare"
    if all(x >= 0 for x in space):
        return space, "space"
    return None, None


def run4_speech_digits_and_capacity(runner, tag):
    """Run 4: Multi-Model Spoken Digits Arithmetic + Synthetic-TTS Capacity Curve (4 -> 10 -> 20 -> 35)."""
    t0 = time.monotonic()
    E = runner.E_cpu

    # ================= PART 4A: SPOKEN DIGITS (0-9) =================
    sd_dir = ROOT / "spoken_digits"
    with np.load(sd_dir / "acoustics.npz") as f:
        sd_protos = f["prototypes"].astype(np.float64)  # (10, 2304)
        sd_signals = f["signals"].astype(np.float64)  # (1124, 2304)
        sd_keys = [str(k) for k in f["keys"]]
    single_plan = json.loads((sd_dir / "single_plan.json").read_text())
    pair_plan = json.loads((sd_dir / "pair_plan.json").read_text())
    key_to_idx = {k: i for i, k in enumerate(sd_keys)}

    digit_ids = []
    for w in DIGITS:
        tid, _ = resolve_in_context_token(runner.tokenizer, w)
        assert tid is not None, f"Digit {w} split in {tag}"
        digit_ids.append(tid)
    digit_embs = E[digit_ids].astype(np.float64)  # (10, D)

    mapped, polar_scores, geom_info = polar_embed_words(sd_signals, sd_protos, digit_embs)
    shifted, _, _ = polar_embed_words(sd_signals, sd_protos, np.roll(digit_embs, -1, axis=0))
    rng_sc = np.random.default_rng(73631019)
    perm_c = rng_sc.permutation(sd_signals.shape[1])
    signs_c = rng_sc.choice([-1.0, 1.0], size=sd_signals.shape[1])
    x_scram = (sd_signals - sd_protos.mean(0))[:, perm_c] * signs_c + sd_protos.mean(0)
    scrambled, _, _ = polar_embed_words(x_scram, sd_protos, digit_embs)

    # Plain cosine & polar acoustic ceilings on single_plan (n=500)
    plain_cos = unit64(sd_signals - sd_protos.mean(0)) @ unit64(sd_protos - sd_protos.mean(0)).T
    single_idx = np.array([key_to_idx[c["key"]] for c in single_plan], dtype=np.int64)
    single_truth = np.array([c["digit"] for c in single_plan], dtype=np.int64)
    single_spk = np.array([c["speaker"] for c in single_plan])
    single_plain_acc = float(np.mean(plain_cos[single_idx].argmax(axis=1) == single_truth))
    single_polar_acc = float(np.mean(polar_scores[single_idx].argmax(axis=1) == single_truth))

    # Helper: pick best prefix on literal ceiling
    def pick_best_template(user_tmpl, n_slots, lit_slots, parse_fn, lit_truth, prefixes, n_steps=2):
        best = None
        for pref in prefixes:
            tpl = build_slot_chat_template(runner.tokenizer, user_tmpl, "zero", "one", pref, n_slots)
            ids_t = torch.tensor(tpl["ids"], dtype=torch.long, device=runner.device)
            tpl["base_emb"] = runner.embed_layer(ids_t).detach().clone()
            tpl["prefix"] = pref
            texts, _, _ = greedy_rollout_text(runner, tpl, lit_slots, n_steps=n_steps)
            preds = [parse_fn(tx) for tx in texts]
            acc = float(np.mean([p == g for p, g in zip(preds, lit_truth)]))
            if best is None or acc > best[0]:
                best = (acc, tpl, texts)
            if acc >= 0.99:
                break
        return best

    def parse_digit(tx):
        m = re.match(r"^\s*([0-9])\b", tx)
        return int(m.group(1)) if m else -1

    def parse_sum(tx):
        m = re.match(r"^\s*(1[0-8]|[0-9])\b", tx)
        return int(m.group(1)) if m else -1

    def parse_cmp(tx):
        s = tx.strip().lower()
        if s.startswith("first"):
            return 0
        if s.startswith("second"):
            return 1
        if s.startswith("equal"):
            return 2
        return -1

    # --- Task 4A-1: Single-slot 10-way Recognition (n=500) ---
    u_single = "What digit is this number word? Reply with only a single digit from 0 to 9.\nNumber: {SLOT}"
    lit_single_slots = digit_embs[:, None, :].astype(np.float32)  # (10, 1, D)
    lit_s_acc, tpl_single, _ = pick_best_template(
        u_single, 1, lit_single_slots, parse_digit, list(range(10)), ["", "Digit:"], n_steps=2
    )
    single_opt_ids, _ = resolve_option_tokens(runner.tokenizer, tpl_single["text"], [str(i) for i in range(10)])

    sd_single_res = dict(
        n=len(single_plan),
        prefix=tpl_single["prefix"],
        literal_acc=lit_s_acc,
        acoustic_plain_cos_acc=single_plain_acc,
        acoustic_polar_acc=single_polar_acc,
    )
    for arm_name, mat in [("mapped", mapped), ("scrambled", scrambled), ("shifted", shifted)]:
        slots = mat[single_idx, None, :]  # (500, 1, D)
        texts, _, fl = greedy_rollout_text(runner, tpl_single, slots, n_steps=2)
        preds = np.array([parse_digit(tx) for tx in texts], dtype=np.int64)
        ok_unc = (preds == single_truth).astype(float)
        entry = dict(
            unconstrained=summarize_metric(ok_unc, groups=single_spk),
            valid_rate=float(np.mean(preds >= 0)),
        )
        if arm_name == "shifted":
            entry["shifted_target_acc"] = summarize_metric((preds == (single_truth + 1) % 10).astype(float), groups=single_spk)
        if single_opt_ids is not None:
            forced = fl[:, single_opt_ids].argmax(dim=-1).numpy()
            entry["forced"] = summarize_metric((forced == single_truth).astype(float), groups=single_spk)
        sd_single_res[arm_name] = entry

    print(
        f"[RUN4 {tag} DIGITS-SINGLE] lit={lit_s_acc*100:.1f}% polar={single_polar_acc*100:.2f}% | "
        f"mapped={sd_single_res['mapped']['unconstrained']['mean']*100:.2f}% "
        f"scram={sd_single_res['scrambled']['unconstrained']['mean']*100:.2f}% "
        f"shift_tgt={sd_single_res['shifted']['shifted_target_acc']['mean']*100:.2f}%",
        flush=True,
    )

    # --- Task 4A-2 & 4A-3: 2-Slot Addition (n=400) & Comparison (n=400) ---
    lit_pair_slots = np.stack([[digit_embs[a], digit_embs[b]] for a in range(10) for b in range(10)]).astype(np.float32)
    lit_add_truth = [a + b for a in range(10) for b in range(10)]
    lit_cmp_truth = [0 if a > b else (1 if a < b else 2) for a in range(10) for b in range(10)]

    ia = np.array([key_to_idx[p["a_key"]] for p in pair_plan], dtype=np.int64)
    ib = np.array([key_to_idx[p["b_key"]] for p in pair_plan], dtype=np.int64)
    pair_sum_truth = np.array([p["sum"] for p in pair_plan], dtype=np.int64)
    pair_cmp_truth = np.array([CMPS.index(p["compare"]) for p in pair_plan], dtype=np.int64)
    pair_groups = np.array([f"{p['a_speaker']}|{p['b_speaker']}" for p in pair_plan])

    # Acoustic polar ceilings for 2-slot tasks
    pa_pol = polar_scores[ia].argmax(axis=1)
    pb_pol = polar_scores[ib].argmax(axis=1)
    add_polar_acc = float(np.mean((pa_pol + pb_pol) == pair_sum_truth))
    cmp_polar_pred = np.where(pa_pol > pb_pol, 0, np.where(pa_pol < pb_pol, 1, 2))
    cmp_polar_acc = float(np.mean(cmp_polar_pred == pair_cmp_truth))

    # Addition
    u_add = "Add the two spoken numbers. Reply with only the integer sum.\nFirst number: {SLOT}\nSecond number: {SLOT}"
    lit_add_acc, tpl_add, _ = pick_best_template(
        u_add, 2, lit_pair_slots, parse_sum, lit_add_truth, ["", "Sum:", "Answer:"], n_steps=3
    )
    sd_add_res = dict(
        n=len(pair_plan),
        prefix=tpl_add["prefix"],
        literal_acc=lit_add_acc,
        acoustic_polar_acc=add_polar_acc,
    )
    pair_arms = [
        ("mapped", np.stack([mapped[ia], mapped[ib]], axis=1)),
        ("scrambled_b", np.stack([mapped[ia], scrambled[ib]], axis=1)),
        ("shifted", np.stack([shifted[ia], shifted[ib]], axis=1)),
    ]
    shifted_sum_truth = np.array([((p["a_digit"] + 1) % 10) + ((p["b_digit"] + 1) % 10) for p in pair_plan], dtype=np.int64)
    for arm_name, slots in pair_arms:
        texts, _, _ = greedy_rollout_text(runner, tpl_add, slots, n_steps=3)
        preds = np.array([parse_sum(tx) for tx in texts], dtype=np.int64)
        entry = dict(
            unconstrained=summarize_metric((preds == pair_sum_truth).astype(float), groups=pair_groups),
            valid_rate=float(np.mean(preds >= 0)),
        )
        if arm_name == "shifted":
            entry["shifted_target_acc"] = summarize_metric((preds == shifted_sum_truth).astype(float), groups=pair_groups)
        sd_add_res[arm_name] = entry

    print(
        f"[RUN4 {tag} DIGITS-ADD]    lit={lit_add_acc*100:.1f}% polar={add_polar_acc*100:.2f}% | "
        f"mapped={sd_add_res['mapped']['unconstrained']['mean']*100:.2f}% "
        f"scram_b={sd_add_res['scrambled_b']['unconstrained']['mean']*100:.2f}% "
        f"shift_tgt={sd_add_res['shifted']['shifted_target_acc']['mean']*100:.2f}%",
        flush=True,
    )

    # Comparison
    u_cmp = (
        "Compare the two spoken numbers. Which spoken number is larger? "
        "Reply with only one word: First, Second, or Equal.\nFirst number: {SLOT}\nSecond number: {SLOT}"
    )
    lit_cmp_acc, tpl_cmp, _ = pick_best_template(
        u_cmp, 2, lit_pair_slots, parse_cmp, lit_cmp_truth, ["", "Answer:"], n_steps=2
    )
    cmp_opt_ids, _ = resolve_option_tokens(runner.tokenizer, tpl_cmp["text"], CMPS)
    sd_cmp_res = dict(
        n=len(pair_plan),
        prefix=tpl_cmp["prefix"],
        literal_acc=lit_cmp_acc,
        acoustic_polar_acc=cmp_polar_acc,
    )
    shifted_cmp_truth = np.array(
        [
            0 if ((p["a_digit"] + 1) % 10) > ((p["b_digit"] + 1) % 10)
            else (1 if ((p["a_digit"] + 1) % 10) < ((p["b_digit"] + 1) % 10) else 2)
            for p in pair_plan
        ],
        dtype=np.int64,
    )
    for arm_name, slots in pair_arms:
        texts, _, fl = greedy_rollout_text(runner, tpl_cmp, slots, n_steps=2)
        preds = np.array([parse_cmp(tx) for tx in texts], dtype=np.int64)
        entry = dict(
            unconstrained=summarize_metric((preds == pair_cmp_truth).astype(float), groups=pair_groups),
            valid_rate=float(np.mean(preds >= 0)),
        )
        if arm_name == "shifted":
            entry["shifted_target_acc"] = summarize_metric((preds == shifted_cmp_truth).astype(float), groups=pair_groups)
        if cmp_opt_ids is not None:
            forced = fl[:, cmp_opt_ids].argmax(dim=-1).numpy()
            entry["forced"] = summarize_metric((forced == pair_cmp_truth).astype(float), groups=pair_groups)
        sd_cmp_res[arm_name] = entry

    print(
        f"[RUN4 {tag} DIGITS-CMP]    lit={lit_cmp_acc*100:.1f}% polar={cmp_polar_acc*100:.2f}% | "
        f"mapped={sd_cmp_res['mapped']['unconstrained']['mean']*100:.2f}% "
        f"scram_b={sd_cmp_res['scrambled_b']['unconstrained']['mean']*100:.2f}% "
        f"shift_tgt={sd_cmp_res['shifted']['shifted_target_acc']['mean']*100:.2f}%",
        flush=True,
    )

    # ================= PART 4B: SYNTHETIC-TTS CAPACITY CURVE (4 -> 10 -> 20 -> 35) =================
    with np.load(OVERNIGHT_DIR / "tts_capacity_acoustics.npz") as f:
        cap_words_all = [str(w) for w in f["words"]]
        cap_protos_all = f["prototypes"].astype(np.float64)  # (35, 2304)
        cap_signals_all = f["signals"].astype(np.float64)  # (700, 2304)
        cap_labels_all = f["labels"].astype(np.int64)
        cap_speakers_all = f["speakers"]

    valid_indices = []
    valid_words = []
    valid_tids = []
    excluded_words = []
    for idx, w in enumerate(cap_words_all):
        tid, _ = resolve_in_context_token(runner.tokenizer, w)
        if tid is not None and tid not in valid_tids:
            valid_indices.append(idx)
            valid_words.append(w)
            valid_tids.append(tid)
        else:
            excluded_words.append(w)

    print(f"[RUN4 {tag} CAPACITY] Single-token words: {len(valid_words)}/35 (excluded: {excluded_words})", flush=True)
    v_sizes = [v for v in (4, 10, 20) if v < len(valid_words)] + [len(valid_words)]

    u_rep = "Write the given word again. Reply with only that single word.\nWord: {SLOT}"
    # Choose best prefix ("Word:" or "") on the full valid_words literal set
    lit_all_embs = E[valid_tids].astype(np.float32)[:, None, :]
    word_lower_set = {w.lower(): i for i, w in enumerate(valid_words)}

    def make_word_parser(w_list):
        mp = {w.lower(): i for i, w in enumerate(w_list)}
        def _parse(tx):
            m = re.match(r"^\s*([a-zA-Z]+)", tx)
            if not m:
                return -1
            return mp.get(m.group(1).lower(), -1)
        return _parse

    lit_cap_acc, tpl_rep, _ = pick_best_template(
        u_rep, 1, lit_all_embs, make_word_parser(valid_words), list(range(len(valid_words))), ["Word:", ""], n_steps=2
    )
    print(f"[RUN4 {tag} CAPACITY] Repeat template prefix={tpl_rep['prefix']!r}, literal_all={lit_cap_acc*100:.1f}%", flush=True)

    capacity_curve = []
    for V in v_sizes:
        sub_orig_idx = valid_indices[:V]
        sub_words = valid_words[:V]
        sub_tids = valid_tids[:V]
        orig_to_new = {oi: ni for ni, oi in enumerate(sub_orig_idx)}

        mask = np.array([l in orig_to_new for l in cap_labels_all], dtype=bool)
        X_v = cap_signals_all[mask]
        y_v = np.array([orig_to_new[l] for l in cap_labels_all[mask]], dtype=np.int64)
        spk_v = cap_speakers_all[mask]
        P_v = cap_protos_all[sub_orig_idx]
        W_v = E[sub_tids].astype(np.float64)

        # Plain cosine & polar acoustic ceilings
        cos_v = unit64(X_v - P_v.mean(0)) @ unit64(P_v - P_v.mean(0)).T
        cos_acc = float(np.mean(cos_v.argmax(axis=1) == y_v))

        mapped_v, polar_v, g_v = polar_embed_words(X_v, P_v, W_v)
        polar_pred = polar_v.argmax(axis=1)
        polar_acc = float(np.mean(polar_pred == y_v))

        # Scrambled control
        rng_v = np.random.default_rng(73631019 + V)
        perm_v = rng_v.permutation(X_v.shape[1])
        signs_v = rng_v.choice([-1.0, 1.0], size=X_v.shape[1])
        X_scr_v = (X_v - P_v.mean(0))[:, perm_v] * signs_v + P_v.mean(0)
        scram_v, _, _ = polar_embed_words(X_scr_v, P_v, W_v)

        parser_v = make_word_parser(sub_words)
        opt_ids_v, _ = resolve_option_tokens(runner.tokenizer, tpl_rep["text"], sub_words)

        # Literal check for this V
        lit_tx, _, _ = greedy_rollout_text(runner, tpl_rep, W_v[:, None, :].astype(np.float32), n_steps=2)
        lit_v_acc = float(np.mean([parser_v(tx) == i for i, tx in enumerate(lit_tx)]))

        # Mapped & Scrambled
        map_tx, _, map_fl = greedy_rollout_text(runner, tpl_rep, mapped_v[:, None, :], n_steps=2)
        scr_tx, _, scr_fl = greedy_rollout_text(runner, tpl_rep, scram_v[:, None, :], n_steps=2)

        map_pred = np.array([parser_v(tx) for tx in map_tx], dtype=np.int64)
        scr_pred = np.array([parser_v(tx) for tx in scr_tx], dtype=np.int64)

        ent_v = dict(
            V=V,
            n_clips=int(len(y_v)),
            words=sub_words,
            geometry=g_v,
            literal_acc=lit_v_acc,
            acoustic_cosine_acc=cos_acc,
            acoustic_polar_acc=polar_acc,
            mapped_unconstrained=summarize_metric((map_pred == y_v).astype(float), groups=spk_v),
            mapped_agrees_polar=float(np.mean(map_pred == polar_pred)),
            mapped_valid_rate=float(np.mean(map_pred >= 0)),
            scrambled_unconstrained=summarize_metric((scr_pred == y_v).astype(float), groups=spk_v),
        )
        if opt_ids_v is not None:
            map_f = map_fl[:, opt_ids_v].argmax(dim=-1).numpy()
            scr_f = scr_fl[:, opt_ids_v].argmax(dim=-1).numpy()
            ent_v["mapped_forced"] = summarize_metric((map_f == y_v).astype(float), groups=spk_v)
            ent_v["scrambled_forced"] = summarize_metric((scr_f == y_v).astype(float), groups=spk_v)
        capacity_curve.append(ent_v)
        print(
            f"[RUN4 {tag} CAP V={V:2d} n={len(y_v):3d}] lit={lit_v_acc*100:5.1f}% "
            f"cos={cos_acc*100:5.2f}% polar={polar_acc*100:5.2f}% | "
            f"mapped={ent_v['mapped_unconstrained']['mean']*100:5.2f}% "
            f"(agr_pol={ent_v['mapped_agrees_polar']*100:5.1f}%) "
            f"scram={ent_v['scrambled_unconstrained']['mean']*100:5.2f}%",
            flush=True,
        )

    return dict(
        spoken_digits=dict(
            geometry=geom_info,
            single=sd_single_res,
            add=sd_add_res,
            compare=sd_cmp_res,
        ),
        capacity_curve=dict(
            excluded_multi_token_words=excluded_words,
            prefix=tpl_rep["prefix"],
            curve=capacity_curve,
        ),
        elapsed_sec=time.monotonic() - t0,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_dir = OVERNIGHT_DIR / "phase1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.tag}.json"
    if out_path.exists() and not args.force:
        print(f"[SKIP] {out_path} already exists.", flush=True)
        return

    # Read exact operating scale from existing multimodel audit
    mm_audit = json.loads((MULTIMODEL_DIR / args.tag / "audit.json").read_text())
    op_scale = float(mm_audit["selected_operating_scale_mult"])

    t_start = time.monotonic()
    wipe_hf_cache()
    print(f"================ PHASE 1: {args.model} ({args.tag}, op_scale={op_scale:g}x) ================", flush=True)

    model = None
    runner = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation="sdpa",
        )
        model.eval()
        print(f"Loaded {args.model} in {time.monotonic()-t_start:.1f}s; VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

        emb_layer = model.get_input_embeddings()
        embed_scale = float(emb_layer.embed_scale.item()) if hasattr(emb_layer, "embed_scale") else 1.0
        E_cpu = emb_layer.weight.detach().cpu().float().numpy() * embed_scale
        if abs(embed_scale - 1.0) > 1e-6:
            print(f"[EMBED SCALE] Applied Gemma-style embed_scale={embed_scale:.5f} to E_cpu for exact inputs_embeds parity", flush=True)
        stop_ids = get_stop_ids(tokenizer, model)
        runner = BatchedModelRunner(model, tokenizer, E_cpu, stop_ids, batch_size=args.batch_size)

        used_ids = set()
        primary_info = resolve_word_list(tokenizer, PRIMARY_WORDS, used_ids)
        second_info = resolve_word_list(tokenizer, SECOND_WORDS, used_ids)
        speech_lex_info = resolve_word_list(tokenizer, ["up", "right", "down", "left"], set())

        audit = run_preflight_audit(runner, tokenizer, model, args.model, primary_info, second_info, speech_lex_info)
        median_norm = audit["median_native_norm"]
        anchors_primary = E_cpu[[x["id"] for x in primary_info]].astype(np.float64)
        anchors_second = E_cpu[[x["id"] for x in second_info]].astype(np.float64)

        run1 = run1_icrl_comparison(runner, anchors_primary, anchors_second, median_norm, op_scale, args.tag)
        run3 = run3_uk_and_layers(runner, args.tag, primary_info, second_info, median_norm, op_scale)
        run4 = run4_speech_digits_and_capacity(runner, args.tag)

        elapsed = time.monotonic() - t_start
        payload = dict(
            tag=args.tag,
            model_id=args.model,
            op_scale=op_scale,
            audit=audit,
            run1_icrl=run1,
            run3_uk_and_layers=run3,
            run4_speech_and_capacity=run4,
            total_elapsed_sec=elapsed,
        )
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"================ FINISHED PHASE 1 {args.tag} in {elapsed:.1f}s -> {out_path} ================", flush=True)
    finally:
        if runner is not None:
            del runner
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        wipe_hf_cache()
        print(f"[CACHE WIPED] {HF_CACHE}", flush=True)


if __name__ == "__main__":
    main()
