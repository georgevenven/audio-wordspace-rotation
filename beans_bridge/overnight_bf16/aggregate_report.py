"""Aggregate all Phase 1 (Runs 1, 3, 4) and Phase 2 (Run 2) JSON results into
canonical summary files and REPORT.md under beans_bridge/overnight_bf16/.
"""
import json
from pathlib import Path

OVERNIGHT_DIR = Path(__file__).resolve().parent
ROOT = OVERNIGHT_DIR.parent
MULTIMODEL_DIR = ROOT / "multimodel"

PHASE1_TAGS = [
    ("qwen25_7b", "Qwen2.5-7B-Instruct"),
    ("llama31_8b", "Llama-3.1-8B-Instruct"),
    ("mistral_7b", "Mistral-7B-Instruct-v0.3"),
    ("gemma2_9b", "Gemma-2-9B-IT"),
]

PHASE2_TAGS = [
    ("qwen25_05b_it", "Qwen2.5-0.5B-Instruct", False),
    ("qwen25_15b_it", "Qwen2.5-1.5B-Instruct", False),
    ("qwen25_3b_it", "Qwen2.5-3B-Instruct", False),
    ("qwen25_7b_base", "Qwen2.5-7B (Base)", True),
    ("llama31_8b_base", "Llama-3.1-8B (Base)", True),
]


def pct(x):
    return f"{100.0 * x:.2f}%"


def pct_ci(d):
    return f"{100.0 * d['mean']:.2f}% `[{100.0 * d['ci95'][0]:.1f}, {100.0 * d['ci95'][1]:.1f}]`"


def main():
    p1 = {tag: json.loads((OVERNIGHT_DIR / "phase1" / f"{tag}.json").read_text()) for tag, _ in PHASE1_TAGS}
    p2 = {tag: json.loads((OVERNIGHT_DIR / "phase2" / f"{tag}.json").read_text()) for tag, _, _ in PHASE2_TAGS}
    mm = {
        tag: json.loads((MULTIMODEL_DIR / tag / "scores.json").read_text())
        for tag in ("qwen25_7b", "llama31_8b")
    }
    mm_aud = {
        tag: json.loads((MULTIMODEL_DIR / tag / "audit.json").read_text())
        for tag in ("qwen25_7b", "llama31_8b")
    }

    # 1. icrl_comparison.json
    icrl_out = {
        tag: dict(
            model_id=p1[tag]["model_id"],
            op_scale=p1[tag]["op_scale"],
            datasets=p1[tag]["run1_icrl"],
        )
        for tag, _ in PHASE1_TAGS
    }
    (OVERNIGHT_DIR / "icrl_comparison.json").write_text(json.dumps(icrl_out, indent=2) + "\n")

    # 2. uk_and_layers.json
    uk_out = {
        tag: dict(
            model_id=p1[tag]["model_id"],
            op_scale=p1[tag]["op_scale"],
            run3=p1[tag]["run3_uk_and_layers"],
        )
        for tag, _ in PHASE1_TAGS
    }
    (OVERNIGHT_DIR / "uk_and_layers.json").write_text(json.dumps(uk_out, indent=2) + "\n")

    # 3. speech_multimodel_capacity.json
    speech_out = {
        tag: dict(
            model_id=p1[tag]["model_id"],
            run4=p1[tag]["run4_speech_and_capacity"],
        )
        for tag, _ in PHASE1_TAGS
    }
    (OVERNIGHT_DIR / "speech_multimodel_capacity.json").write_text(json.dumps(speech_out, indent=2) + "\n")

    # 4. scaling_base_instruct.json (includes Phase 2 models + Qwen2.5-7B-Instruct & Llama-3.1-8B-Instruct references)
    scaling_out = dict(
        phase2_models=p2,
        instruct_references=dict(
            qwen25_7b_it=dict(
                model_id=mm["qwen25_7b"]["model_id"],
                audit=mm_aud["qwen25_7b"],
                beans_1x_rigid=mm["qwen25_7b"]["battery1_beans"]["scale_sweep_pooled"]["1x"]["rigid_first"],
                beans_1x_random=mm["qwen25_7b"]["battery1_beans"]["scale_sweep_pooled"]["1x"]["random_first"],
                beans_5x=mm["qwen25_7b"]["battery1_beans"]["pooled"],
                beans_bounds=mm["qwen25_7b"]["battery1_beans"]["pooled_contradiction_bounds"],
                songmae=mm["qwen25_7b"]["battery1_beans"]["song"],
                vision=mm["qwen25_7b"]["battery2_vision"],
                spilled_anchors=mm["qwen25_7b"]["battery3_spilled_anchors"],
                arm1_subvoronoi=mm["qwen25_7b"]["battery4_subvoronoi"],
            ),
            llama31_8b_it=dict(
                model_id=mm["llama31_8b"]["model_id"],
                audit=mm_aud["llama31_8b"],
                beans_1x=mm["llama31_8b"]["battery1_beans"]["pooled"],
                beans_5x_rigid=mm["llama31_8b"]["battery1_beans"]["scale_sweep_pooled"]["5x"]["rigid_first"],
                beans_5x_random=mm["llama31_8b"]["battery1_beans"]["scale_sweep_pooled"]["5x"]["random_first"],
                beans_bounds=mm["llama31_8b"]["battery1_beans"]["pooled_contradiction_bounds"],
                songmae=mm["llama31_8b"]["battery1_beans"]["song"],
                vision=mm["llama31_8b"]["battery2_vision"],
                spilled_anchors=mm["llama31_8b"]["battery3_spilled_anchors"],
                arm1_subvoronoi=mm["llama31_8b"]["battery4_subvoronoi"],
            ),
        ),
    )
    (OVERNIGHT_DIR / "scaling_base_instruct.json").write_text(json.dumps(scaling_out, indent=2) + "\n")

    # 5. Master summary.json
    summary = dict(
        phase1_models=[m for _, m in PHASE1_TAGS],
        phase2_models=[m for _, m, _ in PHASE2_TAGS],
        run1_icrl_headline={},
        run2_scaling_headline={},
        run3_uk_and_layers_headline={},
        run4_speech_headline={},
    )
    for tag, label in PHASE1_TAGS:
        r1 = p1[tag]["run1_icrl"]
        summary["run1_icrl_headline"][tag] = {
            ds: {
                arm: r1[ds]["metrics"][arm]["first_correct"]["mean"]
                for arm in ("icrl_zeropad", "icrl_randproj", "icrl_ot_embed", "icrl_ot_pca", "random", "spun", "rigid")
            }
            for ds in ("beans_5enc", "esc50_songmae", "esc50_dasheng", "cifar10_dinov2")
        }
        r3 = p1[tag]["run3_uk_and_layers"]
        summary["run3_uk_and_layers_headline"][tag] = dict(
            uk_deltas={e["name"]: e["paired_delta"]["mean"] for e in r3["uk_sweep"]},
            uk_both_right={e["name"]: e["both_right"] for e in r3["uk_sweep"]},
            layer_top16_mean={a: r3["layer_anatomy"]["arms"][a]["top16_selected_mean_contrast"] for a in ("rigid", "spun", "random")},
            layer_peak={a: (r3["layer_anatomy"]["arms"][a]["peak_all_heads_layer"], r3["layer_anatomy"]["arms"][a]["peak_all_heads_contrast"]) for a in ("rigid", "spun", "random")},
        )
        r4 = p1[tag]["run4_speech_and_capacity"]
        summary["run4_speech_headline"][tag] = dict(
            digits_single=r4["spoken_digits"]["single"]["mapped"]["unconstrained"]["mean"],
            digits_add=r4["spoken_digits"]["add"]["mapped"]["unconstrained"]["mean"],
            digits_compare=r4["spoken_digits"]["compare"]["mapped"]["unconstrained"]["mean"],
            capacity={str(e["V"]): dict(mapped=e["mapped_unconstrained"]["mean"], polar=e["acoustic_polar_acc"], scram=e["scrambled_unconstrained"]["mean"]) for e in r4["capacity_curve"]["curve"]},
        )
    for tag, label, _ in PHASE2_TAGS:
        d = p2[tag]
        bs = f"{d['best_scale']:g}x"
        summary["run2_scaling_headline"][tag] = dict(
            is_base=d["is_base"],
            best_scale=d["best_scale"],
            beans_1x_rigid=d["beans_by_scale"]["1x"]["metrics"]["rigid"]["first_correct"]["mean"],
            beans_5x_rigid=d["beans_by_scale"]["5x"]["metrics"]["rigid"]["first_correct"]["mean"],
            beans_best_rigid=d["beans_by_scale"][bs]["metrics"]["rigid"]["first_correct"]["mean"],
            beans_best_random=d["beans_by_scale"][bs]["metrics"]["random"]["first_correct"]["mean"],
            songmae_rigid=d["songmae"]["metrics"]["rigid"]["first_correct"]["mean"],
            vision_rigid=d["vision"]["metrics"]["rigid"]["first_correct"]["mean"],
            spill_rigid=d["spilled_anchors"]["arms"]["rigid"]["spill_any_count"],
            arm1_man_minus_rand=d["arm1_subvoronoi"]["contrasts"]["vocab_manifold_minus_random"]["mean"],
        )
    (OVERNIGHT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # ================= BUILD CRISP REPORT.md =================
    lines = []
    lines.append("# Overnight PyTorch `bf16` Suite — Runs 1, 2, 3, and 4")
    lines.append("")
    lines.append("All models evaluated in unquantized **`torch.bfloat16`** on RTX 4090 with exact `0.00e+00` `input_ids`/`inputs_embeds` forward parity, strictly one model at a time, zero modifications to any sealed file in `beans_bridge/`.")
    lines.append("")

    # ---- RUN 1 ----
    lines.append("## Run 1 — Direct Head-to-Head vs. ICRL (`arXiv:2509.17552`, NeurIPS 2025)")
    lines.append("")
    lines.append("Unconstrained full-vocabulary 1st-token accuracy (`95%` cluster-bootstrap CI in JSON). All four ICRL baselines (`icrl_zeropad`, `icrl_randproj`, `icrl_ot_embed`, `icrl_ot_pca`) fit strictly unsupervised feature-bank statistics (`H_bank`) and native LLM token pool statistics (`E_pool`, `n=4096`), matching `ztlmememe/LLMxFM_ICRL`.")
    lines.append("")
    ds_titles = [
        ("beans_5enc", "BEANS-Next 5-Enc (`n=600`, `d_in=5632`)"),
        ("esc50_songmae", "ESC-50 Balanced SongMAE (`n=600`, `d_in=1536`)"),
        ("esc50_dasheng", "ESC-50 Balanced Dasheng (`n=600`, `d_in=768`)"),
        ("cifar10_dinov2", "CIFAR-10 DINOv2 (`n=200`, `d_in=384`)"),
    ]
    for ds_key, ds_title in ds_titles:
        cos_val = p1["qwen25_7b"]["run1_icrl"][ds_key]["metrics"]["cosine"]["mean"]
        lines.append(f"### 1.{ds_titles.index((ds_key, ds_title))+1}. {ds_title} — Exact Cosine Ceiling: `{pct(cos_val)}`")
        lines.append("")
        lines.append("| Model (Scale) | `icrl_zeropad` | `icrl_randproj` | `icrl_ot_embed` | `icrl_ot_pca` | `random` (iso) | `spun` | **`rigid` (Ours)** | `rigid − best_ICRL` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for tag, label in PHASE1_TAGS:
            m = p1[tag]["run1_icrl"][ds_key]["metrics"]
            sc = p1[tag]["op_scale"]
            icrl_vals = [m[a]["first_correct"]["mean"] for a in ("icrl_zeropad", "icrl_randproj", "icrl_ot_embed", "icrl_ot_pca")]
            best_icrl = max(icrl_vals)
            rig = m["rigid"]["first_correct"]["mean"]
            lines.append(
                f"| {label} (`{sc:g}×`) | {pct(m['icrl_zeropad']['first_correct']['mean'])} | "
                f"{pct(m['icrl_randproj']['first_correct']['mean'])} | {pct(m['icrl_ot_embed']['first_correct']['mean'])} | "
                f"{pct(m['icrl_ot_pca']['first_correct']['mean'])} | {pct(m['random']['first_correct']['mean'])} | "
                f"{pct(m['spun']['first_correct']['mean'])} | **{pct(rig)}** | **{(rig - best_icrl)*100:+.2f} pp** |"
            )
            if ds_key == "beans_5enc" and "native_1x_iso_metrics" in p1[tag]["run1_icrl"][ds_key]:
                m1 = p1[tag]["run1_icrl"][ds_key]["native_1x_iso_metrics"]
                rig1 = m1["rigid"]["first_correct"]["mean"]
                lines.append(
                    f"| ↳ {label} (`1×` native) | — | — | — | — | {pct(m1['random']['first_correct']['mean'])} | "
                    f"{pct(m1['spun']['first_correct']['mean'])} | **{pct(rig1)}** | **{(rig1 - best_icrl)*100:+.2f} pp** |"
                )
        lines.append("")

    # ---- RUN 2 ----
    lines.append("## Run 2 — Scaling Law (`0.5B → 7B`) & Base vs. Instruct in Pure `bf16`")
    lines.append("")
    lines.append("| Model | Type | Best Scale | BEANS `1×` (`rigid`/`rand`) | BEANS `5×` (`rigid`/`rand`) | Best `other` / `spun` / `brk` | Bound Excess (`truth`/`nn`) | SongMAE (`rigid`/`rand`) | Vision (`rigid`/`rand`) | Spilled Anchors (`rigid`/`rand`) | Arm 1 `man−rand` $\\Delta$ ($p$) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    # Ordered rows: Qwen 0.5B -> 1.5B -> 3B -> 7B-IT -> 7B-Base, then Llama 8B-IT -> 8B-Base
    def fmt_p2_row(label, typ, d):
        bs = f"{d['best_scale']:g}x"
        m1 = d["beans_by_scale"]["1x"]["metrics"]
        m5 = d["beans_by_scale"]["5x"]["metrics"]
        mb = d["beans_by_scale"][bs]["metrics"]
        bb = d["beans_by_scale"][bs]["contradiction_bounds"]
        et = (bb.get("random_vs_rigid_first/truth") or bb["random_vs_rigid/truth"])["original"]["excess"]
        en = (bb.get("random_vs_rigid_first/nearest") or bb["random_vs_rigid/nearest"])["original"]["excess"]
        sm = d["songmae"]["metrics"]
        vm = d["vision"]["metrics"]
        sp = d["spilled_anchors"]["arms"]
        a1 = d["arm1_subvoronoi"]["contrasts"]["vocab_manifold_minus_random"]
        return (
            f"| {label} | {typ} | `{bs}` | {pct(m1['rigid']['first_correct']['mean'])} / {pct(m1['random']['first_correct']['mean'])} | "
            f"{pct(m5['rigid']['first_correct']['mean'])} / {pct(m5['random']['first_correct']['mean'])} | "
            f"{pct(mb['other']['first_correct']['mean'])} / {pct(mb['spun']['first_correct']['mean'])} / {pct(mb['broken']['first_correct']['mean'])} | "
            f"`{et:+d}` / `{en:+d}` | {pct(sm['rigid']['first_correct']['mean'])} / {pct(sm['random']['first_correct']['mean'])} | "
            f"{pct(vm['rigid']['first_correct']['mean'])} / {pct(vm['random']['first_correct']['mean'])} | "
            f"**{sp['rigid']['spill_any_count']}/200** / {sp['random']['spill_any_count']}/200 | "
            f"`{a1['mean']:+.3f}` (`p={a1['sign_test_p']:.2e}`) |"
        )

    def fmt_mm_row(label, tag):
        s = mm[tag]
        op = f"{s['operating_scale_mult']:g}x"
        sw = s["battery1_beans"]["scale_sweep_pooled"]
        mb = s["battery1_beans"]["pooled"]
        bb = s["battery1_beans"]["pooled_contradiction_bounds"]
        et = (bb.get("random_vs_rigid_first/truth") or bb["random_vs_rigid/truth"])["original"]["excess"]
        en = (bb.get("random_vs_rigid_first/nearest") or bb["random_vs_rigid/nearest"])["original"]["excess"]
        sm = s["battery1_beans"]["song"]
        vm = s["battery2_vision"]["metrics"]
        sp = s["battery3_spilled_anchors"]["arms"]
        a1 = s["battery4_subvoronoi"]["contrasts"]["vocab_manifold_minus_random"]
        return (
            f"| {label} *(ref)* | Instruct | `{op}` | {pct(sw['1x']['rigid_first'])} / {pct(sw['1x']['random_first'])} | "
            f"{pct(sw['5x']['rigid_first'])} / {pct(sw['5x']['random_first'])} | "
            f"{pct(mb['other']['first_correct']['mean'])} / {pct(mb['spun']['first_correct']['mean'])} / {pct(mb['broken']['first_correct']['mean'])} | "
            f"`{et:+d}` / `{en:+d}` | {pct(sm['rigid']['first_correct']['mean'])} / {pct(sm['random']['first_correct']['mean'])} | "
            f"{pct(vm['rigid']['first_correct']['mean'])} / {pct(vm['random']['first_correct']['mean'])} | "
            f"**{sp['rigid']['spill_any_count']}/200** / {sp['random']['spill_any_count']}/200 | "
            f"`{a1['mean']:+.3f}` (`p={a1['sign_test_p']:.2e}`) |"
        )

    lines.append(fmt_p2_row("Qwen2.5-0.5B-Instruct", "Instruct", p2["qwen25_05b_it"]))
    lines.append(fmt_p2_row("Qwen2.5-1.5B-Instruct", "Instruct", p2["qwen25_15b_it"]))
    lines.append(fmt_p2_row("Qwen2.5-3B-Instruct", "Instruct", p2["qwen25_3b_it"]))
    lines.append(fmt_mm_row("Qwen2.5-7B-Instruct", "qwen25_7b"))
    lines.append(fmt_p2_row("Qwen2.5-7B", "Base (plain)", p2["qwen25_7b_base"]))
    lines.append(fmt_mm_row("Llama-3.1-8B-Instruct", "llama31_8b"))
    lines.append(fmt_p2_row("Llama-3.1-8B", "Base (plain)", p2["llama31_8b_base"]))
    lines.append("")

    # Base model knn_plain secondary prompt check
    lines.append("**Base Model Fair-Prompt Cross-Check (`knn_plain`, no chat wrapper, `n=600`):**")
    for btag, blab in [("qwen25_7b_base", "Qwen2.5-7B (Base)"), ("llama31_8b_base", "Llama-3.1-8B (Base)")]:
        kp = p2[btag]["base_knn_plain_check"]
        km = kp["metrics"]
        lines.append(
            f"- **{blab}** (`{kp['scale_mult']:g}×`, pure-text `{pct(kp['pure_text_acc'])}`): "
            f"`rigid` **{pct(km['rigid']['first_correct']['mean'])}**, `spun` {pct(km['spun']['first_correct']['mean'])}, "
            f"`random` {pct(km['random']['first_correct']['mean'])}"
        )
    lines.append("")

    # ---- RUN 3 ----
    lines.append("## Run 3 — Readable Lexical Manifold Rank ($U_k$) Sweep & Layerwise Attention Anatomy")
    lines.append("")
    lines.append("### 3a. $U_k$ Principal Subspace Rank Sweep (`n=100` Arm 1 pairs, $\\alpha=0.85$, $\\perp B_{100}$, `<1e-5` Top-20 score match)")
    lines.append("")
    for tag, label in PHASE1_TAGS:
        r3 = p1[tag]["run3_uk_and_layers"]
        lines.append(f"#### {label} (`eff_rank={r3['eff_vocab_rank']}`)")
        lines.append("| Subspace | Vocab Var | Pair T1 / T20 | Max Q1−Q2 T20 Diff | BR / Flip | Paired $\\Delta$ (95% CI) | `%>0` | 3-Seed Mean $\\Delta$ (BR) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for e in r3["uk_sweep"]:
            aud = e["audit"]
            pd = e["paired_delta"]
            s3 = f"`{e['three_seed_mean_delta']:+.3f}` ({e['three_seed_mean_both_right']:.1f})" if "three_seed_mean_delta" in e else "—"
            lines.append(
                f"| `{e['name']}` | {e['explained_var_frac']*100:.1f}% | "
                f"{aud['pair_all_slots_top1_frac']*100:.0f}% / {aud['pair_all_slots_top20_frac']*100:.0f}% | "
                f"`{aud['max_q1_q2_top20_score_diff']:.1e}` | **{e['both_right']}**/{e['both_flipped']} | "
                f"`{pd['mean']:+.3f}` `[{pd['ci95'][0]:+.2f}, {pd['ci95'][1]:+.2f}]` | {pd['frac_pos']*100:.0f}% | {s3} |"
            )
        lines.append("")

    lines.append("### 3b. Layerwise Attention Anatomy (`n=64` BEANS-Next episodes, `eager` attention)")
    lines.append("")
    lines.append("| Model ($L \\times H$) | All-Heads Peak Layer (`rigid`) | Peak All-Heads Contrast (`rigid` / `spun` / `random`) | Top-16 Pure-Text Heads Mean Contrast (`rigid` / `spun` / `random`) | `rigid / random` Top-16 Ratio |")
    lines.append("|---|---:|---:|---:|---:|")
    for tag, label in PHASE1_TAGS:
        la = p1[tag]["run3_uk_and_layers"]["layer_anatomy"]
        ar = la["arms"]
        pk_l = ar["rigid"]["peak_all_heads_layer"]
        pk_r = ar["rigid"]["all_heads_label_contrast_by_layer"][pk_l]
        pk_s = ar["spun"]["all_heads_label_contrast_by_layer"][pk_l]
        pk_x = ar["random"]["all_heads_label_contrast_by_layer"][pk_l]
        t_r = ar["rigid"]["top16_selected_mean_contrast"]
        t_s = ar["spun"]["top16_selected_mean_contrast"]
        t_x = ar["random"]["top16_selected_mean_contrast"]
        ratio = f"{t_r / max(abs(t_x), 1e-6):.1f}×" if abs(t_x) > 1e-6 else "∞"
        lines.append(
            f"| {label} (`{la['num_layers']}×{la['num_heads']}`) | Layer **{pk_l}** | "
            f"**`{pk_r:+.4f}`** / `{pk_s:+.4f}` / `{pk_x:+.4f}` | "
            f"**`{t_r:+.4f}`** / `{t_s:+.4f}` / `{t_x:+.4f}` | **{ratio}** |"
        )
    lines.append("")

    # ---- RUN 4 ----
    lines.append("## Run 4 — Multi-Model Spoken Digits Arithmetic & Synthetic-TTS Capacity Curve (`4 → 10 → 20 → 35` Words)")
    lines.append("")
    lines.append("### 4a. Spoken Digits (`0–9`, reusing `spoken_digits/acoustics.npz`, zero human training)")
    lines.append("")
    sd_ref = p1["qwen25_7b"]["run4_speech_and_capacity"]["spoken_digits"]
    p_s = pct(sd_ref["single"]["acoustic_polar_acc"])
    p_a = pct(sd_ref["add"]["acoustic_polar_acc"])
    p_c = pct(sd_ref["compare"]["acoustic_polar_acc"])
    lines.append(f"| Model | Single 10-Way (`n=500`, polar=`{p_s}`) Lit / **Mapped** / Scram / Shift-Tgt | 2-Slot Addition (`n=400`, polar=`{p_a}`) Lit / **Mapped** / Scram-B / Shift-Tgt | 2-Slot Compare (`n=400`, polar=`{p_c}`) Lit / **Mapped** / Scram-B / Shift-Tgt |")
    lines.append("|---|---:|---:|---:|")
    for tag, label in PHASE1_TAGS:
        sd = p1[tag]["run4_speech_and_capacity"]["spoken_digits"]
        s1, s2, s3 = sd["single"], sd["add"], sd["compare"]
        lines.append(
            f"| {label} | {pct(s1['literal_acc'])} / **{pct(s1['mapped']['unconstrained']['mean'])}** / {pct(s1['scrambled']['unconstrained']['mean'])} / {pct(s1['shifted']['shifted_target_acc']['mean'])} | "
            f"{pct(s2['literal_acc'])} / **{pct(s2['mapped']['unconstrained']['mean'])}** / {pct(s2['scrambled_b']['unconstrained']['mean'])} / {pct(s2['shifted']['shifted_target_acc']['mean'])} | "
            f"{pct(s3['literal_acc'])} / **{pct(s3['mapped']['unconstrained']['mean'])}** / {pct(s3['scrambled_b']['unconstrained']['mean'])} / {pct(s3['shifted']['shifted_target_acc']['mean'])} |"
        )
    lines.append("")

    lines.append("### 4b. Synthetic-TTS Capacity Curve (`V = 4 → 10 → 20 → 35` Words on Speech Commands v0.02, 20 human clips/word)")
    lines.append("")
    lines.append("| Model | `V = 4` (Mapped / Polar / Scram) | `V = 10` (Mapped / Polar / Scram) | `V = 20` (Mapped / Polar / Scram) | `V = max` (Mapped / Polar / Scram) |")
    lines.append("|---|---:|---:|---:|---:|")
    for tag, label in PHASE1_TAGS:
        cc = p1[tag]["run4_speech_and_capacity"]["capacity_curve"]["curve"]
        cols = []
        for e in cc:
            cols.append(
                f"(`V={e['V']}`) **{pct(e['mapped_unconstrained']['mean'])}** / {pct(e['acoustic_polar_acc'])} / {pct(e['scrambled_unconstrained']['mean'])}"
            )
        while len(cols) < 4:
            cols.append("—")
        lines.append(f"| {label} | " + " | ".join(cols) + " |")
    lines.append("")

    lines.append("## Output Files")
    lines.append("")
    lines.append("- `summary.json` — Master headline summary across Runs 1–4")
    lines.append("- `icrl_comparison.json` — Full Run 1 metrics & 95% CIs (BEANS-Next, ESC-50 SongMAE, ESC-50 Dasheng, CIFAR-10)")
    lines.append("- `scaling_base_instruct.json` — Full Run 2 metrics & 95% CIs (0.5B–7B scaling + Base vs. Instruct)")
    lines.append("- `uk_and_layers.json` — Full Run 3 $U_k$ rank sweep & per-layer/per-head attention trajectories")
    lines.append("- `speech_multimodel_capacity.json` — Full Run 4 Spoken Digits & Synthetic-TTS capacity curves")
    lines.append("- `tts_capacity_acoustics.npz` — 35-word eSpeak NG + 700-clip human HuBERT Base acoustic bank")
    lines.append("")

    (OVERNIGHT_DIR / "REPORT.md").write_text("\n".join(lines))
    print(f"Generated REPORT.md and all 5 JSON deliverables under {OVERNIGHT_DIR}", flush=True)


if __name__ == "__main__":
    main()
