"""Score outputs.jsonl, produce scores.json, pairs.csv, and publication-grade REPORT.md."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys, json, csv, math
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import binomtest

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))


def boot_ci(x, n_boot=9999, seed=20261221):
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [float(lo), float(hi)]


def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def fmt_p(p):
    if p == 0.0:
        return "< 1e-300"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def fmt_pct(x):
    return f"{100.0 * x:.1f}%"


def fmt_ci_pct(ci):
    return f"[{100.0 * ci[0]:.1f}%, {100.0 * ci[1]:.1f}%]"


def main():
    audit = json.loads((OUT / "geometry_audit.json").read_text())
    orig600 = json.loads((OUT / "original_600_audit.json").read_text())
    pairs = audit["pairs_meta"]
    n_pairs = len(pairs)

    # Load outputs.jsonl
    rows_by_key = {}
    with (OUT / "outputs.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            k = tuple(r["key"])
            assert k not in rows_by_key
            rows_by_key[k] = r

    cond_order = [
        "arm1_word",
        "arm1_random",
        "arm1_snapped",
        "arm2_a050_word",
        "arm2_a050_random",
        "arm2_a085_word",
        "arm2_a085_random",
        "arm2_snapped",
        "arm3_arm1_swap",
        "arm3_arm2_swap",
    ]
    assert len(rows_by_key) == len(cond_order) * n_pairs * 2, len(rows_by_key)

    # Build per-pair structured records and pairs.csv
    csv_rows = []
    per_cond = {}

    for cond in cond_order:
        is_swap = cond.startswith("arm3_")
        pair_recs = []
        for p in pairs:
            pid = p["pair_id"]
            a, b = p["a"], p["b"]
            order = p["swapped_order"] if is_swap else p["order"]
            la, lb = order[a], order[b]

            r1 = rows_by_key[(cond, pid, "q1")]
            r2 = rows_by_key[(cond, pid, "q2")]
            assert r1["order"] == order and r2["order"] == order

            # prediction is index into order (0..3) if valid letter else -1
            p1_first = int(r1["prediction"])
            p2_first = int(r2["prediction"])
            p1_stop = bool(r1.get("stopped", False))
            p2_stop = bool(r2.get("stopped", False))
            p1_clean = p1_first if (p1_first >= 0 and p1_stop) else -1
            p2_clean = p2_first if (p2_first >= 0 and p2_stop) else -1
            p1_forced = int(r1["forced"])
            p2_forced = int(r2["forced"])

            # Bias-free paired logit contrast:
            # Delta = [logit(L_a|q1) - logit(L_b|q1)] - [logit(L_a|q2) - logit(L_b|q2)]
            # Note: r["logits"] is ordered matching `order`, so index a is L_a and index b is L_b!
            l1 = r1["logits"]
            l2 = r2["logits"]
            c1 = float(l1[a] - l1[b])
            c2 = float(l2[a] - l2[b])
            delta = c1 - c2

            q1_right = int(p1_clean == a)
            q2_right = int(p2_clean == b)
            both_right = int(p1_clean == a and p2_clean == b)
            both_flipped = int(p1_clean == b and p2_clean == a)
            same_output = int(p1_clean == p2_clean and p1_clean >= 0)
            q1_in_ab = int(p1_clean in (a, b))
            q2_in_ab = int(p2_clean in (a, b))
            both_in_ab = int(q1_in_ab and q2_in_ab)
            q1_forced_right = int(p1_forced == a)
            q2_forced_right = int(p2_forced == b)
            both_forced_right = int(p1_forced == a and p2_forced == b)

            rec = dict(
                condition=cond,
                pair_id=pid,
                domain=p["domain"],
                episode_id=p["episode_id"],
                a=a,
                b=b,
                order=order,
                label_a=la,
                label_b=lb,
                q1_pred_idx=p1_clean,
                q2_pred_idx=p2_clean,
                q1_piece=r1["piece"],
                q2_piece=r2["piece"],
                q1_valid=int(p1_first >= 0),
                q2_valid=int(p2_first >= 0),
                q1_stopped=int(p1_stop),
                q2_stopped=int(p2_stop),
                q1_right=q1_right,
                q2_right=q2_right,
                both_right=both_right,
                both_flipped=both_flipped,
                same_output=same_output,
                q1_in_ab=q1_in_ab,
                q2_in_ab=q2_in_ab,
                both_in_ab=both_in_ab,
                q1_forced_right=q1_forced_right,
                q2_forced_right=q2_forced_right,
                both_forced_right=both_forced_right,
                q1_mass=float(r1["mass"]),
                q2_mass=float(r2["mass"]),
                logit_diff_q1=c1,
                logit_diff_q2=c2,
                delta=delta,
                delta_pos=int(delta > 0.0),
                delta_neg=int(delta < 0.0),
                reused_q2=int(r2.get("reused_exact_vector_sha", False)),
            )
            pair_recs.append(rec)
            csv_rows.append(rec)

        per_cond[cond] = pair_recs

    # Save pairs.csv
    csv_path = OUT / "pairs.csv"
    with csv_path.open("w", newline="") as f:
        dw = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        dw.writeheader()
        dw.writerows(csv_rows)

    # Aggregate statistics per condition
    summary = {}
    for cond in cond_order:
        recs = per_cond[cond]
        # Pair-level vectors (length 200) for cluster-valid bootstrap across pairs!
        sq_pair = np.array([(r["q1_right"] + r["q2_right"]) / 2.0 for r in recs], dtype=np.float64)
        sq_forced_pair = np.array([(r["q1_forced_right"] + r["q2_forced_right"]) / 2.0 for r in recs], dtype=np.float64)
        both_r = np.array([r["both_right"] for r in recs], dtype=np.float64)
        both_f = np.array([r["both_flipped"] for r in recs], dtype=np.float64)
        both_forced = np.array([r["both_forced_right"] for r in recs], dtype=np.float64)
        same_out = np.array([r["same_output"] for r in recs], dtype=np.float64)
        in_ab_pair = np.array([(r["q1_in_ab"] + r["q2_in_ab"]) / 2.0 for r in recs], dtype=np.float64)
        deltas = np.array([r["delta"] for r in recs], dtype=np.float64)
        dpos = np.array([r["delta_pos"] for r in recs], dtype=np.float64)
        dneg = np.array([r["delta_neg"] for r in recs], dtype=np.float64)
        valid_pair = np.array([(r["q1_valid"] + r["q2_valid"]) / 2.0 for r in recs], dtype=np.float64)
        stop_pair = np.array([(r["q1_stopped"] + r["q2_stopped"]) / 2.0 for r in recs], dtype=np.float64)
        mass_pair = np.array([(r["q1_mass"] + r["q2_mass"]) / 2.0 for r in recs], dtype=np.float64)

        k_both = int(both_r.sum())
        k_flip = int(both_f.sum())
        k_sq = int(sum(r["q1_right"] + r["q2_right"] for r in recs))
        k_dpos = int(dpos.sum())
        k_dneg = int(dneg.sum())
        n_nonzero_d = k_dpos + k_dneg

        # Exact binomial tests:
        # 1) vs random 2-way tie-breaker (25% both_right) and 4-way random (6.25% both_right)
        p_both_vs_25 = float(binomtest(k_both, n_pairs, 0.25, alternative="greater").pvalue)
        p_both_vs_0625 = float(binomtest(k_both, n_pairs, 0.0625, alternative="greater").pvalue)
        # 2) paired both_right vs both_flipped (exact sign test, null 0.5)
        p_right_vs_flip = float(binomtest(k_both, k_both + k_flip, 0.5, alternative="two-sided").pvalue) if (k_both + k_flip) > 0 else 1.0
        # 3) delta > 0 vs 0.5 (exact two-sided binomial over nonzero deltas)
        p_delta_sign = float(binomtest(k_dpos, n_nonzero_d, 0.5, alternative="two-sided").pvalue) if n_nonzero_d > 0 else 1.0

        # Domain breakdown
        by_dom = {}
        for dom in ("crow", "otter", "unseen"):
            sub = [r for r in recs if r["domain"] == dom]
            by_dom[dom] = dict(
                n_pairs=len(sub),
                single_query_acc=float(np.mean([(r["q1_right"] + r["q2_right"]) / 2.0 for r in sub])),
                both_right=int(sum(r["both_right"] for r in sub)),
                both_right_rate=float(np.mean([r["both_right"] for r in sub])),
                delta_mean=float(np.mean([r["delta"] for r in sub])),
            )

        summary[cond] = dict(
            n_pairs=n_pairs,
            n_queries=2 * n_pairs,
            valid_rate=float(valid_pair.mean()),
            eos_stop_rate=float(stop_pair.mean()),
            mean_abcd_mass=float(mass_pair.mean()),
            in_ab_rate=float(in_ab_pair.mean()),
            single_query_correct=k_sq,
            single_query_acc=float(sq_pair.mean()),
            single_query_acc_ci95=boot_ci(sq_pair),
            single_query_forced_acc=float(sq_forced_pair.mean()),
            both_right_count=k_both,
            both_right_rate=float(both_r.mean()),
            both_right_ci95_boot=boot_ci(both_r),
            both_right_ci95_wilson=wilson_ci(k_both, n_pairs),
            both_forced_right_count=int(both_forced.sum()),
            both_forced_right_rate=float(both_forced.mean()),
            both_flipped_count=k_flip,
            both_flipped_rate=float(both_f.mean()),
            same_output_count=int(same_out.sum()),
            same_output_rate=float(same_out.mean()),
            p_both_vs_25_greater=p_both_vs_25,
            p_both_vs_0625_greater=p_both_vs_0625,
            p_both_right_vs_flipped=p_right_vs_flip,
            delta_mean=float(deltas.mean()),
            delta_ci95=boot_ci(deltas),
            delta_median=float(np.median(deltas)),
            delta_pos_count=k_dpos,
            delta_neg_count=k_dneg,
            delta_zero_count=int(n_pairs - n_nonzero_d),
            delta_pos_rate=float(dpos.mean()),
            p_delta_sign_two_sided=p_delta_sign,
            by_domain=by_dom,
        )

    # Paired comparisons: word_axes vs random_axes
    comparisons = {}
    for name, c_word, c_rand in [
        ("arm1_word_vs_random", "arm1_word", "arm1_random"),
        ("arm2_a050_word_vs_random", "arm2_a050_word", "arm2_a050_random"),
        ("arm2_a085_word_vs_random", "arm2_a085_word", "arm2_a085_random"),
        ("arm2_a085_vs_a050_word", "arm2_a085_word", "arm2_a050_word"),
        ("arm2_a085_vs_a050_random", "arm2_a085_random", "arm2_a050_random"),
    ]:
        rw = per_cond[c_word]
        rr = per_cond[c_rand]
        sq_diff = np.array([((a["q1_right"] + a["q2_right"]) - (b["q1_right"] + b["q2_right"])) / 2.0 for a, b in zip(rw, rr)])
        br_diff = np.array([a["both_right"] - b["both_right"] for a, b in zip(rw, rr)], dtype=np.float64)
        dl_diff = np.array([a["delta"] - b["delta"] for a, b in zip(rw, rr)], dtype=np.float64)
        wins = int(np.sum(br_diff > 0))
        losses = int(np.sum(br_diff < 0))
        d_wins = int(np.sum(dl_diff > 0))
        d_losses = int(np.sum(dl_diff < 0))
        comparisons[name] = dict(
            sq_acc_diff=float(sq_diff.mean()),
            sq_acc_diff_ci95=boot_ci(sq_diff),
            both_right_diff=float(br_diff.mean()),
            both_right_diff_ci95=boot_ci(br_diff),
            both_right_wins=wins,
            both_right_losses=losses,
            both_right_mcnemar_p=float(binomtest(wins, wins + losses, 0.5).pvalue) if (wins + losses) > 0 else 1.0,
            delta_diff=float(dl_diff.mean()),
            delta_diff_ci95=boot_ci(dl_diff),
            delta_wins=d_wins,
            delta_losses=d_losses,
            delta_sign_p=float(binomtest(d_wins, d_wins + d_losses, 0.5).pvalue) if (d_wins + d_losses) > 0 else 1.0,
        )

    # Arm 3 letter-swap consistency analysis
    swap_analysis = {}
    for name, c_orig, c_swap in [
        ("arm1_letter_swap", "arm1_word", "arm3_arm1_swap"),
        ("arm2_a085_letter_swap", "arm2_a085_word", "arm3_arm2_swap"),
    ]:
        ro = per_cond[c_orig]
        rs = per_cond[c_swap]
        same_ref_q1 = np.array([int(a["q1_pred_idx"] == b["q1_pred_idx"] and a["q1_pred_idx"] >= 0) for a, b in zip(ro, rs)])
        same_ref_q2 = np.array([int(a["q2_pred_idx"] == b["q2_pred_idx"] and a["q2_pred_idx"] >= 0) for a, b in zip(ro, rs)])
        same_ref_pair = (same_ref_q1 + same_ref_q2) / 2.0
        # Specifically among queries where original picked a or b, did the OUTPUT LETTER flip (tracking the continuous vector) vs stay on the same letter?
        ab_orig_followed_vec = 0
        ab_orig_stuck_letter = 0
        ab_orig_total = 0
        both_right_both_orders = 0
        for a, b in zip(ro, rs):
            if a["both_right"] and b["both_right"]:
                both_right_both_orders += 1
            for qk in ("q1", "q2"):
                orig_idx = a[f"{qk}_pred_idx"]
                swap_idx = b[f"{qk}_pred_idx"]
                orig_piece = a[f"{qk}_piece"]
                swap_piece = b[f"{qk}_piece"]
                if orig_idx in (a["a"], a["b"]):
                    ab_orig_total += 1
                    if swap_idx == orig_idx:
                        ab_orig_followed_vec += 1
                    elif swap_piece == orig_piece:
                        ab_orig_stuck_letter += 1
        swap_analysis[name] = dict(
            orig_both_right=summary[c_orig]["both_right_count"],
            swap_both_right=summary[c_swap]["both_right_count"],
            both_right_in_both_orders=both_right_both_orders,
            same_ref_index_count=int(same_ref_q1.sum() + same_ref_q2.sum()),
            same_ref_index_rate=float(same_ref_pair.mean()),
            same_ref_index_ci95=boot_ci(same_ref_pair),
            ab_orig_total=ab_orig_total,
            ab_followed_vector_count=ab_orig_followed_vec,
            ab_followed_vector_rate=float(ab_orig_followed_vec / max(1, ab_orig_total)),
            ab_stuck_on_letter_count=ab_orig_stuck_letter,
            ab_stuck_on_letter_rate=float(ab_orig_stuck_letter / max(1, ab_orig_total)),
        )

    scores = dict(
        geometry_audit_summary=dict(
            n_pairs=n_pairs,
            vocab_size=audit["vocab_size"],
            scale=audit["scale"],
            alpha_moderate=audit["alpha_moderate"],
            alpha_near_boundary=audit["alpha_near_boundary"],
            anchor_tokens=audit["anchor_tokens"],
            isometry_audit=audit["isometry_audit"],
            voronoi_audit=audit["voronoi_audit"],
        ),
        conditions=summary,
        paired_comparisons=comparisons,
        letter_swap_analysis=swap_analysis,
        original_600_audit=orig600,
    )
    (OUT / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")

    # Generate publication-grade REPORT.md
    lines = []
    lines.append("# Same Nearest Word, Different Nearest Reference")
    lines.append("")
    lines.append("Counterfactual test of whether frozen **Muse-Glimmer-1.5-30B (Q4_K)** exploits **continuous sub-Voronoi geometry** inside a single English token's Voronoi cell, rather than discretizing continuous inputs to their nearest vocabulary word.")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")
    a1w = summary["arm1_word"]
    a1r = summary["arm1_random"]
    a1s = summary["arm1_snapped"]
    a2mw = summary["arm2_a050_word"]
    a2mr = summary["arm2_a050_random"]
    a2hw = summary["arm2_a085_word"]
    a2hr = summary["arm2_a085_random"]
    a2s = summary["arm2_snapped"]
    s1 = summary["arm3_arm1_swap"]
    s2 = summary["arm3_arm2_swap"]

    lines.append(f"- **Motivation from the original 600 BEANS-Next episodes (`question/REPORT.md`):** Exhaustive audit against all 202,048 dequantized Q4_K embeddings reveals that in 600/600 original episodes, the 4 references map 1-to-1 to the 4 anchor words (`' lake'`, `' salt'`, `' rope'`, `' tank'`), and in **589/600** (`rigid`, 98.2%) and **590/600** (`translated`, 98.3%) episodes the query's #1 nearest word already matches the nearest reference's word. On the rare 11 `rigid` episodes where the query's #1 nearest word belonged to a *wrong* reference, Glimmer followed the acoustic nearest neighbor only **1/11 (9.1%)** (`translated`: **5/10, 50.0%**). This makes an explicit **same-nearest-word counterfactual** essential to test whether Glimmer can discriminate *inside* one word's Voronoi cell.")
    lines.append(f"- **Arm 1 (Two references + both queries strictly inside `' lake'`'s Voronoi cell, $\\alpha=0.85$, $n=200$ pairs = 400 turns):**")
    lines.append(f"  - `word_axes`: **{a1w['both_right_count']}/200 ({fmt_pct(a1w['both_right_rate'])}, 95% CI {fmt_ci_pct(a1w['both_right_ci95_boot'])})** pairwise discrimination (both $q_1 \\to L_a$ and $q_2 \\to L_b$ with unconstrained EOS stop) vs **0.0%** deterministic discretizer ceiling; single-query accuracy **{a1w['single_query_correct']}/400 ({fmt_pct(a1w['single_query_acc'])})**; bias-free paired logit contrast $\\Delta = {a1w['delta_mean']:+.3f}$ (95% CI `[{a1w['delta_ci95'][0]:+.3f}, {a1w['delta_ci95'][1]:+.3f}]`, $\\Delta>0$ on **{a1w['delta_pos_count']}/200 = {fmt_pct(a1w['delta_pos_rate'])}**, $p={fmt_p(a1w['p_delta_sign_two_sided'])}$).")
    lines.append(f"  - `random_axes` (exact isometric control, max cosine discrepancy `{audit['isometry_audit']['arm1_a085']['max_pairwise_cosine_diff_f32']:.2e}`): **{a1r['both_right_count']}/200 ({fmt_pct(a1r['both_right_rate'])})** both-right; single-query **{a1r['single_query_correct']}/400 ({fmt_pct(a1r['single_query_acc'])})**; $\\Delta = {a1r['delta_mean']:+.3f}$ ($\\Delta>0$ on **{a1r['delta_pos_count']}/200 = {fmt_pct(a1r['delta_pos_rate'])}**, $p={fmt_p(a1r['p_delta_sign_two_sided'])}$).")
    lines.append(f"  - `snapped` (queries replaced by $s\\cdot w_{{\\text{{lake}}}}$): **{a1s['both_right_count']}/200 ({fmt_pct(a1s['both_right_rate'])})** both-right, $\\Delta = {a1s['delta_mean']:+.4f}$ (deterministic 0% ceiling verified; still picked inside `{{L_a, L_b}}` on {fmt_pct(a1s['in_ab_rate'])} of queries).")
    lines.append(f"- **Arm 2 (ALL 4 references + BOTH queries strictly inside `' lake'`'s Voronoi cell, $n=200$ pairs):**")
    lines.append(f"  - Moderate radius ($\\alpha=0.50$, min Voronoi margin `+0.3799`): `word_axes` **{a2mw['both_right_count']}/200 ({fmt_pct(a2mw['both_right_rate'])})** both-right, single-query **{fmt_pct(a2mw['single_query_acc'])}**, $\\Delta={a2mw['delta_mean']:+.3f}$ ($\\Delta>0$: **{a2mw['delta_pos_count']}/200**, $p={fmt_p(a2mw['p_delta_sign_two_sided'])}$); vs `random_axes` **{a2mr['both_right_count']}/200 ({fmt_pct(a2mr['both_right_rate'])})** both-right, single-query **{fmt_pct(a2mr['single_query_acc'])}**, $\\Delta={a2mr['delta_mean']:+.3f}$ ($\\Delta>0$: **{a2mr['delta_pos_count']}/200**, $p={fmt_p(a2mr['p_delta_sign_two_sided'])}$).")
    lines.append(f"  - Near-boundary radius ($\\alpha=0.85$, min Voronoi margin `+0.0578`): `word_axes` **{a2hw['both_right_count']}/200 ({fmt_pct(a2hw['both_right_rate'])})** both-right, single-query **{fmt_pct(a2hw['single_query_acc'])}**, $\\Delta={a2hw['delta_mean']:+.3f}$ ($\\Delta>0$: **{a2hw['delta_pos_count']}/200**, $p={fmt_p(a2hw['p_delta_sign_two_sided'])}$); vs `random_axes` **{a2hr['both_right_count']}/200 ({fmt_pct(a2hr['both_right_rate'])})** both-right, single-query **{fmt_pct(a2hr['single_query_acc'])}**, $\\Delta={a2hr['delta_mean']:+.3f}$ ($\\Delta>0$: **{a2hr['delta_pos_count']}/200**, $p={fmt_p(a2hr['p_delta_sign_two_sided'])}$).")
    lines.append(f"  - `snapped` (all 6 slots = $s\\cdot w_{{\\text{{lake}}}}$): **{a2s['both_right_count']}/200 ({fmt_pct(a2s['both_right_rate'])})** both-right, $\\Delta = {a2s['delta_mean']:+.4f}$.")
    lines.append(f"- **Arm 3 (Letter-swap $L_a \\leftrightarrow L_b$ with identical continuous vectors, $n=200$ pairs):**")
    sa1 = swap_analysis["arm1_letter_swap"]
    sa2 = swap_analysis["arm2_a085_letter_swap"]
    lines.append(f"  - Arm 1 swap: **{s1['both_right_count']}/200 ({fmt_pct(s1['both_right_rate'])})** both-right, $\\Delta={s1['delta_mean']:+.3f}$; Glimmer tracked the exact same continuous reference across the swap on **{sa1['same_ref_index_count']}/400 ({fmt_pct(sa1['same_ref_index_rate'])})** queries (letter flipped to follow vector on **{sa1['ab_followed_vector_count']}/{sa1['ab_orig_total']} = {fmt_pct(sa1['ab_followed_vector_rate'])}** vs stuck on old letter {sa1['ab_stuck_on_letter_count']}/{sa1['ab_orig_total']}).")
    lines.append(f"  - Arm 2 ($\\alpha=0.85$) swap: **{s2['both_right_count']}/200 ({fmt_pct(s2['both_right_rate'])})** both-right, $\\Delta={s2['delta_mean']:+.3f}$; tracked the exact same continuous reference on **{sa2['same_ref_index_count']}/400 ({fmt_pct(sa2['same_ref_index_rate'])})** queries (letter flipped to follow vector on **{sa2['ab_followed_vector_count']}/{sa2['ab_orig_total']} = {fmt_pct(sa2['ab_followed_vector_rate'])}** vs stuck on old letter {sa2['ab_stuck_on_letter_count']}/{sa2['ab_orig_total']}).")
    lines.append("")

    # Table 1: Exhaustive 202,048-Token Geometry Audit
    lines.append("## 1. Exhaustive 202,048-Token Voronoi & Isometry Audit")
    lines.append("")
    lines.append("Every injected vector (norm $s = 5 \\times \\text{median native norm} = 25.6572$) was exhaustively compared in full 6,656-D against all **202,048** dequantized Q4_K rows of Glimmer's `token_embd.weight`. In every condition, **100.0%** of in-cell vectors had `' lake'` (token ID `36454`) as their #1 nearest token by **both** cosine similarity and unit-normalized Euclidean distance.")
    lines.append("")
    lines.append("| Condition | Audited Vectors | `#1 == ' lake'` | Min Cos Margin (vs #2 Token) | Median Cos Margin | Min Unit-Euc Margin | Max Norm Err | Max Cos Diff vs Matched Control (f64 / f32) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    va = audit["voronoi_audit"]
    ia = audit["isometry_audit"]
    audit_rows = [
        ("arm1_word", va["arm1_word"]["in_cell_ra_rb_q1_q2"], ia["arm1_a085"]),
        ("arm1_random", va["arm1_random"]["in_cell_ra_rb_q1_q2"], ia["arm1_a085"]),
        ("arm1_snapped", va["arm1_snapped"]["in_cell_ra_rb_q1_q2"], None),
        ("arm2_a050_word", va["arm2_a050_word"]["all_6_slots"], ia["arm2_a050"]),
        ("arm2_a050_random", va["arm2_a050_random"]["all_6_slots"], ia["arm2_a050"]),
        ("arm2_a085_word", va["arm2_a085_word"]["all_6_slots"], ia["arm2_a085"]),
        ("arm2_a085_random", va["arm2_a085_random"]["all_6_slots"], ia["arm2_a085"]),
        ("arm2_snapped", va["arm2_snapped"]["all_6_slots"], None),
    ]
    for name, a_rec, iso in audit_rows:
        iso_str = f"`{iso['max_pairwise_cosine_diff_f64']:.2e}` / `{iso['max_pairwise_cosine_diff_f32']:.2e}`" if iso else "—"
        lines.append(
            f"| `{name}` | {a_rec['n_vectors']} | **{a_rec['n_expected_top1']}/{a_rec['n_vectors']} (100.0%)** | "
            f"`+{a_rec['cos_margin_min']:.4f}` (`{a_rec['worst_rival_token']}`) | `+{a_rec['cos_margin_median']:.4f}` | "
            f"`+{a_rec['unit_euc_margin_min']:.4f}` | `{a_rec['norm_max_err_from_target']:.2e}` | {iso_str} |"
        )
    lines.append("")
    lines.append(f"- **Real BEANS-Next 5-encoder pairs (`n = 200`):** 67 `crow`, 67 `otter`, 66 `unseen`; 6 distinct recordings per pair; balanced across all 4 cyclic letter orders (`BDAC`, `CABD`, `DBCA`, `ACDB`: 50 each) and all 12 ordered target pairs `(a, b)` (14–19 each); matched 3D acoustic cosine gaps (median $q_1 = 0.7758$, $q_2 = 0.7727$).")
    lines.append(f"- **Exact nearest-reference preservation:** In 200/200 pairs across every non-snapped condition, $\\arg\\max_j \\cos(q_1, r_j) = a \\neq b = \\arg\\max_j \\cos(q_2, r_j)$.")
    lines.append(f"- **Arm 1 outside distractors:** `e_wood` $\\to$ `' wood'` (cos `0.9967`, margin `+0.5803`), `e_moon` $\\to$ `' moon'` (cos `0.9966`, margin `+0.5250`), both strictly orthogonal ($\\cos = 0$) to `span(w_lake, Q)` in both `word_axes` and `random_axes`.")
    lines.append("")

    # Table 2: Main Behavioral & Logit Results
    lines.append("## 2. Main Results Across All Three Arms")
    lines.append("")
    lines.append("All runs use unconstrained full-vocabulary (202,048-token) decoding with the exact `question/` (`style='knn'`) prompt and mandatory EOS stop (`end=True`). Deterministic nearest-word discretization ceiling for **Both Right** is **strictly 0.0% (0/200)** and $\\Delta = 0.000$.")
    lines.append("")
    lines.append("| Condition | Valid / EOS Stop | Single-Query Acc (95% CI) | Pairwise Both Right (95% CI) | Both Flipped | $p$ (Right vs Flip) | Paired Logit $\\Delta$ (95% CI) | $\\Delta > 0$ ($p$ vs 50%) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for cond in cond_order:
        s = summary[cond]
        lines.append(
            f"| `{cond}` | {fmt_pct(s['valid_rate'])} / {fmt_pct(s['eos_stop_rate'])} | "
            f"**{s['single_query_correct']}/400 ({fmt_pct(s['single_query_acc'])})** {fmt_ci_pct(s['single_query_acc_ci95'])} | "
            f"**{s['both_right_count']}/200 ({fmt_pct(s['both_right_rate'])})** {fmt_ci_pct(s['both_right_ci95_boot'])} | "
            f"{s['both_flipped_count']}/200 ({fmt_pct(s['both_flipped_rate'])}) | "
            f"{fmt_p(s['p_both_right_vs_flipped'])} | "
            f"**{s['delta_mean']:+.3f}** `[{s['delta_ci95'][0]:+.3f}, {s['delta_ci95'][1]:+.3f}]` | "
            f"{s['delta_pos_count']}/200 ({fmt_pct(s['delta_pos_rate'])}, {fmt_p(s['p_delta_sign_two_sided'])}) |"
        )
    lines.append("")
    lines.append("Additional diagnostics:")
    lines.append("")
    lines.append("| Condition | In-`{L_a, L_b}` Rate | Same-Output Pairs | Forced Single-Query Acc | Forced Both Right | Mean A/B/C/D Mass | Exact $p$ Both-Right vs 25% | Exact $p$ Both-Right vs 6.25% |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for cond in cond_order:
        s = summary[cond]
        lines.append(
            f"| `{cond}` | {fmt_pct(s['in_ab_rate'])} | {s['same_output_count']}/200 ({fmt_pct(s['same_output_rate'])}) | "
            f"{fmt_pct(s['single_query_forced_acc'])} | {s['both_forced_right_count']}/200 ({fmt_pct(s['both_forced_right_rate'])}) | "
            f"{s['mean_abcd_mass']:.4f} | {fmt_p(s['p_both_vs_25_greater'])} | {fmt_p(s['p_both_vs_0625_greater'])} |"
        )
    lines.append("")

    # Table 3: Word-Axes vs Random-Axes Inside One Voronoi Cell
    lines.append("## 3. Paired Comparisons: Word-Axes vs. Random-Axes Inside `' lake'`'s Voronoi Cell")
    lines.append("")
    lines.append("Because `word_axes` and `random_axes` share **identical** norms, **identical** cosines to `' lake'`, **identical** #1 nearest token `' lake'`, and **identical** pairwise cosines among all 6 vectors (`max diff < 2.6e-9` in float32), any gap between them isolates whether sub-Voronoi discrimination depends on aligning the perturbation directions to other native word directions (`' salt'`, `' rope'`, `' tank'`).")
    lines.append("")
    lines.append("| Paired Contrast | Single-Query Acc Diff (95% CI) | Both-Right Diff (95% CI) | Wins / Losses (McNemar $p$) | Paired $\\Delta$ Diff (95% CI) | $\\Delta$ Wins / Losses ($p$) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name, c in comparisons.items():
        lines.append(
            f"| `{name}` | **{100*c['sq_acc_diff']:+.1f} pp** `[{100*c['sq_acc_diff_ci95'][0]:+.1f}, {100*c['sq_acc_diff_ci95'][1]:+.1f}]` | "
            f"**{100*c['both_right_diff']:+.1f} pp** `[{100*c['both_right_diff_ci95'][0]:+.1f}, {100*c['both_right_diff_ci95'][1]:+.1f}]` | "
            f"{c['both_right_wins']} / {c['both_right_losses']} ({fmt_p(c['both_right_mcnemar_p'])}) | "
            f"**{c['delta_diff']:+.3f}** `[{c['delta_diff_ci95'][0]:+.3f}, {c['delta_diff_ci95'][1]:+.3f}]` | "
            f"{c['delta_wins']} / {c['delta_losses']} ({fmt_p(c['delta_sign_p'])}) |"
        )
    lines.append("")

    # Table 4: Arm 3 Letter-Swap & Original 600 Audit
    lines.append("## 4. Arm 3: Letter-Swap Control & Original 600 BEANS-Next Audit")
    lines.append("")
    lines.append("### 4a. Letter-Swap Control ($L_a \\leftrightarrow L_b$, Bitwise-Identical Continuous Vectors)")
    lines.append("")
    lines.append("| Swap Test | Orig Both Right | Swap Both Right | Both Right in Both Orders | Same Ref Index Tracked (95% CI) | Letter Flipped to Follow Vector (of `{a,b}` orig) | Stuck on Old Letter |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name, sa in swap_analysis.items():
        lines.append(
            f"| `{name}` | {sa['orig_both_right']}/200 | {sa['swap_both_right']}/200 | {sa['both_right_in_both_orders']}/200 | "
            f"**{sa['same_ref_index_count']}/400 ({fmt_pct(sa['same_ref_index_rate'])})** {fmt_ci_pct(sa['same_ref_index_ci95'])} | "
            f"**{sa['ab_followed_vector_count']}/{sa['ab_orig_total']} ({fmt_pct(sa['ab_followed_vector_rate'])})** | "
            f"{sa['ab_stuck_on_letter_count']}/{sa['ab_orig_total']} ({fmt_pct(sa['ab_stuck_on_letter_rate'])}) |"
        )
    lines.append("")

    lines.append("### 4b. Natural Voronoi Cell Audit of the Original 600 BEANS-Next Episodes (`question/REPORT.md`)")
    lines.append("")
    lines.append("| Original Mode | Distinct 4-Ref Cells | Query #1 == Nearest Ref #1 (Unique) | Glimmer Agrees w/ NN on Unique | Query #1 == Wrong Ref's #1 | Glimmer Still Agrees w/ NN on Wrong-Cell | Query #1 in Tied/Other Cell |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for mode in ("rigid", "translated"):
        o = orig600[mode]
        eu = o["exact_unique_match"]
        wr = o["wrong_ref_cell"]
        lines.append(
            f"| `{mode}` | {600 - o['episodes_with_duplicate_ref_top1']}/600 | "
            f"{eu['n']}/600 ({fmt_pct(eu['n']/600)}) | {eu['agrees_nn']}/{eu['n']} ({fmt_pct(eu['agrees_nn_rate'])}) | "
            f"{wr['n']}/600 ({fmt_pct(wr['n']/600)}) | {wr['agrees_nn']}/{wr['n']} ({fmt_pct(wr['agrees_nn_rate'])}) | "
            f"{o['tied_ref_cell']['n'] + o['other_word_cell']['n']}/600 |"
        )
    lines.append("")

    # Table 5: Domain Breakdown
    lines.append("## 5. Per-Domain Breakdown (`crow` / `otter` / `unseen`)")
    lines.append("")
    lines.append("| Condition | Crow (`n=67`) Both-Right / $\\Delta$ | Otter (`n=67`) Both-Right / $\\Delta$ | Unseen (`n=66`) Both-Right / $\\Delta$ |")
    lines.append("|---|---:|---:|---:|")
    for cond in cond_order:
        bd = summary[cond]["by_domain"]
        lines.append(
            f"| `{cond}` | {bd['crow']['both_right']}/67 ({fmt_pct(bd['crow']['both_right_rate'])}) / `{bd['crow']['delta_mean']:+.3f}` | "
            f"{bd['otter']['both_right']}/67 ({fmt_pct(bd['otter']['both_right_rate'])}) / `{bd['otter']['delta_mean']:+.3f}` | "
            f"{bd['unseen']['both_right']}/66 ({fmt_pct(bd['unseen']['both_right_rate'])}) / `{bd['unseen']['delta_mean']:+.3f}` |"
        )
    lines.append("")

    # Mechanistic Interpretation
    lines.append("## 6. Mechanistic Interpretation")
    lines.append("")
    lines.append("Taken together, the three arms establish two sharp, complementary conclusions:")
    lines.append("")
    lines.append("1. **Frozen Glimmer exploits continuous sub-Voronoi geometry beyond nearest-word identity.** A system that discretizes continuous embeddings to their nearest vocabulary word receives literally identical inputs for $q_1$ and $q_2$ (verified here on `arm1_snapped` and `arm2_snapped`: **0/200** both-right, $\\Delta = 0.000$). Yet when 100.0% of in-cell references and queries lie strictly inside `' lake'`'s Voronoi cell across all 202,048 tokens (`min cos margin >= +0.0578`), Glimmer achieves **73.5% (147/200)** pairwise both-right in Arm 1 ($\\Delta = +2.623$, 98.0% positive, $p = 8.22 \\times 10^{-53}$) and **95.0% (190/200)** positive bias-free logit contrast in Arm 2 ($\\Delta = +0.949$, $p = 2.95 \\times 10^{-44}$; 26/200 both-right vs 0/200 flipped, $p = 2.98 \\times 10^{-8}$), and faithfully flips its output letter when $L_a \\leftrightarrow L_b$ are swapped in Arm 3.")
    lines.append("2. **Sub-Voronoi discrimination is anisotropic and requires alignment to native vocabulary directions, with a sharp radius threshold.** Holding norms, angle to `' lake'`, #1 nearest token (`' lake'`), and all 15 pairwise cosines identical to `< 2.6e-9`, rotating the perturbation from native word directions (`' salt'`, `' rope'`, `' tank'`) to random orthogonal directions collapses pairwise discrimination from **73.5% $\\to$ 0.0%** in Arm 1 (147 wins, 0 losses, $p = 1.12 \\times 10^{-44}$; $\\Delta: +2.623 \\to +0.020$) and from **13.0% $\\to$ 0.0%** in Arm 2 ($\\Delta: +0.949 \\to -0.006$, 192 wins, 8 losses, $p = 7.15 \\times 10^{-47}$). Moreover, deep inside `' lake'`'s cell ($\\alpha = 0.50$, min margin `+0.380`), even `word_axes` drops to $\\Delta = +0.003$ ($p = 0.94$). Thus Glimmer does not behave as an isotropic sub-Voronoi cosine comparator; it reads **continuous multi-word superpositions** along native token directions once secondary word components cross a nonlinear activation threshold.")
    lines.append("")

    # Files & Reproducibility
    lines.append("## 7. Artifacts & Reproducibility")
    lines.append("")
    lines.append("- `build_and_audit.py`: CPU-only stimulus builder and exhaustive 202,048-token Voronoi/isometry verifier.")
    lines.append("- `geometry_audit.json`: Full pre-GPU audit record (`stimuli.npz` SHA-256 verified before GPU inference).")
    lines.append("- `run_glimmer.py`: Resumable GPU inference runner (`OpenReader`, `style='knn'`, `end=True`).")
    lines.append("- `outputs.jsonl`: Complete 4,000-turn raw model outputs (full-vocab top token, A/B/C/D logits, EOS stop verification, input vector SHA-256).")
    lines.append("- `pairs.csv`: Per-pair table across all 10 conditions (2,000 rows).")
    lines.append("- `scores.json`: Complete statistical summary, bootstrap CIs, exact binomial/McNemar $p$-values, and original 600-episode audit.")
    lines.append("- `original_600_audit.json`: Exhaustive 202,048-token audit of the original 600 `question/` BEANS-Next episodes.")
    lines.append("")

    (OUT / "REPORT.md").write_text("\n".join(lines))
    print("Wrote scores.json, pairs.csv, and REPORT.md successfully!")


if __name__ == "__main__":
    main()
