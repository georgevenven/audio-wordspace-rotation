"""Grade Benchmark 1 (Spoken Digits: 1A Recognition, 1B Addition, 1C Comparison)
with speaker-clustered 95% bootstrap CIs and exact byte-identity verification.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import jread, save
from metrics import boot_means, csvout, interval

HERE = ROOT / "spoken_digits"
DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
CMPS = ["First", "Second", "Equal"]


def cmp_label(a, b):
    return 0 if a > b else (1 if a < b else 2)


def load_outputs():
    rows = {}
    with (HERE / "outputs.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            k = tuple(r["key"])
            assert k not in rows
            rows[k] = r
    return rows


def cluster_stats(mat, groups, names, seed=321901):
    b = boot_means(mat, groups, n=9999, seed=seed)
    out = {}
    for i, name in enumerate(names):
        out[name] = dict(
            mean=float(mat[:, i].mean()),
            count=int(np.sum(mat[:, i])) if np.all((mat[:, i] == 0) | (mat[:, i] == 1)) else None,
            ci95=[float(x) for x in interval(b[:, i])],
        )
    return out, b


def two_way_boot_ci(mat, grp_a, grp_b, n=9999, seed=321902):
    """Two-way speaker cluster bootstrap (resample A-speakers and B-speakers independently)."""
    rng = np.random.default_rng(seed)
    ua, ixa = np.unique(grp_a, return_inverse=True)
    ub, ixb = np.unique(grp_b, return_inverse=True)
    na, nb = len(ua), len(ub)
    out = np.empty((n, mat.shape[1]), dtype=np.float64)
    for t in range(n):
        wa = np.bincount(rng.integers(na, size=na), minlength=na)
        wb = np.bincount(rng.integers(nb, size=nb), minlength=nb)
        w = wa[ixa] * wb[ixb]
        s = w.sum()
        out[t] = (w[:, None] * mat).sum(axis=0) / s if s > 0 else mat.mean(axis=0)
    return out


def grade_single(raw, single_plan, geom):
    lit_correct = sum(
        int(raw[("single", "literal", str(d))]["unconstrained"] == d and raw[("single", "literal", str(d))].get("stopped", False))
        for d in range(10)
    )
    lit_forced = sum(int(raw[("single", "literal", str(d))]["forced"] == d) for d in range(10))
    cent_pred = raw[("single", "centroid", "c")]["forced"]

    rows = []
    for item in single_plan:
        tid = item["trial_id"]
        k = item["key"]
        d = item["digit"]
        g = geom[k]
        r_map = raw[("single", "mapped", tid)]
        r_scr = raw[("single", "scrambled", tid)]
        r_shf = raw[("single", "shifted", tid)]
        assert r_map["slot_shas"] == [g["mapped_sha"]]
        assert r_scr["slot_shas"] == [g["scrambled_sha"]]
        assert r_shf["slot_shas"] == [g["shifted_sha"]]

        map_uncon = int(r_map["unconstrained"] == d)
        map_complete = int(r_map["unconstrained"] == d and r_map.get("stopped", False))
        map_forced = int(r_map["forced"] == d)
        map_valid = int(r_map["unconstrained"] >= 0)
        map_stopped = int(bool(r_map.get("stopped", False)))

        scr_uncon = int(r_scr["unconstrained"] == d)
        scr_forced = int(r_scr["forced"] == d)
        shf_orig_uncon = int(r_shf["unconstrained"] == d)
        shf_orig_forced = int(r_shf["forced"] == d)
        shf_shift_uncon = int(r_shf["unconstrained"] == ((d + 1) % 10))
        shf_shift_forced = int(r_shf["forced"] == ((d + 1) % 10))
        plain_ok = int(g["plain_pred"] == d)
        polar_ok = int(g["polar_pred"] == d)
        agrees_polar = int(r_map["forced"] == g["polar_pred"])

        rows.append(
            dict(
                trial_id=tid,
                key=k,
                speaker=item["speaker"],
                digit=d,
                word=item["word"],
                mapped_piece=r_map["piece"],
                mapped_unconstrained=r_map["unconstrained"],
                mapped_forced=r_map["forced"],
                mapped_stopped=map_stopped,
                mapped_mass=r_map["mass"],
                plain_pred=g["plain_pred"],
                polar_pred=g["polar_pred"],
                scrambled_forced=r_scr["forced"],
                shifted_forced=r_shf["forced"],
                mapped_complete=map_complete,
                mapped_uncon_ok=map_uncon,
                mapped_forced_ok=map_forced,
                mapped_valid=map_valid,
                scrambled_uncon_ok=scr_uncon,
                scrambled_forced_ok=scr_forced,
                shifted_orig_uncon_ok=shf_orig_uncon,
                shifted_orig_forced_ok=shf_orig_forced,
                shifted_target_uncon_ok=shf_shift_uncon,
                shifted_target_forced_ok=shf_shift_forced,
                plain_ok=plain_ok,
                polar_ok=polar_ok,
                agrees_polar=agrees_polar,
            )
        )

    fields = [
        "mapped_complete",
        "mapped_uncon_ok",
        "mapped_forced_ok",
        "mapped_valid",
        "mapped_stopped",
        "mapped_mass",
        "plain_ok",
        "polar_ok",
        "agrees_polar",
        "scrambled_uncon_ok",
        "scrambled_forced_ok",
        "shifted_orig_uncon_ok",
        "shifted_orig_forced_ok",
        "shifted_target_uncon_ok",
        "shifted_target_forced_ok",
    ]
    mat = np.array([[r[f] for f in fields] for r in rows], dtype=np.float64)
    groups = [r["speaker"] for r in rows]
    stats, boot = cluster_stats(mat, groups, fields, seed=101)

    idx_f = {f: i for i, f in enumerate(fields)}
    diffs = {}
    for label, a, b in [
        ("mapped_complete_minus_scrambled_uncon", "mapped_complete", "scrambled_uncon_ok"),
        ("mapped_forced_minus_scrambled_forced", "mapped_forced_ok", "scrambled_forced_ok"),
        ("mapped_complete_minus_shifted_orig", "mapped_complete", "shifted_orig_uncon_ok"),
        ("mapped_complete_minus_plain_proto", "mapped_complete", "plain_ok"),
        ("mapped_complete_minus_polar_proto", "mapped_complete", "polar_ok"),
    ]:
        dvec = mat[:, idx_f[a]] - mat[:, idx_f[b]]
        dboot = boot[:, idx_f[a]] - boot[:, idx_f[b]]
        diffs[label] = dict(mean=float(dvec.mean()), ci95=[float(x) for x in interval(dboot)])

    per_digit = {}
    for d in range(10):
        sub = [r for r in rows if r["digit"] == d]
        per_digit[DIGITS[d]] = dict(
            n=len(sub),
            mapped_complete=float(np.mean([r["mapped_complete"] for r in sub])),
            mapped_forced=float(np.mean([r["mapped_forced_ok"] for r in sub])),
            plain_proto=float(np.mean([r["plain_ok"] for r in sub])),
            polar_proto=float(np.mean([r["polar_ok"] for r in sub])),
            shifted_target=float(np.mean([r["shifted_target_uncon_ok"] for r in sub])),
        )

    return rows, dict(
        n=len(rows),
        speakers=len(set(groups)),
        literal_complete=lit_correct,
        literal_forced=lit_forced,
        centroid_forced_digit=int(cent_pred),
        metrics=stats,
        diffs=diffs,
        per_digit=per_digit,
    )


def grade_pairs(raw, pair_plan, geom):
    # Literal 100-pair ceilings
    lit_add_uncon = sum(
        int(raw[("add", "literal", f"{a}_{b}")]["unconstrained"] == (a + b))
        for a in range(10)
        for b in range(10)
    )
    lit_add_forced = sum(
        int(raw[("add", "literal", f"{a}_{b}")]["forced"] == (a + b))
        for a in range(10)
        for b in range(10)
    )
    lit_cmp_uncon = sum(
        int(raw[("compare", "literal", f"{a}_{b}")]["unconstrained"] == cmp_label(a, b))
        for a in range(10)
        for b in range(10)
    )
    lit_cmp_forced = sum(
        int(raw[("compare", "literal", f"{a}_{b}")]["forced"] == cmp_label(a, b))
        for a in range(10)
        for b in range(10)
    )

    rows = []
    for p in pair_plan:
        pid = p["pair_id"]
        da, db = p["a_digit"], p["b_digit"]
        true_sum = da + db
        true_cmp = cmp_label(da, db)
        sh_a, sh_b = (da + 1) % 10, (db + 1) % 10
        sh_sum = sh_a + sh_b
        sh_cmp = cmp_label(sh_a, sh_b)

        ga = geom[p["a_key"]]
        gb = geom[p["b_key"]]
        pa_plain, pb_plain = ga["plain_pred"], gb["plain_pred"]
        pa_polar, pb_polar = ga["polar_pred"], gb["polar_pred"]

        add_m = raw[("add", "mapped", pid)]
        add_s = raw[("add", "scrambled_b", pid)]
        add_h = raw[("add", "shifted", pid)]
        cmp_m = raw[("compare", "mapped", pid)]
        cmp_s = raw[("compare", "scrambled_b", pid)]
        cmp_h = raw[("compare", "shifted", pid)]

        # CRITICAL BYTE-IDENTITY ASSERTIONS between 1B (add) and 1C (compare)!
        assert add_m["slot_shas"] == cmp_m["slot_shas"] == [ga["mapped_sha"], gb["mapped_sha"]]
        assert add_s["slot_shas"] == cmp_s["slot_shas"] == [ga["mapped_sha"], gb["scrambled_sha"]]
        assert add_h["slot_shas"] == cmp_h["slot_shas"] == [ga["shifted_sha"], gb["shifted_sha"]]

        add_lit = raw[("add", "literal", f"{da}_{db}")]
        cmp_lit = raw[("compare", "literal", f"{da}_{db}")]
        add_pl_lit = raw[("add", "literal", f"{pa_plain}_{pb_plain}")]
        cmp_pl_lit = raw[("compare", "literal", f"{pa_plain}_{pb_plain}")]

        rows.append(
            dict(
                pair_id=pid,
                a_speaker=p["a_speaker"],
                b_speaker=p["b_speaker"],
                a_digit=da,
                b_digit=db,
                true_sum=true_sum,
                true_cmp=CMPS[true_cmp],
                # 1B Addition
                add_mapped_piece=add_m["piece"],
                add_mapped_uncon=add_m["unconstrained"],
                add_mapped_forced=add_m["forced"],
                add_mapped_stopped=int(bool(add_m.get("stopped", False))),
                add_mapped_valid=int(add_m["unconstrained"] >= 0),
                add_mapped_complete=int(add_m["unconstrained"] == true_sum and add_m.get("stopped", False)),
                add_mapped_uncon_ok=int(add_m["unconstrained"] == true_sum),
                add_mapped_forced_ok=int(add_m["forced"] == true_sum),
                add_mapped_mae=abs(add_m["forced"] - true_sum),
                add_mapped_mass=add_m["mass"],
                add_literal_ok=int(add_lit["unconstrained"] == true_sum),
                add_plain_code_ok=int((pa_plain + pb_plain) == true_sum),
                add_polar_code_ok=int((pa_polar + pb_polar) == true_sum),
                add_plain_lit_ok=int(add_pl_lit["unconstrained"] == true_sum),
                add_scrambled_b_uncon_ok=int(add_s["unconstrained"] == true_sum),
                add_scrambled_b_forced_ok=int(add_s["forced"] == true_sum),
                add_shifted_orig_uncon_ok=int(add_h["unconstrained"] == true_sum),
                add_shifted_orig_forced_ok=int(add_h["forced"] == true_sum),
                add_shifted_target_uncon_ok=int(add_h["unconstrained"] == sh_sum),
                add_shifted_target_forced_ok=int(add_h["forced"] == sh_sum),
                add_agrees_polar_code=int(add_m["forced"] == (pa_polar + pb_polar)),
                # 1C Comparison
                cmp_mapped_piece=cmp_m["piece"],
                cmp_mapped_uncon=cmp_m["unconstrained"],
                cmp_mapped_forced=cmp_m["forced"],
                cmp_mapped_stopped=int(bool(cmp_m.get("stopped", False))),
                cmp_mapped_valid=int(cmp_m["unconstrained"] >= 0),
                cmp_mapped_complete=int(cmp_m["unconstrained"] == true_cmp and cmp_m.get("stopped", False)),
                cmp_mapped_uncon_ok=int(cmp_m["unconstrained"] == true_cmp),
                cmp_mapped_forced_ok=int(cmp_m["forced"] == true_cmp),
                cmp_mapped_mass=cmp_m["mass"],
                cmp_literal_ok=int(cmp_lit["unconstrained"] == true_cmp),
                cmp_plain_code_ok=int(cmp_label(pa_plain, pb_plain) == true_cmp),
                cmp_polar_code_ok=int(cmp_label(pa_polar, pb_polar) == true_cmp),
                cmp_plain_lit_ok=int(cmp_pl_lit["unconstrained"] == true_cmp),
                cmp_scrambled_b_uncon_ok=int(cmp_s["unconstrained"] == true_cmp),
                cmp_scrambled_b_forced_ok=int(cmp_s["forced"] == true_cmp),
                cmp_shifted_orig_uncon_ok=int(cmp_h["unconstrained"] == true_cmp),
                cmp_shifted_orig_forced_ok=int(cmp_h["forced"] == true_cmp),
                cmp_shifted_target_uncon_ok=int(cmp_h["unconstrained"] == sh_cmp),
                cmp_shifted_target_forced_ok=int(cmp_h["forced"] == sh_cmp),
                cmp_agrees_polar_code=int(cmp_m["forced"] == cmp_label(pa_polar, pb_polar)),
                # Joint 1B + 1C on byte-identical vectors
                joint_both_complete=int(
                    add_m["unconstrained"] == true_sum
                    and add_m.get("stopped", False)
                    and cmp_m["unconstrained"] == true_cmp
                    and cmp_m.get("stopped", False)
                ),
                joint_both_forced=int(add_m["forced"] == true_sum and cmp_m["forced"] == true_cmp),
                joint_plain_code=int((pa_plain + pb_plain) == true_sum and cmp_label(pa_plain, pb_plain) == true_cmp),
            )
        )

    fields = [
        "add_mapped_complete",
        "add_mapped_uncon_ok",
        "add_mapped_forced_ok",
        "add_mapped_valid",
        "add_mapped_stopped",
        "add_mapped_mae",
        "add_mapped_mass",
        "add_literal_ok",
        "add_plain_code_ok",
        "add_polar_code_ok",
        "add_plain_lit_ok",
        "add_scrambled_b_uncon_ok",
        "add_scrambled_b_forced_ok",
        "add_shifted_orig_uncon_ok",
        "add_shifted_orig_forced_ok",
        "add_shifted_target_uncon_ok",
        "add_shifted_target_forced_ok",
        "add_agrees_polar_code",
        "cmp_mapped_complete",
        "cmp_mapped_uncon_ok",
        "cmp_mapped_forced_ok",
        "cmp_mapped_valid",
        "cmp_mapped_stopped",
        "cmp_mapped_mass",
        "cmp_literal_ok",
        "cmp_plain_code_ok",
        "cmp_polar_code_ok",
        "cmp_plain_lit_ok",
        "cmp_scrambled_b_uncon_ok",
        "cmp_scrambled_b_forced_ok",
        "cmp_shifted_orig_uncon_ok",
        "cmp_shifted_orig_forced_ok",
        "cmp_shifted_target_uncon_ok",
        "cmp_shifted_target_forced_ok",
        "cmp_agrees_polar_code",
        "joint_both_complete",
        "joint_both_forced",
        "joint_plain_code",
    ]
    mat = np.array([[r[f] for f in fields] for r in rows], dtype=np.float64)
    grp_a = [r["a_speaker"] for r in rows]
    grp_b = [r["b_speaker"] for r in rows]

    # Primary: two-way speaker cluster bootstrap (resampling both A-speakers and B-speakers)
    boot_2w = two_way_boot_ci(mat, grp_a, grp_b, n=9999, seed=202)
    stats_a, boot_a = cluster_stats(mat, grp_a, fields, seed=203)
    metrics = {}
    for i, name in enumerate(fields):
        metrics[name] = dict(
            mean=float(mat[:, i].mean()),
            count=int(np.sum(mat[:, i])) if np.all((mat[:, i] == 0) | (mat[:, i] == 1)) else None,
            ci95_twoway_speaker=[float(x) for x in interval(boot_2w[:, i])],
            ci95_speaker_a=stats_a[name]["ci95"],
        )

    idx_f = {f: i for i, f in enumerate(fields)}
    diffs = {}
    for label, a, b in [
        ("add_mapped_minus_scrambled_b", "add_mapped_complete", "add_scrambled_b_uncon_ok"),
        ("add_mapped_minus_shifted_orig", "add_mapped_complete", "add_shifted_orig_uncon_ok"),
        ("add_mapped_minus_plain_code", "add_mapped_complete", "add_plain_code_ok"),
        ("add_mapped_minus_polar_code", "add_mapped_complete", "add_polar_code_ok"),
        ("cmp_mapped_minus_scrambled_b", "cmp_mapped_complete", "cmp_scrambled_b_uncon_ok"),
        ("cmp_mapped_minus_shifted_orig", "cmp_mapped_complete", "cmp_shifted_orig_uncon_ok"),
        ("cmp_mapped_minus_plain_code", "cmp_mapped_complete", "cmp_plain_code_ok"),
        ("cmp_mapped_minus_polar_code", "cmp_mapped_complete", "cmp_polar_code_ok"),
    ]:
        dvec = mat[:, idx_f[a]] - mat[:, idx_f[b]]
        dboot = boot_2w[:, idx_f[a]] - boot_2w[:, idx_f[b]]
        diffs[label] = dict(mean=float(dvec.mean()), ci95_twoway_speaker=[float(x) for x in interval(dboot)])

    per_cmp = {}
    for cls in CMPS:
        sub = [r for r in rows if r["true_cmp"] == cls]
        per_cmp[cls] = dict(
            n=len(sub),
            mapped_complete=float(np.mean([r["cmp_mapped_complete"] for r in sub])),
            mapped_forced=float(np.mean([r["cmp_mapped_forced_ok"] for r in sub])),
            literal=float(np.mean([r["cmp_literal_ok"] for r in sub])),
            plain_code=float(np.mean([r["cmp_plain_code_ok"] for r in sub])),
            scrambled_b=float(np.mean([r["cmp_scrambled_b_uncon_ok"] for r in sub])),
        )
    macro_cmp = float(np.mean([per_cmp[c]["mapped_complete"] for c in CMPS]))

    return rows, dict(
        n=len(rows),
        a_speakers=len(set(grp_a)),
        b_speakers=len(set(grp_b)),
        literal_100_add_uncon=lit_add_uncon,
        literal_100_add_forced=lit_add_forced,
        literal_100_cmp_uncon=lit_cmp_uncon,
        literal_100_cmp_forced=lit_cmp_forced,
        macro_cmp_complete=macro_cmp,
        per_cmp_class=per_cmp,
        metrics=metrics,
        diffs=diffs,
    )


def main():
    raw = load_outputs()
    single_plan = jread(HERE / "single_plan.json")
    pair_plan = jread(HERE / "pair_plan.json")
    geom = jread(HERE / "geometry.json")

    single_rows, single_summary = grade_single(raw, single_plan, geom)
    pair_rows, pair_summary = grade_pairs(raw, pair_plan, geom)

    scores = dict(single=single_summary, pairs=pair_summary)
    save(HERE / "scores.json", scores)
    csvout(HERE / "single_scored.csv", single_rows)
    csvout(HERE / "pairs_scored.csv", pair_rows)

    sm = single_summary["metrics"]
    pm = pair_summary["metrics"]
    print("=== BENCHMARK 1: SPOKEN DIGITS SUMMARY ===")
    print(
        f"1A Single (n=500, {single_summary['speakers']} spks): "
        f"mapped_complete={100*sm['mapped_complete']['mean']:.2f}% (CI {100*sm['mapped_complete']['ci95'][0]:.1f}-{100*sm['mapped_complete']['ci95'][1]:.1f}%) | "
        f"plain_proto={100*sm['plain_ok']['mean']:.2f}% | polar={100*sm['polar_ok']['mean']:.2f}% | "
        f"scrambled={100*sm['scrambled_uncon_ok']['mean']:.2f}% | shifted_orig={100*sm['shifted_orig_uncon_ok']['mean']:.2f}% | "
        f"shifted_target={100*sm['shifted_target_uncon_ok']['mean']:.2f}% | literal={single_summary['literal_complete']}/10"
    )
    print(
        f"1B Add (n=400, {pair_summary['a_speakers']}+{pair_summary['b_speakers']} spks): "
        f"mapped_complete={100*pm['add_mapped_complete']['mean']:.2f}% (CI {100*pm['add_mapped_complete']['ci95_twoway_speaker'][0]:.1f}-{100*pm['add_mapped_complete']['ci95_twoway_speaker'][1]:.1f}%) | "
        f"plain_code={100*pm['add_plain_code_ok']['mean']:.2f}% | polar_code={100*pm['add_polar_code_ok']['mean']:.2f}% | "
        f"literal={100*pm['add_literal_ok']['mean']:.2f}% | scrambled_b={100*pm['add_scrambled_b_uncon_ok']['mean']:.2f}% | "
        f"shifted_orig={100*pm['add_shifted_orig_uncon_ok']['mean']:.2f}% | shifted_target={100*pm['add_shifted_target_uncon_ok']['mean']:.2f}% | "
        f"MAE={pm['add_mapped_mae']['mean']:.2f}"
    )
    print(
        f"1C Compare (n=400, byte-identical slots): "
        f"mapped_complete={100*pm['cmp_mapped_complete']['mean']:.2f}% (CI {100*pm['cmp_mapped_complete']['ci95_twoway_speaker'][0]:.1f}-{100*pm['cmp_mapped_complete']['ci95_twoway_speaker'][1]:.1f}%) | "
        f"macro={100*pair_summary['macro_cmp_complete']:.2f}% | plain_code={100*pm['cmp_plain_code_ok']['mean']:.2f}% | "
        f"literal={100*pm['cmp_literal_ok']['mean']:.2f}% | scrambled_b={100*pm['cmp_scrambled_b_uncon_ok']['mean']:.2f}% | "
        f"shifted_orig={100*pm['cmp_shifted_orig_uncon_ok']['mean']:.2f}% | shifted_target={100*pm['cmp_shifted_target_uncon_ok']['mean']:.2f}% | "
        f"joint_1B_1C={100*pm['joint_both_complete']['mean']:.2f}%"
    )


if __name__ == "__main__":
    main()
