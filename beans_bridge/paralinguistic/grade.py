"""Grade Benchmark 2 (Paralinguistic 4-Way Matching: 2A Speaker, 2B Emotion)
including exact cosine ceiling, decision agreement, 95% bootstrap CIs, matched-pair exchange,
and exact deterministic additive-bias contradiction bounds (limits/check.py blossom matching).
"""
import json
import sys
from collections import Counter
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import jread, save
from metrics import boot_means, csvout, interval

HERE = ROOT / "paralinguistic"
ARMS = ("random", "word", "broken")


def load_outputs():
    rows = {}
    with (HERE / "outputs.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            k = tuple(r["key"])
            assert k not in rows
            rows[k] = r
    return rows


def exact_contradiction_bound(items, target_key):
    """Exact limits/build.py + limits/check.py additive-bias contradiction bound using Fraction arithmetic
    and maximum-cardinality blossom matching over clip-disjoint conflicting pairs within identical prompt condition.
    """
    graph = nx.Graph()
    for i, j in combinations(sorted(items), 2):
        s, t = items[i], items[j]
        a, b = s[target_key], t[target_key]
        if a == b or s["condition"] != t["condition"]:
            continue
        if not s["files"].isdisjoint(t["files"]):
            continue
        # Tension > 0 means any fixed additive bias per prompt condition must err on at least one of {s, t}
        diff = (s["z"][b] - s["z"][a]) + (t["z"][a] - t["z"][b])
        if diff > 0:
            graph.add_edge(i, j)

    edges = sorted(sorted(e) for e in nx.max_weight_matching(graph, maxcardinality=True))

    # Independent verification (exact limits/check.py logic)
    used = set()
    gaps = []
    for left, right in edges:
        assert left != right and left not in used and right not in used
        s, t = items[left], items[right]
        a, b = s[target_key], t[target_key]
        assert a != b and s["condition"] == t["condition"]
        assert s["files"].isdisjoint(t["files"])
        diff = (s["z"][b] - s["z"][a]) + (t["z"][a] - t["z"][b])
        assert diff > 0
        gaps.append(diff)
        used.update([left, right])

    n = len(items)
    ceiling = n - len(edges)
    obs_random = sum(r["random_complete"] == r[target_key] for r in items.values())
    obs_word = sum(r["word_complete"] == r[target_key] for r in items.values())
    assert obs_random <= ceiling, (obs_random, ceiling)

    # Also compute two-alternative matched-pair exchange accuracy (cancels any fixed bias)
    ex_total = 0
    ex_wins = {arm: 0 for arm in ("random", "word", "broken")}
    for i, j in combinations(sorted(items), 2):
        s, t = items[i], items[j]
        a, b = s[target_key], t[target_key]
        if a == b or s["condition"] != t["condition"] or not s["files"].isdisjoint(t["files"]):
            continue
        ex_total += 1
        for arm in ("random", "word", "broken"):
            zs = s["z_" + arm]
            zt = t["z_" + arm]
            if (zs[a] + zt[b]) > (zs[b] + zt[a]):
                ex_wins[arm] += 1

    return dict(
        n=n,
        random_complete=obs_random,
        word_complete=obs_word,
        conflicts=len(edges),
        ceiling=ceiling,
        excess_over_ceiling=obs_word - ceiling,
        minimum_margin=float(min(gaps)) if gaps else 0.0,
        conflict_graph_edges=graph.number_of_edges(),
        matched_exchange_pairs=ex_total,
        matched_exchange_acc={arm: (ex_wins[arm] / ex_total if ex_total else None) for arm in ex_wins},
        pairs=edges,
    )


def grade_task(task_name, raw, plan, geom, cluster_field):
    rows = []
    bound_items = {}
    for ep, g in zip(plan, geom, strict=True):
        eid = ep["episode_id"]
        assert eid == g["episode_id"] and ep["order"] == g["order"] and ep["target"] == g["target"]
        recs = {arm: raw[(task_name, eid, arm)] for arm in ARMS}
        for arm in ARMS:
            assert recs[arm]["order"] == ep["order"]
            assert recs[arm]["slot_sha"] == g[f"{arm}_sha"]
        # Verify identical prompt across all 3 arms
        for field in ("order", "prompt", "choices", "style", "tokens"):
            assert recs["random"][field] == recs["word"][field] == recs["broken"][field]

        target = ep["target"]
        nearest = g["nearest"]
        row = dict(
            episode_id=eid,
            cluster=str(ep[cluster_field]),
            order=ep["order"],
            target=target,
            nearest=nearest,
            exact_cosine_ok=int(nearest == target),
        )
        for arm in ARMS:
            r = recs[arm]
            pred = int(r["prediction"])
            stopped = bool(r.get("stopped", False)) if pred >= 0 else False
            complete = pred if (pred >= 0 and stopped) else -1
            row[f"{arm}_pred"] = pred
            row[f"{arm}_complete_choice"] = complete
            row[f"{arm}_forced"] = int(r["forced"])
            row[f"{arm}_valid"] = int(pred >= 0)
            row[f"{arm}_stopped"] = int(stopped)
            row[f"{arm}_mass"] = float(r["mass"])
            row[f"{arm}_complete_ok"] = int(complete == target)
            row[f"{arm}_forced_ok"] = int(int(r["forced"]) == target)
            row[f"{arm}_agrees_cosine"] = int(complete == nearest)
            row[f"{arm}_forced_agrees_cosine"] = int(int(r["forced"]) == nearest)

        rows.append(row)
        bound_items[eid] = dict(
            truth=target,
            nearest=nearest,
            files=set(ep["clip_shas"]),
            condition=(recs["random"]["order"], recs["random"]["prompt"], tuple(recs["random"]["choices"])),
            z=tuple(map(Fraction.from_float, recs["random"]["logits"])),
            z_random=tuple(map(Fraction.from_float, recs["random"]["logits"])),
            z_word=tuple(map(Fraction.from_float, recs["word"]["logits"])),
            z_broken=tuple(map(Fraction.from_float, recs["broken"]["logits"])),
            word_complete=row["word_complete_choice"],
            random_complete=row["random_complete_choice"],
        )

    fields = [
        "exact_cosine_ok",
        "random_complete_ok",
        "word_complete_ok",
        "broken_complete_ok",
        "random_forced_ok",
        "word_forced_ok",
        "broken_forced_ok",
        "random_valid",
        "word_valid",
        "broken_valid",
        "random_stopped",
        "word_stopped",
        "broken_stopped",
        "random_agrees_cosine",
        "word_agrees_cosine",
        "broken_agrees_cosine",
    ]
    mat = np.array([[r[f] for f in fields] for r in rows], dtype=np.float64)
    clusters = [r["cluster"] for r in rows]
    ep_ids = [r["episode_id"] for r in rows]

    boot_ep = boot_means(mat, ep_ids, n=9999, seed=401)
    boot_cl = boot_means(mat, clusters, n=9999, seed=402)
    idx_f = {f: i for i, f in enumerate(fields)}

    metrics = {}
    for i, name in enumerate(fields):
        metrics[name] = dict(
            count=int(np.sum(mat[:, i])),
            mean=float(mat[:, i].mean()),
            ci95_episode=[float(x) for x in interval(boot_ep[:, i])],
            ci95_cluster=[float(x) for x in interval(boot_cl[:, i])],
        )

    diffs = {}
    for label, a, b in [
        ("word_minus_random", "word_complete_ok", "random_complete_ok"),
        ("word_minus_broken", "word_complete_ok", "broken_complete_ok"),
        ("word_minus_cosine", "word_complete_ok", "exact_cosine_ok"),
        ("word_agree_minus_random_agree", "word_agrees_cosine", "random_agrees_cosine"),
    ]:
        dv = mat[:, idx_f[a]] - mat[:, idx_f[b]]
        diffs[label] = dict(
            mean=float(dv.mean()),
            ci95_episode=[float(x) for x in interval(boot_ep[:, idx_f[a]] - boot_ep[:, idx_f[b]])],
            ci95_cluster=[float(x) for x in interval(boot_cl[:, idx_f[a]] - boot_cl[:, idx_f[b]])],
            wins=int(np.sum(mat[:, idx_f[a]] > mat[:, idx_f[b]])),
            losses=int(np.sum(mat[:, idx_f[a]] < mat[:, idx_f[b]])),
        )

    pos_bias = {
        arm: dict(Counter(r[f"{arm}_complete_choice"] for r in rows))
        for arm in ARMS
    }

    bounds = {
        "truth": exact_contradiction_bound(bound_items, "truth"),
        "nearest": exact_contradiction_bound(bound_items, "nearest"),
    }

    summary = dict(
        n=len(rows),
        clusters=len(set(clusters)),
        cluster_field=cluster_field,
        metrics=metrics,
        diffs=diffs,
        position_choice_counts=pos_bias,
        contradiction_bounds={k: {x: v for x, v in d.items() if x != "pairs"} for k, d in bounds.items()},
    )
    return rows, summary, bounds


def main():
    raw = load_outputs()
    spk_plan = jread(HERE / "speaker_eval_plan.json")
    emo_plan = jread(HERE / "emotion_eval_strong_plan.json")

    specs = [
        ("speaker_ast", "2A Speaker (Cross-Word, AST)", spk_plan, "speaker_ast_geometry.json", "query_speaker"),
        ("speaker_hubert", "2A Speaker (Cross-Word, HuBERT)", spk_plan, "speaker_hubert_geometry.json", "query_speaker"),
        ("emotion_hubert", "2B Emotion (Cross-Speaker RAVDESS, HuBERT)", emo_plan, "emotion_hubert_geometry.json", "query_actor"),
    ]
    all_scores = {}
    all_bounds = {}
    print("=== BENCHMARK 2: PARALINGUISTIC 4-WAY MATCHING SUMMARY ===")
    for task_id, label, plan, geom_file, cl_field in specs:
        geom = jread(HERE / geom_file)
        rows, summary, bounds = grade_task(task_id, raw, plan, geom, cl_field)
        all_scores[task_id] = summary
        all_bounds[task_id] = bounds
        csvout(HERE / f"{task_id}_scored.csv", rows)

        m = summary["metrics"]
        d = summary["diffs"]
        bt = summary["contradiction_bounds"]["truth"]
        bn = summary["contradiction_bounds"]["nearest"]
        print(
            f"{label} (n={summary['n']}, {summary['clusters']} clusters):\n"
            f"  random={m['random_complete_ok']['count']}/{summary['n']} ({100*m['random_complete_ok']['mean']:.2f}%) | "
            f"word={m['word_complete_ok']['count']}/{summary['n']} ({100*m['word_complete_ok']['mean']:.2f}%, ep CI {100*m['word_complete_ok']['ci95_episode'][0]:.1f}-{100*m['word_complete_ok']['ci95_episode'][1]:.1f}%) | "
            f"query_broken={m['broken_complete_ok']['count']}/{summary['n']} ({100*m['broken_complete_ok']['mean']:.2f}%) | "
            f"exact_cosine={m['exact_cosine_ok']['count']}/{summary['n']} ({100*m['exact_cosine_ok']['mean']:.2f}%)\n"
            f"  gain(word-random)=+{100*d['word_minus_random']['mean']:.2f}pp (ep CI +{100*d['word_minus_random']['ci95_episode'][0]:.1f} to +{100*d['word_minus_random']['ci95_episode'][1]:.1f}pp, +{d['word_minus_random']['wins']}/-{d['word_minus_random']['losses']}) | "
            f"word agrees w/ cosine={m['word_agrees_cosine']['count']}/{summary['n']} ({100*m['word_agrees_cosine']['mean']:.2f}%)\n"
            f"  Contradiction bound (truth):  random={bt['random_complete']}, fixed-bias ceiling={bt['ceiling']} ({bt['conflicts']} disjoint pairs), word={bt['word_complete']} (excess={bt['excess_over_ceiling']:+d})\n"
            f"  Contradiction bound (cosine): random={bn['random_complete']}, fixed-bias ceiling={bn['ceiling']} ({bn['conflicts']} disjoint pairs), word={bn['word_complete']} (excess={bn['excess_over_ceiling']:+d})"
        )

    save(HERE / "scores.json", all_scores)
    save(HERE / "contradiction_bounds.json", all_bounds)


if __name__ == "__main__":
    main()
