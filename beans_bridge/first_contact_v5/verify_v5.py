"""Independent check of results.csv: recompute every cell from the raw logits without v5_core or analyze.py."""
import csv, json, collections, numpy as np
res = {tuple(r[k] for k in ("model", "dataset", "arm", "classes", "question", "rule")): r for r in csv.DictReader(open("results.csv"))}
held = set(json.load(open("../first_contact_v4/test6_gemma_mechanism.json"))["heldout_classes"]); worst = n = 0; worst_ci = 0
key = {}
for mk in ("gemma2_9b", "llama31_8b", "mistral_7b", "qwen25_7b"):
    C = json.load(open(f"calib_{mk}.json"))["bias"]; g = collections.defaultdict(list)
    for r in csv.DictReader(open(f"per_trial_{mk}.csv")): g[r["dataset"], r["arm"], r["question"]].append(r)
    for (ds, arm, q), rows in g.items():
        k = (ds, r_ := None); ids = [(r["trial"], r["class_id"], r["match_first"], r["cos_match"], r["src_x"], r["src_match"], r["src_foil"]) for r in rows]
        assert key.setdefault(ds, ids) == ids, "trials differ between models, questions or arms"
        b = 0 if ds == "words" else C[f"{q}_{1536 if ds == 'birdsong' else 768}" + ("_answer" if arm == "intact_answer" else "")]["bias"]
        acc = {ru: collections.defaultdict(list) for ru in ("both_orders", "asked_once", "asked_once_corrected")}
        w = lambda d, first: .5 if abs(d) <= 1e-9 else float((d > 0) == first)     # did it choose the match?
        for r in rows:
            d1, d2 = (float(r[f"o{i}_logit1"]) - float(r[f"o{i}_logit2"]) for i in (1, 2)); f = r["match_first"] == "1"; c = int(r["class_id"])
            acc["both_orders"][c].append(w((d1 - d2) / 2, f)); acc["asked_once"][c].append((w(d1, f) + w(d2, not f)) / 2)
            acc["asked_once_corrected"][c].append((w(d1 - b, f) + w(d2 - b, not f)) / 2)
        for ru, a in acc.items():
            for sub in ("all", "heldout41"):
                r = res.get((mk, ds, arm, sub, q, ru))
                if not r: continue
                pc = np.array([np.mean(v) for c, v in a.items() if sub == "all" or c in held]); m = 100 * pc.mean()
                bs = 100 * pc[np.random.default_rng(1).integers(0, len(pc), (10000, len(pc)))].mean(1)
                worst = max(worst, abs(m - float(r["match_pct"]))); worst_ci = max(worst_ci, abs(np.percentile(bs, 2.5) - float(r["ci_lo"])), abs(np.percentile(bs, 97.5) - float(r["ci_hi"]))); n += 1
out = dict(cells_checked=n, cells_in_results=len(res), max_abs_diff_mean_points=round(worst, 4), max_abs_diff_ci_edge_points_other_seed=round(worst_ci, 3))
print(out); assert n == len(res) and worst < .0051; json.dump(out, open("verification_v5.json", "w"), indent=1)
