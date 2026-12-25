"""Test 4: asked-once scores for every v3 and v4 result, recomputed from the saved logits. No model is run.
asked_once = argmax of the raw option logits on a single presentation. Where both orders were saved, the two
presentations are scored separately and averaged (= expected accuracy when the order is a coin flip).
both_orders = the "paired" score that v3/v4 used as headline: margins from two presentations are combined first.
nosig = asked once after subtracting the placeholder-prompt logits (v3/v4 "calibrated"). Class-level bootstrap CIs."""
import csv, json, re
from collections import defaultdict
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
SKIP = {"trial_idx", "pair_idx", "q_idx"}

def hits(S, y):
    m = np.abs(S - S.max(1, keepdims=True)) <= 1e-9
    return m[np.arange(len(y)), y] / m.sum(1)

def summ(h, c, n_boot=10000):
    u = np.unique(c); pc = np.array([h[c == k].mean() for k in u])
    b = pc[np.random.default_rng(20261228).integers(0, len(u), (n_boot, len(u)))].mean(1)
    return [float(pc.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), len(u)]

rows = []
for v in ("v3", "v4"):
    for p in sorted((H.parent / f"first_contact_{v}").glob("per_trial_*.csv")):
        R = list(csv.DictReader(p.open())); cols = R[0].keys()
        two = "l1_o1" in cols
        L = [c for c in cols if re.fullmatch(r"l_?([A-Z]|\d)", c)]
        NS = [c for c in cols if re.fullmatch(r"(nosig_|ns_?)([A-Z]|\d)", c)]
        ycol = next(c for c in ("own_closer_slot_o1", "true_slot_o1", "odd_pos", "mid_pos", "true_perm_idx", "true_opt", "ans_idx", "clean_target") if c in cols)
        keys = [c for c in ("model", "sender", "condition", "mode", "level", "variant", "question", "paraphrase_id", "arm") if c in cols]
        g = defaultdict(list)
        for r in R: g[tuple(r[k] for k in keys)].append(r)
        for k, rs in g.items():
            kd = dict(zip(keys, k)); y = np.array([int(r[ycol]) for r in rs])
            if kd.get("question", "").startswith("less"): y = 1 - y       # correct answer = the farther item
            c = np.array([int(r.get("class_id", r.get("trial_idx", r.get("q_idx")))) for r in rs])
            ns = np.array([[float(r[n]) for n in NS] for r in rs]) if NS else None
            model = kd.pop("model", None) or ("gemma2_9b" if "gemma" in p.name else "qwen25_7b")
            o = dict(version=v, file=p.name, model=model, cell=" | ".join(kd.values()), n_trials=len(rs))
            if two:
                a, b = (np.array([[float(r[f"l{i}_{s}"]) for i in (1, 2)] for r in rs]) for s in ("o1", "o2"))
                m = ((a[:, 0] - a[:, 1]) + (b[:, 1] - b[:, 0])) / 2
                o["asked_once"] = summ((hits(a, y) + hits(b, 1 - y)) / 2, c)
                o["nosig"] = summ((hits(a - ns, y) + hits(b - ns, 1 - y)) / 2, c)
                o["both_orders"] = summ(hits(np.stack([m, -m], 1), y), c)
                o["option1_rate"] = float(((a[:, 0] > a[:, 1]).mean() + (b[:, 0] > b[:, 1]).mean()) / 2)
                o["chance"] = .5
            else:
                a = np.array([[float(r[x]) for x in L] for r in rs])
                o["asked_once"] = summ(hits(a, y), c); o["chance"] = 1 / len(L)
                if ns is not None and ns.shape[1]: o["nosig"] = summ(hits(a - ns, y), c)
                o["max_option_rate"] = float(np.bincount(a.argmax(1), minlength=len(L)).max() / len(a))
            # cross-check against the hit columns the original runs saved
            for col, key in (("hit_single_raw", "asked_once"), ("hit_raw", "asked_once"), ("hit", "asked_once"), ("hit_paired", "both_orders"), ("hit_own_cos_paired", "both_orders")):
                if col in cols:
                    o[f"absdiff_{col}"] = abs(o[key][0] - summ(np.array([float(r[col]) for r in rs]), c, 2)[0])
            rows.append(o)
d = [o[k] for o in rows for k in o if k.startswith("absdiff")]
print("cells", len(rows), "cross-checks", len(d), "max abs diff", max(d), "n>1e-3:", sum(x > 1e-3 for x in d))
(H / "v3_v4_asked_once.json").write_text(json.dumps(rows, indent=1))
f3 = lambda s: "" if s is None else f"{100*s[0]:.2f} [{100*s[1]:.1f}, {100*s[2]:.1f}]"
with (H / "v3_v4_asked_once.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow("version file model cell n_trials n_classes chance_pct asked_once_pct nosig_corrected_pct both_orders_pct option1_rate_pct max_option_rate_pct".split())
    for o in rows:
        w.writerow([o["version"], o["file"], o["model"], o["cell"], o["n_trials"], o["asked_once"][3], f"{100*o['chance']:.1f}", f3(o["asked_once"]), f3(o.get("nosig")), f3(o.get("both_orders")),
                    f"{100*o['option1_rate']:.1f}" if "option1_rate" in o else "", f"{100*o['max_option_rate']:.1f}" if "max_option_rate" in o else ""])
