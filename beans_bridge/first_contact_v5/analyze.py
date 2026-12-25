"""Locked before testing. Reads only per_trial_*.csv and calib_*.json. analyze.py [dir] -> results.json, results.csv"""
import sys, json
from v5_core import *
import pandas as pd
D = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
RULES = ["both_orders", "asked_once", "asked_once_corrected"]
DIM = dict(fsd50k=768, images=768, birdsong=1536)
rnd = lambda t: [round(100 * x, 2) for x in t]
def diff_ci(a, b, c, unit=None):                     # paired class bootstrap of mean(a)-mean(b)
    return class_ci(a - b, c)
def load(mk):
    p = D / f"per_trial_{mk}.csv"
    if not p.exists(): return None
    df = pd.read_csv(p); C = json.loads((HERE / f"calib_{mk}.json").read_text())["bias"]; out = {}
    for (ds, arm, q), g in df.groupby(["dataset", "arm", "question"], sort=False):
        g = g.sort_values("trial"); o1 = g[["o1_logit1", "o1_logit2"]].values; o2 = g[["o2_logit1", "o2_logit2"]].values
        bias = 0. if ds == "words" else C[f"{q}_{DIM[ds]}" + ("_answer" if arm.endswith("_answer") else "")]["bias"]
        s = scores(o1, o2, g["match_first"].values, bias); s.update(c=g["class_id"].values, gap=(g["cos_match"] - g["cos_foil"]).values, src=g["src_x"].values,
            option1=float(((o1[:, 0] > o1[:, 1]).mean() + (o2[:, 0] > o2[:, 1]).mean()) / 2), digit=float((g["o1_digit_top"].mean() + g["o2_digit_top"].mean()) / 2))
        out[ds, arm, q] = s
    return out
R, rows = {"primary": {}, "cells": {}, "heads": {}}, []
bird = build_trials("birdsong")["bird"]
for mk in MODELS:
    S = load(mk)
    if S is None: continue
    for (ds, arm, q), s in S.items():
        for sub, k in [("all", slice(None))] + ([("heldout41", np.isin(s["c"], list(HELD)))] if ds == "fsd50k" and mk == "gemma2_9b" else []):
            for ru in RULES:
                if ds == "words" and ru == "asked_once_corrected": continue
                m, lo, hi = rnd(class_ci(s[ru][k], s["c"][k])); rows.append([mk, ds, arm, sub, q, ru, len(np.unique(s["c"][k])), m, lo, hi, round(100 * s["option1"], 2), round(100 * s["digit"], 2)])
    def verdict(arm, ru):
        v = {}
        for ds in DATASETS:
            m, l = S[ds, arm, "more"], S[ds, arm, "less"]; a, b = class_ci(m[ru], m["c"]), class_ci(l[ru], l["c"])
            v[ds] = {"more": rnd(a), "less": rnd(b), "more_minus_less": rnd(diff_ci(m[ru], l[ru], m["c"])), "flip_pass": bool(a[1] > .5 and b[2] < .5)}
            if ds == "birdsong":
                a, b = class_ci(m[ru], bird), class_ci(l[ru], bird); v[ds]["bird_level"] = {"more": rnd(a), "less": rnd(b), "flip_pass": bool(a[1] > .5 and b[2] < .5)}
        v["model_pass"] = all(v[d]["flip_pass"] for d in DATASETS); return v
    R["primary"][mk] = {arm: {ru: verdict(arm, ru) for ru in RULES} for arm in dict.fromkeys(a for _, a, _ in S) if arm.startswith("intact")}
    if mk == "gemma2_9b":
        for ds in DATASETS:
            c = S[ds, "intact", "more"]["c"]; k = np.isin(c, list(HELD)) if ds == "fsd50k" else np.ones(len(c), bool); H = {}
            for ru in RULES:
                h = {}
                for q in QUESTIONS:
                    r_ = np.mean([S[ds, f"random{i:02d}", q][ru] for i in range(10)], 0); t = S[ds, "top20", q][ru]; i0 = S[ds, "intact", q][ru]
                    h[q] = dict(intact=rnd(class_ci(i0[k], c[k])), top20=rnd(class_ci(t[k], c[k])), random_mean=rnd(class_ci(r_[k], c[k])), top20_minus_random=rnd(diff_ci(t[k], r_[k], c[k])),
                                random_range=rnd([min(class_ci(S[ds, f"random{i:02d}", q][ru][k], c[k], 2)[0] for i in range(10)), max(class_ci(S[ds, f"random{i:02d}", q][ru][k], c[k], 2)[0] for i in range(10))]),
                                spearman_margin_vs_cos_gap={a: round(float(pd.Series(S[ds, a, q]["margin"][k]).corr(pd.Series(S[ds, a, q]["gap"][k]), method="spearman")), 3) for a in ("intact", "top20")})
                fall = h["more"]["top20_minus_random"][2] < 0; rise = h["less"]["top20_minus_random"][1] > 0; above = h["less"]["top20"][1] > 50
                h["verdict"] = ("mixed" if above else "comparison" if rise else "more-only loss") if fall else ("direction only" if above else "less-only loss" if rise else "neither")
                H[ru] = h
            R["heads"][ds] = H
        p = D / "gemma_mcq50.json"
        if p.exists(): R["heads"]["mcq50"] = {a: 2 * sum(v) for a, v in json.loads(p.read_text()).items()}
pd.DataFrame(rows, columns="model dataset arm classes question rule n_classes match_pct ci_lo ci_hi option1_pct digit_top_pct".split()).to_csv(D / "results.csv", index=False)
(D / "results.json").write_text(json.dumps(R, indent=1)); print(json.dumps(R["primary"], indent=None)[:100000]); print(json.dumps(R["heads"])[:100000])
