"""Stage 1 Ceiling (within-clip self-similarity features only, 5-fold ESC-50 CV)
AND Reading Check ("steady, regularly repeating, or one-off?" on 60 made-up strings, all 6 permutations).

The Ceiling is strictly a reference showing how much class information exists in the within-clip
temporal pattern alone; it is NEVER part of the zero-training LLM method!
"""
import itertools
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT = BASE / "beans_bridge" / "first_contact"
sys.path.insert(0, str(OUT))

from fc_core import (
    SEED,
    bootstrap_ci,
    cluster_clip_to_letters,
    l2_norm,
    paired_stat,
    shuffle_pattern_string,
    tie_aware_hits,
)


def string_features(pat, order_sensitive=True):
    """Extract pure within-clip pattern features from a letter string (ZERO cross-clip symbols)."""
    T = len(pat)
    cnt = Counter(pat)
    vals = np.array(sorted(cnt.values(), reverse=True), dtype=np.float64)
    probs = vals / max(T, 1)
    K = len(cnt)
    ent = float(-np.sum(probs * np.log(probs + 1e-12)))
    top1 = float(probs[0]) if len(probs) else 0.0
    top2 = float(probs[1]) if len(probs) > 1 else 0.0
    dot_frac = float(cnt.get(".", 0) / max(T, 1))
    # Bag-of-letters stats (order-invariant!)
    base = [float(T), float(K), float(K) / max(T, 1), ent, top1, top2, dot_frac]
    if not order_sensitive:
        return np.array(base, dtype=np.float64)

    # Temporal order features
    runs = []
    cur = 1
    for i in range(1, T):
        if pat[i] == pat[i - 1]:
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    runs.append(cur)
    runs = np.array(runs, dtype=np.float64)
    n_runs = float(len(runs))
    trans_rate = float(len(runs) - 1) / max(T - 1, 1)
    # Lag-k exact match rates
    lags = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
    lag_feats = []
    for k in lags:
        if T > k:
            lag_feats.append(float(np.mean([pat[i] == pat[i + k] for i in range(T - k)])))
        else:
            lag_feats.append(0.0)
    # Periodicity peak over lags 2..min(20, T//2)
    per_vals = [float(np.mean([pat[i] == pat[i + k] for i in range(T - k)])) for k in range(2, min(21, max(3, T // 2 + 1))) if T > k]
    per_max = max(per_vals) if per_vals else 0.0
    per_arg = float(np.argmax(per_vals) + 2) if per_vals else 0.0
    # First half vs second half overlap
    h = max(1, T // 2)
    h1, h2 = Counter(pat[:h]), Counter(pat[h:])
    ov = sum(min(h1[c], h2[c]) for c in set(h1) | set(h2)) / max(min(h, T - h), 1)
    # First-appearance positions of clusters 2..5 normalized by T
    seen = []
    first_pos = []
    for i, ch in enumerate(pat):
        if ch != "." and ch not in seen:
            seen.append(ch)
            first_pos.append(i / max(T, 1))
    fp4 = (first_pos[1:5] + [1.0, 1.0, 1.0, 1.0])[:4]
    return np.array(
        base
        + [n_runs, trans_rate, float(runs.mean()), float(runs.std()), float(runs.max()), float(runs.min()),
           float(runs[0]) / max(T, 1), float(runs[-1]) / max(T, 1), per_max, per_arg, ov]
        + lag_feats
        + fp4,
        dtype=np.float64,
    )


def ssm_features(step_vecs):
    """Pure within-clip continuous T x T self-similarity matrix features (rotation-invariant!)."""
    V = l2_norm(step_vecs)
    T = len(V)
    S = V @ V.T  # (T, T), strictly invariant to ANY orthogonal rotation Q!
    iu = np.triu_indices(T, k=1)
    off = S[iu] if len(iu[0]) > 0 else np.array([1.0])
    q10, q25, q50, q75, q90 = np.percentile(off, [10, 25, 50, 75, 90])
    rec = [float(np.mean(off >= th)) for th in [0.5, 0.65, 0.75, 0.85, 0.92]]

    lags = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25]
    lag_means, lag_stds = [], []
    for k in lags:
        if T > k:
            d = np.diag(S, k=k)
            lag_means.append(float(d.mean()))
            lag_stds.append(float(d.std()))
        else:
            lag_means.append(0.0)
            lag_stds.append(0.0)

    # Periodicity peak & sharpness (lags 2..min(25, T//2))
    p_lags = [float(np.diag(S, k=k).mean()) for k in range(2, min(26, max(3, T // 2 + 1))) if T > k]
    p_max = max(p_lags) if p_lags else 0.0
    p_min = min(p_lags) if p_lags else 0.0
    p_arg = float(np.argmax(p_lags) + 2) if p_lags else 0.0

    # Novelty curve (adjacent step dissimilarity 1 - S[t, t+1])
    nov = 1.0 - np.diag(S, k=1) if T > 1 else np.array([0.0])
    # First half vs second half similarity
    h = max(1, T // 2)
    h11 = float(S[:h, :h].mean())
    h22 = float(S[h:, h:].mean()) if T > h else h11
    h12 = float(S[:h, h:].mean()) if T > h else h11
    # Eigenvalue spectrum of S / T (rotation-invariant intrinsic dimensionality!)
    eigs = np.sort(np.linalg.eigvalsh(S))[::-1] / max(T, 1)
    top_eigs = np.pad(eigs[:6], (0, max(0, 6 - len(eigs))))[:6].tolist()

    return np.array(
        [float(T), float(off.mean()), float(off.std()), q10, q25, q50, q75, q90,
         p_max, p_max - p_min, p_arg, float(nov.mean()), float(nov.std()), float(nov.max()),
         float(np.sum(nov > 0.25)) / max(T, 1), h11, h22, h12]
        + rec + lag_means + lag_stds + top_eigs,
        dtype=np.float64,
    )


def run_ceiling():
    t0 = time.time()
    chosen = json.loads((OUT / "stage1_dev_chosen.json").read_text())["locked_stage1"]
    tau = float(chosen["cos_thresh"])
    qdb = float(chosen["quiet_db_arm_b"])

    z = np.load(OUT / "esc50_trimmed_dasheng_steps.npz", allow_pickle=True)
    vecs = z["step_vecs"]
    dbs = z["step_db"]
    lens = z["lengths"]
    y = z["target"].astype(np.int64)
    folds = z["fold"].astype(np.int64)
    files = [str(f) for f in z["files"]]
    classes = [str(c) for c in z["classes"]]
    N = len(y)

    # Build feature matrices
    X_a, X_c, X_b, X_ssm = [], [], [], []
    for i in range(N):
        T = int(lens[i])
        sv = vecs[i, :T].astype(np.float64)
        pa, _ = cluster_clip_to_letters(sv, tau)
        pb, _ = cluster_clip_to_letters(sv, tau, step_db=dbs[i, :T], quiet_db=qdb)
        pc = shuffle_pattern_string(pa, seed=SEED + 2000 + i)
        X_a.append(string_features(pa, order_sensitive=True))
        X_c.append(string_features(pc, order_sensitive=False))
        X_b.append(string_features(pb, order_sensitive=True))
        X_ssm.append(ssm_features(sv))
    X_a = np.stack(X_a)
    X_c = np.stack(X_c)
    X_b = np.stack(X_b)
    X_ssm = np.stack(X_ssm)
    X_ssm_plus_a = np.hstack([X_ssm, X_a])

    # Evaluate 5-fold ESC-50 CV on the EXACT SAME 5 fixed 10-way ESC-50 groups (c % 5 == s)!
    feat_sets = [
        ("arm_c_bag_of_letters_no_order", X_c),
        ("arm_a_letters_only", X_a),
        ("arm_b_letters_plus_quiet_dot", X_b),
        ("continuous_ssm_only", X_ssm),
        ("continuous_ssm_plus_arm_a", X_ssm_plus_a),
    ]

    results = {}
    csv_hits = {}
    print("\n[Stage 1 Ceiling] 5-fold ESC-50 CV (within-clip self-similarity ONLY, exact same 5x10-way groups):", flush=True)
    for fname, X in feat_sets:
        for cname, make_clf in [
            ("logreg", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0, random_state=SEED))),
            ("hgb", lambda: HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.05, random_state=SEED)),
        ]:
            key = f"{fname}__{cname}"
            clip_hit = np.zeros(N, dtype=np.float64)
            cls_acc = np.zeros(50, dtype=np.float64)
            for s in range(5):
                cids = [c for c in range(50) if c % 5 == s]
                g_mask = np.isin(y, cids)
                for fval in sorted(set(folds.tolist())):
                    tr = g_mask & (folds != fval)
                    te = g_mask & (folds == fval)
                    clf = make_clf()
                    clf.fit(X[tr], y[tr])
                    probs = clf.predict_proba(X[te])
                    clf_cls = list(clf.classes_)
                    y_te_loc = np.array([clf_cls.index(int(c)) for c in y[te]], dtype=np.int64)
                    clip_hit[te] = tie_aware_hits(probs, y_te_loc)
            for c in range(50):
                cls_acc[c] = float(clip_hit[y == c].mean())
            m, se, ci = bootstrap_ci(cls_acc)
            results[key] = {"mean": m, "se": se, "ci95": ci, "n": 50, "per_class": cls_acc.tolist()}
            csv_hits[key] = clip_hit
            print(f"  {key:40s} | 10-way acc = {m*100:5.2f}% [{ci[0]*100:4.1f}, {ci[1]*100:4.1f}]", flush=True)

    # Paired contrasts showing how much temporal order adds over bag-of-letters!
    contrasts = {
        "arm_a_minus_arm_c_logreg": paired_stat(results["arm_a_letters_only__logreg"]["per_class"], results["arm_c_bag_of_letters_no_order__logreg"]["per_class"]),
        "arm_a_minus_arm_c_hgb": paired_stat(results["arm_a_letters_only__hgb"]["per_class"], results["arm_c_bag_of_letters_no_order__hgb"]["per_class"]),
        "ssm_minus_arm_c_logreg": paired_stat(results["continuous_ssm_only__logreg"]["per_class"], results["arm_c_bag_of_letters_no_order__logreg"]["per_class"]),
        "ssm_minus_arm_c_hgb": paired_stat(results["continuous_ssm_only__hgb"]["per_class"], results["arm_c_bag_of_letters_no_order__hgb"]["per_class"]),
    }
    print("  Ceiling order-vs-bag contrasts:", {k: f"{v['diff']*100:+.2f} pp [{v['ci95'][0]*100:+.1f},{v['ci95'][1]*100:+.1f}]" for k, v in contrasts.items()}, flush=True)

    # Save per-clip CSV for Ceiling
    keys = list(csv_hits.keys())
    rows = ["clip_idx,file,true_class,true_name,fold," + ",".join(keys)]
    for i in range(N):
        tc = int(y[i])
        rows.append(f"{i},{files[i]},{tc},{classes[tc]},{int(folds[i])}," + ",".join(f"{csv_hits[k][i]:.4f}" for k in keys))
    (OUT / "per_clip_stage1_ceiling.csv").write_text("\n".join(rows) + "\n")

    out = {"locked_tau": tau, "locked_quiet_db": qdb, "results": results, "contrasts": contrasts, "elapsed_sec": round(time.time() - t0, 2)}
    (OUT / "stage1_ceiling_results.json").write_text(json.dumps(out, indent=2))
    print(f"[Stage 1 Ceiling] Saved stage1_ceiling_results.json in {out['elapsed_sec']}s", flush=True)


def make_reading_check_items():
    """60 made-up strings with unambiguous ground-truth answers in {steady, regularly repeating, one-off}."""
    steady = [
        "AAAAAAAAAAAAAAAAAAAA",
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        "AAAAAAAAAAAA",
        "AAAAAAAAAAAAAAAAAAAAAAAAA",
        "AAAAAAAAAAAAAAAAAA",
        "AAAAAAAAAAAAAAABAAAA",
        "AAAAAAAABAAAAAAAAAAA",
        "AAAAAAAAAAAAAAAAAAAAB",
        "BAAAAAAAAAAAAAAAAAAA",
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        "AAAAAAAAAAAAAAA",
        "AAAAAAAAAABAAAAAAAAAAAAAAAAAAA",
        "AAAAAAAAAAAAAAAAABAAAAAAAAAAAA",
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        "AAAAAAAAA",
        "AAAAAAAAAAAAAAAAAAAAAA",
        "AAAAABAAAAAAAAAAAAAAAAAA",
        "AAAAAAAAAAAAAAAAAAAAABAAA",
        "AAAAAAAAAAAAAAAA",
        "AAAAAAAAAAAAAAAAAAAAAAAAAA",
    ]
    repeating = [
        "ABABABABABABABABABAB",
        "AABBAABBAABBAABBAABB",
        "AAABAAABAAABAAABAAAB",
        "ABBABBABBABBABBABB",
        "ABCABCABCABCABCABC",
        "ABABABABABABABABABABABABABAB",
        "AAAABAAAABAAAABAAAAB",
        "AABBCCAABBCCAABBCC",
        "ABBBABBBABBBABBBABBB",
        "AABAAABAAABAAABAAABA",
        "ABABABABABAB",
        "AABBAABBAABBAABB",
        "AAABBAAABBAAABBAAABB",
        "ABCDABCDABCDABCD",
        "ABACABACABACABACABAC",
        "ABAABAABAABAABAABA",
        "AABBBAABBBAABBBAABBB",
        "ABABABABABABABAB",
        "AAABBBAAABBBAAABBB",
        "ABBABBABBABBABBA",
    ]
    one_off = [
        "AAAABBBBBBBBBBBBBBBB",
        "ABBBBBBBBBBBBBBBBBBB",
        "AAAAAAABCCCCCCCCCCCC",
        "AAAAAAAAABCDAAAAAAAA",
        "AAAAABCAAAAAAAAAAAAA",
        "AAAAAAAAAAAAABBBAAAA",
        "ABCCCCCCCCCCCCCCCCCC",
        "AAABBBBBBBBBBBBBBBBB",
        "AAAAAAAAAABCCCCCCCCC",
        "ABCDAAAAAAAAAAAAAAAA",
        "AAAAAAAAAAABCDEAAAAA",
        "AABBBBBBBBBBBBBBBBBB",
        "AAAAAAAAAAAAABCAAAAA",
        "ABCDEFFFFFFFFFFFFFFF",
        "AAAAAAAABBAAAAAAAAAA",
        "AAAABCDEFAAAAAAAAAAA",
        "ABBBBBBBBBBBBBBB",
        "AAAAAAAAAABCAAAAAAAA",
        "AAABCDEAAAAAAAAAAAAA",
        "AAAAAABCCCCCCCCCCCCC",
    ]
    # Normalize cluster names strictly by order of appearance!
    def norm_order(s):
        mp = {}
        out = []
        alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        for ch in s:
            if ch not in mp:
                mp[ch] = alpha[len(mp)]
            out.append(mp[ch])
        return "".join(out)

    items = []
    for lab, lst in [(0, steady), (1, repeating), (2, one_off)]:
        for s in lst:
            items.append((norm_order(s), lab))
    return items


def run_reading_check_for_model(model, tok, use_chat_template=False):
    """Evaluate 'steady, regularly repeating, or one-off?' on 60 made-up strings under ALL 6
    (3! = 6) answer-order permutations! Chance = 33.33%.
    """
    import torch
    from fc_core import resolve_single_token_letters

    labels = ["steady", "regularly repeating", "one-off"]
    items = make_reading_check_items()
    pats = [x[0] for x in items]
    ys = np.array([x[1] for x in items], dtype=np.int64)
    bare3, sp3 = resolve_single_token_letters(tok, ["A", "B", "C"])

    def build_p(opt_list, pat_str):
        body = (
            f"You are shown the temporal pattern of a sound as a string of letters.\n"
            f"Each character is 0.1 seconds. Equal letters sound alike; letters have no other meaning.\n"
            f"Is this pattern steady, regularly repeating, or one-off?\n"
            f"A. {opt_list[0]}\n"
            f"B. {opt_list[1]}\n"
            f"C. {opt_list[2]}\n"
            f"Pattern: {'(none provided)' if pat_str is None else pat_str}\n"
        )
        if use_chat_template:
            return tok.apply_chat_template(
                [{"role": "user", "content": body + "Reply with only the single letter (A, B, or C)."}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return body + "Answer with only the letter:\n"

    # Determine bare vs space token IDs
    add_sp = not use_chat_template
    probe = torch.tensor([tok.encode(build_p(labels, "ABABABABAB"), add_special_tokens=add_sp)], device="cuda")
    with torch.no_grad():
        lg = model(input_ids=probe).logits[0, -1].float().cpu().numpy()
    sb = float(np.max(lg[bare3])) if bare3 else -1e9
    ss = float(np.max(lg[sp3])) if sp3 else -1e9
    l3_ids = bare3 if (bare3 is not None and sb >= ss) else sp3

    perms = list(itertools.permutations([0, 1, 2]))  # all 6 permutations!
    raw_hits = np.zeros((6, len(items)), dtype=np.float64)
    cal_hits = np.zeros((6, len(items)), dtype=np.float64)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    @torch.no_grad()
    def score_list(opt_list, pat_list):
        seqs = [tok.encode(build_p(opt_list, p), add_special_tokens=add_sp) for p in pat_list]
        out = np.zeros((len(seqs), 3), dtype=np.float64)
        for st in range(0, len(seqs), 32):
            ch = seqs[st : st + 32]
            ml = max(len(x) for x in ch)
            inp = torch.full((len(ch), ml), pad_id, dtype=torch.long, device="cuda")
            att = torch.zeros((len(ch), ml), dtype=torch.long, device="cuda")
            lps = []
            for i, s in enumerate(ch):
                inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
                att[i, : len(s)] = 1
                lps.append(len(s) - 1)
            lgs = model(input_ids=inp, attention_mask=att, use_cache=False).logits
            out[st : st + len(ch)] = lgs[torch.arange(len(ch), device="cuda"), torch.tensor(lps, device="cuda")][:, l3_ids].float().cpu().numpy()
        return out

    for pi, perm in enumerate(perms):
        opt_names = [labels[c] for c in perm]
        null_l = score_list(opt_names, [None])[0]
        raw_l = score_list(opt_names, pats)
        raw_c = np.zeros_like(raw_l)
        cal_c = np.zeros_like(raw_l)
        for j, c_canon in enumerate(perm):
            raw_c[:, c_canon] = raw_l[:, j]
            cal_c[:, c_canon] = raw_l[:, j] - null_l[j]
        raw_hits[pi] = tie_aware_hits(raw_c, ys)
        cal_hits[pi] = tie_aware_hits(cal_c, ys)

    item_raw = raw_hits.mean(axis=0)
    item_cal = cal_hits.mean(axis=0)
    by_cat = {}
    for ci, cname in enumerate(labels):
        m = ys == ci
        by_cat[cname] = {"raw": float(item_raw[m].mean()), "cal": float(item_cal[m].mean()), "n": int(m.sum())}
    rm, rse, rci = bootstrap_ci(item_raw)
    cm, cse, cci = bootstrap_ci(item_cal)
    return {
        "n_strings": len(items),
        "chance": 1.0 / 3.0,
        "overall_raw": {"mean": rm, "se": rse, "ci95": rci},
        "overall_cal": {"mean": cm, "se": cse, "ci95": cci},
        "by_category": by_cat,
    }


if __name__ == "__main__":
    run_ceiling()
