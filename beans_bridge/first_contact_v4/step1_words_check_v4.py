"""Step 1: WORDS-ONLY verification across ALL 4 LLMs (Gemma-2-9B, Llama-3.1-8B, Mistral-7B, Qwen2.5-7B)
BEFORE touching ANY real audio or synthetic-vector test!
Verifies on concrete real words:
  - Test 1: more_like, less_like (choices MUST flip!), and irrelevant ("Which letter comes first, Y or Z?" -> Y!)
  - Test 2: all 10 paraphrases P01..P10
  - Test 3: between (3-way), rank3 (6-way), analogy (2-way both orders)
Also verifies bit-for-bit inputs_embeds hook parity (< 1e-3) for every locked template.
Saves v4_words_check.json for pre-registration in PROTOCOL.md BEFORE any real-data testing!
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

V4_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(V4_DIR))

from v4_core import (
    ANALOGY_TEMPLATES,
    BETWEEN_TEMPLATES,
    MODEL_ORDER,
    RANK3_PERMS,
    RANK3_TEMPLATES,
    SEED,
    TEST1_QUESTIONS,
    TEST2_PARAPHRASES,
    V4Injector,
    build_abx_question_template,
    load_llm_v4,
    score_abx_both_orders_metrics,
    tie_aware_hits,
    unload_llm_v4,
)

# Concrete word sets completely disjoint from FSD50K audio testing
WORD_CATS = {
    "animals": ["dog", "cat", "horse", "cow", "sheep", "elephant"],
    "fruits": ["apple", "banana", "orange", "grape", "pear", "peach"],
    "vehicles": ["car", "truck", "bus", "train", "bicycle", "airplane"],
    "tools": ["hammer", "wrench", "screwdriver", "saw", "pliers", "drill"],
    "furniture": ["chair", "table", "sofa", "desk", "bed", "cabinet"],
    "clothing": ["shirt", "pants", "jacket", "hat", "shoes", "sweater"],
    "colors": ["red", "blue", "green", "yellow", "purple", "black"],
    "body": ["hand", "foot", "arm", "leg", "head", "finger"],
    "planets": ["Mars", "Venus", "Jupiter", "Saturn", "Mercury", "Neptune"],
    "metals": ["iron", "copper", "gold", "silver", "aluminum", "bronze"],
}

# 30 unambiguous ordered triples (low, mid, high) for real-word "between" verification
BETWEEN_WORDS = [
    ("cold", "warm", "hot"),
    ("tiny", "medium", "huge"),
    ("morning", "noon", "night"),
    ("infant", "teenager", "elder"),
    ("whisper", "speak", "shout"),
    ("crawl", "walk", "run"),
    ("penny", "dime", "dollar"),
    ("second", "minute", "hour"),
    ("day", "month", "year"),
    ("freezing", "cool", "boiling"),
    ("empty", "half", "full"),
    ("sad", "neutral", "happy"),
    ("bronze", "silver", "gold"),
    ("village", "town", "city"),
    ("pond", "lake", "ocean"),
    ("pebble", "rock", "boulder"),
    ("seed", "sapling", "tree"),
    ("dark", "dim", "bright"),
    ("slow", "steady", "fast"),
    ("Monday", "Wednesday", "Friday"),
    ("January", "June", "December"),
    ("1", "5", "10"),
    ("10", "50", "100"),
    ("A", "M", "Z"),
    ("first", "second", "third"),
    ("spring", "summer", "autumn"),
    ("breakfast", "lunch", "dinner"),
    ("kitten", "cat", "lion"),
    ("hill", "ridge", "mountain"),
    ("drizzle", "rain", "storm"),
]

# 24 unambiguous rank-3 word problems: (X, closest, middle, farthest)
RANK3_WORDS = [
    ("puppy", "dog", "wolf", "hammer"),
    ("kitten", "cat", "tiger", "bicycle"),
    ("apple", "pear", "carrot", "wrench"),
    ("car", "truck", "bicycle", "banana"),
    ("chair", "stool", "desk", "eagle"),
    ("shirt", "sweater", "shoes", "Jupiter"),
    ("hammer", "mallet", "screwdriver", "orange"),
    ("violin", "cello", "piano", "potato"),
    ("ocean", "sea", "pond", "pencil"),
    ("gold", "silver", "iron", "lettuce"),
    ("rain", "drizzle", "snow", "sofa"),
    ("eagle", "hawk", "chicken", "bus"),
    ("rose", "tulip", "oak", "toaster"),
    ("bread", "toast", "pasta", "guitar"),
    ("king", "prince", "mayor", "lamp"),
    ("doctor", "nurse", "teacher", "brick"),
    ("Mars", "Venus", "Moon", "spoon"),
    ("blue", "navy", "green", "carpet"),
    ("knife", "dagger", "fork", "cloud"),
    ("river", "stream", "lake", "hat"),
    ("coffee", "espresso", "tea", "ladder"),
    ("guitar", "banjo", "drum", "shark"),
    ("winter", "autumn", "summer", "wallet"),
    ("finger", "thumb", "toe", "airplane"),
]

# 30 unambiguous word analogies: (A, B, C, D_true, D_foil)
ANALOGY_WORDS = [
    ("king", "queen", "man", "woman", "chair"),
    ("Paris", "France", "Tokyo", "Japan", "apple"),
    ("hot", "cold", "up", "down", "table"),
    ("dog", "puppy", "cat", "kitten", "hammer"),
    ("bird", "fly", "fish", "swim", "pencil"),
    ("eye", "see", "ear", "hear", "brick"),
    ("sun", "day", "moon", "night", "shoe"),
    ("doctor", "hospital", "teacher", "school", "river"),
    ("big", "small", "fast", "slow", "silver"),
    ("pen", "write", "knife", "cut", "cloud"),
    ("hand", "glove", "foot", "sock", "lamp"),
    ("winter", "snow", "summer", "sun", "fork"),
    ("happy", "sad", "bright", "dark", "train"),
    ("car", "road", "boat", "water", "jacket"),
    ("cow", "milk", "bee", "honey", "desk"),
    ("tree", "leaf", "flower", "petal", "copper"),
    ("author", "book", "painter", "painting", "spoon"),
    ("London", "England", "Rome", "Italy", "banana"),
    ("father", "mother", "brother", "sister", "wrench"),
    ("fire", "hot", "ice", "cold", "sofa"),
    ("baker", "bread", "tailor", "suit", "planet"),
    ("finger", "hand", "toe", "foot", "bus"),
    ("laugh", "joy", "cry", "sorrow", "iron"),
    ("pilot", "plane", "captain", "ship", "carrot"),
    ("grass", "green", "sky", "blue", "hammer"),
    ("sleep", "bed", "eat", "table", "mountain"),
    ("wing", "bird", "fin", "fish", "sweater"),
    ("question", "answer", "problem", "solution", "orange"),
    ("student", "learn", "chef", "cook", "cabinet"),
    ("morning", "breakfast", "evening", "dinner", "drill"),
]


def build_word_abx_50():
    rng = np.random.default_rng(SEED + 101)
    cats = list(WORD_CATS.keys())
    out = []
    for ci, cat in enumerate(cats):
        words = WORD_CATS[cat]
        others = [c for c in cats if c != cat]
        for t in range(5):
            wp = rng.choice(words, size=2, replace=False)
            oc = others[(ci + t) % len(others)]
            wf = str(rng.choice(WORD_CATS[oc]))
            slot_o1 = t % 2
            candA, candB = (str(wp[1]), wf) if slot_o1 == 0 else (wf, str(wp[1]))
            out.append({"class_id": ci, "x": str(wp[0]), "candA": candA, "candB": candB, "true_slot_o1": int(slot_o1)})
    return out


def eval_word_abx_question(inj, tpl, trials, flip_target=False):
    opts = tpl["options"]
    p1 = [inj.render_prompt(tpl, [f" {t['x']}", f" {t['candA']}", f" {t['candB']}"]) for t in trials]
    p2 = [inj.render_prompt(tpl, [f" {t['x']}", f" {t['candB']}", f" {t['candA']}"]) for t in trials]
    p_ns = [inj.render_prompt(tpl, [inj.placeholder] * 3)]
    l1 = inj.score_text_prompts(p1, opts)
    l2 = inj.score_text_prompts(p2, opts)
    ns = inj.score_text_prompts(p_ns, opts)[0]
    y1 = np.array([t["true_slot_o1"] for t in trials], dtype=np.int64)
    if flip_target:
        y1 = 1 - y1
    cids = np.array([t["class_id"] for t in trials], dtype=np.int64)
    m = score_abx_both_orders_metrics(l1[:, 0], l1[:, 1], l2[:, 0], l2[:, 1], y1, cids, ns, n_classes=10)
    # Also compute fraction choosing option 1 (Y) raw across both orders (for irrelevant check!)
    chose_Y_raw = float(0.5 * (np.mean(l1[:, 0] > l1[:, 1]) + np.mean(l2[:, 0] > l2[:, 1])))
    return {
        "paired": m["paired"]["mean"],
        "single_raw": m["single_raw"]["mean"],
        "single_cal": m["single_cal"]["mean"],
        "chose_Y_raw": chose_Y_raw,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODEL_ORDER)
    args = ap.parse_args()

    out_path = V4_DIR / "v4_words_check.json"
    saved = json.loads(out_path.read_text()) if out_path.exists() else {"models": {}, "note": "Words-only prompt verification BEFORE any real audio/vector testing."}

    abx_words = build_word_abx_50()
    t0_all = time.time()

    for mk in args.models:
        t0 = time.time()
        print(f"\n=== [Step 1 Words-Only: {mk}] ===", flush=True)
        model, tok, spec = load_llm_v4(mk)
        try:
            inj = V4Injector(model, tok, placeholder=spec["placeholder"], batch_size=spec["batch_size"])

            # 1. Test 1 families (direct_12 vs xyz_12) on more_like, less_like, irrelevant
            fam_res = {}
            for fam in ["direct_12", "xyz_12"]:
                t_more = build_abx_question_template(fam, TEST1_QUESTIONS["more_like"])
                t_less = build_abx_question_template(fam, TEST1_QUESTIONS["less_like"])
                t_irr = build_abx_question_template(fam, TEST1_QUESTIONS["irrelevant"])
                r_more = eval_word_abx_question(inj, t_more, abx_words, flip_target=False)
                r_less = eval_word_abx_question(inj, t_less, abx_words, flip_target=True)
                r_irr = eval_word_abx_question(inj, t_irr, abx_words, flip_target=False)
                fam_res[fam] = {"more_like": r_more, "less_like": r_less, "irrelevant": r_irr}
                print(
                    f"  family={fam:10s} | more={r_more['paired']*100:.1f}% (raw={r_more['single_raw']*100:.1f}%) "
                    f"| less={r_less['paired']*100:.1f}% (raw={r_less['single_raw']*100:.1f}%) "
                    f"| irrel chose_Y={r_irr['chose_Y_raw']*100:.1f}% (paired_match={r_irr['paired']*100:.1f}%)",
                    flush=True,
                )

            # Pick family maximizing min(more_paired, less_paired, irrel_chose_Y) then sum
            best_fam = max(
                ["direct_12", "xyz_12"],
                key=lambda f: (
                    round(min(fam_res[f]["more_like"]["paired"], fam_res[f]["less_like"]["paired"], fam_res[f]["irrelevant"]["chose_Y_raw"]), 6),
                    round(fam_res[f]["more_like"]["paired"] + fam_res[f]["less_like"]["paired"] + fam_res[f]["irrelevant"]["chose_Y_raw"], 6),
                ),
            )
            print(f"  LOCKED Test 1/2 family: {best_fam}", flush=True)

            # 2. Test 2: all 10 paraphrases on real words
            p_res = {}
            for pid, qtxt in TEST2_PARAPHRASES:
                tpl = build_abx_question_template(best_fam, qtxt)
                p_res[pid] = eval_word_abx_question(inj, tpl, abx_words, flip_target=False)
            print("  Test 2 words-only (10 paraphrases paired):", {k: round(v["paired"] * 100, 1) for k, v in p_res.items()}, flush=True)

            # 3a. Test 3 Between on 30 real-word triples (balanced positions)
            bet_res = {}
            for bname, bcfg in BETWEEN_TEMPLATES.items():
                ps, ys = [], []
                for idx, (lo, mid, hi) in enumerate(BETWEEN_WORDS):
                    mp = idx % 3
                    pair = [lo, hi] if (idx // 3) % 2 == 0 else [hi, lo]
                    slots = [None, None, None]
                    slots[mp] = mid
                    pi = 0
                    for s in range(3):
                        if s != mp:
                            slots[s] = pair[pi]
                            pi += 1
                    ps.append(inj.render_prompt(bcfg, [f" {w}" for w in slots]))
                    ys.append(mp)
                lg = inj.score_text_prompts(ps, bcfg["options"])
                ns = inj.score_text_prompts([inj.render_prompt(bcfg, [inj.placeholder] * 3)], bcfg["options"])[0]
                bet_res[bname] = {
                    "raw": float(tie_aware_hits(lg, ys).mean()),
                    "cal": float(tie_aware_hits(lg - ns[None, :], ys).mean()),
                }
            best_bet = max(BETWEEN_TEMPLATES.keys(), key=lambda k: (round(bet_res[k]["raw"], 6), round(bet_res[k]["cal"], 6)))
            print("  Test 3 BETWEEN words:", bet_res, "-> locked:", best_bet, flush=True)

            # 3b. Test 3 Rank3 on 24 real-word items (balanced across all 6 permutations)
            rk_res = {}
            for rname, rcfg in RANK3_TEMPLATES.items():
                ps, ys = [], []
                for idx, (wx, w1, w2, w3) in enumerate(RANK3_WORDS):
                    pidx = idx % 6
                    perm = RANK3_PERMS[pidx]
                    ordered = [w1, w2, w3]
                    slots = [None, None, None]
                    for rk, sid in enumerate(perm):
                        slots[sid] = ordered[rk]
                    ps.append(inj.render_prompt(rcfg, [f" {wx}", f" {slots[0]}", f" {slots[1]}", f" {slots[2]}"]))
                    ys.append(pidx)
                lg = inj.score_text_prompts(ps, rcfg["options"])
                ns = inj.score_text_prompts([inj.render_prompt(rcfg, [inj.placeholder] * 4)], rcfg["options"])[0]
                rk_res[rname] = {
                    "raw": float(tie_aware_hits(lg, ys).mean()),
                    "cal": float(tie_aware_hits(lg - ns[None, :], ys).mean()),
                }
            best_rk = max(RANK3_TEMPLATES.keys(), key=lambda k: (round(rk_res[k]["cal"], 6), round(rk_res[k]["raw"], 6)))
            print("  Test 3 RANK3 words:", rk_res, "-> locked:", best_rk, flush=True)

            # 3c. Test 3 Analogy on 30 real-word analogies (balanced & BOTH orders)
            an_res = {}
            for aname, acfg in ANALOGY_TEMPLATES.items():
                p1, p2, ys = [], [], []
                for idx, (wa, wb, wc, wt, wf) in enumerate(ANALOGY_WORDS):
                    s1 = idx % 2
                    cA, cB = (wt, wf) if s1 == 0 else (wf, wt)
                    p1.append(inj.render_prompt(acfg, [f" {wa}", f" {wb}", f" {wc}", f" {cA}", f" {cB}"]))
                    p2.append(inj.render_prompt(acfg, [f" {wa}", f" {wb}", f" {wc}", f" {cB}", f" {cA}"]))
                    ys.append(s1)
                l1 = inj.score_text_prompts(p1, acfg["options"])
                l2 = inj.score_text_prompts(p2, acfg["options"])
                ns = inj.score_text_prompts([inj.render_prompt(acfg, [inj.placeholder] * 5)], acfg["options"])[0]
                m = score_abx_both_orders_metrics(l1[:, 0], l1[:, 1], l2[:, 0], l2[:, 1], ys, np.arange(len(ys)), ns)
                an_res[aname] = {"paired": m["paired"]["mean"], "single_raw": m["single_raw"]["mean"]}
            best_an = max(ANALOGY_TEMPLATES.keys(), key=lambda k: (round(an_res[k]["paired"], 6), round(an_res[k]["single_raw"], 6)))
            print("  Test 3 ANALOGY words:", an_res, "-> locked:", best_an, flush=True)

            # Hook parity on every locked template
            hp = {
                "abx": inj.verify_hook_parity(build_abx_question_template(best_fam, TEST1_QUESTIONS["more_like"]), 3),
                "between": inj.verify_hook_parity(BETWEEN_TEMPLATES[best_bet], 3),
                "rank3": inj.verify_hook_parity(RANK3_TEMPLATES[best_rk], 4),
                "analogy": inj.verify_hook_parity(ANALOGY_TEMPLATES[best_an], 5),
            }
            print("  Hook parity max_abs_diff:", hp, flush=True)

            saved["models"][mk] = {
                "repo": spec["repo"],
                "locked_scale_mult": spec["locked_scale_mult"],
                "test1_families": fam_res,
                "chosen_abx_family": best_fam,
                "test2_paraphrases_words": p_res,
                "test3_between_words": bet_res,
                "chosen_between_tpl": best_bet,
                "test3_rank3_words": rk_res,
                "chosen_rank3_tpl": best_rk,
                "test3_analogy_words": an_res,
                "chosen_analogy_tpl": best_an,
                "hook_parity": hp,
                "elapsed_sec": round(time.time() - t0, 1),
            }
            out_path.write_text(json.dumps(saved, indent=2))
        finally:
            unload_llm_v4(model, tok, mk, delete_temp_cache=True)

    print(f"\nALL STEP 1 WORDS-ONLY CHECKS DONE in {time.time()-t0_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
