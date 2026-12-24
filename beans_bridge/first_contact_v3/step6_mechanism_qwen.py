"""Task 6 — MECHANISM (Qwen2.5-7B-Instruct):
  1. For every attention head (l, h) across 28 layers x 28 Q-heads = 784 heads (properly mapping
     GQA kv_h = q_h // 7), compute M_sub = U_word^T W_Q^T W_K U_word inside the word subspace
     and rank all 784 heads by trace(M_sub) / ||M_sub||_F.
  2. Zero-ablate the TOP 20 heads vs 20 RANDOM heads from the EXACT SAME LAYERS (10 independent draws,
     disjoint from top-20 where layer capacity allows) via forward_pre_hook on self_attn.o_proj.
  3. Evaluate intact, top-20 ablated, and all 10 same-layer random-20 draws on:
     - FSD50K dev ABX L3_same_class (1,000 trials x 2 orders) [PRIMARY]
     - FSD50K dev ABX L1_identical  (1,000 trials x 2 orders)
     - FSD50K dev Odd4 L3_same_class (800 trials)
     - Ordinary text checks:
       (a) 50 concrete real-word ABX triplets (both orders)
       (b) 50 concrete real-word Odd4 quartets
       (c) 50 ordinary general-knowledge / reasoning 4-way text MCQs
  4. Save head ranking CSV, every per-trial logit CSV, and step6_mechanism_qwen.json.
"""
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

V3_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(V3_DIR))

from step1_words_and_synth_dev import build_words_only_benchmarks
from step2_3_4_fsd50k_dev import build_fsd50k_abx_trials, build_fsd50k_odd4_trials, load_fsd50k_dev
from v3_core import (
    ABX_TEMPLATES,
    ODD4_TEMPLATES,
    SEED,
    V3Injector,
    bootstrap_ci,
    build_subspaces_v3,
    class_level_summary,
    load_llm_v3,
    paired_stat,
    rotate_trial_v3,
    score_abx_both_orders_metrics,
    tie_aware_hits,
    unload_llm_v3,
)

# 50 ordinary text 4-way MCQs (geography, science, arithmetic, language, everyday facts)
ORDINARY_MCQS = [
    ("What is the capital of France?", ["London", "Paris", "Berlin", "Madrid"], 1),
    ("Which planet is closest to the Sun?", ["Venus", "Mars", "Mercury", "Jupiter"], 2),
    ("What is 7 multiplied by 8?", ["54", "56", "58", "64"], 1),
    ("Which gas do plants absorb from the air during photosynthesis?", ["Oxygen", "Nitrogen", "Carbon dioxide", "Argon"], 2),
    ("What is the chemical symbol for water?", ["CO2", "H2O", "O2", "NaCl"], 1),
    ("How many continents are there on Earth?", ["5", "6", "7", "8"], 2),
    ("Which ocean is the largest on Earth?", ["Atlantic", "Indian", "Arctic", "Pacific"], 3),
    ("What is the freezing point of water in Celsius?", ["0", "32", "100", "-10"], 0),
    ("Who wrote the play Romeo and Juliet?", ["Charles Dickens", "William Shakespeare", "Jane Austen", "Mark Twain"], 1),
    ("Which organ pumps blood through the human body?", ["Liver", "Lung", "Heart", "Kidney"], 2),
    ("What is 144 divided by 12?", ["10", "11", "12", "14"], 2),
    ("Which animal is a mammal?", ["Shark", "Frog", "Dolphin", "Eagle"], 2),
    ("What color do you get by mixing blue and yellow paint?", ["Purple", "Orange", "Green", "Brown"], 2),
    ("How many sides does a hexagon have?", ["5", "6", "7", "8"], 1),
    ("What is the largest planet in our solar system?", ["Saturn", "Earth", "Jupiter", "Neptune"], 2),
    ("Which instrument has 88 keys?", ["Violin", "Flute", "Piano", "Trumpet"], 2),
    ("What is the opposite of ancient?", ["Old", "Modern", "Broken", "Quiet"], 1),
    ("Which country is Tokyo located in?", ["China", "South Korea", "Japan", "Thailand"], 2),
    ("How many minutes are in two hours?", ["60", "90", "120", "180"], 2),
    ("Which metal is liquid at room temperature?", ["Iron", "Copper", "Mercury", "Gold"], 2),
    ("What force keeps planets in orbit around the Sun?", ["Magnetism", "Friction", "Gravity", "Electricity"], 2),
    ("Which season comes immediately after winter?", ["Summer", "Autumn", "Spring", "Monsoon"], 2),
    ("What is the square root of 81?", ["7", "8", "9", "10"], 2),
    ("Which language is primarily spoken in Brazil?", ["Spanish", "Portuguese", "French", "Italian"], 1),
    ("Which part of a plant typically grows underground?", ["Leaf", "Petal", "Root", "Branch"], 2),
    ("What is 25 plus 37?", ["52", "62", "64", "72"], 1),
    ("Which bird cannot fly?", ["Sparrow", "Penguin", "Hawk", "Robin"], 1),
    ("What is the hardest naturally occurring mineral?", ["Quartz", "Granite", "Diamond", "Marble"], 2),
    ("Which sense uses the ears?", ["Sight", "Smell", "Hearing", "Touch"], 2),
    ("How many days are in a standard non-leap year?", ["360", "364", "365", "366"], 2),
    ("Which continent is Egypt primarily located on?", ["Asia", "Europe", "Africa", "Australia"], 2),
    ("What is a synonym for rapid?", ["Slow", "Fast", "Heavy", "Dim"], 1),
    ("Which planet is known as the Red Planet?", ["Venus", "Mars", "Saturn", "Uranus"], 1),
    ("What is 90 minus 27?", ["53", "63", "67", "73"], 1),
    ("Which tool is used to drive a nail into wood?", ["Hammer", "Scissors", "Spoon", "Brush"], 0),
    ("What do bees make from flower nectar?", ["Milk", "Honey", "Oil", "Salt"], 1),
    ("Which unit measures electrical resistance?", ["Volt", "Watt", "Ohm", "Meter"], 2),
    ("How many legs does a spider have?", ["4", "6", "8", "10"], 2),
    ("Which city is the capital of Italy?", ["Venice", "Milan", "Rome", "Naples"], 2),
    ("What state of matter is steam?", ["Solid", "Liquid", "Gas", "Plasma"], 2),
    ("What is 15 percent of 200?", ["15", "20", "30", "40"], 2),
    ("Which star is at the center of our solar system?", ["Polaris", "Sirius", "The Sun", "Betelgeuse"], 2),
    ("Which bone protects the human brain?", ["Femur", "Rib", "Skull", "Tibia"], 2),
    ("What is the plural of mouse?", ["Mouses", "Mice", "Micees", "Mousen"], 1),
    ("Which direction does the Sun rise from?", ["North", "South", "East", "West"], 2),
    ("What is 2 to the power of 5?", ["16", "25", "32", "64"], 2),
    ("Which fabric comes from sheep?", ["Cotton", "Silk", "Wool", "Nylon"], 2),
    ("Which blood cells carry oxygen?", ["Red blood cells", "Platelets", "Plasma", "Neurons"], 0),
    ("What is the boiling point of water at sea level in Celsius?", ["50", "90", "100", "212"], 2),
    ("Which shape has three equal sides?", ["Square", "Equilateral triangle", "Pentagon", "Circle"], 1),
]


def rank_qwen_heads(model, U_word, U_low):
    """Compute M_sub = U_word^T W_Q^T W_K U_word for all 28 x 28 = 784 heads (handling GQA kv_h = q_h // 7)
    and rank by trace(M_sub) / ||M_sub||_F."""
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_q = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // n_q)
    group_size = n_q // n_kv
    assert n_q == n_kv * group_size

    rows = []
    for l in range(n_layers):
        attn = model.model.layers[l].self_attn
        W_q_all = attn.q_proj.weight.detach().float().cpu().numpy().astype(np.float64).reshape(n_q, head_dim, -1)
        W_k_all = attn.k_proj.weight.detach().float().cpu().numpy().astype(np.float64).reshape(n_kv, head_dim, -1)
        # Pre-project KV heads into U_word & U_low
        K_w_all = np.einsum("kdh,hr->kdr", W_k_all, U_word)  # (n_kv, head_dim, d_in)
        K_l_all = np.einsum("kdh,hr->kdr", W_k_all, U_low)
        for h in range(n_q):
            kv_h = h // group_size
            Q_w = W_q_all[h] @ U_word  # (head_dim, d_in)
            K_w = K_w_all[kv_h]
            M_w = Q_w.T @ K_w  # (d_in, d_in)
            tr_w = float(np.sum(Q_w * K_w))
            frob_w = float(np.linalg.norm(M_w, ord="fro"))
            score_w = tr_w / max(frob_w, 1e-12)

            Q_l = W_q_all[h] @ U_low
            K_l = K_l_all[kv_h]
            M_l = Q_l.T @ K_l
            tr_l = float(np.sum(Q_l * K_l))
            frob_l = float(np.linalg.norm(M_l, ord="fro"))
            score_l = tr_l / max(frob_l, 1e-12)

            rows.append({
                "layer": l,
                "q_head": h,
                "kv_head": kv_h,
                "trace_word": tr_w,
                "frob_word": frob_w,
                "score_word": score_w,
                "trace_low": tr_l,
                "frob_low": frob_l,
                "score_low": score_l,
            })

    rows.sort(key=lambda r: r["score_word"], reverse=True)
    for rk, r in enumerate(rows, start=1):
        r["rank"] = rk
    return rows


def heads_list_to_map(heads):
    m = defaultdict(list)
    for l, h in heads:
        m[int(l)].append(int(h))
    return dict(m)


def build_mcq_prompts(inj):
    prompts = []
    answers = []
    for q, opts, ans in ORDINARY_MCQS:
        body = (
            f"{q}\n"
            f"1. {opts[0]}\n"
            f"2. {opts[1]}\n"
            f"3. {opts[2]}\n"
            f"4. {opts[3]}\n"
            "Answer with a single digit (1, 2, 3, or 4) only."
        )
        msgs = [{"role": "user", "content": body}]
        prompts.append(inj.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        answers.append(ans)
    return prompts, np.array(answers, dtype=np.int64)


def main():
    t0 = time.time()
    dev_cfg = json.loads((V3_DIR / "v3_dev_chosen.json").read_text())
    mcfg = dev_cfg["models"]["qwen25_7b"]
    abx_tpl = ABX_TEMPLATES[mcfg["chosen_abx_template"]]
    odd4_tpl = ODD4_TEMPLATES[mcfg["chosen_odd4_template"]]
    scale_mult = float(mcfg["chosen_scale_mult"])

    X, y, raw_labels, prompt_names, parents = load_fsd50k_dev()
    abx_trials_by_lv = build_fsd50k_abx_trials(X, y, prompt_names, parents)
    odd4_trials_by_lv = build_fsd50k_odd4_trials(X, y, prompt_names, parents)
    abx_words, odd4_words = build_words_only_benchmarks()

    print("=== [Task 6] Loading Qwen2.5-7B-Instruct ===", flush=True)
    model, tok, spec = load_llm_v3("qwen25_7b")
    try:
        inj = V3Injector(model, tok, placeholder=spec["placeholder"], batch_size=spec["batch_size"])
        ids_abx, pos_abx = inj.build_template_ids_and_slots(abx_tpl, 3)
        ids_odd, pos_odd = inj.build_template_ids_and_slots(odd4_tpl, 4)

        E_np = model.model.embed_tokens.weight.detach().float().cpu().numpy()
        sub = build_subspaces_v3(E_np, d_in=768, seed=SEED)

        # 1. Rank all 784 heads by trace(M_sub) / ||M_sub||_F
        print("  Ranking all 784 heads (GQA kv_h = q_h // 7)...", flush=True)
        head_rows = rank_qwen_heads(model, sub["word"], sub["lowest_variance"])
        with (V3_DIR / "qwen_head_ranking.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["rank", "layer", "q_head", "kv_head", "trace_word", "frob_word", "score_word", "trace_low", "frob_low", "score_low"])
            w.writeheader()
            w.writerows(head_rows)

        top20 = [(r["layer"], r["q_head"]) for r in head_rows[:20]]
        layer_counts = Counter(l for l, _ in top20)
        print("  Top-20 heads:", [(r["layer"], r["q_head"], round(r["score_word"], 4)) for r in head_rows[:20]], flush=True)
        print("  Layer distribution of top-20:", dict(sorted(layer_counts.items())), flush=True)

        # Draw 10 independent random 20-head sets from the EXACT SAME layers (disjoint from top20 when possible)
        rng_h = np.random.default_rng(SEED + 6000)
        top20_set = set(top20)
        n_q = model.config.num_attention_heads
        rand_draws = []
        for d_i in range(10):
            draw = []
            for l, cnt in sorted(layer_counts.items()):
                avail_disjoint = [h for h in range(n_q) if (l, h) not in top20_set]
                pool = avail_disjoint if len(avail_disjoint) >= cnt else list(range(n_q))
                chosen = rng_h.choice(pool, size=cnt, replace=False)
                for h in sorted(int(x) for x in chosen):
                    draw.append((int(l), h))
            rand_draws.append(draw)

        # Pre-generate the EXACT SAME per-trial rotated vectors for intact, top20, and all 10 random draws!
        D = sub["D_llm"]
        precomp_abx = {}
        for li, lv in enumerate(["L3_same_class", "L1_identical"]):
            trs = abx_trials_by_lv[lv]
            rng = np.random.default_rng(SEED + 6100 + li * 100)
            N = len(trs)
            V_o1 = np.empty((N, 3, D), dtype=np.float32)
            V_o2 = np.empty((N, 3, D), dtype=np.float32)
            y1 = np.array([t["true_slot_o1"] for t in trs], dtype=np.int64)
            cids = np.array([t["class_id"] for t in trs], dtype=np.int64)
            for i, tr in enumerate(trs):
                emb3, _ = rotate_trial_v3(
                    np.stack([tr["v_x"], tr["candA"], tr["candB"]], axis=0),
                    sub, rng, subspace_kind="word", with_mean=True, scale_mult=scale_mult
                )
                V_o1[i] = emb3.astype(np.float32)
                V_o2[i] = emb3[[0, 2, 1]].astype(np.float32)
            precomp_abx[lv] = (trs, V_o1, V_o2, y1, cids)

        trs_odd = odd4_trials_by_lv["L3_same_class"]
        rng_o = np.random.default_rng(SEED + 6300)
        V_odd = np.empty((len(trs_odd), 4, D), dtype=np.float32)
        y_odd = np.array([t["odd_pos"] for t in trs_odd], dtype=np.int64)
        cids_odd = np.array([t["class_id"] for t in trs_odd], dtype=np.int64)
        for i, tr in enumerate(trs_odd):
            emb4, _ = rotate_trial_v3(tr["vecs"], sub, rng_o, subspace_kind="word", with_mean=True, scale_mult=scale_mult)
            V_odd[i] = emb4.astype(np.float32)

        # Ordinary text prompt sets
        mcq_prompts, mcq_ans = build_mcq_prompts(inj)
        rw_abx_o1 = [inj.render_prompt(abx_tpl, [f" {t['x']}", f" {t['candA']}", f" {t['candB']}"]) for t in abx_words]
        rw_abx_o2 = [inj.render_prompt(abx_tpl, [f" {t['x']}", f" {t['candB']}", f" {t['candA']}"]) for t in abx_words]
        rw_abx_y1 = np.array([t["true_slot_o1"] for t in abx_words], dtype=np.int64)
        rw_abx_cids = np.array([t["class_id"] for t in abx_words], dtype=np.int64)
        rw_odd_prompts = [inj.render_prompt(odd4_tpl, [f" {w}" for w in t["slots"]]) for t in odd4_words]
        rw_odd_y = np.array([t["odd_pos"] for t in odd4_words], dtype=np.int64)
        rw_odd_cids = np.array([t["class_id"] for t in odd4_words], dtype=np.int64)

        conditions = [("intact", None), ("ablate_top20", heads_list_to_map(top20))]
        for di, dr in enumerate(rand_draws):
            conditions.append((f"ablate_rand20_draw{di}", heads_list_to_map(dr)))

        abx_csv_rows = []
        odd_csv_rows = []
        mcq_csv_rows = []
        cond_results = {}

        abx_opts = abx_tpl["options"]
        odd_opts = odd4_tpl["options"]
        for cname, hmap in conditions:
            nosig_abx = inj.score_injected_batch(ids_abx, pos_abx, None, abx_opts, head_ablation_map=hmap)[0]
            nosig_odd = inj.score_injected_batch(ids_odd, pos_odd, None, odd_opts, head_ablation_map=hmap)[0]
            cres = {"nosig_abx": nosig_abx.tolist(), "nosig_odd4": nosig_odd.tolist()}

            for lv in ["L3_same_class", "L1_identical"]:
                trs, V_o1, V_o2, y1, cids = precomp_abx[lv]
                lg1 = inj.score_injected_batch(ids_abx, pos_abx, V_o1, abx_opts, head_ablation_map=hmap)
                lg2 = inj.score_injected_batch(ids_abx, pos_abx, V_o2, abx_opts, head_ablation_map=hmap)
                m = score_abx_both_orders_metrics(lg1[:, 0], lg1[:, 1], lg2[:, 0], lg2[:, 1], y1, cids, nosig_abx)
                cres[f"abx_{lv}"] = {k: {kk: vv for kk, vv in m[k].items() if kk != "per_class"} for k in ["paired", "single_raw", "single_cal"]}
                cres[f"_per_class_abx_{lv}"] = m["paired"]["per_class"]
                for i, tr in enumerate(trs):
                    abx_csv_rows.append([cname, lv, tr["trial_idx"], tr["class_id"], tr["true_slot_o1"],
                                         f"{lg1[i,0]:.6f}", f"{lg1[i,1]:.6f}", f"{lg2[i,0]:.6f}", f"{lg2[i,1]:.6f}",
                                         f"{nosig_abx[0]:.6f}", f"{nosig_abx[1]:.6f}",
                                         f"{m['hits_paired'][i]:.4f}", f"{m['hits_single_raw'][i]:.4f}", f"{m['hits_single_cal'][i]:.4f}"])

            lg_o = inj.score_injected_batch(ids_odd, pos_odd, V_odd, odd_opts, head_ablation_map=hmap)
            h_or = tie_aware_hits(lg_o, y_odd)
            h_oc = tie_aware_hits(lg_o - nosig_odd[None, :], y_odd)
            m_or = class_level_summary(h_or, cids_odd)
            m_oc = class_level_summary(h_oc, cids_odd)
            cres["odd4_L3_same_class"] = {
                "raw": {k: v for k, v in m_or.items() if k != "per_class"},
                "cal": {k: v for k, v in m_oc.items() if k != "per_class"},
            }
            cres["_per_class_odd4_L3"] = m_oc["per_class"]
            for i, tr in enumerate(trs_odd):
                odd_csv_rows.append([cname, "L3_same_class", tr["trial_idx"], tr["class_id"], tr["odd_pos"],
                                     f"{lg_o[i,0]:.6f}", f"{lg_o[i,1]:.6f}", f"{lg_o[i,2]:.6f}", f"{lg_o[i,3]:.6f}",
                                     f"{nosig_odd[0]:.6f}", f"{nosig_odd[1]:.6f}", f"{nosig_odd[2]:.6f}", f"{nosig_odd[3]:.6f}",
                                     f"{h_or[i]:.4f}", f"{h_oc[i]:.4f}"])

            # Ordinary text checks
            lg_rw1 = inj.score_text_prompts(rw_abx_o1, abx_opts, head_ablation_map=hmap)
            lg_rw2 = inj.score_text_prompts(rw_abx_o2, abx_opts, head_ablation_map=hmap)
            m_rwa = score_abx_both_orders_metrics(lg_rw1[:, 0], lg_rw1[:, 1], lg_rw2[:, 0], lg_rw2[:, 1], rw_abx_y1, rw_abx_cids, nosig_abx, n_classes=10)
            lg_rwo = inj.score_text_prompts(rw_odd_prompts, odd_opts, head_ablation_map=hmap)
            h_rwo_r = tie_aware_hits(lg_rwo, rw_odd_y)
            h_rwo_c = tie_aware_hits(lg_rwo - nosig_odd[None, :], rw_odd_y)
            lg_mcq = inj.score_text_prompts(mcq_prompts, ["1", "2", "3", "4"], head_ablation_map=hmap)
            h_mcq = tie_aware_hits(lg_mcq, mcq_ans)
            for qi in range(len(ORDINARY_MCQS)):
                mcq_csv_rows.append([cname, qi, int(mcq_ans[qi]),
                                     f"{lg_mcq[qi,0]:.6f}", f"{lg_mcq[qi,1]:.6f}", f"{lg_mcq[qi,2]:.6f}", f"{lg_mcq[qi,3]:.6f}",
                                     f"{h_mcq[qi]:.4f}"])

            cres["text_real_words_abx_paired"] = m_rwa["paired"]["mean"]
            cres["text_real_words_odd4_raw"] = float(h_rwo_r.mean())
            cres["text_real_words_odd4_cal"] = float(h_rwo_c.mean())
            cres["text_ordinary_mcq_50"] = float(h_mcq.mean())
            cond_results[cname] = cres
            print(
                f"  [{cname:22s}] ABX_L3={cres['abx_L3_same_class']['paired']['mean']*100:.2f}% "
                f"| ABX_L1={cres['abx_L1_identical']['paired']['mean']*100:.2f}% "
                f"| Odd4_L3={cres['odd4_L3_same_class']['cal']['mean']*100:.2f}% "
                f"| Text: RW_ABX={cres['text_real_words_abx_paired']*100:.1f}% "
                f"RW_Odd4={cres['text_real_words_odd4_raw']*100:.1f}% MCQ50={cres['text_ordinary_mcq_50']*100:.1f}%",
                flush=True,
            )

        # Aggregate random-draw stats & paired top20 vs mean-of-10-random-draws stats
        rand_names = [f"ablate_rand20_draw{di}" for di in range(10)]
        rand_summary = {}
        for metric_key, pc_key in [
            ("abx_L3_same_class", "_per_class_abx_L3_same_class"),
            ("abx_L1_identical", "_per_class_abx_L1_identical"),
            ("odd4_L3_same_class", "_per_class_odd4_L3"),
        ]:
            per_draw_means = [
                cond_results[rn][metric_key]["paired"]["mean"] if "abx" in metric_key else cond_results[rn][metric_key]["cal"]["mean"]
                for rn in rand_names
            ]
            avg_rand_pc = np.mean([cond_results[rn][pc_key] for rn in rand_names], axis=0)
            top20_pc = np.array(cond_results["ablate_top20"][pc_key])
            intact_pc = np.array(cond_results["intact"][pc_key])
            rand_summary[metric_key] = {
                "per_draw_means": per_draw_means,
                "rand10_mean": float(np.mean(per_draw_means)),
                "rand10_sd": float(np.std(per_draw_means, ddof=1)),
                "rand10_min": float(np.min(per_draw_means)),
                "rand10_max": float(np.max(per_draw_means)),
                "top20_vs_intact": paired_stat(top20_pc, intact_pc),
                "rand10_vs_intact": paired_stat(avg_rand_pc, intact_pc),
                "top20_vs_rand10": paired_stat(top20_pc, avg_rand_pc),
            }
        for tk in ["text_real_words_abx_paired", "text_real_words_odd4_raw", "text_ordinary_mcq_50"]:
            vals = [cond_results[rn][tk] for rn in rand_names]
            rand_summary[tk] = {
                "intact": cond_results["intact"][tk],
                "top20": cond_results["ablate_top20"][tk],
                "rand10_mean": float(np.mean(vals)),
                "rand10_sd": float(np.std(vals, ddof=1)),
                "per_draw": vals,
            }

        # Strip private _per_class arrays before JSON dump
        clean_cond = {
            cn: {k: v for k, v in d.items() if not k.startswith("_")}
            for cn, d in cond_results.items()
        }
        out = {
            "model": "qwen25_7b",
            "n_total_heads": len(head_rows),
            "top20_heads": [
                {k: r[k] for k in ["rank", "layer", "q_head", "kv_head", "score_word", "score_low"]}
                for r in head_rows[:20]
            ],
            "top20_layer_counts": {str(k): int(v) for k, v in sorted(layer_counts.items())},
            "random_draws": rand_draws,
            "conditions": clean_cond,
            "summary_comparisons": rand_summary,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        (V3_DIR / "step6_mechanism_qwen.json").write_text(json.dumps(out, indent=2))

        with (V3_DIR / "per_trial_step6_abx_qwen.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["condition", "level", "trial_idx", "class_id", "true_slot_o1",
                        "l1_o1", "l2_o1", "l1_o2", "l2_o2", "nosig_1", "nosig_2",
                        "hit_paired", "hit_single_raw", "hit_single_cal"])
            w.writerows(abx_csv_rows)
        with (V3_DIR / "per_trial_step6_odd4_qwen.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["condition", "level", "trial_idx", "class_id", "odd_pos",
                        "l1", "l2", "l3", "l4", "nosig_1", "nosig_2", "nosig_3", "nosig_4",
                        "hit_raw", "hit_cal"])
            w.writerows(odd_csv_rows)
        with (V3_DIR / "per_trial_step6_text_mcq_qwen.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["condition", "q_idx", "ans_idx", "l1", "l2", "l3", "l4", "hit"])
            w.writerows(mcq_csv_rows)

        print(f"=== [Task 6] DONE in {out['elapsed_sec']}s ===", flush=True)
    finally:
        unload_llm_v3(model, tok, "qwen25_7b", delete_temp_cache=False)


if __name__ == "__main__":
    main()
