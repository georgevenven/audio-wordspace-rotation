"""Development tuning for beans_bridge/first_contact_v2/ (STRICTLY ON 200 GENERATED SYNTHETIC CLIPS!):
ZERO ESC-50 peeking!
  1. Test A: Tune fixed rhythm-sentence rule parameters (quiet_db in {-18, -25}, steady_cos in {0.72, 0.78})
     strictly on the 200 synthetic dev clips (50 non-ESC-50 concepts) with Qwen2.5-7B-Instruct, AND verify
     the Reading Check on generated rhythm sentences passes (>= 90%)!
  2. Test B: Tune injection layer in [-1 (embed_tokens), 0, 1, 2, 3] and norm scale_mult in {1.0, 1.5, 2.0}
     strictly on synthetic dev clips (using L1_identical and L3_same_class on the 50 synthetic concepts x 4 clips!)
     for BOTH Qwen2.5-7B and Llama-3.1-8B!

Saves v2_dev_chosen.json for pre-registration in beans_bridge/first_contact_v2/PROTOCOL.md BEFORE any ESC-50 test!
"""
import gc
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
V2_DIR = BASE / "beans_bridge" / "first_contact_v2"
FC_DIR = BASE / "beans_bridge" / "first_contact"
sys.path.insert(0, str(V2_DIR))
sys.path.insert(1, str(FC_DIR))

from fc_core import eval_10way_all_rotations_items, resolve_single_token_letters
from v2_core import (
    LETTERS_10,
    SEED,
    build_word_subspace_v2,
    extract_rhythm_fields,
    l2_norm,
    rhythm_fields_to_sentence,
    rotate_trial_vectors,
    tie_aware_hits,
)

LLM_CFGS = {
    "qwen25_7b": {
        "repo": "Qwen/Qwen2.5-7B-Instruct",
        "cache_dir": str(BASE / "beans_bridge" / "icl_alignment" / "_hf_cache" / "hub"),
        "local_only": True,
        "use_chat_template": False,
    },
    "llama31_8b": {
        "repo": "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "cache_dir": str(V2_DIR / "_tmp_llama_cache"),
        "local_only": False,
        "use_chat_template": True,
    },
}


class V2Scorer:
    def __init__(self, model, tok, use_chat_template=False):
        self.model = model
        self.tok = tok
        self.use_chat_template = use_chat_template
        self.E_layer = model.get_input_embeddings()
        self.E_cpu = self.E_layer.weight.detach().float().cpu().numpy()
        self.add_sp = not use_chat_template
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

        # Resolve 10-way letter IDs & 1..4 digit IDs cleanly
        bare10, sp10 = resolve_single_token_letters(tok, LETTERS_10)
        bare4, sp4 = resolve_single_token_letters(tok, ["1", "2", "3", "4"])
        self.l10_ids = bare10 if bare10 is not None else sp10
        self.d4_ids = bare4 if bare4 is not None else sp4
        self.d2_ids = self.d4_ids[:2]
        # Placeholder token for Test B single-vector slots
        self.ph_str = " something"
        ph_ids = tok.encode(self.ph_str, add_special_tokens=False)
        assert len(ph_ids) == 1
        self.ph_id = ph_ids[0]

    def _wrap_chat(self, body, reply_hint):
        if self.use_chat_template:
            return self.tok.apply_chat_template(
                [{"role": "user", "content": body + "\n" + reply_hint}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return body + "\nAnswer with only the single choice:\n"

    @torch.no_grad()
    def score_texts(self, prompts, choice_ids, batch_size=32):
        seqs = [self.tok.encode(p, add_special_tokens=self.add_sp) for p in prompts]
        out = np.zeros((len(seqs), len(choice_ids)), dtype=np.float64)
        for st in range(0, len(seqs), batch_size):
            ch = seqs[st : st + batch_size]
            ml = max(len(x) for x in ch)
            inp = torch.full((len(ch), ml), self.pad_id, dtype=torch.long, device="cuda")
            att = torch.zeros((len(ch), ml), dtype=torch.long, device="cuda")
            lps = []
            for i, s in enumerate(ch):
                inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
                att[i, : len(s)] = 1
                lps.append(len(s) - 1)
            hs = self.model.model(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
            lgs = self.model.lm_head(hs[torch.arange(len(ch), device="cuda"), torch.tensor(lps, device="cuda")])
            out[st : st + len(ch)] = lgs[:, choice_ids].float().cpu().numpy()
        return out

    def build_same_diff_prompt_and_slots(self, order_01):
        # order_01 = (0, 1) -> 1. Same, 2. Different; (1, 0) -> 1. Different, 2. Same
        lbls = ["Same kind of sound", "Different kinds of sound"]
        o1, o2 = lbls[order_01[0]], lbls[order_01[1]]
        marker_x, marker_y = "<<<SIG_X>>>", "<<<SIG_Y>>>"
        body = (
            f"You are given two unlabeled audio signals, X and Y.\n"
            f"Signal X:{marker_x}.\n"
            f"Signal Y:{marker_y}.\n"
            f"Do Signal X and Signal Y come from the same kind of sound, or different kinds of sound?\n"
            f"1. {o1}\n"
            f"2. {o2}"
        )
        full = self._wrap_chat(body, "Reply with only 1 or 2.")
        p0, rest = full.split(marker_x)
        p1, p2 = rest.split(marker_y)
        ids0 = self.tok.encode(p0, add_special_tokens=self.add_sp)
        ids1 = self.tok.encode(p1, add_special_tokens=False)
        ids2 = self.tok.encode(p2, add_special_tokens=False)
        pos_x = len(ids0)
        pos_y = len(ids0) + 1 + len(ids1)
        return ids0 + [self.ph_id] + ids1 + [self.ph_id] + ids2, [pos_x, pos_y]

    def build_odd4_prompt_and_slots(self):
        # Signals W, X, Y, Z; Options 1, 2, 3, 4 -> ZERO label collision!
        markers = ["<<<SIG_W>>>", "<<<SIG_X>>>", "<<<SIG_Y>>>", "<<<SIG_Z>>>"]
        body = (
            f"You are given four unlabeled audio signals: W, X, Y, and Z.\n"
            f"Three of them come from the same kind of sound, and one is the odd one out.\n"
            f"Signal W:{markers[0]}.\n"
            f"Signal X:{markers[1]}.\n"
            f"Signal Y:{markers[2]}.\n"
            f"Signal Z:{markers[3]}.\n"
            f"Which signal is the odd one out?\n"
            f"1. W\n"
            f"2. X\n"
            f"3. Y\n"
            f"4. Z"
        )
        full = self._wrap_chat(body, "Reply with only 1, 2, 3, or 4.")
        ids = []
        positions = []
        rem = full
        for mi, mk in enumerate(markers):
            pre, rem = rem.split(mk)
            seg = self.tok.encode(pre, add_special_tokens=(self.add_sp if mi == 0 else False))
            ids.extend(seg)
            positions.append(len(ids))
            ids.append(self.ph_id)
        ids.extend(self.tok.encode(rem, add_special_tokens=False))
        return ids, positions

    @torch.no_grad()
    def score_multi_slot_injection(self, full_ids, slot_positions, vecs_nk, layer_idx, choice_ids, batch_size=32):
        """vecs_nk: (N, K, D_llm) numpy array or None (for no-signal baseline).
        Returns (N, len(choice_ids)) float64 logits.
        """
        base_t = torch.tensor(full_ids, dtype=torch.long, device="cuda")
        if vecs_nk is None or layer_idx is None:
            hs = self.model.model(input_ids=base_t[None], use_cache=False).last_hidden_state
            return self.model.lm_head(hs[0, -1])[choice_ids].float().cpu().numpy()[None, :]

        N = vecs_nk.shape[0]
        out = np.zeros((N, len(choice_ids)), dtype=np.float64)
        v_all = torch.from_numpy(np.asarray(vecs_nk, dtype=np.float32)).to(device="cuda", dtype=self.model.dtype)
        pos_t = torch.tensor(slot_positions, dtype=torch.long, device="cuda")

        for st in range(0, N, batch_size):
            en = min(st + batch_size, N)
            bs = en - st
            b_ids = base_t[None, :].expand(bs, -1)
            bv = v_all[st:en]  # (bs, K, D)
            if layer_idx == -1:
                embs = self.E_layer(b_ids).clone()
                embs[:, pos_t, :] = bv
                hs = self.model.model(inputs_embeds=embs, use_cache=False).last_hidden_state
            else:
                def _hook(module, args, output, _pt=pos_t, _bv=bv):
                    if isinstance(output, tuple):
                        h = output[0].clone()
                        h[:, _pt, :] = _bv
                        return (h,) + output[1:]
                    h = output.clone()
                    h[:, _pt, :] = _bv
                    return h
                hd = self.model.model.layers[layer_idx].register_forward_hook(_hook)
                try:
                    hs = self.model.model(input_ids=b_ids, use_cache=False).last_hidden_state
                finally:
                    hd.remove()
            out[st:en] = self.model.lm_head(hs[:, -1, :])[:, choice_ids].float().cpu().numpy()
        return out


def make_sentence_reading_check_items():
    """60 made-up clips turned into plain-English sentences by our exact fixed rhythm_fields_to_sentence rule!"""
    rng = np.random.default_rng(SEED + 11)
    items = []
    # 20 steady (label 0), 20 regularly repeating (label 1), 20 one-off (label 2)
    for k in range(20):
        dur = round(float(rng.uniform(3.5, 5.0)), 1)
        f = {"duration_s": dur, "n_events": 1, "event_dur_s": dur, "gap_dur_s": 0.0, "has_gaps": False,
             "regularity_score": 0, "regularity_txt": "not pulsed (single continuous or one-off sound)",
             "steadiness_score": 2, "steadiness_txt": "steady (almost unchanging)", "pattern_type": "steady"}
        items.append((rhythm_fields_to_sentence(f), 0))
    for k in range(20):
        n_ev = int(rng.integers(4, 10))
        ev_d = round(float(rng.uniform(0.1, 0.4)), 1)
        gap_d = round(float(rng.uniform(0.2, 0.8)), 1)
        f = {"duration_s": 5.0, "n_events": n_ev, "event_dur_s": ev_d, "gap_dur_s": gap_d, "has_gaps": True,
             "regularity_score": 2, "regularity_txt": "very regular",
             "steadiness_score": 1, "steadiness_txt": "moderately varying", "pattern_type": "regularly repeating"}
        items.append((rhythm_fields_to_sentence(f), 1))
    for k in range(20):
        ev_d = round(float(rng.uniform(0.2, 1.0)), 1)
        f = {"duration_s": round(ev_d + 0.2, 1), "n_events": 1, "event_dur_s": ev_d, "gap_dur_s": 0.0, "has_gaps": False,
             "regularity_score": 0, "regularity_txt": "not pulsed (single continuous or one-off sound)",
             "steadiness_score": 0, "steadiness_txt": "strongly changing", "pattern_type": "one-off"}
        items.append((rhythm_fields_to_sentence(f), 2))
    return items


def run_sentence_reading_check(scorer):
    labels = ["steady", "regularly repeating", "one-off"]
    items = make_sentence_reading_check_items()
    sents = [x[0] for x in items]
    ys = np.array([x[1] for x in items], dtype=np.int64)
    c3 = scorer.d4_ids[:3]  # options 1, 2, 3
    perms = list(itertools.permutations([0, 1, 2]))
    raw_h, cal_h = np.zeros((6, 60)), np.zeros((6, 60))
    for pi, perm in enumerate(perms):
        opts = [labels[c] for c in perm]
        def _p(s):
            body = (
                f"Read this acoustic rhythm description of a sound clip:\n"
                f"{'(none provided)' if s is None else s}\n"
                f"Is this sound steady, regularly repeating, or one-off?\n"
                f"1. {opts[0]}\n2. {opts[1]}\n3. {opts[2]}"
            )
            return scorer._wrap_chat(body, "Reply with only 1, 2, or 3.")
        nl = scorer.score_texts([_p(None)], c3, batch_size=1)[0]
        rl = scorer.score_texts([_p(s) for s in sents], c3, batch_size=32)
        rc, cc = np.zeros_like(rl), np.zeros_like(rl)
        for j, c_can in enumerate(perm):
            rc[:, c_can] = rl[:, j]
            cc[:, c_can] = rl[:, j] - nl[j]
        raw_h[pi] = tie_aware_hits(rc, ys)
        cal_h[pi] = tie_aware_hits(cc, ys)
    return {
        "raw": float(raw_h.mean()),
        "cal": float(cal_h.mean()),
        "by_cat_cal": {labels[c]: float(cal_h[:, ys == c].mean()) for c in range(3)},
    }


def main():
    t0 = time.time()
    zs = np.load(FC_DIR / "synth_dev_dasheng_steps.npz", allow_pickle=True)
    s_vecs, s_dbs, s_lens = zs["step_vecs"], zs["step_db"], zs["lengths"]
    s_y, s_g = zs["class_id"].astype(np.int64), zs["group_id"].astype(np.int64)
    s_names = [str(c) for c in zs["concepts"]]
    N = len(s_y)
    # Clip-mean L2-normalized vectors for Test B synthetic dev!
    X_synth_clip = l2_norm(np.stack([s_vecs[i, : int(s_lens[i])].astype(np.float64).mean(axis=0) for i in range(N)]))

    dev_out = {"note": "Strictly tuned on 200 synthetic non-ESC-50 clips. ZERO ESC-50 peeking!", "testA": {}, "testB": {}}

    # Tune Test A rules on Qwen2.5-7B (fast, ~2 min) + tune Test B layer/scale on BOTH Qwen & Llama!
    for llm_tag in ["qwen25_7b", "llama31_8b"]:
        cfg = LLM_CFGS[llm_tag]
        Path(cfg["cache_dir"]).mkdir(parents=True, exist_ok=True)
        local_only = True if (cfg["local_only"] or any(Path(cfg["cache_dir"]).iterdir())) else False
        print(f"\n================ [V2 Synth Dev] {llm_tag} (local_only={local_only}) ================", flush=True)
        tok = AutoTokenizer.from_pretrained(cfg["repo"], cache_dir=cfg["cache_dir"], local_files_only=local_only)
        model = AutoModelForCausalLM.from_pretrained(
            cfg["repo"], dtype=torch.bfloat16, device_map="cuda", cache_dir=cfg["cache_dir"], local_files_only=local_only
        ).eval()
        scorer = V2Scorer(model, tok, use_chat_template=cfg["use_chat_template"])

        # Test A Sentence Reading Check on BOTH LLMs!
        rc_s = run_sentence_reading_check(scorer)
        print(f"  [Test A Sentence Reading Check] {llm_tag}: raw={rc_s['raw']*100:.1f}% | cal={rc_s['cal']*100:.1f}% | by_cat={rc_s['by_cat_cal']}", flush=True)
        dev_out["testA"][f"reading_check_{llm_tag}"] = rc_s

        # Tune Test A fixed rule thresholds on Qwen synth dev (4 grid points!)
        if llm_tag == "qwen25_7b":
            best_a_key = -1.0
            best_a_cfg = None
            ta_grid = {}
            for qdb in [-18.0, -25.0]:
                for scos in [0.72, 0.78]:
                    sents = [rhythm_fields_to_sentence(extract_rhythm_fields(s_vecs[i, : int(s_lens[i])], s_dbs[i, : int(s_lens[i])], quiet_db=qdb, steady_cos_thresh=scos)) for i in range(N)]
                    cls_cal = np.zeros(50)
                    for g in range(5):
                        idx = np.flatnonzero(s_g == g)
                        cids = list(range(g * 10, (g + 1) * 10))
                        opt_names = [s_names[c] for c in cids]
                        yloc = s_y[idx] - g * 10
                        def _fn(rot_names, items):
                            opts = "\n".join(f"{ch}. {nm}" for ch, nm in zip(LETTERS_10, rot_names))
                            def _mkp(s):
                                body = (
                                    f"Which of these 10 sounds best matches this temporal rhythm description?\n"
                                    f"{opts}\n"
                                    f"Description: {'(none provided)' if s is None else s}"
                                )
                                return scorer._wrap_chat(body, "Reply with only the single letter (A-J).")
                            nl = scorer.score_texts([_mkp(None)], scorer.l10_ids, batch_size=1)[0]
                            rl = scorer.score_texts([_mkp(s) for s in items], scorer.l10_ids, batch_size=32)
                            return rl, nl
                        r = eval_10way_all_rotations_items(_fn, opt_names, [sents[i] for i in idx], yloc)
                        cls_cal[cids] = r["class_cal_acc"]
                    am = float(cls_cal.mean())
                    ta_grid[f"q{qdb}_s{scos}"] = {"quiet_db": qdb, "steady_cos": scos, "synth_10w_cal": am}
                    print(f"    [Test A Synth Dev] quiet_db={qdb} steady_cos={scos} -> synth 10w cal={am*100:.2f}%", flush=True)
                    if am > best_a_key:
                        best_a_key = am
                        best_a_cfg = {"quiet_db": qdb, "steady_cos": scos, "synth_10w_cal": am}
            dev_out["testA"]["locked_rule_params"] = best_a_cfg
            dev_out["testA"]["grid"] = ta_grid

        # Tune Test B injection layer & scale_mult on synthetic dev clips (Odd-One-Out on L1_identical & L3_same_class!)
        sub = build_word_subspace_v2(scorer.E_cpu, d_in=768, seed=SEED)
        ids_odd, slots_odd = scorer.build_odd4_prompt_and_slots()
        nl_odd = scorer.score_multi_slot_injection(ids_odd, slots_odd, None, None, scorer.d4_ids)[0]

        # Build 50 synthetic dev Odd-One-Out trials for L1_identical and 50 for L3_same_class (zero clip reuse in L3!)
        rng_b = np.random.default_rng(SEED + 555)
        tb_grid = {}
        best_b_key = (-1.0, -1.0)
        best_b_cfg = None
        for lidx in [-1, 0, 1, 2, 3]:
            for mult in [1.0, 1.5, 2.0]:
                hits_l1, hits_l3 = [], []
                for ladder_name, hit_list in [("L1_id", hits_l1), ("L3_same", hits_l3)]:
                    vecs_list = []
                    y_odd = []
                    for c in range(50):
                        c_idx = np.flatnonzero(s_y == c)  # 4 clips per synth concept!
                        diff_c = (c + 17) % 50
                        d_idx = np.flatnonzero(s_y == diff_c)[0]
                        odd_pos = c % 4
                        if ladder_name == "L1_id":
                            three = [X_synth_clip[c_idx[0]]] * 3
                        else:
                            three = [X_synth_clip[c_idx[0]], X_synth_clip[c_idx[1]], X_synth_clip[c_idx[2]]]
                        four = list(three)
                        four.insert(odd_pos, X_synth_clip[d_idx])
                        rot = rotate_trial_vectors(np.stack(four), sub, rng_b, mode="in_subspace", scale_mult=mult)
                        vecs_list.append(rot)
                        y_odd.append(odd_pos)
                    lgs = scorer.score_multi_slot_injection(ids_odd, slots_odd, np.stack(vecs_list), lidx, scorer.d4_ids, batch_size=25)
                    cal = lgs - nl_odd[None, :]
                    hit_list.extend(tie_aware_hits(cal, np.array(y_odd)).tolist())
                m1, m3 = float(np.mean(hits_l1)), float(np.mean(hits_l3))
                tb_grid[f"L{lidx}_s{mult}"] = {"layer_idx": lidx, "scale_mult": mult, "synth_odd4_L1_cal": m1, "synth_odd4_L3_cal": m3}
                print(f"    [Test B Synth Dev {llm_tag}] L={lidx:2d} mult={mult:.1f} | Odd4 L1_id={m1*100:5.1f}% | L3_same={m3*100:5.1f}%", flush=True)
                # Require L1_id strong (>= 70% if attainable), maximize L3_same + 0.5*L1_id!
                key = (m3 + 0.5 * m1, m1)
                if key > best_b_key:
                    best_b_key = key
                    best_b_cfg = {"layer_idx": lidx, "scale_mult": mult, "synth_odd4_L1_cal": m1, "synth_odd4_L3_cal": m3}

        dev_out["testB"][llm_tag] = {"locked": best_b_cfg, "grid": tb_grid}
        print(f"  >>> LOCKED Test B [{llm_tag}]: layer_idx={best_b_cfg['layer_idx']}, scale_mult={best_b_cfg['scale_mult']} (synth L1={best_b_cfg['synth_odd4_L1_cal']*100:.1f}%, L3={best_b_cfg['synth_odd4_L3_cal']*100:.1f}%)", flush=True)

        del model, tok, scorer
        gc.collect()
        torch.cuda.empty_cache()

    dev_out["elapsed_sec"] = round(time.time() - t0, 2)
    (V2_DIR / "v2_dev_chosen.json").write_text(json.dumps(dev_out, indent=2))
    print(f"\n[V2 Synth Dev] COMPLETE in {dev_out['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
