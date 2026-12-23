"""Phase 1: Extract all 29 Qwen2.5-7B-Instruct layer representations for ESC-50 classes
and run Hook Parity + Oracle Text-Injection Sanity Check on SEEN classes of Split 0.
"""
import json
import os
import time
from pathlib import Path

BASE_DIR = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT_DIR = BASE_DIR / "beans_bridge" / "zero_example_align"
HF_CACHE = BASE_DIR / "beans_bridge" / "icl_alignment" / "_hf_cache"

os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_REPO = "Qwen/Qwen2.5-7B-Instruct"
FEATS_PATH = BASE_DIR / "esc" / "feats.npz"


def load_classes():
    z = np.load(FEATS_PATH, allow_pickle=True)
    classes = [str(c).replace("_", " ") for c in z["classes"]]
    assert len(classes) == 50
    return classes


def extract_all_29_layers(model, tok, classes):
    """Extract embed_tokens + layers[0..27] for all 50 classes under both prompt_ctx and standalone."""
    t0 = time.time()
    n_layers = model.config.num_hidden_layers
    assert n_layers == 28, f"Expected 28 layers, got {n_layers}"
    d_model = model.config.hidden_size
    E_weight = model.get_input_embeddings().weight.detach().float().cpu().numpy()  # (V, D)

    prompt_prefix = "You hear a single sound:"
    standalone_prefix = "The sound of"
    p_pref_ids = tok.encode(prompt_prefix, add_special_tokens=False)
    s_pref_ids = tok.encode(standalone_prefix, add_special_tokens=False)

    prompt_ctx = np.zeros((n_layers + 1, len(classes), d_model), dtype=np.float32)
    prompt_ctx_embed_last = np.zeros((len(classes), d_model), dtype=np.float32)
    standalone = np.zeros((n_layers + 1, len(classes), d_model), dtype=np.float32)
    standalone_embed_last = np.zeros((len(classes), d_model), dtype=np.float32)
    token_counts = np.zeros(len(classes), dtype=np.int64)
    class_tokens_info = []

    with torch.no_grad():
        for ci, cname in enumerate(classes):
            # 1) prompt_ctx: "You hear a single sound: " + cname
            p_full = tok.encode(f"{prompt_prefix} {cname}", add_special_tokens=False)
            assert p_full[: len(p_pref_ids)] == p_pref_ids, (
                f"Prefix mismatch for {cname}: {p_full[:len(p_pref_ids)]} vs {p_pref_ids}"
            )
            p_cname_ids = p_full[len(p_pref_ids) :]
            token_counts[ci] = len(p_cname_ids)
            class_tokens_info.append(
                dict(
                    idx=ci,
                    name=cname,
                    n_tokens=len(p_cname_ids),
                    tokens=[tok.decode([tid]) for tid in p_cname_ids],
                )
            )
            prompt_ctx[0, ci] = E_weight[p_cname_ids].mean(axis=0)
            prompt_ctx_embed_last[ci] = E_weight[p_cname_ids[-1]]

            inp_p = torch.tensor([p_full], dtype=torch.long, device=model.device)
            out_p = model(input_ids=inp_p, output_hidden_states=True, use_cache=False)
            # hidden_states[0] is embed_tokens output, hidden_states[l+1] is output of layers[l]
            for l in range(n_layers):
                prompt_ctx[l + 1, ci] = out_p.hidden_states[l + 1][0, -1, :].float().cpu().numpy()

            # 2) standalone: "The sound of " + cname
            s_full = tok.encode(f"{standalone_prefix} {cname}", add_special_tokens=False)
            assert s_full[: len(s_pref_ids)] == s_pref_ids, (
                f"Standalone prefix mismatch for {cname}"
            )
            s_cname_ids = s_full[len(s_pref_ids) :]
            standalone[0, ci] = E_weight[s_cname_ids].mean(axis=0)
            standalone_embed_last[ci] = E_weight[s_cname_ids[-1]]

            inp_s = torch.tensor([s_full], dtype=torch.long, device=model.device)
            out_s = model(input_ids=inp_s, output_hidden_states=True, use_cache=False)
            for l in range(n_layers):
                standalone[l + 1, ci] = out_s.hidden_states[l + 1][0, -1, :].float().cpu().numpy()

    layer_names = ["embed_tokens"] + [f"L{l}" for l in range(n_layers)]
    save_path = OUT_DIR / "all_layers_class_reps.npz"
    np.savez(
        save_path,
        prompt_ctx=prompt_ctx,
        prompt_ctx_embed_last=prompt_ctx_embed_last,
        standalone=standalone,
        standalone_embed_last=standalone_embed_last,
        class_names=np.array(classes),
        token_counts=token_counts,
        layer_names=np.array(layer_names),
    )
    n_single = int(np.sum(token_counts == 1))
    n_multi = int(np.sum(token_counts > 1))
    print(
        f"[phase1] Extracted all 29 layers for 50 classes in {time.time()-t0:.1f}s -> {save_path}\n"
        f"         Single-token classes: {n_single}/50, Multi-token classes: {n_multi}/50 "
        f"(max tokens={int(token_counts.max())})",
        flush=True,
    )
    return dict(
        prompt_ctx=prompt_ctx,
        prompt_ctx_embed_last=prompt_ctx_embed_last,
        standalone=standalone,
        standalone_embed_last=standalone_embed_last,
        token_counts=token_counts,
        class_tokens_info=class_tokens_info,
        layer_names=layer_names,
    )


def make_layer_injection_hook(pos, vec_tensor):
    """Forward hook for model.model.layers[L] that replaces hidden state at token `pos`."""
    # vec_tensor: (B, D) or (D,) in model dtype on model device
    def hook_fn(module, inputs, output):
        if isinstance(output, tuple):
            hs = output[0].clone()
            if vec_tensor.ndim == 1:
                hs[:, pos, :] = vec_tensor
            else:
                hs[:, pos, :] = vec_tensor
            return (hs,) + output[1:]
        else:
            hs = output.clone()
            hs[:, pos, :] = vec_tensor
            return hs

    return hook_fn


def build_prompt_a(placeholder_str, option_names, answer_suffix="Answer with only the letter:"):
    letters = "ABCDEFGHIJ"
    opts = "\n".join(f"{letters[i]}. {name}" for i, name in enumerate(option_names))
    return (
        f"You hear a single sound:{placeholder_str}.\n"
        f"Which of the following 10 sounds is this?\n"
        f"{opts}\n"
        f"{answer_suffix}"
    )


def build_prompt_b_prefix(placeholder_str, option_names):
    opts = ", ".join(option_names)
    return (
        f"You hear a single sound:{placeholder_str}.\n"
        f"Possible sounds: {opts}.\n"
        f"The sound is"
    )


def find_placeholder_pos(tok, prefix_str, full_ids):
    pref_ids = tok.encode(prefix_str, add_special_tokens=False)
    assert full_ids[: len(pref_ids)] == pref_ids, "Prefix tokenization shifted!"
    return len(pref_ids)


def check_hook_parity(model, tok, classes, token_counts):
    """Verify exact 0.00e+00 max logit diff for input embedding & hidden-layer hooks."""
    # Pick a single-token seen class from Split 0 (c % 5 != 0)
    seen_s0 = [c for c in range(50) if c % 5 != 0]
    single_seen = [c for c in seen_s0 if token_counts[c] == 1]
    c_test = single_seen[0]
    cname = classes[c_test]
    opt_names = [classes[c] for c in seen_s0[:10]]
    if cname not in opt_names:
        opt_names[0] = cname

    prefix_str = "You hear a single sound:"
    prompt = build_prompt_a(f" {cname}", opt_names)
    ids = tok.encode(prompt, add_special_tokens=False)
    pos = find_placeholder_pos(tok, prefix_str, ids)
    tok_at_pos = tok.decode([ids[pos]])
    assert tok_at_pos == f" {cname}", f"Expected ' {cname}', got {tok_at_pos!r}"

    inp = torch.tensor([ids], dtype=torch.long, device=model.device)
    with torch.no_grad():
        ref_out = model(input_ids=inp, output_hidden_states=True, use_cache=False)
        ref_logits = ref_out.logits[0, -1, :].float()

        # Check 1: inputs_embeds injection
        emb_layer = model.get_input_embeddings()
        embeds = emb_layer(inp).clone()
        vec_emb = emb_layer.weight[ids[pos]].clone()
        embeds[0, pos, :] = vec_emb
        out_emb = model(inputs_embeds=embeds, use_cache=False)
        diff_emb = float((out_emb.logits[0, -1, :].float() - ref_logits).abs().max().item())

        # Check 2: hidden-layer hook at L in [0, 7, 14, 21, 27]
        layer_diffs = {}
        for L in [0, 7, 14, 21, 27]:
            vec_L = ref_out.hidden_states[L + 1][0, pos, :].clone()
            handle = model.model.layers[L].register_forward_hook(make_layer_injection_hook(pos, vec_L))
            try:
                out_L = model(input_ids=inp, use_cache=False)
            finally:
                handle.remove()
            diff_L = float((out_L.logits[0, -1, :].float() - ref_logits).abs().max().item())
            layer_diffs[f"L{L}"] = diff_L

        # Check 3: Prompt B KV-cache parity
        pb_pref = build_prompt_b_prefix(f" {cname}", opt_names)
        pb_ids = tok.encode(pb_pref, add_special_tokens=False)
        pb_pos = find_placeholder_pos(tok, prefix_str, pb_ids)
        cont_ids = tok.encode(f" {cname}", add_special_tokens=False)
        full_b = torch.tensor([pb_ids + cont_ids], dtype=torch.long, device=model.device)
        # Full forward with L=14 hook
        vec_b14 = model(
            input_ids=torch.tensor([pb_ids], dtype=torch.long, device=model.device),
            output_hidden_states=True,
            use_cache=False,
        ).hidden_states[15][0, pb_pos, :].clone()

        h1 = model.model.layers[14].register_forward_hook(make_layer_injection_hook(pb_pos, vec_b14))
        try:
            full_out = model(input_ids=full_b, use_cache=False)
        finally:
            h1.remove()
        # Cached forward: prefix with hook -> continuation with past_key_values
        h2 = model.model.layers[14].register_forward_hook(make_layer_injection_hook(pb_pos, vec_b14))
        try:
            pref_out = model(
                input_ids=torch.tensor([pb_ids], dtype=torch.long, device=model.device),
                use_cache=True,
            )
        finally:
            h2.remove()
        # Compute log-prob of cont_ids from both
        lp_full = torch.log_softmax(full_out.logits[0, len(pb_ids) - 1 : len(pb_ids) - 1 + len(cont_ids), :].float(), dim=-1)
        score_full = float(sum(lp_full[i, cont_ids[i]].item() for i in range(len(cont_ids))) / len(cont_ids))

        lp_pref_last = torch.log_softmax(pref_out.logits[0, -1, :].float(), dim=-1)
        if len(cont_ids) == 1:
            score_cached = float(lp_pref_last[cont_ids[0]].item())
        else:
            cont_inp = torch.tensor([cont_ids[:-1]], dtype=torch.long, device=model.device)
            cont_out = model(input_ids=cont_inp, past_key_values=pref_out.past_key_values, use_cache=False)
            lps = [lp_pref_last[cont_ids[0]].item()]
            for i in range(len(cont_ids) - 1):
                lp_i = torch.log_softmax(cont_out.logits[0, i, :].float(), dim=-1)
                lps.append(lp_i[cont_ids[i + 1]].item())
            score_cached = float(np.mean(lps))
        pb_cache_diff = abs(score_full - score_cached)

    # Also check top predicted tokens for Prompt A (to see whether Qwen outputs " A" or "A")
    top5_ids = torch.topk(ref_logits, 5).indices.tolist()
    top5_toks = [(tok.decode([tid]), float(ref_logits[tid].item())) for tid in top5_ids]

    parity = dict(
        test_class=cname,
        embed_tokens_max_abs_diff=diff_emb,
        layer_max_abs_diffs=layer_diffs,
        prompt_b_kv_cache_abs_diff=pb_cache_diff,
        prompt_a_top5_tokens=top5_toks,
    )
    print(f"[parity] embed_tokens diff={diff_emb:.2e}, layers={layer_diffs}, pb_cache_diff={pb_cache_diff:.2e}", flush=True)
    print(f"[parity] Prompt A (clean '{cname}') top-5 next tokens: {top5_toks}", flush=True)
    assert diff_emb == 0.0, f"Embed parity failed: {diff_emb}"
    for k, v in layer_diffs.items():
        assert v == 0.0, f"Layer {k} parity failed: {v}"
    return parity


def eval_prompt_a_single(model, tok, prompt_str, pos, letter_tok_ids, layer_idx, vec_np):
    """Run one Prompt A forward pass with injection at layer_idx (None=null, -1=embed, 0..27=layer)."""
    ids = tok.encode(prompt_str, add_special_tokens=False)
    inp = torch.tensor([ids], dtype=torch.long, device=model.device)
    with torch.no_grad():
        if layer_idx is None:
            out = model(input_ids=inp, use_cache=False)
        elif layer_idx == -1:
            embeds = model.get_input_embeddings()(inp).clone()
            embeds[0, pos, :] = torch.tensor(vec_np, dtype=embeds.dtype, device=model.device)
            out = model(inputs_embeds=embeds, use_cache=False)
        else:
            vec_t = torch.tensor(vec_np, dtype=model.dtype, device=model.device)
            handle = model.model.layers[layer_idx].register_forward_hook(make_layer_injection_hook(pos, vec_t))
            try:
                out = model(input_ids=inp, use_cache=False)
            finally:
                handle.remove()
        logits = out.logits[0, -1, :].float()
        scores = np.array([float(logits[tid].item()) for tid in letter_tok_ids], dtype=np.float64)
    return scores


def eval_prompt_b_single(model, tok, pref_str, pos, option_names, layer_idx, vec_np):
    """Run Prompt B scoring length-normalized log-prob of ' ' + c_i for each option."""
    pref_ids = tok.encode(pref_str, add_special_tokens=False)
    inp_pref = torch.tensor([pref_ids], dtype=torch.long, device=model.device)
    with torch.no_grad():
        if layer_idx is None:
            pref_out = model(input_ids=inp_pref, use_cache=True)
        elif layer_idx == -1:
            embeds = model.get_input_embeddings()(inp_pref).clone()
            embeds[0, pos, :] = torch.tensor(vec_np, dtype=embeds.dtype, device=model.device)
            pref_out = model(inputs_embeds=embeds, use_cache=True)
        else:
            vec_t = torch.tensor(vec_np, dtype=model.dtype, device=model.device)
            handle = model.model.layers[layer_idx].register_forward_hook(make_layer_injection_hook(pos, vec_t))
            try:
                pref_out = model(input_ids=inp_pref, use_cache=True)
            finally:
                handle.remove()

        lp0 = torch.log_softmax(pref_out.logits[0, -1, :].float(), dim=-1)
        scores = np.zeros(len(option_names), dtype=np.float64)
        for oi, cname in enumerate(option_names):
            # Tokenize continuation in exact context of prefix
            full_ids = tok.encode(f"{pref_str} {cname}", add_special_tokens=False)
            assert full_ids[: len(pref_ids)] == pref_ids
            cont_ids = full_ids[len(pref_ids) :]
            if len(cont_ids) == 1:
                scores[oi] = float(lp0[cont_ids[0]].item())
            else:
                # Clone KV cache for clean evaluation of multi-token continuations
                # (In transformers 4.57 DynamicCache is mutated in-place if reused directly!)
                from copy import deepcopy
                kv_copy = deepcopy(pref_out.past_key_values)
                cont_inp = torch.tensor([cont_ids[:-1]], dtype=torch.long, device=model.device)
                cont_out = model(input_ids=cont_inp, past_key_values=kv_copy, use_cache=False)
                lps = [float(lp0[cont_ids[0]].item())]
                for j in range(len(cont_ids) - 1):
                    lp_j = torch.log_softmax(cont_out.logits[0, j, :].float(), dim=-1)
                    lps.append(float(lp_j[cont_ids[j + 1]].item()))
                scores[oi] = float(np.mean(lps))
    return scores


def run_oracle_check(model, tok, classes, reps):
    """Run Oracle text-injection check on 10 SEEN classes of Split 0 (5 single-token + 5 multi-token)."""
    seen_s0 = [c for c in range(50) if c % 5 != 0]
    tc = reps["token_counts"]
    single_seen = [c for c in seen_s0 if tc[c] == 1][:5]
    multi_seen = [c for c in seen_s0 if tc[c] > 1][:5]
    oracle_classes = single_seen + multi_seen
    assert len(oracle_classes) == 10
    oracle_names = [classes[c] for c in oracle_classes]
    print(f"[oracle] Split-0 SEEN test classes (5 single + 5 multi): {oracle_names}", flush=True)

    # Check placeholder token candidates (must be 1 token after "You hear a single sound:")
    prefix_str = "You hear a single sound:"
    pref_ids = tok.encode(prefix_str, add_special_tokens=False)
    for cand in [" something", " sound", " noise", " audio", " unknown", " X"]:
        fids = tok.encode(f"{prefix_str}{cand}", add_special_tokens=False)
        assert fids[: len(pref_ids)] == pref_ids
        rem = fids[len(pref_ids) :]
        print(f"  placeholder {cand!r} -> {len(rem)} tok(s): {[tok.decode([t]) for t in rem]}", flush=True)

    # Use " something" as neutral single-token placeholder (verify 1 token)
    placeholder = " something"
    fids = tok.encode(f"{prefix_str}{placeholder}", add_special_tokens=False)
    assert len(fids) == len(pref_ids) + 1

    # Check letter tokens for Prompt A (with trailing space vs without)
    # Test both "Answer with only the letter:" (scoring " A".." J") and "Answer with only the letter: " (scoring "A".."J")
    letters = list("ABCDEFGHIJ")
    ids_space = [tok.encode(f" {L}", add_special_tokens=False) for L in letters]
    ids_nospace = [tok.encode(L, add_special_tokens=False) for L in letters]
    assert all(len(x) == 1 for x in ids_space) and all(len(x) == 1 for x in ids_nospace)
    letter_ids_space = [x[0] for x in ids_space]
    letter_ids_nospace = [x[0] for x in ids_nospace]

    # Quick check of which Prompt A suffix makes Qwen assign highest mass to letters
    test_p1 = build_prompt_a(" dog", oracle_names, "Answer with only the letter:")
    test_p2 = build_prompt_a(" dog", oracle_names, "Answer with only the letter:\n")
    with torch.no_grad():
        for tag, pstr, lids in [
            ("colon_score_spaceLetter", test_p1, letter_ids_space),
            ("colon_score_Letter", test_p1, letter_ids_nospace),
            ("colonNL_score_Letter", test_p2, letter_ids_nospace),
        ]:
            inp = torch.tensor([tok.encode(pstr, add_special_tokens=False)], device=model.device)
            logits = model(input_ids=inp, use_cache=False).logits[0, -1, :].float()
            probs = torch.softmax(logits, dim=-1)
            letter_mass = float(sum(probs[tid].item() for tid in lids))
            top3 = [(tok.decode([tid]), float(probs[tid].item())) for tid in torch.topk(probs, 3).indices.tolist()]
            print(f"  Prompt A format check [{tag}]: sum_prob(A..J)={letter_mass:.4f}, top3={top3}", flush=True)

    # Use colonNL ("Answer with only the letter:\n") or colon ("Answer with only the letter:") whichever has higher mass
    # Let's test colon + spaceLetter vs colonNL + Letter in the oracle check!
    test_layers = [-1, 0, 7, 14, 21, 27]  # -1 = embed_tokens

    results = dict(
        oracle_classes=oracle_classes,
        oracle_names=oracle_names,
        single_token_mask=[bool(tc[c] == 1) for c in oracle_classes],
        placeholder=placeholder,
        runs={},
    )

    # Evaluate across (rep_type in [prompt_ctx, standalone]) x (prompt in [A_colon_sp, A_colonNL, B_direct])
    prompt_configs = [
        ("prompt_A_colon_sp", "A", "Answer with only the letter:", letter_ids_space),
        ("prompt_A_colonNL", "A", "Answer with only the letter:\n", letter_ids_nospace),
        ("prompt_B_direct", "B", None, None),
    ]

    for rep_type in ["prompt_ctx", "standalone"]:
        rep_arr = reps[rep_type]  # (29, 50, 3584)
        results["runs"][rep_type] = {}
        for p_name, p_kind, suffix, lids in prompt_configs:
            results["runs"][rep_type][p_name] = {}
            # First compute null scores for each of 10 cyclic rotations
            null_scores_by_rot = []
            for rot in range(10):
                rot_classes = oracle_classes[rot:] + oracle_classes[:rot]
                rot_names = [classes[c] for c in rot_classes]
                if p_kind == "A":
                    pstr = build_prompt_a(placeholder, rot_names, suffix)
                    pos = find_placeholder_pos(tok, prefix_str, tok.encode(pstr, add_special_tokens=False))
                    ns = eval_prompt_a_single(model, tok, pstr, pos, lids, None, None)
                else:
                    pstr = build_prompt_b_prefix(placeholder, rot_names)
                    pos = find_placeholder_pos(tok, prefix_str, tok.encode(pstr, add_special_tokens=False))
                    ns = eval_prompt_b_single(model, tok, pstr, pos, rot_names, None, None)
                null_scores_by_rot.append(ns)

            for layer_idx in test_layers:
                lname = "embed_tokens" if layer_idx == -1 else f"L{layer_idx}"
                rep_slot = 0 if layer_idx == -1 else layer_idx + 1
                raw_hits, cal_hits = [], []
                single_raw, multi_raw = [], []
                single_cal, multi_cal = [], []
                ranks_raw, ranks_cal = [], []

                for i, c in enumerate(oracle_classes):
                    # Use cyclic rotation i so every class is tested at a different option position
                    rot = i
                    rot_classes = oracle_classes[rot:] + oracle_classes[:rot]
                    rot_names = [classes[cc] for cc in rot_classes]
                    true_local = rot_classes.index(c)  # always 0 if rot=i; better use rot = (i * 3) % 10!
                    rot = (i * 3) % 10
                    rot_classes = oracle_classes[rot:] + oracle_classes[:rot]
                    rot_names = [classes[cc] for cc in rot_classes]
                    true_local = rot_classes.index(c)

                    vec = rep_arr[rep_slot, c]
                    if p_kind == "A":
                        pstr = build_prompt_a(placeholder, rot_names, suffix)
                        pos = find_placeholder_pos(tok, prefix_str, tok.encode(pstr, add_special_tokens=False))
                        sc = eval_prompt_a_single(model, tok, pstr, pos, lids, layer_idx, vec)
                    else:
                        pstr = build_prompt_b_prefix(placeholder, rot_names)
                        pos = find_placeholder_pos(tok, prefix_str, tok.encode(pstr, add_special_tokens=False))
                        sc = eval_prompt_b_single(model, tok, pstr, pos, rot_names, layer_idx, vec)

                    sc_cal = sc - null_scores_by_rot[rot]
                    hit_r = int(np.argmax(sc) == true_local)
                    hit_c = int(np.argmax(sc_cal) == true_local)
                    rank_r = int(np.flatnonzero(np.argsort(-sc) == true_local)[0]) + 1
                    rank_c = int(np.flatnonzero(np.argsort(-sc_cal) == true_local)[0]) + 1
                    raw_hits.append(hit_r)
                    cal_hits.append(hit_c)
                    ranks_raw.append(rank_r)
                    ranks_cal.append(rank_c)
                    if tc[c] == 1:
                        single_raw.append(hit_r)
                        single_cal.append(hit_c)
                    else:
                        multi_raw.append(hit_r)
                        multi_cal.append(hit_c)

                res_entry = dict(
                    raw_top1=float(np.mean(raw_hits)),
                    cal_top1=float(np.mean(cal_hits)),
                    single_raw=float(np.mean(single_raw)),
                    multi_raw=float(np.mean(multi_raw)),
                    single_cal=float(np.mean(single_cal)),
                    multi_cal=float(np.mean(multi_cal)),
                    mean_rank_raw=float(np.mean(ranks_raw)),
                    mean_rank_cal=float(np.mean(ranks_cal)),
                )
                results["runs"][rep_type][p_name][lname] = res_entry

            summary_str = " | ".join(
                f"{ln}:{results['runs'][rep_type][p_name][ln]['raw_top1']*100:.0f}%({results['runs'][rep_type][p_name][ln]['cal_top1']*100:.0f}%)"
                for ln in ["embed_tokens", "L0", "L7", "L14", "L21", "L27"]
            )
            print(f"[oracle] {rep_type:10s} {p_name:18s} raw(cal): {summary_str}", flush=True)

    return results


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    classes = load_classes()

    print(f"[phase1] Loading {MODEL_REPO} in bfloat16 on CUDA...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_REPO)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_REPO, dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()

    reps = extract_all_29_layers(model, tok, classes)
    parity = check_hook_parity(model, tok, classes, reps["token_counts"])
    oracle = run_oracle_check(model, tok, classes, reps)

    out = dict(
        model=MODEL_REPO,
        elapsed_sec=round(time.time() - t0, 2),
        class_tokens_info=reps["class_tokens_info"],
        parity=parity,
        oracle=oracle,
    )
    out_path = OUT_DIR / "phase1_oracle.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[phase1] Done in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
