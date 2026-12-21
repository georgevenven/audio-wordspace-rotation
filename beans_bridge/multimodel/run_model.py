"""Full 6-Battery Unquantized (bf16) Replication Harness for Open-Weight LLMs.

Runs strictly one model at a time on RTX 4090 in torch.bfloat16, reusing all
frozen audio/vision/speech vectors in beans_bridge/ (read-only) and writing
audit.json, scores.json, and patching.json under beans_bridge/multimodel/<tag>/.
"""
import argparse
import gc
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

# Ensure dedicated HF cache and online download BEFORE importing huggingface/transformers
MULTIMODEL_DIR = Path(__file__).resolve().parent
HF_CACHE = MULTIMODEL_DIR / "_hf_cache"
os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from scipy.stats import binomtest
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(MULTIMODEL_DIR))
from data_loader import (
    BOARDS,
    CARDINAL,
    LEX,
    MIX,
    PRIMARY_WORDS,
    SECOND_WORDS,
    THINGS,
    align_refs_procrustes,
    boot_means,
    build_episode_arms,
    contradiction_pair_bound,
    load_beans_episodes,
    load_speech_bridge,
    load_subvoronoi_pairs,
    load_vision_episodes,
    lowdin_orthonormalize,
    orth_to,
    project_speech,
    relabel_board,
    summarize_metric,
    summarize_paired_contrast,
    synthetic_pilot_episodes,
    tetrahedron,
    unit64,
)

ALPHABET = "ABCD"
FALLBACK_ANCHORS = [
    "bird", "fish", "tree", "rock", "star", "bell", "ring", "gold",
    "sand", "wind", "fire", "rain", "hill", "road", "gate", "ship",
]


def resolve_in_context_token(tokenizer, word):
    """Find the exact single token ID for `word` when preceded by a space in context."""
    base = tokenizer.encode("Hello", add_special_tokens=False)
    ext = tokenizer.encode("Hello " + word, add_special_tokens=False)
    if len(ext) == len(base) + 1 and ext[: len(base)] == base:
        tid = int(ext[-1])
        return tid, tokenizer.decode([tid])
    # Fallback: direct encode
    direct = tokenizer.encode(" " + word, add_special_tokens=False)
    if len(direct) == 1:
        tid = int(direct[0])
        return tid, tokenizer.decode([tid])
    direct2 = tokenizer.encode(word, add_special_tokens=False)
    if len(direct2) == 1:
        tid = int(direct2[0])
        return tid, tokenizer.decode([tid])
    return None, None


def resolve_word_list(tokenizer, words, used_ids):
    """Resolve 4 single-token words, falling back cleanly only if a word splits."""
    resolved = []
    for w in words:
        tid, piece = resolve_in_context_token(tokenizer, w)
        if tid is not None and tid not in used_ids:
            used_ids.add(tid)
            resolved.append(dict(requested=w, word=w, id=tid, piece=piece, fallback=False))
        else:
            found = None
            for fb in FALLBACK_ANCHORS:
                tid2, piece2 = resolve_in_context_token(tokenizer, fb)
                if tid2 is not None and tid2 not in used_ids:
                    used_ids.add(tid2)
                    found = dict(requested=w, word=fb, id=tid2, piece=piece2, fallback=True)
                    break
            assert found is not None, f"Could not resolve single-token word for {w}"
            resolved.append(found)
    return resolved


def get_stop_ids(tokenizer, model):
    stop = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, int):
            stop.add(tokenizer.eos_token_id)
        else:
            stop.update(int(x) for x in tokenizer.eos_token_id)
    gen_eos = getattr(model.generation_config, "eos_token_id", None)
    if gen_eos is not None:
        if isinstance(gen_eos, int):
            stop.add(gen_eos)
        else:
            stop.update(int(x) for x in gen_eos)
    vocab = tokenizer.get_vocab()
    for tok in ["<|im_end|>", "<|eot_id|>", "<end_of_turn>", "</s>", "<|endoftext|>", "<eos>"]:
        if tok in vocab:
            stop.add(int(vocab[tok]))
    return sorted(stop)


def render_chat(tokenizer, user_text, assistant_prefix=""):
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return rendered + assistant_prefix


def build_knn_template(tokenizer, order, slot_a="lake", slot_b="salt", assistant_prefix=""):
    """Build exact knn chat prompt and locate the 5 slot indices & 4 label indices."""
    def make_text(slot, ord_str):
        lines = "\n".join(f" {slot} {c}" for c in ord_str) + f"\n {slot}"
        user_msg = (
            "Classify the last item by matching it to one of the four examples.\n"
            + lines
            + "\nGive the label of the most similar example. Output exactly one of A, B, C, D."
        )
        return render_chat(tokenizer, user_msg, assistant_prefix=assistant_prefix)

    t_a = make_text(slot_a, order)
    t_b = make_text(slot_b, order)
    ids_a = np.array(tokenizer.encode(t_a, add_special_tokens=False), dtype=np.int64)
    ids_b = np.array(tokenizer.encode(t_b, add_special_tokens=False), dtype=np.int64)
    assert len(ids_a) == len(ids_b), f"slot token len mismatch: {len(ids_a)} vs {len(ids_b)}"
    slot_pos = np.flatnonzero(ids_a != ids_b)
    assert len(slot_pos) == 5, f"expected 5 slot positions, got {len(slot_pos)}: {slot_pos}"
    assert len(set(ids_a[slot_pos].tolist())) == 1, f"inconsistent slot_a ids: {ids_a[slot_pos]}"

    # Locate the 4 label positions by diffing against a cyclically rotated order
    alt_order = "".join(ALPHABET[(ALPHABET.index(c) + 1) % 4] for c in order)
    ids_alt = np.array(tokenizer.encode(make_text(slot_a, alt_order), add_special_tokens=False), dtype=np.int64)
    assert len(ids_alt) == len(ids_a)
    label_pos = np.flatnonzero(ids_a != ids_alt)
    assert len(label_pos) == 4, f"expected 4 label positions, got {len(label_pos)}"
    decoded_labels = [tokenizer.decode([int(ids_a[p])]).strip() for p in label_pos]
    assert decoded_labels == list(order), f"decoded labels {decoded_labels} != {list(order)}"

    # Resolve answer token IDs immediately following the generation prompt
    ans_bare = []
    ans_space = []
    for c in order:
        e1 = tokenizer.encode(t_a + c, add_special_tokens=False)
        ans_bare.append(int(e1[-1]) if len(e1) == len(ids_a) + 1 else -1)
        e2 = tokenizer.encode(t_a + " " + c, add_special_tokens=False)
        ans_space.append(int(e2[-1]) if len(e2) == len(ids_a) + 1 else -1)
    assert all(x >= 0 for x in ans_bare) or all(x >= 0 for x in ans_space), (ans_bare, ans_space)

    return dict(
        order=order,
        ids=ids_a,
        slot_pos=slot_pos,
        label_pos=label_pos,
        ans_bare=ans_bare,
        ans_space=ans_space,
        text=t_a,
    )


def build_memory_template(tokenizer, order, slot_a="lake", slot_b="salt"):
    """Build exact pattern-completion `memory` prompt (Battery 3)."""
    user_msg = (
        "Remember the four key-value pairs. Then recognize the repeated key and write its value. "
        "There are only four different keys. Ignore small differences."
    )
    def make_text(slot):
        prefix = "\n".join(f" {slot} {c}" for c in order) + f"\n {slot}"
        return render_chat(tokenizer, user_msg, assistant_prefix=prefix)

    t_a = make_text(slot_a)
    t_b = make_text(slot_b)
    ids_a = np.array(tokenizer.encode(t_a, add_special_tokens=False), dtype=np.int64)
    ids_b = np.array(tokenizer.encode(t_b, add_special_tokens=False), dtype=np.int64)
    assert len(ids_a) == len(ids_b), f"memory len mismatch: {len(ids_a)} vs {len(ids_b)}"
    slot_pos = np.flatnonzero(ids_a != ids_b)
    assert len(slot_pos) == 5, f"expected 5 memory slots, got {len(slot_pos)}"

    ans_ids = []
    for c in order:
        e = tokenizer.encode(t_a + " " + c, add_special_tokens=False)
        ans_ids.append(int(e[-1]))
    return dict(order=order, ids=ids_a, slot_pos=slot_pos, ans_ids=ans_ids, text=t_a)


def build_speech_template(tokenizer, task, board_tuple, slot_a="up", slot_b="down"):
    """Build exact Battery 6 speech-bridge template (matching native/prepare.py)."""
    def make_text(slot):
        if task in ("map", "remap"):
            b = board_tuple if task == "map" else relabel_board(board_tuple)
            up, right, down, left = [THINGS[i] for i in b]
            user_msg = (
                "You start at the center of a map. Move one cell. Answer with the object you land on.\n"
                f"Map (top row first):\n. | {up} | .\n{left} | center | {right}\n. | {down} | .\n"
                f"Move direction: {slot}"
            )
            return render_chat(tokenizer, user_msg, assistant_prefix="Object:"), THINGS
        if task == "copy":
            user_msg = f"Write the given direction again. Answer with one word.\nMove direction: {slot}"
            return render_chat(tokenizer, user_msg, assistant_prefix="Direction:"), LEX
        if task == "cardinal":
            user_msg = (
                "On a standard map with north at the top, which cardinal direction does the move point to? "
                f"Answer with one compass direction.\nMove direction: {slot}"
            )
            return render_chat(tokenizer, user_msg, assistant_prefix="Direction:"), CARDINAL
        raise ValueError(task)

    t_a, labels = make_text(slot_a)
    t_b, _ = make_text(slot_b)
    ids_a = np.array(tokenizer.encode(t_a, add_special_tokens=False), dtype=np.int64)
    ids_b = np.array(tokenizer.encode(t_b, add_special_tokens=False), dtype=np.int64)
    assert len(ids_a) == len(ids_b), f"speech {task} len mismatch: {len(ids_a)} vs {len(ids_b)}"
    slot_pos = np.flatnonzero(ids_a != ids_b)
    assert len(slot_pos) == 1, f"expected 1 speech slot for {task}, got {len(slot_pos)}"

    ans_ids = []
    for w in labels:
        e = tokenizer.encode(t_a + " " + w, add_special_tokens=False)
        assert len(e) == len(ids_a) + 1, f"speech label {w} split in {task}: {len(e)} vs {len(ids_a)}"
        ans_ids.append(int(e[-1]))
    return dict(ids=ids_a, slot_pos=int(slot_pos[0]), ans_ids=ans_ids, labels=labels, text=t_a)


@torch.no_grad()
def forward_last_logits(model, inputs_embeds):
    """Run forward pass and return last-token logits (B, V) in float32 on CPU."""
    out = model(inputs_embeds=inputs_embeds, logits_to_keep=1, use_cache=False)
    return out.logits[:, -1, :].float()


class BatchedModelRunner:
    def __init__(self, model, tokenizer, embed_weight_cpu_f32, stop_ids, batch_size=16):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.embed_layer = model.get_input_embeddings()
        self.E_cpu = embed_weight_cpu_f32  # (V, D) float32
        self.D = self.E_cpu.shape[1]
        self.V = self.E_cpu.shape[0]
        self.stop_ids = set(stop_ids)
        self.batch_size = batch_size
        self.knn_templates = {}
        self.knn_ans_key = "ans_bare"  # verified on pure-text sanity check
        self.knn_prefix = ""
        self.slot_a = "lake"
        self.slot_b = "salt"

    def set_knn_prefix(self, prefix):
        self.knn_prefix = prefix
        self.knn_templates = {}

    def get_knn_template(self, order, slot_a=None, slot_b=None):
        slot_a = self.slot_a if slot_a is None else slot_a
        slot_b = self.slot_b if slot_b is None else slot_b
        if order not in self.knn_templates:
            tpl = build_knn_template(
                self.tokenizer, order, slot_a=slot_a, slot_b=slot_b, assistant_prefix=self.knn_prefix
            )
            ids_t = torch.tensor(tpl["ids"], dtype=torch.long, device=self.device)
            with torch.no_grad():
                tpl["base_emb"] = self.embed_layer(ids_t).detach().clone()  # (L, D) bf16 on GPU
            self.knn_templates[order] = tpl
        return self.knn_templates[order]

    @torch.no_grad()
    def eval_knn_batch(self, orders, slots_list, check_eos=True):
        """Evaluate list of (order, slots (5, D) float32) on knn prompt in dense zero-pad batches.

        Returns per-item dict with first_id, first_piece, pred_first, pred_forced, stopped,
        pred_complete, logits_4 (indexed by slot 0..3 matching order[0..3]), legal_mass.
        """
        n = len(orders)
        # Verify all templates share identical length (zero padding!)
        tpls = [self.get_knn_template(o) for o in orders]
        lengths = {len(t["ids"]) for t in tpls}
        assert len(lengths) == 1, f"Non-uniform knn lengths: {lengths}"
        L = next(iter(lengths))

        results = [None] * n
        # Build all GPU batches
        for start in range(0, n, self.batch_size):
            end = min(n, start + self.batch_size)
            B = end - start
            emb = torch.empty((B, L, self.D), dtype=self.dtype, device=self.device)
            ans_ids_batch = []
            for bi, idx in enumerate(range(start, end)):
                t = tpls[idx]
                emb[bi] = t["base_emb"]
                s_t = torch.from_numpy(np.ascontiguousarray(slots_list[idx])).to(device=self.device, dtype=self.dtype)
                emb[bi, t["slot_pos"], :] = s_t
                ans_ids_batch.append(t[self.knn_ans_key])

            logits = forward_last_logits(self.model, emb)  # (B, V) float32 on GPU
            top1_ids = logits.argmax(dim=-1).tolist()
            # Compute logsumexp over full vocab on GPU
            lse_all = torch.logsumexp(logits, dim=-1).cpu().numpy()

            # Gather the 4 answer logits per item
            ans_t = torch.tensor(ans_ids_batch, dtype=torch.long, device=self.device)  # (B, 4)
            logits_4 = logits.gather(1, ans_t).cpu().numpy()  # (B, 4)
            lse_4 = logsumexp(logits_4, axis=-1)
            legal_mass = np.exp(lse_4 - lse_all)

            stopped_list = [True] * B
            next_ids_list = [-1] * B
            if check_eos:
                # 2nd forward pass appending the greedy 1st token embedding
                top1_t = torch.tensor(top1_ids, dtype=torch.long, device=self.device)
                next_emb = self.embed_layer(top1_t).unsqueeze(1)  # (B, 1, D)
                emb2 = torch.cat([emb, next_emb], dim=1)  # (B, L+1, D)
                logits2 = forward_last_logits(self.model, emb2)
                next_ids_list = logits2.argmax(dim=-1).tolist()
                stopped_list = [nid in self.stop_ids for nid in next_ids_list]
                # Allow single trailing whitespace token before EOS (e.g., Gemma-2 'B\n<end_of_turn>')
                ws_idx = [
                    bi for bi, nid in enumerate(next_ids_list)
                    if (not stopped_list[bi]) and self.tokenizer.decode([nid]).isspace()
                ]
                if ws_idx:
                    ws_t = torch.tensor([next_ids_list[bi] for bi in ws_idx], dtype=torch.long, device=self.device)
                    emb3 = torch.cat([emb2[ws_idx], self.embed_layer(ws_t).unsqueeze(1)], dim=1)
                    logits3 = forward_last_logits(self.model, emb3)
                    next3_ids = logits3.argmax(dim=-1).tolist()
                    for bi, n3 in zip(ws_idx, next3_ids):
                        if n3 in self.stop_ids:
                            stopped_list[bi] = True

            for bi, idx in enumerate(range(start, end)):
                t = tpls[idx]
                ans_ids = ans_ids_batch[bi]
                top1 = int(top1_ids[bi])
                piece = self.tokenizer.decode([top1])
                if top1 in ans_ids:
                    pred_first = ans_ids.index(top1)
                else:
                    # Also check stripped single-letter match
                    s = piece.strip()
                    pred_first = t["order"].index(s) if (len(s) == 1 and s in t["order"]) else -1
                pred_forced = int(np.argmax(logits_4[bi]))
                stopped = bool(stopped_list[bi])
                pred_complete = pred_first if (pred_first >= 0 and stopped) else -1
                results[idx] = dict(
                    top1_id=top1,
                    piece=piece,
                    next_id=int(next_ids_list[bi]),
                    stopped=stopped,
                    pred_first=pred_first,
                    pred_complete=pred_complete,
                    pred_forced=pred_forced,
                    logits_4=logits_4[bi].tolist(),
                    legal_mass=float(legal_mass[bi]),
                )
        return results


def score_knn_arms(episodes, arm_results, arms_order):
    """Score multiple knn arms against episodes with query-group bootstrap 95% CIs."""
    y = np.array([e["truth"] for e in episodes], dtype=np.int64)
    nn = np.array([e["nearest"] for e in episodes], dtype=np.int64)
    groups = np.array([e["group"] for e in episodes])
    metrics = {"cosine": summarize_metric((nn == y).astype(float), groups=groups)}

    correct_cols = {}
    first_cols = {}
    agrees_cols = {}
    for arm in arms_order:
        res = arm_results[arm]
        pf = np.array([r["pred_first"] for r in res], dtype=np.int64)
        pc = np.array([r["pred_complete"] for r in res], dtype=np.int64)
        pfo = np.array([r["pred_forced"] for r in res], dtype=np.int64)
        mass = np.array([r["legal_mass"] for r in res], dtype=np.float64)
        c_complete = (pc == y).astype(float)
        c_first = (pf == y).astype(float)
        c_forced = (pfo == y).astype(float)
        a_complete = (pc == nn).astype(float)
        a_first = (pf == nn).astype(float)
        correct_cols[arm] = c_complete
        first_cols[arm] = c_first
        agrees_cols[arm] = a_complete
        metrics[arm] = dict(
            complete_correct=summarize_metric(c_complete, groups=groups),
            first_correct=summarize_metric(c_first, groups=groups),
            forced_correct=summarize_metric(c_forced, groups=groups),
            complete_rate=summarize_metric((pc >= 0).astype(float), groups=groups),
            valid_rate=summarize_metric((pf >= 0).astype(float), groups=groups),
            agrees_cosine=summarize_metric(a_complete, groups=groups),
            first_agrees_cosine=summarize_metric(a_first, groups=groups),
            legal_mass=summarize_metric(mass, groups=groups),
        )

    if "rigid" in correct_cols:
        for other in arms_order:
            if other == "rigid":
                continue
            metrics[f"rigid_minus_{other}_complete"] = summarize_metric(
                correct_cols["rigid"] - correct_cols[other], groups=groups
            )
            metrics[f"rigid_minus_{other}_first"] = summarize_metric(
                first_cols["rigid"] - first_cols[other], groups=groups
            )
        metrics["rigid_minus_cosine_complete"] = summarize_metric(
            correct_cols["rigid"] - (nn == y).astype(float), groups=groups
        )
    return metrics


def run_preflight_audit(runner, tokenizer, model, model_id, primary_info, second_info, speech_lex_info):
    """Run all pre-flight checks: norm stats, input_ids vs inputs_embeds parity, pure-text sanity."""
    E = runner.E_cpu
    V, D = E.shape
    # Sample 2,048 non-zero native tokens (avoid special tokens at ends)
    row_norms = np.linalg.norm(E, axis=1)
    lo = min(1024, V // 10)
    hi = max(lo + 4096, int(V * 0.90))
    cand_ids = np.flatnonzero(row_norms[lo:hi] > 1e-6) + lo
    rng = np.random.default_rng(35188)
    sample_ids = rng.choice(cand_ids, size=min(2048, len(cand_ids)), replace=False)
    sample_norms = row_norms[sample_ids]
    median_native_norm = float(np.median(sample_norms))

    # Verify apply_chat_template(tokenize=False) + encode(add_special_tokens=False) == tokenize=True
    test_msg = [{"role": "user", "content": "Hello world."}]
    s_chat = tokenizer.apply_chat_template(test_msg, tokenize=False, add_generation_prompt=True)
    ids_from_str = tokenizer.encode(s_chat, add_special_tokens=False)
    ids_direct = tokenizer.apply_chat_template(test_msg, tokenize=True, add_generation_prompt=True)
    if hasattr(ids_direct, "input_ids"):
        ids_direct = ids_direct["input_ids"]
    elif isinstance(ids_direct, dict):
        ids_direct = ids_direct["input_ids"]
    chat_tok_exact = (list(ids_from_str) == list(ids_direct))

    # Build knn template with primary words[0] & [1]
    w0, w1 = primary_info[0]["word"], primary_info[1]["word"]
    runner.slot_a, runner.slot_b = w0, w1
    tpl = runner.get_knn_template(MIX[0])
    ids_t = torch.tensor(tpl["ids"], dtype=torch.long, device=runner.device).unsqueeze(0)

    # 1-turn parity check: model(input_ids=...) vs model(inputs_embeds=embed_tokens(...))
    with torch.no_grad():
        logits_ids = model(input_ids=ids_t, use_cache=False).logits[:, -1, :].float()
        emb_t = model.get_input_embeddings()(ids_t)
        logits_emb_full = model(inputs_embeds=emb_t, use_cache=False).logits[:, -1, :].float()
        logits_emb_keep1 = model(inputs_embeds=emb_t, logits_to_keep=1, use_cache=False).logits[:, -1, :].float()

    parity_ids_vs_embeds = float((logits_ids - logits_emb_full).abs().max().item())
    parity_keep1 = float((logits_emb_full - logits_emb_keep1).abs().max().item())
    print(
        f"[AUDIT] {model_id}: V={V}, D={D}, median_norm={median_native_norm:.5f}, "
        f"chat_tok_exact={chat_tok_exact}, parity(ids vs embeds)={parity_ids_vs_embeds:.2e}, "
        f"parity(keep1)={parity_keep1:.2e}",
        flush=True,
    )
    assert parity_ids_vs_embeds < 1e-3, f"PARITY FAILED: {parity_ids_vs_embeds}"
    # Note: logits_to_keep=1 uses a 1-row cuBLAS GEMM vs L-row GEMM in bf16 (1 ULP = 0.0625..0.125 at |logit|~15..30)
    assert parity_keep1 < 0.5, f"LOGITS_TO_KEEP PARITY FAILED: {parity_keep1}"

    # Pure-text 4-shot sanity check (16 trials: 4 cyclic orders x 4 targets)
    p_embs = E[[x["id"] for x in primary_info]]  # (4, D)
    pt_orders = []
    pt_slots = []
    pt_truth = []
    for o in MIX:
        for t in range(4):
            pt_orders.append(o)
            pt_slots.append(np.vstack([p_embs, p_embs[t : t + 1]]))
            pt_truth.append(t)

    # Determine whether model naturally outputs bare "A" or space-prefixed " A",
    # and if an RLHF model emits CoT headers ("## Step 1:") with empty prefix, fall back cleanly to "Label:"
    def eval_pure_text_prefix(pref):
        runner.set_knn_prefix(pref)
        t0 = runner.get_knn_template(MIX[0])
        has_bare = all(x >= 0 for x in t0["ans_bare"])
        has_space = all(x >= 0 for x in t0["ans_space"])
        runner.knn_ans_key = "ans_bare" if has_bare else "ans_space"
        res = runner.eval_knn_batch(pt_orders, pt_slots, check_eos=True)
        if has_bare and has_space:
            bare_hits = sum(r["top1_id"] == runner.get_knn_template(o)["ans_bare"][t] for r, o, t in zip(res, pt_orders, pt_truth))
            space_hits = sum(r["top1_id"] == runner.get_knn_template(o)["ans_space"][t] for r, o, t in zip(res, pt_orders, pt_truth))
            if space_hits > bare_hits:
                runner.knn_ans_key = "ans_space"
                res = runner.eval_knn_batch(pt_orders, pt_slots, check_eos=True)
        valid_rate = float(np.mean([r["pred_first"] >= 0 for r in res]))
        first_acc = float(np.mean([r["pred_first"] == t for r, t in zip(res, pt_truth)]))
        comp_acc = float(np.mean([r["pred_complete"] == t for r, t in zip(res, pt_truth)]))
        stop_rate = float(np.mean([r["stopped"] for r in res]))
        return res, valid_rate, first_acc, comp_acc, stop_rate

    pt_res, pt_valid, pt_first_acc, pt_comp_acc, pt_stop_rate = eval_pure_text_prefix("")
    if pt_valid < 0.80 or pt_first_acc < 0.80:
        print(
            f"[AUDIT] Empty prefix gave valid={pt_valid:.3f} acc={pt_first_acc:.3f} "
            f"(pieces={[r['piece'] for r in pt_res[:4]]}); switching to assistant_prefix='Label:'",
            flush=True,
        )
        pt_res, pt_valid, pt_first_acc, pt_comp_acc, pt_stop_rate = eval_pure_text_prefix("Label:")

    tpl = runner.get_knn_template(MIX[0])
    print(
        f"[AUDIT] Pure-text 4-shot knn (n=16, prefix={runner.knn_prefix!r}, key={runner.knn_ans_key}): "
        f"first_acc={pt_first_acc:.3f}, complete_acc={pt_comp_acc:.3f}, stop_rate={pt_stop_rate:.3f}, "
        f"sample_pieces={[r['piece'] for r in pt_res[:4]]}",
        flush=True,
    )
    assert pt_first_acc >= 0.875, f"Pure-text knn sanity check too low: {pt_first_acc}"

    cfg = model.config
    n_heads = int(cfg.num_attention_heads)
    head_dim = int(model.model.layers[0].self_attn.o_proj.in_features // n_heads)
    assert model.model.layers[0].self_attn.o_proj.in_features == n_heads * head_dim

    return dict(
        model_id=model_id,
        vocab_size=V,
        hidden_size=D,
        num_hidden_layers=int(cfg.num_hidden_layers),
        num_attention_heads=n_heads,
        num_key_value_heads=int(getattr(cfg, "num_key_value_heads", n_heads)),
        head_dim=head_dim,
        dtype=str(runner.dtype),
        median_native_norm=median_native_norm,
        native_norm_p10=float(np.quantile(sample_norms, 0.10)),
        native_norm_p90=float(np.quantile(sample_norms, 0.90)),
        stop_ids=sorted(runner.stop_ids),
        stop_pieces=[tokenizer.decode([i]) for i in sorted(runner.stop_ids)],
        chat_tok_exact=chat_tok_exact,
        parity_ids_vs_embeds_max_diff=parity_ids_vs_embeds,
        parity_logits_to_keep1_max_diff=parity_keep1,
        knn_ans_key=runner.knn_ans_key,
        knn_assistant_prefix=runner.knn_prefix,
        knn_seq_len=int(len(tpl["ids"])),
        pure_text_knn_first_acc=pt_first_acc,
        pure_text_knn_complete_acc=pt_comp_acc,
        pure_text_knn_stop_rate=pt_stop_rate,
        primary_anchors=primary_info,
        second_anchors=second_info,
        speech_lex_tokens=speech_lex_info,
    )


def select_norm_scale_on_synthetic(runner, anchors_primary, anchors_second, median_norm, scales=(1.0, 3.0, 5.0)):
    """Select best operating norm scale cleanly on the 96-episode synthetic pilot."""
    syn_eps = synthetic_pilot_episodes(n=96)
    pilot_report = {}
    best_scale = 5.0
    best_key = (-1.0, -1.0)
    for mult in scales:
        sc = mult * median_norm
        rigid_slots, rand_slots, orders = [], [], []
        for ep in syn_eps:
            arms = build_episode_arms(
                ep["coords3"], anchors_primary, anchors_second, runner.D, sc, ep["id"], include_all=False
            )
            rigid_slots.append(arms["rigid"])
            rand_slots.append(arms["random"])
            orders.append(ep["order"])
        r_res = runner.eval_knn_batch(orders, rigid_slots, check_eos=True)
        x_res = runner.eval_knn_batch(orders, rand_slots, check_eos=True)
        y = np.array([e["truth"] for e in syn_eps])
        r_comp = float(np.mean([r["pred_complete"] == t for r, t in zip(r_res, y)]))
        r_first = float(np.mean([r["pred_first"] == t for r, t in zip(r_res, y)]))
        x_comp = float(np.mean([r["pred_complete"] == t for r, t in zip(x_res, y)]))
        # Mean correct-vs-best-wrong logit margin on rigid
        margins = []
        for r, t in zip(r_res, y):
            z = np.array(r["logits_4"])
            margins.append(float(z[t] - np.max(np.delete(z, t))))
        mean_margin = float(np.mean(margins))
        pilot_report[f"{mult:g}x"] = dict(
            scale_mult=mult,
            scale_norm=sc,
            rigid_complete=r_comp,
            rigid_first=r_first,
            random_complete=x_comp,
            rigid_minus_random=r_comp - x_comp,
            rigid_mean_margin=mean_margin,
        )
        print(
            f"[PILOT {mult:g}x] rigid_comp={r_comp:.3f} (first={r_first:.3f}, margin={mean_margin:+.2f}) "
            f"random_comp={x_comp:.3f}",
            flush=True,
        )
        # Prefer highest complete accuracy, breaking close ties (within 1.5%) by logit margin
        cand_key = (round(r_comp, 2), mean_margin)
        if cand_key > best_key:
            best_key = cand_key
            best_scale = mult
    return best_scale, pilot_report


def run_battery1_beans(runner, pooled_eps, song_eps, anchors_primary, anchors_second, median_norm, op_scale):
    """Battery 1: Core 5-sound 4-way BEANS-Next rotation (pooled & SongMAE-only) + scale sweep + contradiction bound."""
    t0 = time.monotonic()
    # 1a. Norm-scale sweep (1x, 3x, 5x) on ALL 600 pooled episodes (rigid & random)
    scale_sweep = {}
    cached_pooled_by_scale = {}
    for mult in (1.0, 3.0, 5.0):
        sc = mult * median_norm
        include_all = (mult == op_scale)
        arm_names = ("rigid", "other", "spun", "random", "broken") if include_all else ("rigid", "random")
        slots_by_arm = {a: [] for a in arm_names}
        orders = [e["order"] for e in pooled_eps]
        for ep in pooled_eps:
            arms = build_episode_arms(
                ep["coords3"], anchors_primary, anchors_second, runner.D, sc, ep["id"], include_all=include_all
            )
            for a in arm_names:
                slots_by_arm[a].append(arms[a])
        arm_res = {a: runner.eval_knn_batch(orders, slots_by_arm[a], check_eos=True) for a in arm_names}
        scored = score_knn_arms(pooled_eps, arm_res, arm_names)
        scale_sweep[f"{mult:g}x"] = dict(
            scale_mult=mult,
            rigid_complete=scored["rigid"]["complete_correct"]["mean"],
            rigid_first=scored["rigid"]["first_correct"]["mean"],
            rigid_agrees=scored["rigid"]["agrees_cosine"]["mean"],
            random_complete=scored["random"]["complete_correct"]["mean"],
            random_first=scored["random"]["first_correct"]["mean"],
            random_agrees=scored["random"]["agrees_cosine"]["mean"],
            over_random_complete=scored["rigid_minus_random_complete"],
        )
        print(
            f"[B1 POOLED {mult:g}x] rigid={scored['rigid']['complete_correct']['mean']*100:.2f}% "
            f"(first={scored['rigid']['first_correct']['mean']*100:.2f}%, agr={scored['rigid']['agrees_cosine']['mean']*100:.2f}%) "
            f"random={scored['random']['complete_correct']['mean']*100:.2f}%",
            flush=True,
        )
        if include_all:
            cached_pooled_by_scale["op"] = (arm_res, scored)

    pooled_res, pooled_scored = cached_pooled_by_scale["op"]
    # Contradiction-pair bound on 598 non-dup trials (pooled: random vs rigid, spun vs rigid)
    # Report BOTH complete (1st token + EOS) and first (unconstrained full-vocab 1st token)
    pooled_bounds = {}
    for base_arm in ("random", "spun"):
        for target in ("truth", "nearest"):
            pooled_bounds[f"{base_arm}_vs_rigid/{target}"] = contradiction_pair_bound(
                pooled_eps,
                [r["logits_4"] for r in pooled_res[base_arm]],
                [r["pred_complete"] for r in pooled_res[base_arm]],
                [r["logits_4"] for r in pooled_res["rigid"]],
                [r["pred_complete"] for r in pooled_res["rigid"]],
                target_field=target,
            )
            pooled_bounds[f"{base_arm}_vs_rigid_first/{target}"] = contradiction_pair_bound(
                pooled_eps,
                [r["logits_4"] for r in pooled_res[base_arm]],
                [r["pred_first"] for r in pooled_res[base_arm]],
                [r["logits_4"] for r in pooled_res["rigid"]],
                [r["pred_first"] for r in pooled_res["rigid"]],
                target_field=target,
            )

    # 1b. SongMAE-only (n=600) at op_scale
    sc_op = op_scale * median_norm
    song_arm_names = ("rigid", "random", "broken")
    song_slots = {a: [] for a in song_arm_names}
    song_orders = [e["order"] for e in song_eps]
    for ep in song_eps:
        arms = build_episode_arms(
            ep["coords3"], anchors_primary, anchors_second, runner.D, sc_op, "song:" + ep["id"], include_all=False
        )
        for a in song_arm_names:
            song_slots[a].append(arms[a])
    song_res = {a: runner.eval_knn_batch(song_orders, song_slots[a], check_eos=True) for a in song_arm_names}
    song_scored = score_knn_arms(song_eps, song_res, song_arm_names)
    song_bounds = {}
    for target in ("truth", "nearest"):
        song_bounds[f"random_vs_rigid/{target}"] = contradiction_pair_bound(
            song_eps,
            [r["logits_4"] for r in song_res["random"]],
            [r["pred_complete"] for r in song_res["random"]],
            [r["logits_4"] for r in song_res["rigid"]],
            [r["pred_complete"] for r in song_res["rigid"]],
            target_field=target,
        )

    print(
        f"[B1 DONE in {time.monotonic()-t0:.1f}s] Pooled@{op_scale:g}x: "
        f"rigid={pooled_scored['rigid']['complete_correct']['mean']*100:.2f}%, "
        f"other={pooled_scored['other']['complete_correct']['mean']*100:.2f}%, "
        f"spun={pooled_scored['spun']['complete_correct']['mean']*100:.2f}%, "
        f"random={pooled_scored['random']['complete_correct']['mean']*100:.2f}%, "
        f"broken={pooled_scored['broken']['complete_correct']['mean']*100:.2f}% | "
        f"Bound(truth): rand_ceil={pooled_bounds['random_vs_rigid/truth']['original']['ceiling']}/598 "
        f"vs rigid={pooled_bounds['random_vs_rigid/truth']['word']}/598 "
        f"(excess={pooled_bounds['random_vs_rigid/truth']['original']['excess']:+d}) | "
        f"SongMAE: rigid={song_scored['rigid']['complete_correct']['mean']*100:.2f}% vs rand={song_scored['random']['complete_correct']['mean']*100:.2f}%",
        flush=True,
    )
    return dict(
        operating_scale_mult=op_scale,
        scale_sweep_pooled=scale_sweep,
        pooled=pooled_scored,
        pooled_contradiction_bounds=pooled_bounds,
        song=song_scored,
        song_contradiction_bounds=song_bounds,
    )


def run_battery2_vision(runner, vision_eps, anchors_primary, anchors_second, median_norm, op_scale):
    """Battery 2: Vision (DINOv2-small on CIFAR-10, n=200 disjoint 4-way)."""
    t0 = time.monotonic()
    sc = op_scale * median_norm
    arm_names = ("rigid", "other", "spun", "random", "broken")
    slots_by_arm = {a: [] for a in arm_names}
    orders = [e["order"] for e in vision_eps]
    for ep in vision_eps:
        arms = build_episode_arms(
            ep["coords3"], anchors_primary, anchors_second, runner.D, sc, ep["id"], include_all=True
        )
        for a in arm_names:
            slots_by_arm[a].append(arms[a])
    arm_res = {a: runner.eval_knn_batch(orders, slots_by_arm[a], check_eos=True) for a in arm_names}
    scored = score_knn_arms(vision_eps, arm_res, arm_names)
    print(
        f"[B2 VISION in {time.monotonic()-t0:.1f}s] cos=85.50% | "
        f"rigid={scored['rigid']['complete_correct']['mean']*100:.2f}%, "
        f"other={scored['other']['complete_correct']['mean']*100:.2f}%, "
        f"spun={scored['spun']['complete_correct']['mean']*100:.2f}%, "
        f"random={scored['random']['complete_correct']['mean']*100:.2f}%, "
        f"broken={scored['broken']['complete_correct']['mean']*100:.2f}%",
        flush=True,
    )
    return dict(n=len(vision_eps), scale_mult=op_scale, metrics=scored)


@torch.no_grad()
def run_battery3_spilled_anchors(runner, pooled_eps, anchors_primary, anchors_second, primary_info, median_norm, op_scale):
    """Battery 3: Spilled Silent Anchor Words (n=200 pattern-completion continuations, greedy 5 tokens after answer)."""
    t0 = time.monotonic()
    # Select 200 stratified episodes (67 crow / 67 otter / 66 unseen)
    by_dom = {"crow": [], "otter": [], "unseen": []}
    for ep in pooled_eps:
        by_dom[ep["domain"]].append(ep)
    sub_eps = by_dom["crow"][:67] + by_dom["otter"][:67] + by_dom["unseen"][:66]
    assert len(sub_eps) == 200

    w0, w1 = primary_info[0]["word"], primary_info[1]["word"]
    anchor_words = [x["word"].lower() for x in primary_info]
    anchor_pat = re.compile(r"(?:^|[^a-z])(" + "|".join(re.escape(w) for w in anchor_words) + r")(?:$|[^a-z])", re.I)

    mem_tpls = {}
    for o in MIX:
        tpl = build_memory_template(runner.tokenizer, o, slot_a=w0, slot_b=w1)
        ids_t = torch.tensor(tpl["ids"], dtype=torch.long, device=runner.device)
        tpl["base_emb"] = runner.embed_layer(ids_t).detach().clone()
        mem_tpls[o] = tpl
    lengths = {len(t["ids"]) for t in mem_tpls.values()}
    assert len(lengths) == 1
    L = next(iter(lengths))

    sc = op_scale * median_norm
    out_arms = {}
    for arm in ("rigid", "random"):
        slots_list = []
        orders = []
        for ep in sub_eps:
            arms = build_episode_arms(
                ep["coords3"], anchors_primary, anchors_second, runner.D, sc, ep["id"], include_all=False
            )
            slots_list.append(arms[arm])
            orders.append(ep["order"])

        # Greedy generate 7 tokens (1-2 for answer letter + 5 continuation tokens)
        n_gen = 7
        gen_ids_all = []
        for start in range(0, len(sub_eps), runner.batch_size):
            end = min(len(sub_eps), start + runner.batch_size)
            B = end - start
            emb = torch.empty((B, L, runner.D), dtype=runner.dtype, device=runner.device)
            for bi, idx in enumerate(range(start, end)):
                t = mem_tpls[orders[idx]]
                emb[bi] = t["base_emb"]
                s_t = torch.from_numpy(np.ascontiguousarray(slots_list[idx])).to(device=runner.device, dtype=runner.dtype)
                emb[bi, t["slot_pos"], :] = s_t

            # Cache-free greedy rollout of 7 tokens (100% immune to Gemma-2 HybridCache quirks)
            step_ids = []
            cur_emb = emb
            for _ in range(n_gen):
                logits_step = forward_last_logits(runner.model, cur_emb)
                nxt = logits_step.argmax(dim=-1)  # (B,)
                step_ids.append(nxt.cpu().tolist())
                nxt_emb = runner.embed_layer(nxt).unsqueeze(1)
                cur_emb = torch.cat([cur_emb, nxt_emb], dim=1)
            for bi in range(B):
                gen_ids_all.append([step_ids[s][bi] for s in range(n_gen)])

        n_spill_any = 0
        n_spill_exact_first_nonws = 0
        n_immediate_eos = 0
        n_valid_letter = 0
        n_letter_correct = 0
        first_nonws_counts = Counter()
        anchor_word_counts = Counter()
        examples = []

        for ep, gids in zip(sub_eps, gen_ids_all, strict=True):
            pieces = [runner.tokenizer.decode([tid]) for tid in gids]
            # Locate the answer letter token (step 0, or step 1 if step 0 is pure space)
            ans_step = 0
            if pieces[0].strip() == "" and len(pieces) > 1:
                ans_step = 1
            ans_piece = pieces[ans_step].strip()
            valid = (len(ans_piece) == 1 and ans_piece in ep["order"])
            if valid:
                n_valid_letter += 1
                if ep["order"].index(ans_piece) == ep["truth"]:
                    n_letter_correct += 1

            # Inspect the 5 tokens strictly AFTER ans_step
            post_ids = gids[ans_step + 1 : ans_step + 6]
            post_pieces = pieces[ans_step + 1 : ans_step + 6]
            # Truncate at first stop token
            active_pieces = []
            stopped_immediately = (len(post_ids) > 0 and post_ids[0] in runner.stop_ids)
            if stopped_immediately:
                n_immediate_eos += 1
            for tid, pc in zip(post_ids, post_pieces):
                if tid in runner.stop_ids:
                    break
                active_pieces.append(pc)
            post_text = "".join(active_pieces)

            # First non-whitespace token emitted after the answer
            first_nonws = None
            for pc in active_pieces:
                if pc.strip():
                    first_nonws = pc
                    break
            if first_nonws is not None:
                first_nonws_counts[first_nonws] += 1
                if first_nonws.strip().lower() in anchor_words:
                    n_spill_exact_first_nonws += 1

            m = anchor_pat.findall(post_text)
            if m:
                n_spill_any += 1
                for w in set(x.lower() for x in m):
                    anchor_word_counts[w] += 1
            if len(examples) < 8:
                examples.append(dict(order=ep["order"], ans=pieces[: ans_step + 1], post=active_pieces))

        out_arms[arm] = dict(
            n=len(sub_eps),
            valid_letter=n_valid_letter,
            letter_correct=n_letter_correct,
            immediate_eos=n_immediate_eos,
            spill_any_count=n_spill_any,
            spill_any_rate=float(n_spill_any / len(sub_eps)),
            spill_first_nonws_count=n_spill_exact_first_nonws,
            spill_first_nonws_rate=float(n_spill_exact_first_nonws / len(sub_eps)),
            anchor_word_counts=dict(anchor_word_counts),
            top_first_nonws_tokens=first_nonws_counts.most_common(12),
            examples=examples,
        )

    print(
        f"[B3 SPILLED ANCHORS in {time.monotonic()-t0:.1f}s] "
        f"rigid spill={out_arms['rigid']['spill_any_count']}/200 "
        f"(words={out_arms['rigid']['anchor_word_counts']}, eos={out_arms['rigid']['immediate_eos']}/200, "
        f"top={out_arms['rigid']['top_first_nonws_tokens'][:4]}) | "
        f"random spill={out_arms['random']['spill_any_count']}/200",
        flush=True,
    )
    return dict(anchor_words=anchor_words, arms=out_arms)


def build_clean_english_pool(tokenizer, n_vocab, forbid_set):
    """Collect clean single-token lowercase 4..10-letter English words from this model's tokenizer."""
    vocab = tokenizer.get_vocab()
    eng_ids = []
    # Sort by token ID so frequent/standard vocabulary comes first
    for tok_str, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if tid in forbid_set or tid >= n_vocab:
            continue
        # Handle BPE (Ġ) and SentencePiece (▁) word-start markers cleanly
        if tok_str.startswith(("Ġ", "▁", " ")):
            word = tok_str[1:]
        else:
            continue
        if 4 <= len(word) <= 10 and word.isascii() and word.isalpha() and word.islower():
            eng_ids.append(int(tid))
    return np.array(eng_ids, dtype=np.int32)


def audit_subvoronoi_exhaustive(V_f32, pairs, E_unit_f32, top20_ids, srt_ids, tokenizer, scale):
    """Exhaustive full-vocab Top-1/Top-5/Top-20/score-match audit for Arm 1 (400 in-cell vectors)."""
    in_cell = []
    for i, p in enumerate(pairs):
        in_cell.extend([V_f32[i, p["a"]], V_f32[i, p["b"]], V_f32[i, 4], V_f32[i, 5]])
    in_cell = np.stack(in_cell)  # (400, D)
    n_in = len(in_cell)
    norms = np.linalg.norm(in_cell.astype(np.float64), axis=1)
    V_unit = (in_cell.astype(np.float64) / norms[:, None]).astype(np.float32)

    S = V_unit @ E_unit_f32.T  # (400, V)
    idx = np.argpartition(S, -20, axis=1)[:, -20:]
    rows = np.arange(n_in)[:, None]
    vals = S[rows, idx]
    ord20 = np.argsort(-vals, axis=1)
    top20 = idx[rows, ord20]
    top20_vals = vals[rows, ord20]

    v_top1 = top20[:, 0] == top20_ids[0]
    v_top5 = np.all(top20[:, :5] == top20_ids[:5], axis=1)
    v_top20 = np.all(top20 == top20_ids, axis=1)

    p_all_top1 = v_top1.reshape(len(pairs), 4).all(axis=1)
    p_all_top5 = v_top5.reshape(len(pairs), 4).all(axis=1)
    p_all_top20 = v_top20.reshape(len(pairs), 4).all(axis=1)

    q1_idx = np.arange(2, n_in, 4)
    q2_idx = np.arange(3, n_in, 4)
    s_t20 = S[:, top20_ids]
    max_q_t20_diff = float(np.max(np.abs(s_t20[q1_idx] - s_t20[q2_idx])))
    all_margin = top20_vals[:, 0] - top20_vals[:, 1]
    worst_i = int(np.argmin(all_margin))

    S_out = S.copy()
    S_out[:, top20_ids] = -2.0
    max_out_val = float(S_out.max())
    mi = np.unravel_index(int(np.argmax(S_out)), S_out.shape)
    max_out_tok = tokenizer.decode([int(mi[1])])

    return dict(
        n_in_cell_vectors=int(n_in),
        vec_top1_frac=float(np.mean(v_top1)),
        vec_top5_frac=float(np.mean(v_top5)),
        vec_top20_frac=float(np.mean(v_top20)),
        pair_all_slots_top1_frac=float(np.mean(p_all_top1)),
        pair_all_slots_top5_frac=float(np.mean(p_all_top5)),
        pair_all_slots_top20_frac=float(np.mean(p_all_top20)),
        max_q1_q2_top20_score_diff=max_q_t20_diff,
        norm_max_err=float(np.max(np.abs(norms - scale))),
        cos_margin_min_all=float(all_margin.min()),
        worst_rival_token=tokenizer.decode([int(top20[worst_i, 1])]),
        max_outside_top20_cos=max_out_val,
        max_outside_top20_token=max_out_tok,
        cos_to_t19_mean=float(np.mean(s_t20[:, 19])),
    )


def run_battery4_subvoronoi(runner, pairs, primary_info, second_info, median_norm, op_scale):
    """Battery 4: Sub-Voronoi Same-Word (' lake') Counterfactual & Top-20 Score-Matched Double Dissociation."""
    t0 = time.monotonic()
    SEED = 20261222
    sc = op_scale * median_norm
    E = runner.E_cpu
    V, D = E.shape
    E_unit = (E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)).astype(np.float32)

    lake_id = primary_info[0]["id"]
    srt_ids = np.array([primary_info[1]["id"], primary_info[2]["id"], primary_info[3]["id"]], dtype=np.int32)
    wood_id = second_info[1]["id"]
    moon_id = second_info[3]["id"]

    w_lake = unit64(E[lake_id])
    word3_raw = np.stack([unit64(E[i]) for i in srt_ids])
    w_wood = unit64(E[wood_id])
    w_moon = unit64(E[moon_id])

    # Top-256 nearest tokens to ' lake' in THIS model's full embedding table
    sims_lake = E_unit @ w_lake.astype(np.float32)
    lake_order = np.argsort(-sims_lake)
    assert int(lake_order[0]) == lake_id, f"top1 of lake is not lake: {lake_order[0]} vs {lake_id}"
    top20_ids = lake_order[:20].astype(np.int32)

    B100 = np.linalg.svd(E_unit[lake_order[:100]].astype(np.float64), full_matrices=False)[2]
    B256 = np.linalg.svd(E_unit[lake_order[:256]].astype(np.float64), full_matrices=False)[2]
    e_wood = unit64(orth_to(w_wood, B100))
    e_moon = unit64(orth_to(w_moon, np.vstack([B100, e_wood[None, :]])))
    forbid_arm1 = np.vstack([B100, e_wood[None, :], e_moon[None, :]])
    assert np.allclose(forbid_arm1 @ forbid_arm1.T, np.eye(102), atol=1e-10)

    # Verify distractors map cleanly to wood and moon
    assert int(np.argmax(E_unit @ e_wood.astype(np.float32))) == wood_id
    assert int(np.argmax(E_unit @ e_moon.astype(np.float32))) == moon_id

    forbid_set = set(lake_order[:300].tolist()) | {wood_id, moon_id}
    eng_ids = build_clean_english_pool(runner.tokenizer, V, forbid_set)
    print(f"[B4] Clean English pool: {len(eng_ids)} tokens; top20 #20 cos={sims_lake[top20_ids[19]]:.4f}", flush=True)
    assert len(eng_ids) >= 2000, f"Too few clean English tokens: {len(eng_ids)}"

    # Align the 100 real BEANS-Next pairs to THIS model's (lake, salt, rope, tank) tetrahedron
    W4 = np.stack([w_lake, word3_raw[0], word3_raw[1], word3_raw[2]])
    Q_tmp = lowdin_orthonormalize(orth_to(word3_raw, w_lake))
    target_4 = unit64((W4 - W4.mean(axis=0)) @ Q_tmp.T)
    X3 = np.empty((len(pairs), 6, 3), dtype=np.float64)
    for i, p in enumerate(pairs):
        R = align_refs_procrustes(p["refs_3"], p["ref_stems"], target_4)
        pts = np.vstack([p["refs_3"], p["q1_3"][None, :], p["q2_3"][None, :]])
        X3[i] = pts @ R

    # Build top-256 English PCA subspace U256 in B256^perp
    E_fe = E_unit[eng_ids[:20000]].astype(np.float32)
    E_fe_c = E_fe - E_fe.mean(axis=0, keepdims=True)
    B100_f32 = B100.astype(np.float32)
    B256_f32 = B256.astype(np.float32)

    rng = np.random.default_rng(SEED)
    # Top-3 English PCs in B100^perp
    E_p100 = E_fe_c - (E_fe_c @ B100_f32.T) @ B100_f32
    Om_top = rng.standard_normal((D, 20)).astype(np.float32)
    Qr, _ = np.linalg.qr(E_p100 @ Om_top)
    for _ in range(3):
        Q2, _ = np.linalg.qr(E_p100.T @ Qr)
        Qr, _ = np.linalg.qr(E_p100 @ Q2)
    Ue_top, _, _ = np.linalg.svd(E_p100.T @ Qr, full_matrices=False)
    pca3_raw = Ue_top[:, :3].T.astype(np.float64)

    # Top-256 English PCs in B256^perp (U256)
    E_p256 = E_fe_c - (E_fe_c @ B256_f32.T) @ B256_f32
    Om_256 = np.random.default_rng(SEED).standard_normal((D, 280)).astype(np.float32)
    Qr2, _ = np.linalg.qr(E_p256 @ Om_256)
    Ue_256, _, _ = np.linalg.svd(E_p256.T @ Qr2, full_matrices=False)
    U256 = np.linalg.svd(orth_to(Ue_256[:, :256].T.astype(np.float64), B256), full_matrices=False)[2]

    def make_arm1_tensors(Q, alpha):
        V64 = w_lake[None, None, :] + alpha * np.einsum("nid,dj->nij", X3, Q)
        V64 = unit64(V64) * sc
        for i, p in enumerate(pairs):
            others = [j for j in range(4) if j not in (p["a"], p["b"])]
            V64[i, others[0]] = sc * e_wood
            V64[i, others[1]] = sc * e_moon
        return V64, V64.astype(np.float32)

    # Construct Q bases:
    # - vocab_pca_axes: top-3 English PCs in forbid_arm1^perp
    # - vocab_manifold_axes: 3 orthonormal axes strictly inside U256 (perp forbid_arm1) with gentle intruder
    #   deflation so ALL 400 in-cell vectors satisfy 100.0% Ordered Top-20 + <1e-5 score-matched at alpha=0.85!
    # - random_axes: isotropic Gaussian 3D basis in forbid_arm1^perp (with <=5 intruder deflations only if a
    #   stray token barely touches #20 at alpha=0.85, preserving random off-manifold geometry & exact isometry!)
    # - word_axes: orthogonal to forbid_arm1 (or B20+wood+moon / lake+wood+moon if salt/rope/tank in B100)
    word_orth_mode = "B100+wood+moon"
    w3_proj = orth_to(word3_raw, forbid_arm1)
    if np.linalg.eigvalsh(w3_proj @ w3_proj.T).min() <= 1e-3:
        B20 = np.linalg.svd(E_unit[lake_order[:20]].astype(np.float64), full_matrices=False)[2]
        forbid_word_20 = np.linalg.svd(np.vstack([B20, e_wood[None, :], e_moon[None, :]]), full_matrices=False)[2]
        w3_proj = orth_to(word3_raw, forbid_word_20)
        word_orth_mode = "B20+wood+moon"
        if np.linalg.eigvalsh(w3_proj @ w3_proj.T).min() <= 1e-3:
            forbid_word_1 = np.linalg.svd(np.vstack([w_lake[None, :], e_wood[None, :], e_moon[None, :]]), full_matrices=False)[2]
            w3_proj = orth_to(word3_raw, forbid_word_1)
            word_orth_mode = "lake+wood+moon"
    Q_word = lowdin_orthonormalize(w3_proj)
    print(f"[B4] word_axes orth_mode={word_orth_mode}", flush=True)
    Q_pca = lowdin_orthonormalize(orth_to(pca3_raw, forbid_arm1))

    alpha_target = 0.85
    in_x3 = np.concatenate([[X3[i, p["a"]], X3[i, p["b"]], X3[i, 4], X3[i, 5]] for i, p in enumerate(pairs)], axis=0)
    mask_out = np.ones(V, dtype=bool)
    mask_out[top20_ids] = False
    out_idx = np.flatnonzero(mask_out)
    E_out = E_unit[out_idx]
    c19 = float(sims_lake[top20_ids[19]])
    thresh_85 = c19 / np.sqrt(1.0 + alpha_target ** 2)

    def build_strict_top20_in_U256(alpha_val):
        E_out_U = (E_out @ U256.T.astype(np.float32))
        w_pc = np.exp(-np.arange(len(U256)) / 64.0)
        C = lowdin_orthonormalize(np.random.default_rng(SEED + 2).standard_normal((3, len(U256))) * w_pc[None, :])
        intruders = []
        thresh = c19 / np.sqrt(1.0 + alpha_val ** 2)
        for _ in range(50):
            Q_cur = lowdin_orthonormalize(orth_to(C @ U256, forbid_arm1))
            V_u = unit64(w_lake[None, :] + alpha_val * (in_x3 @ Q_cur)).astype(np.float32)
            max_per_tok = (V_u @ E_out.T).max(axis=0)
            bad = np.flatnonzero(max_per_tok >= thresh - 1e-4)
            if len(bad) == 0:
                return Q_cur, len(intruders)
            top_bad = bad[np.argsort(-max_per_tok[bad])[:2]]
            for bi in top_bad:
                intruders.append(E_out_U[bi].astype(np.float64))
            F_i = np.linalg.svd(np.stack(intruders), full_matrices=False)[2]
            C_proj = C - (C @ F_i.T) @ F_i
            if np.linalg.eigvalsh(C_proj @ C_proj.T).min() <= 1e-4:
                return None, len(intruders)
            C = lowdin_orthonormalize(C_proj)
        return None, len(intruders)

    def build_strict_top20_random(alpha_val):
        Q_cur = lowdin_orthonormalize(orth_to(np.random.default_rng(SEED + 101).standard_normal((3, D)), forbid_arm1))
        thresh = c19 / np.sqrt(1.0 + alpha_val ** 2)
        extra_forbid = [forbid_arm1]
        for _ in range(25):
            V_u = unit64(w_lake[None, :] + alpha_val * (in_x3 @ Q_cur)).astype(np.float32)
            max_per_tok = (V_u @ E_out.T).max(axis=0)
            bad = np.flatnonzero(max_per_tok >= thresh - 1e-4)
            if len(bad) == 0:
                return Q_cur
            top_bad = bad[np.argsort(-max_per_tok[bad])[:2]]
            extra_forbid.append(E_out[top_bad].astype(np.float64))
            F_all = np.linalg.svd(np.vstack(extra_forbid), full_matrices=False)[2]
            Q_cur = lowdin_orthonormalize(orth_to(Q_cur, F_all))
        return None

    chosen_man_alpha = None
    Q_man = None
    Q_rand = None
    aud_man = None
    aud_rand = None
    for cand_alpha in (0.85, 0.80, 0.75, 0.70, 0.65):
        Q_m_try, n_def = build_strict_top20_in_U256(cand_alpha)
        Q_r_try = build_strict_top20_random(cand_alpha)
        if Q_m_try is None or Q_r_try is None:
            continue
        _, V32_m_try = make_arm1_tensors(Q_m_try, cand_alpha)
        _, V32_r_try = make_arm1_tensors(Q_r_try, cand_alpha)
        am = audit_subvoronoi_exhaustive(V32_m_try, pairs, E_unit, top20_ids, srt_ids, runner.tokenizer, sc)
        ar = audit_subvoronoi_exhaustive(V32_r_try, pairs, E_unit, top20_ids, srt_ids, runner.tokenizer, sc)
        if (
            am["pair_all_slots_top20_frac"] == 1.0
            and am["max_q1_q2_top20_score_diff"] < 1e-5
            and ar["pair_all_slots_top20_frac"] == 1.0
            and ar["max_q1_q2_top20_score_diff"] < 1e-5
        ):
            chosen_man_alpha = cand_alpha
            Q_man, Q_rand = Q_m_try, Q_r_try
            aud_man, aud_rand = am, ar
            in_u256_m = float(np.mean(np.sum((Q_man @ U256.T) ** 2, axis=1)))
            in_u256_r = float(np.mean(np.sum((Q_rand @ U256.T) ** 2, axis=1)))
            print(
                f"[B4] Strict Top-20 found at alpha={cand_alpha:.2f} (deflated={n_def}, "
                f"inU256 man={in_u256_m:.3f} rand={in_u256_r:.3f})",
                flush=True,
            )
            break
    assert Q_man is not None and Q_rand is not None, "Could not find 100% Top-20 vocab_manifold_axes!"

    # Also ensure word_axes and vocab_pca_axes are 100% Top-1 == ' lake' at highest alpha <= 0.85
    def pick_max_top1_alpha(Q_mat):
        for cand_a in (0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35):
            V64_c, V32_c = make_arm1_tensors(Q_mat, cand_a)
            aud_c = audit_subvoronoi_exhaustive(V32_c, pairs, E_unit, top20_ids, srt_ids, runner.tokenizer, sc)
            if aud_c["pair_all_slots_top1_frac"] == 1.0:
                return cand_a, V64_c, V32_c, aud_c
        raise AssertionError("Could not find 100% Top-1 alpha")

    alpha_word, V64_word, V32_word, aud_word = pick_max_top1_alpha(Q_word)
    alpha_pca, V64_pca, V32_pca, aud_pca = pick_max_top1_alpha(Q_pca)
    print(f"[B4] word_axes alpha={alpha_word:.2f} (100% Top-1), vocab_pca_axes alpha={alpha_pca:.2f} (100% Top-1)", flush=True)

    V64_man, V32_man = make_arm1_tensors(Q_man, chosen_man_alpha)
    V64_rand, V32_rand = make_arm1_tensors(Q_rand, chosen_man_alpha)

    # Verify exact isometry between vocab_manifold_axes and random_axes (< 1e-6)
    U_man = unit64(V32_man.astype(np.float64))
    U_rand = unit64(V32_rand.astype(np.float64))
    iso_diff = float(np.max(np.abs(np.einsum("nid,njd->nij", U_man, U_man) - np.einsum("nid,njd->nij", U_rand, U_rand))))
    assert iso_diff < 1e-6, f"Isometry diff too large: {iso_diff}"

    # Snapped control (identical refs as word_axes, both queries snapped to exact sc * w_lake)
    V32_snap = V32_word.copy()
    V32_snap[:, 4, :] = (sc * w_lake).astype(np.float32)
    V32_snap[:, 5, :] = (sc * w_lake).astype(np.float32)
    aud_snap = audit_subvoronoi_exhaustive(V32_snap, pairs, E_unit, top20_ids, srt_ids, runner.tokenizer, sc)

    conds = {
        "word_axes": (V32_word, alpha_word, aud_word),
        "vocab_pca_axes": (V32_pca, alpha_pca, aud_pca),
        "vocab_manifold_axes": (V32_man, chosen_man_alpha, aud_man),
        "random_axes": (V32_rand, chosen_man_alpha, aud_rand),
        "snapped": (V32_snap, 0.0, aud_snap),
    }

    # Evaluate all 5 conditions (100 pairs x 2 queries = 200 turns each)
    cond_scores = {}
    deltas_by_cond = {}
    for cname, (V32, alpha_used, aud) in conds.items():
        orders = []
        slots_list = []
        for i, p in enumerate(pairs):
            refs = V32[i, :4]
            orders.append(p["order"])
            slots_list.append(np.vstack([refs, V32[i, 4:5]]))
            orders.append(p["order"])
            slots_list.append(np.vstack([refs, V32[i, 5:6]]))
        res = runner.eval_knn_batch(orders, slots_list, check_eos=False)

        both_right = 0
        both_flip = 0
        sq_hits = []
        deltas = []
        for i, p in enumerate(pairs):
            r1 = res[2 * i]
            r2 = res[2 * i + 1]
            a, b = p["a"], p["b"]
            p1, p2 = r1["pred_first"], r2["pred_first"]
            sq_hits.append(int(p1 == a))
            sq_hits.append(int(p2 == b))
            if p1 == a and p2 == b:
                both_right += 1
            elif p1 == b and p2 == a:
                both_flip += 1
            z1 = r1["logits_4"]
            z2 = r2["logits_4"]
            delta = (z1[a] - z1[b]) + (z2[b] - z2[a])
            deltas.append(delta)

        deltas_arr = np.array(deltas, dtype=np.float64)
        deltas_by_cond[cname] = deltas_arr
        br_p = float(binomtest(both_right, both_right + both_flip, 0.5).pvalue) if (both_right + both_flip) > 0 else 1.0
        cond_scores[cname] = dict(
            alpha=alpha_used,
            audit=aud,
            single_query_acc=float(np.mean(sq_hits)),
            both_right=both_right,
            both_flipped=both_flip,
            both_right_vs_flip_p=br_p,
            paired_delta=summarize_paired_contrast(deltas_arr),
        )
        print(
            f"[B4 {cname:20s} a={alpha_used:.2f}] T1={aud['pair_all_slots_top1_frac']*100:.0f}% "
            f"T20={aud['pair_all_slots_top20_frac']*100:.0f}% diff={aud['max_q1_q2_top20_score_diff']:.1e} | "
            f"SQ={np.mean(sq_hits)*100:.1f}% BR={both_right}/100 (flip={both_flip}, p={br_p:.2e}) "
            f"Delta={deltas_arr.mean():+.3f} (%>0={np.mean(deltas_arr>0)*100:.0f}%)",
            flush=True,
        )

    contrasts = {
        "vocab_manifold_minus_random": summarize_paired_contrast(
            deltas_by_cond["vocab_manifold_axes"] - deltas_by_cond["random_axes"]
        ),
        "word_minus_random": summarize_paired_contrast(
            deltas_by_cond["word_axes"] - deltas_by_cond["random_axes"]
        ),
        "vocab_pca_minus_random": summarize_paired_contrast(
            deltas_by_cond["vocab_pca_axes"] - deltas_by_cond["random_axes"]
        ),
    }
    print(
        f"[B4 DONE in {time.monotonic()-t0:.1f}s] iso_diff={iso_diff:.2e}, "
        f"man-rand Delta={contrasts['vocab_manifold_minus_random']['mean']:+.3f} "
        f"(p={contrasts['vocab_manifold_minus_random']['sign_test_p']:.2e})",
        flush=True,
    )
    # Return tensors for Battery 5 Arm 1 patching as well!
    b5_arm1_tensors = {
        "word_axes": V32_word,
        "vocab_manifold_axes": V32_man,
        "random_axes": V32_rand,
    }
    b4_report = dict(
        n_pairs=len(pairs),
        scale_mult=op_scale,
        word_axes_orth_mode=word_orth_mode,
        isometry_max_cos_diff_f32=iso_diff,
        manifold_alpha_used=chosen_man_alpha,
        lake_top20=[
            dict(rank=r + 1, id=int(tid), piece=runner.tokenizer.decode([int(tid)]), cos=float(sims_lake[tid]))
            for r, tid in enumerate(top20_ids)
        ],
        conditions=cond_scores,
        contrasts=contrasts,
    )
    return b4_report, b5_arm1_tensors, eng_ids


def select_text_induction_heads(runner, eng_ids, n_prompts=128):
    """Select top-16 pure-text label-copying heads + 16 matched + 16 random (zero audio!)."""
    t0 = time.monotonic()
    model = runner.model
    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(getattr(cfg, "num_key_value_heads", n_heads))
    group_size = n_heads // n_kv

    rng = np.random.default_rng(41195)
    word_ids = rng.choice(eng_ids, size=4 * n_prompts, replace=False).reshape(n_prompts, 4)
    golds = rng.permutation(np.arange(n_prompts) % 4)
    orders = [MIX[i % 4] for i in range(n_prompts)]

    # Switch to eager attention briefly to extract exact attention weights
    model.set_attn_implementation("eager")
    try:
        attn_to_labels = np.empty((n_prompts, n_layers, n_heads, 4), dtype=np.float32)
        text_correct = 0
        bs = min(4, runner.batch_size)
        for start in range(0, n_prompts, bs):
            end = min(n_prompts, start + bs)
            B = end - start
            tpls = [runner.get_knn_template(orders[i]) for i in range(start, end)]
            L = len(tpls[0]["ids"])
            emb = torch.empty((B, L, runner.D), dtype=runner.dtype, device=runner.device)
            label_pos_batch = []
            ans_batch = []
            for bi, idx in enumerate(range(start, end)):
                t = tpls[bi]
                emb[bi] = t["base_emb"]
                w5 = np.r_[word_ids[idx], word_ids[idx, golds[idx]]]
                w_emb = runner.embed_layer(torch.tensor(w5, dtype=torch.long, device=runner.device))
                emb[bi, t["slot_pos"], :] = w_emb
                label_pos_batch.append(t["label_pos"])
                ans_batch.append(t[runner.knn_ans_key])

            with torch.no_grad():
                out = model(inputs_embeds=emb, output_attentions=True, logits_to_keep=1, use_cache=False)
                logits = out.logits[:, -1, :].float()
                ans_t = torch.tensor(ans_batch, dtype=torch.long, device=runner.device)
                preds = logits.gather(1, ans_t).argmax(dim=-1).cpu().tolist()
                for bi, idx in enumerate(range(start, end)):
                    if preds[bi] == int(golds[idx]):
                        text_correct += 1
                # Gather last-token attention to the 4 label positions across all layers
                lp_t = torch.tensor(np.array(label_pos_batch), dtype=torch.long, device=runner.device)  # (B, 4)
                for l_idx, layer_attn in enumerate(out.attentions):
                    # layer_attn: (B, H, L, L)
                    last_a = layer_attn[:, :, -1, :]  # (B, H, L)
                    lp_exp = lp_t.unsqueeze(1).expand(B, n_heads, 4)
                    gathered = last_a.gather(-1, lp_exp).float().cpu().numpy()  # (B, H, 4)
                    attn_to_labels[start:end, l_idx] = gathered
            del out
        torch.cuda.empty_cache()
    finally:
        model.set_attn_implementation("sdpa")

    # Compute contrast & total label mass (exact formula from beans_bridge/heads/identify.py)
    x = attn_to_labels.astype(np.float64)  # (N, L, H, 4)
    total = x.sum(axis=-1)
    hit = (x * np.eye(4)[golds, None, None]).sum(axis=-1)
    contrast = (hit - (total - hit) / 3.0).mean(axis=0)  # (L, H)
    mass = total.mean(axis=0)  # (L, H)

    rank = np.argsort(-contrast.ravel(), kind="stable")
    selected = []
    for p in rank.tolist():
        l_idx, h_idx = divmod(p, n_heads)
        if sum(i == l_idx for i, _ in selected) < 4:
            selected.append((int(l_idx), int(h_idx)))
        if len(selected) == 16:
            break

    # Matched (same layer, prefer same KV group if enough unused heads exist) + Random (same layer, disjoint)
    matched = []
    random_heads = []
    rng_m = np.random.default_rng(59002)
    by_layer = {}
    for l_idx, h_idx in selected:
        by_layer.setdefault(l_idx, []).append(h_idx)

    kv_matched_count = 0
    for l_idx, q_heads in sorted(by_layer.items()):
        # Try KV-group matching first if every needed KV group has >= 2 unused heads per query
        by_kv = {}
        for h in q_heads:
            by_kv.setdefault(h // group_size, []).append(h)
        can_kv = all(
            len([j for j in range(g * group_size, (g + 1) * group_size) if j not in q_heads]) >= 2 * len(hs)
            for g, hs in by_kv.items()
        )
        if can_kv:
            for g, hs in sorted(by_kv.items()):
                opts = [j for j in range(g * group_size, (g + 1) * group_size) if j not in q_heads]
                dist = np.abs(mass[l_idx, hs][:, None] - mass[l_idx, opts][None, :])
                _, col = linear_sum_assignment(dist)
                m_here = [opts[j] for j in col.tolist()]
                matched.extend((l_idx, h) for h in m_here)
                cand = [j for j in opts if j not in m_here]
                r_here = rng_m.choice(cand, len(hs), replace=False).tolist()
                random_heads.extend((l_idx, int(h)) for h in r_here)
                kv_matched_count += len(hs)
        else:
            opts = [j for j in range(n_heads) if j not in q_heads]
            dist = np.abs(mass[l_idx, q_heads][:, None] - mass[l_idx, opts][None, :])
            _, col = linear_sum_assignment(dist)
            m_here = [opts[j] for j in col.tolist()]
            matched.extend((l_idx, h) for h in m_here)
            cand = [j for j in opts if j not in m_here]
            r_here = rng_m.choice(cand, len(q_heads), replace=False).tolist()
            random_heads.extend((l_idx, int(h)) for h in r_here)

    assert len(set(selected + matched + random_heads)) == 48
    groups = {"selected": selected, "matched": matched, "random": random_heads}
    info = dict(
        n_prompts=n_prompts,
        pure_text_acc=float(text_correct / n_prompts),
        kv_group_matched_heads=kv_matched_count,
        heads=groups,
        mean_contrast={k: float(np.mean([contrast[l, h] for l, h in v])) for k, v in groups.items()},
        mean_mass={k: float(np.mean([mass[l, h] for l, h in v])) for k, v in groups.items()},
    )
    print(
        f"[B5 HEADS in {time.monotonic()-t0:.1f}s] text_acc={text_correct}/{n_prompts} | "
        f"contrast sel={info['mean_contrast']['selected']:.4f} mat={info['mean_contrast']['matched']:.4f} "
        f"rnd={info['mean_contrast']['random']:.4f} | "
        f"mass sel={info['mean_mass']['selected']:.4f} mat={info['mean_mass']['matched']:.4f} | "
        f"kv_matched={kv_matched_count}/16",
        flush=True,
    )
    return info


@torch.no_grad()
def forward_with_oproj_hooks(model, inputs_embeds, n_heads, head_dim, record=False, patch_dict=None):
    """Run forward pass with optional o_proj pre-hooks for recording or head-level patching at last pos."""
    layers = model.model.layers
    recorded = {} if record else None
    hooks = []

    if record:
        for l_idx, layer in enumerate(layers):
            def make_rec(li):
                def hook(_mod, inp):
                    x = inp[0]  # (B, T, n_heads * head_dim)
                    B = x.shape[0]
                    recorded[li] = x[:, -1, :].detach().reshape(B, n_heads, head_dim).clone()
                return hook
            hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(make_rec(l_idx)))

    if patch_dict is not None:
        # patch_dict: {layer_idx: (head_indices_tensor, donor_tensor (B, n_heads, head_dim))}
        for l_idx, (h_idx, donor_act) in patch_dict.items():
            def make_patch(hi, d_act):
                def hook(_mod, inp):
                    x = inp[0].clone()
                    B, T, _ = x.shape
                    x_view = x.view(B, T, n_heads, head_dim)
                    x_view[:, -1, hi, :] = d_act[:, hi, :]
                    return (x,) + inp[1:]
                return hook
            hooks.append(layers[l_idx].self_attn.o_proj.register_forward_pre_hook(make_patch(h_idx, donor_act)))

    try:
        out = model(inputs_embeds=inputs_embeds, logits_to_keep=1, use_cache=False)
        logits = out.logits[:, -1, :].float()
    finally:
        for h in hooks:
            h.remove()
    return logits, recorded


def run_battery5_patching(runner, head_info, pooled_eps, pairs, b5_arm1_tensors, anchors_primary, anchors_second, median_norm, op_scale):
    """Battery 5: Exact 0.00e+00 self-patch parity + Label-Swap patching on BEANS-Next & Arm 1 Sub-Voronoi."""
    t0 = time.monotonic()
    model = runner.model
    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_heads = int(cfg.num_attention_heads)
    head_dim = int(model.model.layers[0].self_attn.o_proj.in_features // n_heads)
    sc = op_scale * median_norm

    def group_to_layer_heads(head_list):
        by_l = {}
        for l_idx, h_idx in head_list:
            by_l.setdefault(l_idx, []).append(h_idx)
        return {l: torch.tensor(hs, dtype=torch.long, device=runner.device) for l, hs in by_l.items()}

    group_specs = {k: group_to_layer_heads(v) for k, v in head_info["heads"].items()}
    all_heads_idx = torch.arange(n_heads, dtype=torch.long, device=runner.device)

    def build_emb_batch(orders, slots_list):
        tpls = [runner.get_knn_template(o) for o in orders]
        L = len(tpls[0]["ids"])
        B = len(orders)
        emb = torch.empty((B, L, runner.D), dtype=runner.dtype, device=runner.device)
        ans_ids = []
        for bi in range(B):
            t = tpls[bi]
            emb[bi] = t["base_emb"]
            s_t = torch.from_numpy(np.ascontiguousarray(slots_list[bi])).to(device=runner.device, dtype=runner.dtype)
            emb[bi, t["slot_pos"], :] = s_t
            ans_ids.append(t[runner.knn_ans_key])
        return emb, torch.tensor(ans_ids, dtype=torch.long, device=runner.device)

    # 5a. Exact 0.00e+00 self-patch parity check on 8 BEANS-Next rigid episodes
    by_dom = {"crow": [], "otter": [], "unseen": []}
    for ep in pooled_eps:
        by_dom[ep["domain"]].append(ep)
    beans_sub = by_dom["crow"][:67] + by_dom["otter"][:67] + by_dom["unseen"][:66]
    assert len(beans_sub) == 200

    chk_orders = [e["order"] for e in beans_sub[:8]]
    chk_slots = [
        build_episode_arms(e["coords3"], anchors_primary, anchors_second, runner.D, sc, e["id"], include_all=False)["rigid"]
        for e in beans_sub[:8]
    ]
    emb_chk, _ = build_emb_batch(chk_orders, chk_slots)
    z_base_chk, rec_chk = forward_with_oproj_hooks(model, emb_chk, n_heads, head_dim, record=True)
    patch_all_self = {l: (all_heads_idx, rec_chk[l]) for l in range(n_layers)}
    z_self_chk, _ = forward_with_oproj_hooks(model, emb_chk, n_heads, head_dim, patch_dict=patch_all_self)
    self_patch_max_diff = float((z_base_chk - z_self_chk).abs().max().item())
    # Also verify non-trivial mutation when patching with a different (shifted-label) donor
    don_chk_orders = [MIX[(MIX.index(o) + 1) % 4] for o in chk_orders]
    emb_don_chk, _ = build_emb_batch(don_chk_orders, chk_slots)
    _, rec_don_chk = forward_with_oproj_hooks(model, emb_don_chk, n_heads, head_dim, record=True)
    patch_all_don = {l: (all_heads_idx, rec_don_chk[l]) for l in range(n_layers)}
    z_don_patched_chk, _ = forward_with_oproj_hooks(model, emb_chk, n_heads, head_dim, patch_dict=patch_all_don)
    donor_patch_effect = float((z_don_patched_chk - z_base_chk).abs().max().item())
    print(
        f"[B5 PARITY] All-layers all-heads self-patch max diff = {self_patch_max_diff:.2e}, "
        f"donor-patch max effect = {donor_patch_effect:.2f}",
        flush=True,
    )
    assert self_patch_max_diff < 1e-5, f"Self-patch parity failed: {self_patch_max_diff}"
    assert donor_patch_effect > 0.1, f"Donor patch hook had no effect: {donor_patch_effect}"

    # 5b. BEANS-Next Label-Swap Patching (n=200, rigid vs random; cyclic label shift)
    beans_patch_report = {}
    for arm in ("rigid", "random"):
        rec_orders = [e["order"] for e in beans_sub]
        don_orders = [MIX[(MIX.index(e["order"]) + 1) % 4] for e in beans_sub]
        slots_list = [
            build_episode_arms(e["coords3"], anchors_primary, anchors_second, runner.D, sc, e["id"], include_all=False)[arm]
            for e in beans_sub
        ]

        shifts = {g: [] for g in ("full_donor", "selected", "matched", "random")}
        for start in range(0, len(beans_sub), runner.batch_size):
            end = min(len(beans_sub), start + runner.batch_size)
            B = end - start
            emb_rec, ans_rec = build_emb_batch(rec_orders[start:end], slots_list[start:end])
            emb_don, ans_don = build_emb_batch(don_orders[start:end], slots_list[start:end])

            # Note: ans_rec[bi, s] is token ID of letter rec_orders[s];
            # we want logits indexed by the 4 letters in fixed A/B/C/D order OR by (L_new, L_old)!
            z_rec, _ = forward_with_oproj_hooks(model, emb_rec, n_heads, head_dim, record=False)
            z_don, don_act = forward_with_oproj_hooks(model, emb_don, n_heads, head_dim, record=True)

            # Build (L_old_tok, L_new_tok) per episode in batch
            l_old_ids = []
            l_new_ids = []
            for bi, idx in enumerate(range(start, end)):
                nn = beans_sub[idx]["nearest"]
                # L_old is the label of slot nn in receiver; L_new is the label of slot nn in donor
                l_old_ids.append(int(ans_rec[bi, nn].item()))
                l_new_ids.append(int(ans_don[bi, nn].item()))
            l_old_t = torch.tensor(l_old_ids, dtype=torch.long, device=runner.device)
            l_new_t = torch.tensor(l_new_ids, dtype=torch.long, device=runner.device)
            ar = torch.arange(B, device=runner.device)

            base_contrast = z_rec[ar, l_new_t] - z_rec[ar, l_old_t]
            don_contrast = z_don[ar, l_new_t] - z_don[ar, l_old_t]
            shifts["full_donor"].extend((don_contrast - base_contrast).cpu().tolist())

            for gname, lmap in group_specs.items():
                pdict = {l: (hi, don_act[l]) for l, hi in lmap.items()}
                z_p, _ = forward_with_oproj_hooks(model, emb_rec, n_heads, head_dim, patch_dict=pdict)
                p_contrast = z_p[ar, l_new_t] - z_p[ar, l_old_t]
                shifts[gname].extend((p_contrast - base_contrast).cpu().tolist())

        arrs = {k: np.array(v, dtype=np.float64) for k, v in shifts.items()}
        beans_patch_report[arm] = dict(
            n=len(beans_sub),
            full_donor=summarize_paired_contrast(arrs["full_donor"]),
            selected=summarize_paired_contrast(arrs["selected"]),
            matched=summarize_paired_contrast(arrs["matched"]),
            random=summarize_paired_contrast(arrs["random"]),
            selected_minus_matched=summarize_paired_contrast(arrs["selected"] - arrs["matched"]),
            selected_minus_random=summarize_paired_contrast(arrs["selected"] - arrs["random"]),
        )
        print(
            f"[B5 BEANS {arm:6s}] full={arrs['full_donor'].mean():+.3f} | "
            f"sel={arrs['selected'].mean():+.3f} (%>0={np.mean(arrs['selected']>0)*100:.0f}%) "
            f"mat={arrs['matched'].mean():+.3f} rnd={arrs['random'].mean():+.3f} | "
            f"sel-mat={beans_patch_report[arm]['selected_minus_matched']['mean']:+.3f} "
            f"(p={beans_patch_report[arm]['selected_minus_matched']['sign_test_p']:.2e})",
            flush=True,
        )

    # 5c. Arm 1 Sub-Voronoi Label-Swap Patching (L_a <-> L_b, n=100 pairs x 2 queries)
    arm1_patch_report = {}
    for cname in ("word_axes", "vocab_manifold_axes", "random_axes"):
        V32 = b5_arm1_tensors[cname]
        rec_orders, don_orders, slots_list, meta_q = [], [], [], []
        for i, p in enumerate(pairs):
            refs = V32[i, :4]
            for q_idx, (t_rec, t_don) in enumerate([(p["a"], p["b"]), (p["b"], p["a"])]):
                rec_orders.append(p["order"])
                don_orders.append(p["swapped_order"])
                slots_list.append(np.vstack([refs, V32[i, 4 + q_idx : 5 + q_idx]]))
                meta_q.append((i, t_rec, t_don))

        raw_shifts = {g: np.zeros(len(slots_list), dtype=np.float64) for g in ("full_donor", "selected", "matched", "random")}
        for start in range(0, len(slots_list), runner.batch_size):
            end = min(len(slots_list), start + runner.batch_size)
            B = end - start
            emb_rec, ans_rec = build_emb_batch(rec_orders[start:end], slots_list[start:end])
            emb_don, ans_don = build_emb_batch(don_orders[start:end], slots_list[start:end])

            z_rec, _ = forward_with_oproj_hooks(model, emb_rec, n_heads, head_dim, record=False)
            z_don, don_act = forward_with_oproj_hooks(model, emb_don, n_heads, head_dim, record=True)

            # In receiver: slot t_rec has label L_old = ans_rec[bi, t_rec];
            # in donor (swapped_order): slot t_rec has label L_new = ans_don[bi, t_rec] (= ans_rec[bi, t_don])!
            l_old_ids = [int(ans_rec[bi, meta_q[start + bi][1]].item()) for bi in range(B)]
            l_new_ids = [int(ans_don[bi, meta_q[start + bi][1]].item()) for bi in range(B)]
            l_old_t = torch.tensor(l_old_ids, dtype=torch.long, device=runner.device)
            l_new_t = torch.tensor(l_new_ids, dtype=torch.long, device=runner.device)
            ar = torch.arange(B, device=runner.device)

            base_c = z_rec[ar, l_new_t] - z_rec[ar, l_old_t]
            don_c = z_don[ar, l_new_t] - z_don[ar, l_old_t]
            raw_shifts["full_donor"][start:end] = (don_c - base_c).cpu().numpy()

            for gname, lmap in group_specs.items():
                pdict = {l: (hi, don_act[l]) for l, hi in lmap.items()}
                z_p, _ = forward_with_oproj_hooks(model, emb_rec, n_heads, head_dim, patch_dict=pdict)
                p_c = z_p[ar, l_new_t] - z_p[ar, l_old_t]
                raw_shifts[gname][start:end] = (p_c - base_c).cpu().numpy()

        # Average over (q1, q2) per pair (100 independent pairs)
        pair_arrs = {k: v.reshape(len(pairs), 2).mean(axis=1) for k, v in raw_shifts.items()}
        arm1_patch_report[cname] = dict(
            n_pairs=len(pairs),
            full_donor=summarize_paired_contrast(pair_arrs["full_donor"]),
            selected=summarize_paired_contrast(pair_arrs["selected"]),
            matched=summarize_paired_contrast(pair_arrs["matched"]),
            random=summarize_paired_contrast(pair_arrs["random"]),
            selected_minus_matched=summarize_paired_contrast(pair_arrs["selected"] - pair_arrs["matched"]),
            selected_minus_random=summarize_paired_contrast(pair_arrs["selected"] - pair_arrs["random"]),
        )
        print(
            f"[B5 ARM1 {cname:20s}] full={pair_arrs['full_donor'].mean():+.3f} | "
            f"sel={pair_arrs['selected'].mean():+.3f} (%>0={np.mean(pair_arrs['selected']>0)*100:.0f}%) "
            f"mat={pair_arrs['matched'].mean():+.3f} rnd={pair_arrs['random'].mean():+.3f} | "
            f"sel-mat={arm1_patch_report[cname]['selected_minus_matched']['mean']:+.3f} "
            f"(p={arm1_patch_report[cname]['selected_minus_matched']['sign_test_p']:.2e})",
            flush=True,
        )

    print(f"[B5 DONE in {time.monotonic()-t0:.1f}s]", flush=True)
    return dict(
        head_selection=head_info,
        self_patch_max_abs_diff=self_patch_max_diff,
        beans_label_swap=beans_patch_report,
        arm1_label_swap=arm1_patch_report,
    )


@torch.no_grad()
def run_battery6_speech_bridge(runner, speech_data, speech_lex_info):
    """Battery 6: 4-Word Synthetic-TTS HuBERT Speech Bridge (all n=1,639 real human clips)."""
    t0 = time.monotonic()
    E = runner.E_cpu
    lex_ids = [x["id"] for x in speech_lex_info]
    words_emb = E[lex_ids].astype(np.float64)  # (4, D)

    roots = speech_data["roots"]
    samples = speech_data["samples"]
    broken_samples = speech_data["broken_samples"]
    truth = speech_data["truth"]
    groups = speech_data["groups"]
    boards = speech_data["boards"]
    n_clips = len(truth)

    # Fit exact closed-form partial isometry into THIS model's 4 written word embeddings
    y_primary, c_primary = project_speech(samples, roots, words_emb)
    y_reassign, _ = project_speech(samples, roots, np.roll(words_emb, -1, axis=0))
    y_broken, _ = project_speech(broken_samples, roots, words_emb)
    centroid, _, radius = tetrahedron(words_emb)
    centroid_f32 = centroid.astype(np.float32)

    # Prebuild templates for copy, cardinal, and all 24 boards for map & remap
    tpl_cache = {}
    for task in ("copy", "cardinal"):
        t = build_speech_template(runner.tokenizer, task, BOARDS[0])
        ids_t = torch.tensor(t["ids"], dtype=torch.long, device=runner.device)
        t["base_emb"] = runner.embed_layer(ids_t).detach().clone()
        tpl_cache[(task, None)] = t
    for b in BOARDS:
        for task in ("map", "remap"):
            t = build_speech_template(runner.tokenizer, task, b)
            ids_t = torch.tensor(t["ids"], dtype=torch.long, device=runner.device)
            t["base_emb"] = runner.embed_layer(ids_t).detach().clone()
            tpl_cache[(task, b)] = t

    def eval_speech_task(task, vectors_f32, board_list):
        # Group by template length so batching has zero padding
        by_len = {}
        for i in range(len(vectors_f32)):
            key = (task, None) if task in ("copy", "cardinal") else (task, board_list[i])
            t = tpl_cache[key]
            by_len.setdefault(len(t["ids"]), []).append((i, t))
        preds = np.empty(len(vectors_f32), dtype=np.int64)
        for L, items in by_len.items():
            for start in range(0, len(items), runner.batch_size):
                chunk = items[start : start + runner.batch_size]
                B = len(chunk)
                emb = torch.empty((B, L, runner.D), dtype=runner.dtype, device=runner.device)
                ans_batch = []
                for bi, (idx, t) in enumerate(chunk):
                    emb[bi] = t["base_emb"]
                    emb[bi, t["slot_pos"], :] = torch.from_numpy(vectors_f32[idx]).to(
                        device=runner.device, dtype=runner.dtype
                    )
                    ans_batch.append(t["ans_ids"])
                logits = forward_last_logits(runner.model, emb)
                ans_t = torch.tensor(ans_batch, dtype=torch.long, device=runner.device)
                p = logits.gather(1, ans_t).argmax(dim=-1).cpu().numpy()
                for bi, (idx, _) in enumerate(chunk):
                    preds[idx] = int(p[bi])
        return preds

    # Literal text sanity check (4 words x 4 tasks across 24 boards for map, 1 board for copy/cardinal)
    lit_ok = {}
    for task in ("copy", "cardinal", "map", "remap"):
        vecs = []
        bs = []
        golds = []
        use_boards = BOARDS if task in ("map", "remap") else [BOARDS[0]]
        for b in use_boards:
            for d in range(4):
                vecs.append(words_emb[d].astype(np.float32))
                bs.append(b)
                if task in ("copy", "cardinal"):
                    golds.append(d)
                elif task == "map":
                    golds.append(b[d])
                else:
                    golds.append(relabel_board(b)[d])
        p_lit = eval_speech_task(task, np.stack(vecs), bs)
        lit_ok[task] = float(np.mean(p_lit == np.array(golds)))

    # Centroid control on map (all 1,639 clips' boards)
    cent_vecs = np.broadcast_to(centroid_f32, (n_clips, runner.D)).copy()
    p_cent = eval_speech_task("map", cent_vecs, boards)

    # Primary on all 4 tasks
    p_copy = eval_speech_task("copy", y_primary, boards)
    p_card = eval_speech_task("cardinal", y_primary, boards)
    p_map = eval_speech_task("map", y_primary, boards)
    p_remap = eval_speech_task("remap", y_primary, boards)

    # Controls on map
    p_broken = eval_speech_task("map", y_broken, boards)
    p_reassign = eval_speech_task("map", y_reassign, boards)

    # Gold targets per clip
    gold_map = np.array([b[t] for b, t in zip(boards, truth)], dtype=np.int64)
    gold_remap = np.array([relabel_board(b)[t] for b, t in zip(boards, truth)], dtype=np.int64)
    gold_reassign_shifted = np.array([b[(t + 1) % 4] for b, t in zip(boards, truth)], dtype=np.int64)

    ok_copy = (p_copy == truth).astype(float)
    ok_card = (p_card == truth).astype(float)
    ok_map = (p_map == gold_map).astype(float)
    ok_remap = (p_remap == gold_remap).astype(float)
    ok_all4 = ((p_copy == truth) & (p_card == truth) & (p_map == gold_map) & (p_remap == gold_remap)).astype(float)
    ok_broken = (p_broken == gold_map).astype(float)
    ok_cent = (p_cent == gold_map).astype(float)
    ok_reass_orig = (p_reassign == gold_map).astype(float)
    ok_reass_shifted = (p_reassign == gold_reassign_shifted).astype(float)

    # Board-relabel consistency: did remap choice equal (map choice + 1) % 4?
    follow_remap = float(np.mean(p_remap == (p_map + 1) % 4))

    res = dict(
        n_clips=n_clips,
        nearest_proto_rule_acc=speech_data["nn_acc"],
        word_radius=radius,
        literal_text_acc=lit_ok,
        copy=summarize_metric(ok_copy, groups=groups),
        cardinal=summarize_metric(ok_card, groups=groups),
        map=summarize_metric(ok_map, groups=groups),
        remap=summarize_metric(ok_remap, groups=groups),
        all4=summarize_metric(ok_all4, groups=groups),
        broken_map=summarize_metric(ok_broken, groups=groups),
        centroid_map=summarize_metric(ok_cent, groups=groups),
        reassign_orig_grade=summarize_metric(ok_reass_orig, groups=groups),
        reassign_shifted_grade=summarize_metric(ok_reass_shifted, groups=groups),
        follow_board_remap_rate=follow_remap,
    )
    print(
        f"[B6 SPEECH in {time.monotonic()-t0:.1f}s] literal={lit_ok} | "
        f"copy={ok_copy.mean()*100:.2f}% card={ok_card.mean()*100:.2f}% "
        f"map={ok_map.mean()*100:.2f}% remap={ok_remap.mean()*100:.2f}% all4={ok_all4.mean()*100:.2f}% | "
        f"broken={ok_broken.mean()*100:.2f}% cent={ok_cent.mean()*100:.2f}% "
        f"reass_orig={ok_reass_orig.mean()*100:.2f}% reass_shift={ok_reass_shifted.mean()*100:.2f}%",
        flush=True,
    )
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--update-b4-b5", action="store_true")
    args = parser.parse_args()

    out_dir = MULTIMODEL_DIR / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()

    print(f"================ LOADING {args.model} ({args.tag}) in bf16 ================", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    model.eval()
    print(f"Loaded {args.model} in {time.monotonic()-t_start:.1f}s; VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Extract CPU float32 copy of input embedding matrix
    E_cpu = model.get_input_embeddings().weight.detach().float().cpu().numpy()
    stop_ids = get_stop_ids(tokenizer, model)
    runner = BatchedModelRunner(model, tokenizer, E_cpu, stop_ids, batch_size=args.batch_size)

    # Resolve single-token anchors & speech words
    used_ids = set()
    primary_info = resolve_word_list(tokenizer, PRIMARY_WORDS, used_ids)
    second_info = resolve_word_list(tokenizer, SECOND_WORDS, used_ids)
    speech_lex_info = resolve_word_list(tokenizer, LEX, set())

    # Pre-flight audit (norm stats, parity < 1e-3, pure-text sanity)
    audit = run_preflight_audit(runner, tokenizer, model, args.model, primary_info, second_info, speech_lex_info)
    median_norm = audit["median_native_norm"]
    anchors_primary = E_cpu[[x["id"] for x in primary_info]].astype(np.float64)
    anchors_second = E_cpu[[x["id"] for x in second_info]].astype(np.float64)

    # Load frozen datasets (CPU)
    pooled_eps, song_eps = load_beans_episodes()
    vision_eps = load_vision_episodes()
    sv_pairs = load_subvoronoi_pairs()
    speech_data = load_speech_bridge()

    if args.update_b4_b5:
        prev_scores = json.loads((out_dir / "scores.json").read_text())
        op_scale = float(prev_scores["operating_scale_mult"])
        b4, b5_arm1_tensors, eng_ids = run_battery4_subvoronoi(runner, sv_pairs, primary_info, second_info, median_norm, op_scale)
        head_info = select_text_induction_heads(runner, eng_ids, n_prompts=128)
        b5 = run_battery5_patching(
            runner, head_info, pooled_eps, sv_pairs, b5_arm1_tensors, anchors_primary, anchors_second, median_norm, op_scale
        )
        prev_scores["battery4_subvoronoi"] = b4
        (out_dir / "scores.json").write_text(json.dumps(prev_scores, indent=2) + "\n")
        (out_dir / "patching.json").write_text(json.dumps(b5, indent=2) + "\n")
        print(f"================ UPDATED B4+B5 FOR {args.tag} in {time.monotonic()-t_start:.1f}s ================", flush=True)
        del model, runner
        gc.collect()
        torch.cuda.empty_cache()
        return

    # Synthetic pilot norm-scale selection (1x, 3x, 5x)
    op_scale, pilot_report = select_norm_scale_on_synthetic(runner, anchors_primary, anchors_second, median_norm)
    audit["synthetic_scale_pilot"] = pilot_report
    audit["selected_operating_scale_mult"] = op_scale
    print(f"[SCALE SELECTED ON SYNTHETIC PILOT] op_scale = {op_scale:g}x", flush=True)

    # Run all 6 batteries
    b1 = run_battery1_beans(runner, pooled_eps, song_eps, anchors_primary, anchors_second, median_norm, op_scale)
    b2 = run_battery2_vision(runner, vision_eps, anchors_primary, anchors_second, median_norm, op_scale)
    b3 = run_battery3_spilled_anchors(runner, pooled_eps, anchors_primary, anchors_second, primary_info, median_norm, op_scale)
    b4, b5_arm1_tensors, eng_ids = run_battery4_subvoronoi(runner, sv_pairs, primary_info, second_info, median_norm, op_scale)
    head_info = select_text_induction_heads(runner, eng_ids, n_prompts=128)
    b5 = run_battery5_patching(
        runner, head_info, pooled_eps, sv_pairs, b5_arm1_tensors, anchors_primary, anchors_second, median_norm, op_scale
    )
    b6 = run_battery6_speech_bridge(runner, speech_data, speech_lex_info)

    elapsed = time.monotonic() - t_start
    audit["total_elapsed_sec"] = elapsed

    scores = dict(
        tag=args.tag,
        model_id=args.model,
        operating_scale_mult=op_scale,
        median_native_norm=median_norm,
        total_elapsed_sec=elapsed,
        battery1_beans=b1,
        battery2_vision=b2,
        battery3_spilled_anchors=b3,
        battery4_subvoronoi=b4,
        battery6_speech_bridge=b6,
    )

    (out_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    (out_dir / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    (out_dir / "patching.json").write_text(json.dumps(b5, indent=2) + "\n")

    print(f"================ FINISHED {args.tag} in {elapsed:.1f}s — SAVED TO {out_dir} ================", flush=True)
    del model, runner
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
