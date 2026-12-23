"""Frozen LLM In-Context Cross-Modal Alignment Experiment (Qwen2.5-7B-Instruct x Dasheng x ESC-50).

Tests whether a frozen LLM given N labeled seen-class audio demonstrations under a single
fixed unlabeled global rotation can name UNSEEN audio classes zero-shot.

Controls & Diagnostics:
  1. Fixed unlabeled global rotations: fixed_vocab_rot vs fixed_random_rot (exact same cosines <1e-9)
  2. Real vs Shuffled (deranged) seen-class names
  3. Scoring: MCQ (A-J), Direct Listed (10-way seq log-prob), Direct Open (unlisted seq log-prob)
  4. Seen-class matching sanity check (10-way MCQ + 40-way direct) on Split 0
  5. Scale pilot (1x vs 3x native median norm) on Split 0
  6. Fitted linear baselines (Procrustes & Ridge with LOCO CV) on exact same N seen pairs
  7. External-map N=0 direct injection reference (Ridge & Procrustes into embed_tokens)
  8. Internal hidden-state reorganization across layers l in {0,4,8,12,16,20,24,27} and N
"""
import argparse
import csv
import gc
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
HF_CACHE = OUT_DIR / "_hf_cache"
os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

sys.path.insert(0, str(OUT_DIR))
from experiment_core import (  # noqa: E402
    N_LIST,
    apply_linear_map,
    build_split_rotations,
    eval_10way_scores,
    eval_linear_10way,
    fit_procrustes,
    fit_ridge_loco_cv,
    load_esc50_dasheng,
    make_splits,
)

MODEL_REPO = "Qwen/Qwen2.5-7B-Instruct"
HIDDEN_LAYERS = [0, 4, 8, 12, 16, 20, 24, 27]
LETTERS = list("ABCDEFGHIJ")


def save_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(f".partial.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def wipe_hf_cache():
    if HF_CACHE.exists():
        shutil.rmtree(HF_CACHE, ignore_errors=True)


def expand_cache(prefix_cache, batch_size):
    """Expand a batch=1 DynamicCache to batch_size without copying prefix tensors."""
    legacy = prefix_cache.to_legacy_cache()
    expanded = tuple(
        (k.expand(batch_size, -1, -1, -1), v.expand(batch_size, -1, -1, -1))
        for k, v in legacy
    )
    return DynamicCache.from_legacy_cache(expanded)


def select_anchor_words_64(tokenizer, E_cpu, classes):
    """Select 64 arbitrary clean single-token English words disjoint from all 50 ESC-50 class names."""
    V, _ = E_cpu.shape
    forbidden = set()
    for cname in classes:
        for part in cname.lower().replace("_", " ").split():
            forbidden.add(part)
    # Also forbid prompt/MCQ keywords
    forbidden.update({"sound", "sounds", "clip", "clips", "audio", "answer", "query", "option", "options", "letter"})

    pat = re.compile(r"^ ([a-z]{4,9})$")
    base_ids = tokenizer.encode("Sounds", add_special_tokens=False)
    nl_ids = tokenizer.encode("Sounds\n", add_special_tokens=False)
    assert len(nl_ids) == len(base_ids) + 1 and nl_ids[:-1] == base_ids
    nl_id = int(nl_ids[-1])

    eq_probe = tokenizer.encode("Sounds\n lake =", add_special_tokens=False)
    w_probe = tokenizer.encode("Sounds\n lake", add_special_tokens=False)
    assert eq_probe[: len(w_probe)] == w_probe
    eq_ids = eq_probe[len(w_probe) :]

    vocab = tokenizer.get_vocab()
    cands = []
    for _, tid in vocab.items():
        tid = int(tid)
        if tid >= V:
            continue
        dec = tokenizer.decode([tid])
        m = pat.match(dec)
        if not m:
            continue
        w = m.group(1)
        if w in forbidden:
            continue
        cands.append((tid, w))
    cands.sort(key=lambda x: x[0])

    rng = np.random.default_rng(77202612)
    order = rng.permutation(len(cands))
    anchor_ids, anchor_words, used = [], [], set()
    for idx in order:
        tid, w = cands[int(idx)]
        if w in used:
            continue
        seq = tokenizer.encode(f"Sounds\n {w} = dog", add_special_tokens=False)
        dog_seq = tokenizer.encode("Sounds\n lake = dog", add_special_tokens=False)[len(eq_probe) :]
        if seq != base_ids + [nl_id, tid] + eq_ids + dog_seq:
            continue
        anchor_ids.append(tid)
        anchor_words.append(w)
        used.add(w)
        if len(anchor_ids) == 64:
            break
    assert len(anchor_ids) == 64, f"Only found {len(anchor_ids)} valid anchor words"

    # Compute median native token norm from a clean interior vocab sample
    row_norms = np.linalg.norm(E_cpu, axis=1)
    lo = min(1024, V // 10)
    hi = int(V * 0.90)
    cand_pool = np.flatnonzero(row_norms[lo:hi] > 1e-6) + lo
    rng_pool = np.random.default_rng(35188)
    pool_ids = rng_pool.choice(cand_pool, size=min(4096, len(cand_pool)), replace=False)
    median_norm = float(np.median(row_norms[pool_ids]))

    anchor_embs = E_cpu[anchor_ids].astype(np.float64)
    return dict(
        anchor_words=anchor_words,
        anchor_ids=anchor_ids,
        anchor_embs=anchor_embs,
        median_norm=median_norm,
        nl_id=nl_id,
        eq_ids=eq_ids,
    )


@torch.no_grad()
def extract_qwen_class_representations(model, tokenizer, E_cpu, classes):
    """Extract Qwen2.5 text representations for all 50 ESC-50 classes:
      - embed_tokens: mean input embedding of (' ' + class_name)
      - hidden_l{l}: last-token hidden state of 'The sound of <class_name>' for l in HIDDEN_LAYERS + [14]
    """
    device = next(model.parameters()).device
    layers_needed = sorted(set(HIDDEN_LAYERS + [14]))

    # 1) embed_tokens (using exact leading-space tokenization in context)
    ctx_base = tokenizer.encode("Sounds\n lake =", add_special_tokens=False)
    embed_vecs = []
    space_tok_lists = []
    plain_tok_lists = []
    for cname in classes:
        full = tokenizer.encode(f"Sounds\n lake = {cname}", add_special_tokens=False)
        assert full[: len(ctx_base)] == ctx_base, f"Tokenization mismatch for {cname}"
        toks = full[len(ctx_base) :]
        assert len(toks) >= 1
        space_tok_lists.append(toks)
        embed_vecs.append(E_cpu[toks].astype(np.float64).mean(axis=0))

        # Plain (start-of-assistant-turn) tokenization
        plain = tokenizer.encode(cname, add_special_tokens=False)
        assert len(plain) >= 1
        plain_tok_lists.append(plain)

    embed_tokens = np.stack(embed_vecs, axis=0)  # (50, D)

    # 2) Hidden states of "The sound of <class_name>" at exact last token of <class_name>
    hidden_by_layer = {l: [] for l in layers_needed}
    for cname in classes:
        prompt = f"The sound of {cname}"
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out = model(input_ids=inp, output_hidden_states=True, use_cache=False)
        for l in layers_needed:
            # hidden_states[0] is input embedding; hidden_states[l+1] is output of transformer layer l
            vec = out.hidden_states[l + 1][0, -1, :].float().cpu().numpy().astype(np.float64)
            hidden_by_layer[l].append(vec)
        del out
    hidden_by_layer = {l: np.stack(v, axis=0) for l, v in hidden_by_layer.items()}

    return dict(
        embed_tokens=embed_tokens,
        hidden_by_layer=hidden_by_layer,
        space_tok_lists=space_tok_lists,
        plain_tok_lists=plain_tok_lists,
    )


class QwenICLRunner:
    """Fast KV-cache-reusing evaluator for MCQ, Direct Listed, Direct Open, and Hidden States."""

    def __init__(self, model, tokenizer, E_cpu, classes, anchor_info, class_reps):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.E_t = torch.from_numpy(E_cpu).to(device=self.device, dtype=self.dtype)
        self.D = E_cpu.shape[1]
        self.classes = classes
        self.nl_id = anchor_info["nl_id"]
        self.eq_ids = anchor_info["eq_ids"]
        self.space_tok_lists = class_reps["space_tok_lists"]
        self.plain_tok_lists = class_reps["plain_tok_lists"]
        self.sample_anchor = anchor_info["anchor_words"][0]
        self.sample_anchor_id = anchor_info["anchor_ids"][0]

        # Letter token IDs for MCQ ("A" .. "J" at start of assistant turn)
        self.letter_ids = []
        for ch in LETTERS:
            t = tokenizer.encode(ch, add_special_tokens=False)
            assert len(t) == 1, f"Letter {ch} tokenized to {t}"
            self.letter_ids.append(int(t[0]))
        self.letter_ids_t = torch.tensor(self.letter_ids, dtype=torch.long, device=self.device)

        # Verify exact token boundaries for Direct Open prompt
        user_direct = (
            "Below are audio clips paired with their English sound names. "
            "For the final audio clip, output only its exact English sound name."
        )
        hdr_direct_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_direct}],
            tokenize=False,
            add_generation_prompt=True,
        ) + "Sounds"
        self.hdr_direct_ids = tokenizer.encode(hdr_direct_str, add_special_tokens=False)

        # Verify boundary for all 50 classes in direct_open format
        w0, w0_id = self.sample_anchor, self.sample_anchor_id
        for ci, cname in enumerate(classes):
            test_str = f"{hdr_direct_str}\n {w0} = {cname}\n {w0} ="
            got = tokenizer.encode(test_str, add_special_tokens=False)
            exp = (
                self.hdr_direct_ids
                + [self.nl_id, w0_id]
                + self.eq_ids
                + self.space_tok_lists[ci]
                + [self.nl_id, w0_id]
                + self.eq_ids
            )
            assert got == exp, f"Direct boundary mismatch on class {cname}"

        # Chat template markers for User-turn MCQ / Direct Listed prompts
        # Build a sentinel prompt to cleanly extract prefix before user content and assistant turn suffix
        marker_a = "MARKER_START_AAA"
        marker_b = "MARKER_END_BBB"
        tmpl = tokenizer.apply_chat_template(
            [{"role": "user", "content": marker_a + marker_b}],
            tokenize=False,
            add_generation_prompt=True,
        )
        pre_chat, rest = tmpl.split(marker_a)
        _, post_chat = rest.split(marker_b)
        self.pre_chat_str = pre_chat
        self.post_chat_str = post_chat
        self.post_chat_ids = tokenizer.encode(post_chat, add_special_tokens=False)

        # Verify clean split for user-turn query: "...Clip: <slot>" + post_chat_str + "A"
        probe_u = f"{pre_chat}Clip: {w0}{post_chat}A"
        probe_u_pre = tokenizer.encode(f"{pre_chat}Clip:", add_special_tokens=False)
        probe_u_full = tokenizer.encode(probe_u, add_special_tokens=False)
        assert probe_u_full == probe_u_pre + [w0_id] + self.post_chat_ids + [self.letter_ids[0]], (
            f"MCQ boundary mismatch: {probe_u_full[-10:]}"
        )

        # Verify plain class token boundaries right after post_chat_str
        for ci, cname in enumerate(classes):
            s_full = tokenizer.encode(f"{pre_chat}Clip: {w0}{post_chat}{cname}", add_special_tokens=False)
            assert s_full == probe_u_pre + [w0_id] + self.post_chat_ids + self.plain_tok_lists[ci], (
                f"Direct listed boundary mismatch for {cname}"
            )

    def _ids_to_emb(self, ids):
        t = torch.tensor(ids, dtype=torch.long, device=self.device)
        return self.E_t[t]

    def _build_demo_block(self, demo_vecs, demo_class_ids):
        """Build embedding tensor for N demonstrations: '\n <slot> = <class_name>' repeated N times."""
        if len(demo_class_ids) == 0:
            return torch.empty((0, self.D), dtype=self.dtype, device=self.device)
        chunks = []
        nl_e = self.E_t[self.nl_id : self.nl_id + 1]
        eq_e = self._ids_to_emb(self.eq_ids)
        vecs_t = torch.from_numpy(np.ascontiguousarray(demo_vecs)).to(device=self.device, dtype=self.dtype)
        for i, cid in enumerate(demo_class_ids):
            c_e = self._ids_to_emb(self.space_tok_lists[int(cid)])
            chunks.append(nl_e)
            chunks.append(vecs_t[i : i + 1])
            chunks.append(eq_e)
            chunks.append(c_e)
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def _prefill(self, prefix_emb):
        out = self.model(inputs_embeds=prefix_emb.unsqueeze(0), use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        del out
        return cache

    @torch.no_grad()
    def eval_mcq(self, demo_vecs, demo_class_ids, query_vecs, query_y, option_classes, batch_size=16):
        """Evaluate 10-way MCQ (A-J) with KV-cache reuse across all queries."""
        assert len(option_classes) == 10
        N = len(demo_class_ids)
        opt_lines = "\n".join(f"{LETTERS[i]}: {self.classes[c]}" for i, c in enumerate(option_classes))

        if N > 0:
            pre_str = self.pre_chat_str + "Below are audio clips paired with their English sound names:\nSounds"
            mid_str = (
                f"\n\nNow identify a NEW audio clip from these 10 options:\n{opt_lines}\n"
                "Respond with only the single letter (A-J).\nClip:"
            )
            pre_emb = self._ids_to_emb(self.tokenizer.encode(pre_str, add_special_tokens=False))
            demo_emb = self._build_demo_block(demo_vecs, demo_class_ids)
            mid_emb = self._ids_to_emb(self.tokenizer.encode(mid_str, add_special_tokens=False))
            prefix_emb = torch.cat([pre_emb, demo_emb, mid_emb], dim=0)
        else:
            pre_str = (
                self.pre_chat_str
                + f"Identify the following audio clip from these 10 options:\n{opt_lines}\n"
                + "Respond with only the single letter (A-J).\nClip:"
            )
            prefix_emb = self._ids_to_emb(self.tokenizer.encode(pre_str, add_special_tokens=False))

        prefix_cache = self._prefill(prefix_emb)
        post_emb = self._ids_to_emb(self.post_chat_ids)  # (L_post, D)
        L_post = post_emb.shape[0]

        M = len(query_vecs)
        q_t = torch.from_numpy(np.ascontiguousarray(query_vecs)).to(device=self.device, dtype=self.dtype)
        scores = np.zeros((M, 10), dtype=np.float64)

        for start in range(0, M, batch_size):
            end = min(start + batch_size, M)
            B = end - start
            suf = torch.empty((B, 1 + L_post, self.D), dtype=self.dtype, device=self.device)
            suf[:, 0, :] = q_t[start:end]
            suf[:, 1:, :] = post_emb.unsqueeze(0)
            cache_b = expand_cache(prefix_cache, B)
            out = self.model(inputs_embeds=suf, past_key_values=cache_b, use_cache=False, logits_to_keep=1)
            logits = out.logits[:, -1, :].float()  # (B, V)
            logp = F.log_softmax(logits, dim=-1)
            scores[start:end] = logp[:, self.letter_ids_t].cpu().numpy()
            del out, cache_b

        del prefix_cache
        c2l = {int(c): i for i, c in enumerate(option_classes)}
        true_local = np.array([c2l[int(c)] for c in query_y], dtype=np.int64)
        metrics = eval_10way_scores(scores, true_local)
        return metrics, scores

    @torch.no_grad()
    def _score_candidates_from_query_prefix(
        self, prefix_cache, query_vecs, pre_q_emb, post_q_emb, cand_tok_lists, batch_size=8
    ):
        """Score exact sequence log-probabilities (both length-normalized and sum) of candidate token
        sequences appended right after [pre_q_emb, query_vec, post_q_emb] sharing prefix_cache.
        """
        M = len(query_vecs)
        C = len(cand_tok_lists)
        q_t = torch.from_numpy(np.ascontiguousarray(query_vecs)).to(device=self.device, dtype=self.dtype)
        L_pre_q = pre_q_emb.shape[0]
        L_post_q = post_q_emb.shape[0]

        first_toks = torch.tensor([t[0] for t in cand_tok_lists], dtype=torch.long, device=self.device)
        multi_idx = [i for i, t in enumerate(cand_tok_lists) if len(t) > 1]
        cand_lens = np.array([len(t) for t in cand_tok_lists], dtype=np.float64)

        sum_logp = np.zeros((M, C), dtype=np.float64)

        # Precompute padded continuation token tensors for multi-token candidates
        if multi_idx:
            max_cont = max(len(cand_tok_lists[i]) - 1 for i in multi_idx)
            n_multi = len(multi_idx)
            pad_id = int(self.tokenizer.eos_token_id or 0)
            cont_in = torch.full((n_multi, max_cont), pad_id, dtype=torch.long, device=self.device)
            cont_tgt = torch.zeros((n_multi, max_cont), dtype=torch.long, device=self.device)
            cont_mask = torch.zeros((n_multi, max_cont), dtype=torch.float32, device=self.device)
            for mi, ci in enumerate(multi_idx):
                toks = cand_tok_lists[ci]
                L_rem = len(toks) - 1
                cont_in[mi, :L_rem] = torch.tensor(toks[:-1], dtype=torch.long, device=self.device)
                cont_tgt[mi, :L_rem] = torch.tensor(toks[1:], dtype=torch.long, device=self.device)
                cont_mask[mi, :L_rem] = 1.0
            cont_in_emb = self.E_t[cont_in]  # (n_multi, max_cont, D)

        for start in range(0, M, batch_size):
            end = min(start + batch_size, M)
            B = end - start
            L_q = L_pre_q + 1 + L_post_q
            suf = torch.empty((B, L_q, self.D), dtype=self.dtype, device=self.device)
            if L_pre_q > 0:
                suf[:, :L_pre_q, :] = pre_q_emb.unsqueeze(0)
            suf[:, L_pre_q, :] = q_t[start:end]
            if L_post_q > 0:
                suf[:, L_pre_q + 1 :, :] = post_q_emb.unsqueeze(0)

            cache_b = expand_cache(prefix_cache, B)
            out_q = self.model(
                inputs_embeds=suf,
                past_key_values=cache_b,
                use_cache=bool(multi_idx),
                logits_to_keep=1,
            )
            logp0 = F.log_softmax(out_q.logits[:, -1, :].float(), dim=-1)  # (B, V)
            sum_logp[start:end, :] = logp0[:, first_toks].cpu().numpy()

            if multi_idx:
                q_cache_legacy = out_q.past_key_values.to_legacy_cache()
                # Process multi-token candidates in sub-chunks to keep VRAM tight (peak < 19 GB)
                max_flat = 24
                # Process per candidate chunk so batch = B * chunk_c <= max_flat
                c_step = max(1, max_flat // B)
                for cs in range(0, n_multi, c_step):
                    ce = min(cs + c_step, n_multi)
                    nc = ce - cs
                    # Repeat-interleave query cache along batch dim: (B, ...) -> (B * nc, ...)
                    # Layout: [q0_c0, q0_c1, ..., q0_c{nc-1}, q1_c0, ...]
                    rep_legacy = tuple(
                        (
                            k.unsqueeze(1).expand(B, nc, -1, -1, -1).reshape(B * nc, *k.shape[1:]),
                            v.unsqueeze(1).expand(B, nc, -1, -1, -1).reshape(B * nc, *v.shape[1:]),
                        )
                        for k, v in q_cache_legacy
                    )
                    rep_cache = DynamicCache.from_legacy_cache(rep_legacy)
                    emb_in = cont_in_emb[cs:ce].unsqueeze(0).expand(B, nc, max_cont, self.D).reshape(B * nc, max_cont, self.D)
                    out_c = self.model(inputs_embeds=emb_in, past_key_values=rep_cache, use_cache=False)
                    lp = F.log_softmax(out_c.logits.float(), dim=-1)  # (B*nc, max_cont, V)
                    tgt = cont_tgt[cs:ce].unsqueeze(0).expand(B, nc, max_cont).reshape(B * nc, max_cont, 1)
                    msk = cont_mask[cs:ce].unsqueeze(0).expand(B, nc, max_cont).reshape(B * nc, max_cont)
                    gathered = lp.gather(-1, tgt).squeeze(-1) * msk
                    extra = gathered.sum(dim=-1).reshape(B, nc).cpu().numpy()
                    for j, ci in enumerate(multi_idx[cs:ce]):
                        sum_logp[start:end, ci] += extra[:, j]
                    del out_c, rep_cache, rep_legacy
                del q_cache_legacy
            del out_q, cache_b

        norm_logp = sum_logp / cand_lens[None, :]
        return norm_logp, sum_logp

    @torch.no_grad()
    def eval_direct_open(
        self, demo_vecs, demo_class_ids, query_vecs, query_y, candidate_classes, batch_size=8
    ):
        """Unlisted continuation '<slot> = <class_name>' scored by exact sequence log-probability."""
        hdr_emb = self._ids_to_emb(self.hdr_direct_ids)
        demo_emb = self._build_demo_block(demo_vecs, demo_class_ids)
        prefix_emb = torch.cat([hdr_emb, demo_emb], dim=0)
        prefix_cache = self._prefill(prefix_emb)

        pre_q_emb = self.E_t[self.nl_id : self.nl_id + 1]
        post_q_emb = self._ids_to_emb(self.eq_ids)
        cand_toks = [self.space_tok_lists[int(c)] for c in candidate_classes]

        norm_lp, sum_lp = self._score_candidates_from_query_prefix(
            prefix_cache, query_vecs, pre_q_emb, post_q_emb, cand_toks, batch_size=batch_size
        )
        del prefix_cache

        c2l = {int(c): i for i, c in enumerate(candidate_classes)}
        true_local = np.array([c2l[int(c)] for c in query_y], dtype=np.int64)
        if len(candidate_classes) == 10:
            m_norm = eval_10way_scores(norm_lp, true_local)
            m_sum = eval_10way_scores(sum_lp, true_local)
        else:
            # General C-way (e.g. 40-way seen-class matching)
            def _gen_metrics(mat):
                order = np.argsort(-mat, axis=1)
                top1 = float(np.mean(order[:, 0] == true_local))
                top3 = float(np.mean(np.any(order[:, :3] == true_local[:, None], axis=1)))
                ranks = np.array([int(np.flatnonzero(order[i] == true_local[i])[0]) + 1 for i in range(len(true_local))])
                cal = mat - mat.mean(axis=0, keepdims=True)
                cal_top1 = float(np.mean(np.argmax(cal, axis=1) == true_local))
                return dict(top1=top1, top3=top3, mean_rank=float(np.mean(ranks)), cal_top1=cal_top1, n_queries=len(true_local))

            m_norm = _gen_metrics(norm_lp)
            m_sum = _gen_metrics(sum_lp)
        return dict(len_norm=m_norm, raw_sum=m_sum), norm_lp

    @torch.no_grad()
    def eval_direct_listed(
        self, demo_vecs, demo_class_ids, query_vecs, query_y, option_classes, batch_size=8
    ):
        """Listed 10-option prompt scored by exact sequence log-probability of the class name."""
        assert len(option_classes) == 10
        N = len(demo_class_ids)
        names_csv = ", ".join(self.classes[c] for c in option_classes)
        if N > 0:
            pre_str = self.pre_chat_str + "Below are audio clips paired with their English sound names:\nSounds"
            mid_str = (
                f"\n\nNow identify a NEW audio clip. Choose ONLY from these 10 sound names: {names_csv}.\n"
                "Respond with only the exact sound name.\nClip:"
            )
            pre_emb = self._ids_to_emb(self.tokenizer.encode(pre_str, add_special_tokens=False))
            demo_emb = self._build_demo_block(demo_vecs, demo_class_ids)
            mid_emb = self._ids_to_emb(self.tokenizer.encode(mid_str, add_special_tokens=False))
            prefix_emb = torch.cat([pre_emb, demo_emb, mid_emb], dim=0)
        else:
            pre_str = (
                self.pre_chat_str
                + f"Identify the following audio clip. Choose ONLY from these 10 sound names: {names_csv}.\n"
                + "Respond with only the exact sound name.\nClip:"
            )
            prefix_emb = self._ids_to_emb(self.tokenizer.encode(pre_str, add_special_tokens=False))

        prefix_cache = self._prefill(prefix_emb)
        pre_q_emb = torch.empty((0, self.D), dtype=self.dtype, device=self.device)
        post_q_emb = self._ids_to_emb(self.post_chat_ids)
        cand_toks = [self.plain_tok_lists[int(c)] for c in option_classes]

        norm_lp, sum_lp = self._score_candidates_from_query_prefix(
            prefix_cache, query_vecs, pre_q_emb, post_q_emb, cand_toks, batch_size=batch_size
        )
        del prefix_cache

        c2l = {int(c): i for i, c in enumerate(option_classes)}
        true_local = np.array([c2l[int(c)] for c in query_y], dtype=np.int64)
        return dict(
            len_norm=eval_10way_scores(norm_lp, true_local),
            raw_sum=eval_10way_scores(sum_lp, true_local),
        ), norm_lp

    @torch.no_grad()
    def extract_query_hidden_states(self, demo_vecs, demo_class_ids, query_vecs, batch_size=16):
        """Extract hidden states at HIDDEN_LAYERS for both query_audio_pos and readout_pos ('=')."""
        hdr_emb = self._ids_to_emb(self.hdr_direct_ids)
        demo_emb = self._build_demo_block(demo_vecs, demo_class_ids)
        prefix_emb = torch.cat([hdr_emb, demo_emb], dim=0)
        prefix_cache = self._prefill(prefix_emb)

        nl_e = self.E_t[self.nl_id : self.nl_id + 1]
        eq_e = self._ids_to_emb(self.eq_ids)
        L_eq = eq_e.shape[0]
        M = len(query_vecs)
        q_t = torch.from_numpy(np.ascontiguousarray(query_vecs)).to(device=self.device, dtype=self.dtype)

        audio_h = {l: np.zeros((M, self.D), dtype=np.float32) for l in HIDDEN_LAYERS}
        readout_h = {l: np.zeros((M, self.D), dtype=np.float32) for l in HIDDEN_LAYERS}

        for start in range(0, M, batch_size):
            end = min(start + batch_size, M)
            B = end - start
            suf = torch.empty((B, 2 + L_eq, self.D), dtype=self.dtype, device=self.device)
            suf[:, 0, :] = nl_e
            suf[:, 1, :] = q_t[start:end]
            suf[:, 2:, :] = eq_e.unsqueeze(0)
            cache_b = expand_cache(prefix_cache, B)
            out = self.model(
                inputs_embeds=suf,
                past_key_values=cache_b,
                use_cache=False,
                output_hidden_states=True,
                logits_to_keep=1,
            )
            for l in HIDDEN_LAYERS:
                hs = out.hidden_states[l + 1]  # (B, 2+L_eq, D)
                audio_h[l][start:end] = hs[:, 1, :].float().cpu().numpy()
                readout_h[l][start:end] = hs[:, -1, :].float().cpu().numpy()
            del out, cache_b

        del prefix_cache
        return audio_h, readout_h

    @torch.no_grad()
    def verify_cache_exactness(self, demo_vecs, demo_class_ids, query_vecs, option_classes):
        """Smoke check: verify cached direct-open sequence log-probs match full uncached forward."""
        hdr_emb = self._ids_to_emb(self.hdr_direct_ids)
        demo_emb = self._build_demo_block(demo_vecs, demo_class_ids)
        prefix_emb = torch.cat([hdr_emb, demo_emb], dim=0)
        prefix_cache = self._prefill(prefix_emb)
        pre_q_emb = self.E_t[self.nl_id : self.nl_id + 1]
        post_q_emb = self._ids_to_emb(self.eq_ids)
        cand_toks = [self.space_tok_lists[int(c)] for c in option_classes]
        _, sum_cached = self._score_candidates_from_query_prefix(
            prefix_cache, query_vecs[:2], pre_q_emb, post_q_emb, cand_toks, batch_size=2
        )
        del prefix_cache

        # Compare against naive full uncached forward for query 0, all 10 candidates
        q0_e = torch.from_numpy(np.ascontiguousarray(query_vecs[0:1])).to(device=self.device, dtype=self.dtype)
        base_q = torch.cat([prefix_emb, pre_q_emb, q0_e, post_q_emb], dim=0)
        L_base = base_q.shape[0]
        max_diff = 0.0
        naive_vals = []
        for ci, toks in enumerate(cand_toks):
            c_e = self._ids_to_emb(toks)
            full = torch.cat([base_q, c_e], dim=0).unsqueeze(0)
            out = self.model(inputs_embeds=full, use_cache=False)
            lp = F.log_softmax(out.logits[0, L_base - 1 : L_base - 1 + len(toks), :].float(), dim=-1)
            naive_sum = sum(float(lp[t, tok_id].item()) for t, tok_id in enumerate(toks))
            naive_vals.append(naive_sum)
            max_diff = max(max_diff, abs(naive_sum - float(sum_cached[0, ci])))
            del out
        corr = float(np.corrcoef(naive_vals, sum_cached[0])[0, 1])
        assert corr > 0.998 and max_diff < 0.7, f"KV cache mismatch: corr={corr:.5f} max_diff={max_diff:.4f}"
        return max_diff, corr


def analyze_hidden_alignment(query_h_by_layer, text_h_by_layer, query_y, unseen_classes):
    """Compute raw and centered cosine margin, 10-way NN accuracy, and within-class audio geometry."""
    unseen_arr = np.array(unseen_classes, dtype=np.int64)
    c2l = {int(c): i for i, c in enumerate(unseen_arr)}
    true_local = np.array([c2l[int(c)] for c in query_y], dtype=np.int64)
    M = len(true_local)

    same_mask = (true_local[:, None] == true_local[None, :]) & ~np.eye(M, dtype=bool)
    diff_mask = true_local[:, None] != true_local[None, :]

    out = {}
    for l in HIDDEN_LAYERS:
        H_q = query_h_by_layer[l].astype(np.float64)  # (M, D)
        H_t = text_h_by_layer[l][unseen_arr].astype(np.float64)  # (10, D)

        # Raw cosine
        Hq_u = H_q / np.maximum(np.linalg.norm(H_q, axis=1, keepdims=True), 1e-12)
        Ht_u = H_t / np.maximum(np.linalg.norm(H_t, axis=1, keepdims=True), 1e-12)
        sims_raw = Hq_u @ Ht_u.T  # (M, 10)
        m_raw = eval_10way_scores(sims_raw, true_local)

        # Centered cosine (removes isotropic anisotropy cone of LLM hidden states)
        Hq_c = H_q - H_q.mean(axis=0, keepdims=True)
        Ht_c = H_t - H_t.mean(axis=0, keepdims=True)
        Hq_cu = Hq_c / np.maximum(np.linalg.norm(Hq_c, axis=1, keepdims=True), 1e-12)
        Ht_cu = Ht_c / np.maximum(np.linalg.norm(Ht_c, axis=1, keepdims=True), 1e-12)
        sims_cen = Hq_cu @ Ht_cu.T
        m_cen = eval_10way_scores(sims_cen, true_local)

        # Within-unseen-class audio geometry (is audio class structure preserved at layer l?)
        qq_cen = Hq_cu @ Hq_cu.T
        same_cos = float(qq_cen[same_mask].mean())
        diff_cos = float(qq_cen[diff_mask].mean())

        out[str(l)] = dict(
            raw_cos_margin=m_raw["margin"],
            raw_nn_top1=m_raw["top1"],
            raw_nn_cal_top1=m_raw["cal_top1"],
            raw_mean_cos_true=float(sims_raw[np.arange(M), true_local].mean()),
            centered_cos_margin=m_cen["margin"],
            centered_nn_top1=m_cen["top1"],
            audio_same_diff_gap=same_cos - diff_cos,
            audio_same_cos=same_cos,
            audio_diff_cos=diff_cos,
        )
    return out


def run_fitted_baselines(X, y, splits, class_reps):
    """Run fitted_procrustes and fitted_ridge (LOCO CV) on all 6 splits x N in {40, 200, 400}
    across 3 Qwen text spaces: embed_tokens, hidden_l14, hidden_l27.
    """
    spaces = {
        "embed_tokens": class_reps["embed_tokens"],
        "hidden_l14": class_reps["hidden_by_layer"][14],
        "hidden_l27": class_reps["hidden_by_layer"][27],
    }
    results = {}
    saved_embed_maps = {}  # For bonus N=0 direct injection reference

    for sp in splits:
        sid = sp["split_id"]
        results[sid] = {}
        saved_embed_maps[sid] = {}
        X_unseen = X[sp["unseen_idx"]]
        y_unseen = y[sp["unseen_idx"]]

        for space_name, text_vecs in spaces.items():
            results[sid][space_name] = {}
            for N in [40, 200, 400]:
                demo_idx = sp["demos_by_n"][N]
                X_tr = X[demo_idx]
                y_tr = y[demo_idx]

                # 1) Procrustes (on unit-normalized target text vectors with optimal isotropic scale)
                tv_unit = text_vecs / np.maximum(np.linalg.norm(text_vecs, axis=1, keepdims=True), 1e-12)
                mu_x_p, mu_y_p, W_p = fit_procrustes(X_tr, tv_unit[y_tr])
                m_proc = eval_linear_10way(X_unseen, y_unseen, sp["unseen_classes"], text_vecs, mu_x_p, mu_y_p, W_p)

                # 2) Ridge with internal leave-one-seen-class-out CV (zero peeking!)
                mu_x_r, mu_y_r, W_r, best_lam, cv_det = fit_ridge_loco_cv(
                    X_tr, y_tr, sp["seen_classes"], text_vecs, lambdas=(0.1, 1.0, 10.0, 100.0)
                )
                m_ridge = eval_linear_10way(X_unseen, y_unseen, sp["unseen_classes"], text_vecs, mu_x_r, mu_y_r, W_r)
                m_ridge["best_lambda"] = best_lam
                m_ridge["cv_details"] = cv_det

                results[sid][space_name][str(N)] = dict(
                    fitted_procrustes=m_proc,
                    fitted_ridge=m_ridge,
                )

                if space_name == "embed_tokens":
                    saved_embed_maps[sid][N] = dict(
                        procrustes=(mu_x_p, mu_y_p, W_p),
                        ridge=(mu_x_r, mu_y_r, W_r),
                    )
    return results, saved_embed_maps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test on Split 0 only")
    parser.add_argument("--keep-cache", action="store_true", help="Do not delete _hf_cache on exit")
    args = parser.parse_args()

    t0 = time.time()
    print(f"[start] smoke={args.smoke}, HF_HOME={HF_CACHE}", flush=True)

    X, y, classes = load_esc50_dasheng()
    splits = make_splits(y, classes)

    print(f"[load] Downloading/loading {MODEL_REPO} in bf16...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_REPO,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    E_cpu = model.get_input_embeddings().weight.detach().float().cpu().numpy()
    print(f"[load] Model ready in {time.time() - t0:.1f}s | E={E_cpu.shape}", flush=True)

    anchor_info = select_anchor_words_64(tokenizer, E_cpu, classes)
    print(
        f"[anchors] 64 words selected | median_native_norm={anchor_info['median_norm']:.4f} | "
        f"sample={anchor_info['anchor_words'][:6]}",
        flush=True,
    )

    class_reps = extract_qwen_class_representations(model, tokenizer, E_cpu, classes)
    runner = QwenICLRunner(model, tokenizer, E_cpu, classes, anchor_info, class_reps)
    print(f"[reps] Extracted 50 class text reps & verified all BPE boundaries ({time.time() - t0:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # 1. Fitted-Map Baselines (fast on CPU, all 6 splits)
    # ------------------------------------------------------------------
    t_fit = time.time()
    fitted_results, saved_embed_maps = run_fitted_baselines(X, y, splits, class_reps)
    save_json(OUT_DIR / "fitted_maps.json", fitted_results)
    print(f"[fitted] All 6 splits fitted_procrustes & fitted_ridge done in {time.time() - t_fit:.1f}s", flush=True)
    for sp_name in ["split_0", "semantic_bridge"]:
        m400 = fitted_results[sp_name]["hidden_l14"]["400"]
        r400 = fitted_results[sp_name]["hidden_l27"]["400"]
        e400 = fitted_results[sp_name]["embed_tokens"]["400"]
        print(
            f"  {sp_name} N=400 | embed_tokens: proc={e400['fitted_procrustes']['top1']*100:.1f}% "
            f"ridge={e400['fitted_ridge']['top1']*100:.1f}% (lam={e400['fitted_ridge']['best_lambda']}) | "
            f"hidden_l14: proc={m400['fitted_procrustes']['top1']*100:.1f}% "
            f"ridge={m400['fitted_ridge']['top1']*100:.1f}% (lam={m400['fitted_ridge']['best_lambda']}) | "
            f"hidden_l27: proc={r400['fitted_procrustes']['top1']*100:.1f}% "
            f"ridge={r400['fitted_ridge']['top1']*100:.1f}% (lam={r400['fitted_ridge']['best_lambda']})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 2. KV-Cache Exactness Smoke Check
    # ------------------------------------------------------------------
    sp0 = splits[0]
    vrot0, rrot0, rot_stats0 = build_split_rotations(
        X, sp0, anchor_info["anchor_embs"], anchor_info["median_norm"], scale=1.0
    )
    demo_idx_40 = sp0["demos_by_n"][40]
    diff_cache, corr_cache = runner.verify_cache_exactness(
        vrot0(X[demo_idx_40]), y[demo_idx_40], vrot0(X[sp0["unseen_idx"][:2]]), sp0["unseen_mcq_order"]
    )
    print(
        f"[verify] KV-cache exactness corr={corr_cache:.6f} max_abs_diff={diff_cache:.4f} | "
        f"rot cos_diff={rot_stats0['max_cos_diff']:.2e} norm_diff={rot_stats0['max_norm_diff']:.2e}",
        flush=True,
    )

    if args.smoke:
        # Fast end-to-end smoke test on Split 0 at N=0, 40, 200 (60 queries)
        q_idx = sp0["unseen_idx"][:60]
        q_y = y[q_idx]
        t_s = time.time()
        for N in [0, 40, 200]:
            d_idx = sp0["demos_by_n"][N]
            d_v = vrot0(X[d_idx]) if N > 0 else np.zeros((0, E_cpu.shape[1]))
            d_y = y[d_idx]
            q_v = vrot0(X[q_idx])
            m_mcq, _ = runner.eval_mcq(d_v, d_y, q_v, q_y, sp0["unseen_mcq_order"])
            m_do, _ = runner.eval_direct_open(d_v, d_y, q_v, q_y, sp0["unseen_mcq_order"])
            m_dl, _ = runner.eval_direct_listed(d_v, d_y, q_v, q_y, sp0["unseen_mcq_order"])
            print(
                f"  [smoke unseen N={N}] mcq={m_mcq['top1']*100:.1f}% (cal={m_mcq['cal_top1']*100:.1f}%) "
                f"dir_open={m_do['len_norm']['top1']*100:.1f}% dir_listed={m_dl['len_norm']['top1']*100:.1f}%",
                flush=True,
            )
        # Smoke seen-class matching at N=200 (first 40 held-out seen queries)
        d_idx = sp0["demos_by_n"][200]
        hs_idx = sp0["heldout_seen_idx"][:40]
        m_seen, _ = runner.eval_direct_open(
            vrot0(X[d_idx]), y[d_idx], vrot0(X[hs_idx]), y[hs_idx], sp0["seen_classes"]
        )
        print(
            f"  [smoke seen 40-way N=200] top1={m_seen['len_norm']['top1']*100:.1f}% "
            f"top3={m_seen['len_norm']['top3']*100:.1f}% ({time.time() - t_s:.1f}s)",
            flush=True,
        )
        # Smoke hidden-state extraction
        ah, rh = runner.extract_query_hidden_states(vrot0(X[d_idx]), y[d_idx], vrot0(X[q_idx]))
        h_stats = analyze_hidden_alignment(ah, class_reps["hidden_by_layer"], q_y, sp0["unseen_classes"])
        print(
            f"  [smoke hidden N=200 L27] raw_margin={h_stats['27']['raw_cos_margin']:+.4f} "
            f"cen_margin={h_stats['27']['centered_cos_margin']:+.4f} "
            f"audio_gap={h_stats['27']['audio_same_diff_gap']:+.4f}",
            flush=True,
        )
        if not args.keep_cache:
            wipe_hf_cache()
        print(f"[smoke OK] Total elapsed: {time.time() - t0:.1f}s", flush=True)
        return

    # ==================================================================
    # FULL EXPERIMENTAL SWEEP
    # ==================================================================
    # Phase A: Select scale STRICTLY on Split 0 HELD-OUT SEEN CLASSES ONLY!
    # NEVER inspect or touch unseen classes during scale selection!
    print("[scale_select] Selecting norm scale strictly on Split 0 held-out SEEN classes...", flush=True)
    hs_idx = sp0["heldout_seen_idx"]  # 400 held-out seen clips (disjoint from demos)
    hs_y = y[hs_idx]
    d200_idx = sp0["demos_by_n"][200]
    seen_scale_sweep = {}
    best_scale = 1.0
    best_seen_acc = -1.0
    for sc in [1.0, 2.0, 3.0, 5.0]:
        vrot_sc, _, _ = build_split_rotations(
            X, sp0, anchor_info["anchor_embs"], anchor_info["median_norm"], scale=sc
        )
        m_seen_sc, _ = runner.eval_direct_open(
            vrot_sc(X[d200_idx]), y[d200_idx], vrot_sc(X[hs_idx]), hs_y, sp0["seen_classes"], batch_size=8
        )
        acc_sc = m_seen_sc["len_norm"]["top1"]
        seen_scale_sweep[str(sc)] = dict(
            seen_40way_top1=acc_sc,
            seen_40way_top3=m_seen_sc["len_norm"]["top3"],
            seen_40way_cal_top1=m_seen_sc["len_norm"]["cal_top1"],
            seen_40way_sum_top1=m_seen_sc["raw_sum"]["top1"],
        )
        print(
            f"  [seen-only scale={sc:.1f}] 40-way DirOpen: top1={acc_sc*100:5.1f}% "
            f"sum={m_seen_sc['raw_sum']['top1']*100:5.1f}% cal={m_seen_sc['len_norm']['cal_top1']*100:5.1f}%",
            flush=True,
        )
        if acc_sc > best_seen_acc:
            best_seen_acc = acc_sc
            best_scale = sc
    print(f"[scale_select] Selected scale={best_scale:.1f} strictly from seen-class matching ({best_seen_acc*100:.1f}%)", flush=True)

    all_scores = dict(
        meta=dict(
            model=MODEL_REPO,
            dtype="bfloat16",
            median_native_norm=anchor_info["median_norm"],
            selected_scale_seen_only=best_scale,
            anchor_words_64=anchor_info["anchor_words"],
            classes=classes,
            splits={
                sp["split_id"]: dict(
                    is_random_cv=sp["is_random_cv"],
                    seen_classes=[classes[c] for c in sp["seen_classes"]],
                    unseen_classes=[classes[c] for c in sp["unseen_classes"]],
                    unseen_mcq_order=[classes[c] for c in sp["unseen_mcq_order"]],
                )
                for sp in splits
            },
        ),
        seen_only_scale_selection=seen_scale_sweep,
        unseen={},
        seen_matching_split0={},
        external_map_n0={},
    )
    csv_rows = []

    # ------------------------------------------------------------------
    # 3. Main Sweep: All 6 Splits (5 canonical rotating + semantic_bridge) x N x Conditions
    #    Uses selected_scale_seen_only (chosen strictly on seen classes!)
    # ------------------------------------------------------------------
    for sp in splits:
        sid = sp["split_id"]
        t_sp = time.time()
        vrot, rrot, rot_stats = build_split_rotations(
            X, sp, anchor_info["anchor_embs"], anchor_info["median_norm"], scale=best_scale
        )
        all_scores["unseen"][sid] = dict(rot_stats=rot_stats, scale=best_scale, conditions={})

        q_idx = sp["unseen_idx"]
        q_y = y[q_idx]
        opt_cls = sp["unseen_mcq_order"]

        # Precompute rotated query vectors
        q_vecs_by_rot = dict(fixed_vocab_rot=vrot(X[q_idx]), fixed_random_rot=rrot(X[q_idx]))
        rots = dict(fixed_vocab_rot=vrot, fixed_random_rot=rrot)

        for rot_name in ["fixed_vocab_rot", "fixed_random_rot"]:
            for label_mode in ["real", "shuffled"]:
                cond_key = f"{rot_name}__{label_mode}"
                all_scores["unseen"][sid]["conditions"][cond_key] = {}

                for N in N_LIST:
                    # At N=0 there are no demonstrations, so real == shuffled identically
                    if N == 0 and label_mode == "shuffled":
                        all_scores["unseen"][sid]["conditions"][cond_key]["0"] = all_scores["unseen"][sid][
                            "conditions"
                        ][f"{rot_name}__real"]["0"]
                        res = all_scores["unseen"][sid]["conditions"][cond_key]["0"]
                    else:
                        d_idx = sp["demos_by_n"][N]
                        d_v = rots[rot_name](X[d_idx]) if N > 0 else np.zeros((0, E_cpu.shape[1]))
                        if label_mode == "real":
                            d_y = y[d_idx]
                        else:
                            d_y = np.array([sp["shuffled_class_map"][int(c)] for c in y[d_idx]], dtype=np.int64)
                        q_v = q_vecs_by_rot[rot_name]

                        m_mcq, _ = runner.eval_mcq(d_v, d_y, q_v, q_y, opt_cls, batch_size=16)
                        m_dl, _ = runner.eval_direct_listed(d_v, d_y, q_v, q_y, opt_cls, batch_size=8)
                        m_do, _ = runner.eval_direct_open(d_v, d_y, q_v, q_y, opt_cls, batch_size=8)
                        res = dict(mcq=m_mcq, direct_listed=m_dl, direct_open=m_do)
                        all_scores["unseen"][sid]["conditions"][cond_key][str(N)] = res

                    csv_rows.append(
                        dict(
                            split_id=sid,
                            is_random_cv=sp["is_random_cv"],
                            rotation=rot_name,
                            label_mode=label_mode,
                            scale=best_scale,
                            N=N,
                            mcq_top1=res["mcq"]["top1"],
                            mcq_top3=res["mcq"]["top3"],
                            mcq_mean_rank=res["mcq"]["mean_rank"],
                            mcq_cal_top1=res["mcq"]["cal_top1"],
                            mcq_max_pred_share=res["mcq"]["max_pred_share"],
                            direct_listed_top1=res["direct_listed"]["len_norm"]["top1"],
                            direct_listed_top3=res["direct_listed"]["len_norm"]["top3"],
                            direct_listed_cal_top1=res["direct_listed"]["len_norm"]["cal_top1"],
                            direct_open_top1=res["direct_open"]["len_norm"]["top1"],
                            direct_open_top3=res["direct_open"]["len_norm"]["top3"],
                            direct_open_mean_rank=res["direct_open"]["len_norm"]["mean_rank"],
                            direct_open_cal_top1=res["direct_open"]["len_norm"]["cal_top1"],
                        )
                    )
                    print(
                        f"  [{sid}] {cond_key:27s} N={N:3d} | "
                        f"MCQ={res['mcq']['top1']*100:5.1f}% (cal={res['mcq']['cal_top1']*100:5.1f}%) | "
                        f"DirList={res['direct_listed']['len_norm']['top1']*100:5.1f}% | "
                        f"DirOpen={res['direct_open']['len_norm']['top1']*100:5.1f}% "
                        f"(cal={res['direct_open']['len_norm']['cal_top1']*100:5.1f}%)",
                        flush=True,
                    )

        # Save incremental checkpoint after each split
        save_json(OUT_DIR / "scores.json", all_scores)
        torch.cuda.empty_cache()
        print(f"[split done] {sid} in {time.time() - t_sp:.1f}s (total {time.time() - t0:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # 4. Seen-Class Matching Sanity Check on Split 0 (N = 40, 200, 400) at selected scale
    # ------------------------------------------------------------------
    print(f"[seen_check] Running Split 0 Seen-Class Matching sanity check (scale={best_scale:.1f})...", flush=True)
    vrot0, rrot0, _ = build_split_rotations(
        X, sp0, anchor_info["anchor_embs"], anchor_info["median_norm"], scale=best_scale
    )
    vrot_1x, _, _ = build_split_rotations(
        X, sp0, anchor_info["anchor_embs"], anchor_info["median_norm"], scale=1.0
    )
    hs_idx = sp0["heldout_seen_idx"]  # 400 clips (10 per seen class, disjoint from demos)
    hs_y = y[hs_idx]

    # Partition the 40 seen classes into 4 disjoint 10-way subsets for exact apples-to-apples 10-way MCQ
    rng_seen_mcq = np.random.default_rng(55500)
    seen_perm = rng_seen_mcq.permutation(sp0["seen_classes"])
    seen_10way_groups = [[int(c) for c in seen_perm[g * 10 : (g + 1) * 10]] for g in range(4)]

    rot_check_list = [
        (f"fixed_vocab_rot_{best_scale:.1f}x", vrot0),
        (f"fixed_random_rot_{best_scale:.1f}x", rrot0),
    ]
    if best_scale != 1.0:
        rot_check_list.append(("fixed_vocab_rot_1.0x", vrot_1x))

    for rot_name, rot_fn in rot_check_list:
        all_scores["seen_matching_split0"][rot_name] = {}
        for label_mode in ["real", "shuffled"]:
            if rot_name == "fixed_vocab_rot_1.0x" and best_scale != 1.0 and label_mode == "shuffled":
                continue
            all_scores["seen_matching_split0"][rot_name][label_mode] = {}
            for N in [40, 200, 400]:
                d_idx = sp0["demos_by_n"][N]
                d_v = rot_fn(X[d_idx])
                if label_mode == "real":
                    d_y = y[d_idx]
                    q_target = hs_y
                else:
                    d_y = np.array([sp0["shuffled_class_map"][int(c)] for c in y[d_idx]], dtype=np.int64)
                    # Under shuffled names, the consistent target for matching is the assigned fake name!
                    q_target = np.array([sp0["shuffled_class_map"][int(c)] for c in hs_y], dtype=np.int64)
                q_v = rot_fn(X[hs_idx])

                # (a) 40-way direct open matching (chance = 2.5%)
                m_40, _ = runner.eval_direct_open(d_v, d_y, q_v, q_target, sp0["seen_classes"], batch_size=8)

                # (b) 10-way MCQ & 10-way direct_open averaged across the 4 disjoint 10-class groups (chance = 10%)
                g_mcq_top1, g_mcq_cal, g_do_top1, g_do_cal = [], [], [], []
                for grp in seen_10way_groups:
                    mask = np.isin(q_target, grp)
                    gm_mcq, _ = runner.eval_mcq(d_v, d_y, q_v[mask], q_target[mask], grp, batch_size=16)
                    gm_do, _ = runner.eval_direct_open(d_v, d_y, q_v[mask], q_target[mask], grp, batch_size=8)
                    g_mcq_top1.append(gm_mcq["top1"])
                    g_mcq_cal.append(gm_mcq["cal_top1"])
                    g_do_top1.append(gm_do["len_norm"]["top1"])
                    g_do_cal.append(gm_do["len_norm"]["cal_top1"])

                res_seen = dict(
                    direct_open_40way=m_40["len_norm"],
                    mcq_10way_top1=float(np.mean(g_mcq_top1)),
                    mcq_10way_cal_top1=float(np.mean(g_mcq_cal)),
                    direct_open_10way_top1=float(np.mean(g_do_top1)),
                    direct_open_10way_cal_top1=float(np.mean(g_do_cal)),
                )
                all_scores["seen_matching_split0"][rot_name][label_mode][str(N)] = res_seen
                print(
                    f"  [seen {rot_name} {label_mode:8s}] N={N:3d} | "
                    f"40-way DirOpen={res_seen['direct_open_40way']['top1']*100:5.1f}% | "
                    f"10-way DirOpen={res_seen['direct_open_10way_top1']*100:5.1f}% | "
                    f"10-way MCQ={res_seen['mcq_10way_top1']*100:5.1f}%",
                    flush=True,
                )

    # ------------------------------------------------------------------
    # 6. Bonus Reference: External-Map Direct Injection at N=0
    # ------------------------------------------------------------------
    print("[ext_map] Running N=0 external-map direct injection reference (all 6 splits)...", flush=True)
    for sp in splits:
        sid = sp["split_id"]
        all_scores["external_map_n0"][sid] = {}
        q_idx = sp["unseen_idx"]
        q_y = y[q_idx]
        opt_cls = sp["unseen_mcq_order"]
        empty_v = np.zeros((0, E_cpu.shape[1]))
        empty_y = np.array([], dtype=np.int64)

        for N in [40, 200, 400]:
            all_scores["external_map_n0"][sid][str(N)] = {}
            for map_name in ["procrustes", "ridge"]:
                mu_x, mu_y, W = saved_embed_maps[sid][N][map_name]
                # Map unseen clips into Qwen embed_tokens space & scale to 1x median native norm
                Y_hat = apply_linear_map(X[q_idx], mu_x, mu_y, W)
                norms = np.linalg.norm(Y_hat, axis=1, keepdims=True)
                Y_hat_scaled = (Y_hat / np.maximum(norms, 1e-12)) * anchor_info["median_norm"]

                m_mcq, _ = runner.eval_mcq(empty_v, empty_y, Y_hat_scaled, q_y, opt_cls, batch_size=16)
                m_dl, _ = runner.eval_direct_listed(empty_v, empty_y, Y_hat_scaled, q_y, opt_cls, batch_size=8)
                m_do, _ = runner.eval_direct_open(empty_v, empty_y, Y_hat_scaled, q_y, opt_cls, batch_size=8)
                all_scores["external_map_n0"][sid][str(N)][map_name] = dict(
                    mcq=m_mcq, direct_listed=m_dl, direct_open=m_do
                )
        r400_r = all_scores["external_map_n0"][sid]["400"]["ridge"]
        r400_p = all_scores["external_map_n0"][sid]["400"]["procrustes"]
        print(
            f"  [ext_map N=0 {sid:15s} fit@400] "
            f"Ridge: MCQ={r400_r['mcq']['top1']*100:5.1f}% DirList={r400_r['direct_listed']['len_norm']['top1']*100:5.1f}% DirOpen={r400_r['direct_open']['len_norm']['top1']*100:5.1f}% | "
            f"Proc: MCQ={r400_p['mcq']['top1']*100:5.1f}% DirOpen={r400_p['direct_open']['len_norm']['top1']*100:5.1f}%",
            flush=True,
        )

    save_json(OUT_DIR / "scores.json", all_scores)

    # Write unseen_curves.csv
    if csv_rows:
        with open(OUT_DIR / "unseen_curves.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    # ------------------------------------------------------------------
    # 7. Inside the Model — Representation Reorganization (Splits 0, 1, 2 + semantic_bridge)
    # ------------------------------------------------------------------
    print("[hidden] Extracting internal hidden-state trajectories (Splits 0, 1, 2 + semantic_bridge, n=200 each)...", flush=True)
    hidden_traj = dict(layers=HIDDEN_LAYERS, splits={})
    for sp in [splits[0], splits[1], splits[2], splits[5]]:
        sid = sp["split_id"]
        vrot, rrot, _ = build_split_rotations(
            X, sp, anchor_info["anchor_embs"], anchor_info["median_norm"], scale=best_scale
        )
        q_idx = sp["unseen_idx_200"]
        q_y = y[q_idx]
        hidden_traj["splits"][sid] = {}

        for cond_name, rot_fn, label_mode in [
            ("fixed_vocab_rot__real", vrot, "real"),
            ("fixed_vocab_rot__shuffled", vrot, "shuffled"),
            ("fixed_random_rot__real", rrot, "real"),
        ]:
            hidden_traj["splits"][sid][cond_name] = {}
            q_v = rot_fn(X[q_idx])
            for N in N_LIST:
                if N == 0 and cond_name == "fixed_vocab_rot__shuffled":
                    hidden_traj["splits"][sid][cond_name]["0"] = hidden_traj["splits"][sid][
                        "fixed_vocab_rot__real"
                    ]["0"]
                    continue
                d_idx = sp["demos_by_n"][N]
                d_v = rot_fn(X[d_idx]) if N > 0 else np.zeros((0, E_cpu.shape[1]))
                if label_mode == "real":
                    d_y = y[d_idx]
                else:
                    d_y = np.array([sp["shuffled_class_map"][int(c)] for c in y[d_idx]], dtype=np.int64)
                audio_h, readout_h = runner.extract_query_hidden_states(d_v, d_y, q_v, batch_size=16)
                hidden_traj["splits"][sid][cond_name][str(N)] = dict(
                    query_audio_pos=analyze_hidden_alignment(
                        audio_h, class_reps["hidden_by_layer"], q_y, sp["unseen_classes"]
                    ),
                    readout_pos=analyze_hidden_alignment(
                        readout_h, class_reps["hidden_by_layer"], q_y, sp["unseen_classes"]
                    ),
                )
        s_r400 = hidden_traj["splits"][sid]["fixed_vocab_rot__real"]["400"]["query_audio_pos"]["27"]
        s_s400 = hidden_traj["splits"][sid]["fixed_vocab_rot__shuffled"]["400"]["query_audio_pos"]["27"]
        r_r400 = hidden_traj["splits"][sid]["fixed_vocab_rot__real"]["400"]["readout_pos"]["27"]
        print(
            f"  [hidden {sid:15s} N=400 L27] audio_pos real_margin={s_r400['raw_cos_margin']:+.4f} "
            f"(nn={s_r400['raw_nn_top1']*100:.1f}%) shuf_margin={s_s400['raw_cos_margin']:+.4f} | "
            f"readout_pos real_margin={r_r400['raw_cos_margin']:+.4f} (nn={r_r400['raw_nn_top1']*100:.1f}%)",
            flush=True,
        )
        torch.cuda.empty_cache()

    save_json(OUT_DIR / "hidden_trajectory.json", hidden_traj)

    # Clean up GPU memory and HF cache
    del model, runner
    gc.collect()
    torch.cuda.empty_cache()
    if not args.keep_cache:
        print(f"[cleanup] Deleting {HF_CACHE}...", flush=True)
        wipe_hf_cache()
    print(f"[DONE] Total elapsed: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
