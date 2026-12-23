"""Step 2: Zero-Example Cross-Modal Alignment & Evaluation on Frozen Qwen/Qwen2.5-7B-Instruct (bf16).

Fits ONE closed-form linear map (Procrustes or LOCO-CV Ridge) on 40 synthetic AudioLDM2 ESC-50
prototypes (plus shuffled control & real-audio-fitted upper bound) and evaluates ZERO-EXAMPLE
single-vector inference on REAL ESC-50 clips from the 10 HELD-OUT UNSEEN CLASSES across:
  - Task 1: 10-way UNSEEN class naming (cyclic A-J MCQ, direct listed seq log-prob, direct open
            seq log-prob, and direct cosine lookup in embed_tokens & layer-14 text space)
  - Task 2: 5-way ESC-50 broad semantic macro-category on 10 UNSEEN classes (cyclic A-E MCQ,
            direct 5-way seq log-prob, direct cosine)
  - Task 3: Binary living-creature reasoning on 10 UNSEEN classes (Yes/No log-odds, BalAcc, AUC)
  - Task 4: 40-way SEEN class real-audio zero-shot naming (direct 40-way seq log-prob & cosine)
  - Bonus A: SongMAE vs Dasheng on 10-way UNSEEN classes (5 CV splits)
  - Bonus B: Bioacoustics 4-way wildlife taxon stress test (200 real BEANS-Next + ESC-50 animals)

Deletes Qwen2.5-7B from _hf_cache immediately on completion.
"""
import gc
import os
import shutil
import sys
import time
from pathlib import Path

BASE_DIR = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT_DIR = BASE_DIR / "beans_bridge" / "tta_alignment"
HF_CACHE = OUT_DIR / "_hf_cache"

os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, str(OUT_DIR))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from common_tta import (
    BIO_TAXA,
    ESC50_BIO_CLASS_TO_TAXON,
    LIVING_MACRO_IDS,
    MACRO_CATEGORIES,
    apply_map_scaled,
    bootstrap_ci,
    eval_binary_scores,
    eval_kway_scores,
    fit_procrustes,
    fit_ridge_loco_cv_prototypes,
    l2_norm,
    load_esc50_features,
    make_splits,
    save_json,
)

MODEL_REPO = "Qwen/Qwen2.5-7B-Instruct"
LETTERS_10 = list("ABCDEFGHIJ")
LETTERS_5 = list("ABCDE")
LETTERS_4 = list("ABCD")


def wipe_hf_cache():
    if HF_CACHE.exists():
        shutil.rmtree(HF_CACHE, ignore_errors=True)


@torch.no_grad()
def verify_inputs_embeds_parity(model, tokenizer):
    """Verify exact 0.00e+00 logit parity between input_ids and inputs_embeds."""
    device = next(model.parameters()).device
    ids = tokenizer.encode(
        "Listen to this sound: thunder. Which sound is it? Answer with one letter.",
        return_tensors="pt",
    ).to(device)
    emb = model.get_input_embeddings()(ids)
    out_ids = model(input_ids=ids, use_cache=False).logits[:, -1, :].float()
    out_emb = model(inputs_embeds=emb, use_cache=False).logits[:, -1, :].float()
    max_diff = float((out_ids - out_emb).abs().max().item())
    print(f"[PARITY] input_ids vs inputs_embeds max_abs_diff = {max_diff:.2e}", flush=True)
    assert max_diff < 1e-5, f"Parity check failed: {max_diff}"
    return max_diff


@torch.no_grad()
def extract_qwen_text_targets(model, tokenizer, E_cpu, classes):
    """Extract Qwen2.5-7B text targets:
      - embed_mean: mean embed_tokens of (' ' + name) in context
      - embed_unit_avg: L2-unit-averaged embed_tokens of (' ' + name)
      - hidden_l14: layer-14 last-token hidden state of 'The sound of <name>'
      - macro_embed_mean: mean embed_tokens of the 5 ESC-50 macro-category names
      - bio_embed_mean: embed_tokens of ['bird', 'frog', 'insect', 'mammal']
      - median_native_norm: median norm of interior vocab tokens
    """
    device = next(model.parameters()).device
    V = E_cpu.shape[0]
    row_norms = np.linalg.norm(E_cpu, axis=1)
    lo, hi = min(1024, V // 10), int(V * 0.90)
    pool = np.flatnonzero(row_norms[lo:hi] > 1e-6) + lo
    rng = np.random.default_rng(35188)
    pool_ids = rng.choice(pool, size=min(4096, len(pool)), replace=False)
    median_norm = float(np.median(row_norms[pool_ids]))

    ctx_base = tokenizer.encode("Listen to this sound:", add_special_tokens=False)
    embed_mean = []
    embed_unit_avg = []
    plain_tok_lists = []
    for cname in classes:
        full = tokenizer.encode(f"Listen to this sound: {cname}", add_special_tokens=False)
        assert full[: len(ctx_base)] == ctx_base, f"Context tokenization mismatch for {cname}"
        toks = full[len(ctx_base) :]
        vecs = E_cpu[toks].astype(np.float64)
        embed_mean.append(vecs.mean(axis=0))
        u_avg = l2_norm(vecs).mean(axis=0)
        embed_unit_avg.append(l2_norm(u_avg) * median_norm)

        plain = tokenizer.encode(cname, add_special_tokens=False)
        assert len(plain) >= 1
        plain_tok_lists.append(plain)

    embed_mean = np.stack(embed_mean, axis=0)
    embed_unit_avg = np.stack(embed_unit_avg, axis=0)

    # Layer-14 hidden state of "The sound of <class>" (mid-layer diagnostic)
    hidden_l14 = []
    for cname in classes:
        ids = tokenizer.encode(f"The sound of {cname}", add_special_tokens=False)
        out = model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), output_hidden_states=True, use_cache=False)
        hidden_l14.append(out.hidden_states[15][0, -1, :].float().cpu().numpy().astype(np.float64))
        del out
    hidden_l14 = np.stack(hidden_l14, axis=0)

    # Macro-category embeddings & plain token lists
    macro_embed = []
    macro_plain_toks = []
    for mname in MACRO_CATEGORIES:
        full = tokenizer.encode(f"Listen to this sound: {mname}", add_special_tokens=False)
        toks = full[len(ctx_base) :]
        macro_embed.append(E_cpu[toks].astype(np.float64).mean(axis=0))
        macro_plain_toks.append(tokenizer.encode(mname, add_special_tokens=False))
    macro_embed = np.stack(macro_embed, axis=0)

    # Bioacoustics 4 taxon embeddings & plain token lists
    bio_embed = []
    bio_plain_toks = []
    for tname in BIO_TAXA:
        full = tokenizer.encode(f"Listen to this sound: {tname}", add_special_tokens=False)
        toks = full[len(ctx_base) :]
        bio_embed.append(E_cpu[toks].astype(np.float64).mean(axis=0))
        bio_plain_toks.append(tokenizer.encode(tname, add_special_tokens=False))
    bio_embed = np.stack(bio_embed, axis=0)

    print(
        f"[TARGETS] median_native_norm={median_norm:.4f} | "
        f"class embed_mean norm med={np.median(np.linalg.norm(embed_mean, axis=1)):.4f} | "
        f"bio_toks={[len(x) for x in bio_plain_toks]}",
        flush=True,
    )
    return dict(
        median_norm=median_norm,
        embed_mean=embed_mean,
        embed_unit_avg=embed_unit_avg,
        hidden_l14=hidden_l14,
        plain_tok_lists=plain_tok_lists,
        macro_embed=macro_embed,
        macro_plain_toks=macro_plain_toks,
        bio_embed=bio_embed,
        bio_plain_toks=bio_plain_toks,
    )


class ZeroExampleQwenEvaluator:
    """Clean, fast single-slot zero-example evaluator with exact chat-template boundary checks."""

    def __init__(self, model, tokenizer, E_cpu):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.E_t = torch.from_numpy(E_cpu).to(device=self.device, dtype=self.dtype)
        self.D = E_cpu.shape[1]

        # Extract exact chat template pre/post strings around user content
        m_a, m_b = "MARKER_START_AAA", "MARKER_END_BBB"
        tmpl = tokenizer.apply_chat_template(
            [{"role": "user", "content": m_a + m_b}],
            tokenize=False,
            add_generation_prompt=True,
        )
        self.pre_chat, rest = tmpl.split(m_a)
        _, self.post_chat = rest.split(m_b)

        # Verify clean single-slot boundary: pre_str + "<word>" + post_str
        # Using a clean leading-space word " lake" between "Listen to this sound:" and "."
        w_str = " lake"
        w_ids = tokenizer.encode(f"{self.pre_chat}Listen to this sound:{w_str}.", add_special_tokens=False)
        pre_ids = tokenizer.encode(f"{self.pre_chat}Listen to this sound:", add_special_tokens=False)
        dot_ids = tokenizer.encode(".", add_special_tokens=False)
        # Verify pre_ids + [lake_id] + dot_ids == w_ids
        assert w_ids[: len(pre_ids)] == pre_ids and w_ids[-len(dot_ids) :] == dot_ids and len(w_ids) == len(pre_ids) + 1 + len(dot_ids), (
            f"Slot boundary check failed: {pre_ids[-3:]} | {w_ids[len(pre_ids)-2:]}"
        )
        self.lake_id = int(w_ids[len(pre_ids)])
        self.pre_slot_ids = pre_ids
        self.pre_slot_emb = self._ids_to_emb(pre_ids)  # (L_pre, D)

        # Single-token IDs for letters A..J and Yes/No
        self.letter_ids = {}
        for ch in LETTERS_10:
            t = tokenizer.encode(ch, add_special_tokens=False)
            assert len(t) == 1
            self.letter_ids[ch] = int(t[0])
        yes_t = tokenizer.encode("Yes", add_special_tokens=False)
        no_t = tokenizer.encode("No", add_special_tokens=False)
        assert len(yes_t) == 1 and len(no_t) == 1
        self.yes_id = int(yes_t[0])
        self.no_id = int(no_t[0])

    def _ids_to_emb(self, ids):
        t = torch.tensor(ids, dtype=torch.long, device=self.device)
        return self.E_t[t]

    def _post_slot_emb(self, suffix_text):
        """Tokenize suffix_text (starting with '.') + post_chat cleanly without merging across the slot."""
        # Tokenize with dummy anchor word and slice after it to guarantee exact BPE boundary
        full = self.tokenizer.encode(
            f"{self.pre_chat}Listen to this sound: lake{suffix_text}{self.post_chat}",
            add_special_tokens=False,
        )
        assert full[: len(self.pre_slot_ids)] == self.pre_slot_ids
        assert full[len(self.pre_slot_ids)] == self.lake_id, "Anchor token merged with suffix!"
        # Skip pre_slot_ids + 1 dummy anchor token (" lake")
        suf_ids = full[len(self.pre_slot_ids) + 1 :]
        return self._ids_to_emb(suf_ids), suf_ids

    @torch.no_grad()
    def eval_single_token_choices(self, query_vecs, suffix_text, choice_token_ids, batch_size=32):
        """Run [pre_slot, audio_vec, post_slot(suffix_text)] and return log-probs over choice_token_ids."""
        post_emb, _ = self._post_slot_emb(suffix_text)
        L_pre, L_post = self.pre_slot_emb.shape[0], post_emb.shape[0]
        M = len(query_vecs)
        q_t = torch.from_numpy(np.ascontiguousarray(query_vecs)).to(device=self.device, dtype=self.dtype)
        choice_t = torch.tensor(choice_token_ids, dtype=torch.long, device=self.device)
        scores = np.zeros((M, len(choice_token_ids)), dtype=np.float64)

        for start in range(0, M, batch_size):
            end = min(start + batch_size, M)
            B = end - start
            inp = torch.empty((B, L_pre + 1 + L_post, self.D), dtype=self.dtype, device=self.device)
            inp[:, :L_pre, :] = self.pre_slot_emb.unsqueeze(0)
            inp[:, L_pre, :] = q_t[start:end]
            inp[:, L_pre + 1 :, :] = post_emb.unsqueeze(0)
            out = self.model(inputs_embeds=inp, use_cache=False, logits_to_keep=1)
            logp = F.log_softmax(out.logits[:, -1, :].float(), dim=-1)
            scores[start:end] = logp[:, choice_t].cpu().numpy()
            del out
        return scores

    @torch.no_grad()
    def eval_cyclic_mcq(self, query_vecs, true_local_idx, option_names, question_header, letters, batch_size=32):
        """Evaluate K-way MCQ with balanced cyclic option rotation across clips (shift = i % K)."""
        K = len(option_names)
        assert len(letters) == K
        M = len(query_vecs)
        letter_toks = [self.letter_ids[ch] for ch in letters]
        # Canonical score matrix aligned to option_names[0..K-1]
        scores_canon = np.zeros((M, K), dtype=np.float64)

        for shift in range(K):
            idxs = np.arange(shift, M, K)
            if len(idxs) == 0:
                continue
            # Position p displays canonical option (p + shift) % K
            rotated_names = [option_names[(p + shift) % K] for p in range(K)]
            opt_lines = "\n".join(f"{letters[p]}: {rotated_names[p]}" for p in range(K))
            suffix = f". {question_header}\n{opt_lines}\nAnswer with one letter."
            sub_scores = self.eval_single_token_choices(query_vecs[idxs], suffix, letter_toks, batch_size=batch_size)
            for p in range(K):
                canon_c = (p + shift) % K
                scores_canon[idxs, canon_c] = sub_scores[:, p]

        metrics = eval_kway_scores(scores_canon, true_local_idx)
        return metrics, scores_canon

    @torch.no_grad()
    def eval_seq_logprob(self, query_vecs, suffix_text, cand_tok_lists, true_local_idx, batch_size=16):
        """Exact sequence log-prob (both length-normalized and sum) for C candidate strings
        appended right after [pre_slot, audio_vec, post_slot(suffix_text)].
        """
        post_emb, _ = self._post_slot_emb(suffix_text)
        L_pre, L_post = self.pre_slot_emb.shape[0], post_emb.shape[0]
        M = len(query_vecs)
        C = len(cand_tok_lists)
        q_t = torch.from_numpy(np.ascontiguousarray(query_vecs)).to(device=self.device, dtype=self.dtype)

        first_toks = torch.tensor([t[0] for t in cand_tok_lists], dtype=torch.long, device=self.device)
        multi_idx = [i for i, t in enumerate(cand_tok_lists) if len(t) > 1]
        cand_lens = np.array([len(t) for t in cand_tok_lists], dtype=np.float64)
        sum_logp = np.zeros((M, C), dtype=np.float64)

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
            inp = torch.empty((B, L_pre + 1 + L_post, self.D), dtype=self.dtype, device=self.device)
            inp[:, :L_pre, :] = self.pre_slot_emb.unsqueeze(0)
            inp[:, L_pre, :] = q_t[start:end]
            inp[:, L_pre + 1 :, :] = post_emb.unsqueeze(0)

            out_q = self.model(inputs_embeds=inp, use_cache=bool(multi_idx), logits_to_keep=1)
            logp0 = F.log_softmax(out_q.logits[:, -1, :].float(), dim=-1)
            sum_logp[start:end] = logp0[:, first_toks].cpu().numpy()

            if multi_idx:
                q_cache = out_q.past_key_values
                legacy_q = q_cache.to_legacy_cache()
                n_multi = len(multi_idx)
                for bi in range(B):
                    # Expand single query's cache across n_multi multi-token candidates
                    from transformers.cache_utils import DynamicCache
                    c_exp = DynamicCache.from_legacy_cache(
                        tuple(
                            (k[bi : bi + 1].expand(n_multi, -1, -1, -1), v[bi : bi + 1].expand(n_multi, -1, -1, -1))
                            for k, v in legacy_q
                        )
                    )
                    out_c = self.model(inputs_embeds=cont_in_emb, past_key_values=c_exp, use_cache=False)
                    lp_c = F.log_softmax(out_c.logits.float(), dim=-1)
                    gathered = lp_c.gather(-1, cont_tgt.unsqueeze(-1)).squeeze(-1)
                    extra = (gathered * cont_mask).sum(dim=-1).cpu().numpy()
                    sum_logp[start + bi, multi_idx] += extra
                    del out_c, c_exp
                del q_cache, legacy_q
            del out_q

        norm_logp = sum_logp / cand_lens[None, :]
        m_norm = eval_kway_scores(norm_logp, true_local_idx)
        m_sum = eval_kway_scores(sum_logp, true_local_idx)
        m_norm["sum_top1"] = m_sum["top1"]
        m_norm["sum_cal_top1"] = m_sum["cal_top1"]
        m_norm["sum_mean_rank"] = m_sum["mean_rank"]
        return m_norm, norm_logp


def build_maps_for_split(synth_protos, real_cents, target_vecs, seen_classes, shuffled_map):
    """Fit all 6 closed-form maps on ONLY the 40 seen classes (zero unseen peeking!)."""
    seen_arr = np.array(seen_classes, dtype=np.int64)
    shuf_arr = np.array([shuffled_map[int(c)] for c in seen_classes], dtype=np.int64)

    X_s = synth_protos[seen_arr]
    X_r = real_cents[seen_arr]
    Y_true = target_vecs[seen_arr]
    Y_shuf = target_vecs[shuf_arr]

    maps = {}
    maps["synth_procrustes"] = fit_procrustes(X_s, Y_true)
    maps["synth_ridge"] = fit_ridge_loco_cv_prototypes(X_s, Y_true)
    maps["synth_shuffled_procrustes"] = fit_procrustes(X_s, Y_shuf)
    maps["synth_shuffled_ridge"] = fit_ridge_loco_cv_prototypes(X_s, Y_shuf)
    maps["real_procrustes"] = fit_procrustes(X_r, Y_true)
    maps["real_ridge"] = fit_ridge_loco_cv_prototypes(X_r, Y_true)
    return maps


def eval_direct_cosine(X_test, true_local_idx, cand_text_vecs, fitted_map):
    """Evaluate direct cosine lookup in Qwen2.5 text space (NO LLM forward pass!).
    Reports seen-mean-centered cosine (removes anisotropy cone using ONLY seen mu_y) and raw cosine.
    """
    Y_hat_c = l2_norm((X_test - fitted_map["mu_x"]) @ fitted_map["W"])
    cand_c = l2_norm(cand_text_vecs - fitted_map["mu_y"][None, :])
    m_cen = eval_kway_scores(Y_hat_c @ cand_c.T, true_local_idx)

    Y_hat_raw = l2_norm((X_test - fitted_map["mu_x"]) @ fitted_map["W"] + fitted_map["mu_y"][None, :])
    cand_raw = l2_norm(cand_text_vecs)
    m_raw = eval_kway_scores(Y_hat_raw @ cand_raw.T, true_local_idx)

    out = dict(m_cen)
    out["raw_top1"] = m_raw["top1"]
    out["raw_mean_rank"] = m_raw["mean_rank"]
    return out


def main():
    t0 = time.time()
    esc = load_esc50_features()
    classes = esc["classes"]
    splits = make_splits(esc["y"], classes)

    # Load Step 1 synthetic & bioacoustics features
    sz = np.load(OUT_DIR / "synth_features.npz", allow_pickle=True)
    synth_dash = sz["dasheng"].astype(np.float64)
    synth_song = sz["songmae"].astype(np.float64)
    synth_y = sz["target"].astype(np.int64)

    synth_dash_protos = l2_norm(np.stack([synth_dash[synth_y == c].mean(0) for c in range(50)]))
    synth_song_protos = l2_norm(np.stack([synth_song[synth_y == c].mean(0) for c in range(50)]))
    real_dash_cents_all = l2_norm(np.stack([esc["dasheng"][esc["y"] == c].mean(0) for c in range(50)]))
    real_song_cents_all = l2_norm(np.stack([esc["songmae"][esc["y"] == c].mean(0) for c in range(50)]))

    bz = np.load(OUT_DIR / "bio_features.npz", allow_pickle=True)
    bio_synth_dash = bz["synth_dasheng"].astype(np.float64)
    bio_synth_y = bz["synth_y"].astype(np.int64)
    beans_real_dash = bz["beans_real_dasheng"].astype(np.float64)
    beans_real_y = bz["beans_real_y"].astype(np.int64)

    # Load frozen Qwen2.5-7B-Instruct in bf16
    print(f"[QWEN] Loading {MODEL_REPO} in bfloat16 (HF_HOME={HF_CACHE})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_REPO,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    ).eval()
    parity_diff = verify_inputs_embeds_parity(model, tokenizer)
    E_cpu = model.get_input_embeddings().weight.detach().float().cpu().numpy()

    targets = extract_qwen_text_targets(model, tokenizer, E_cpu, classes)
    evaluator = ZeroExampleQwenEvaluator(model, tokenizer, E_cpu)
    med_norm = targets["median_norm"]

    # =========================================================================
    # STRICT SEEN-ONLY PILOT ON SPLIT 0 (30 seen -> 10 held-out SEEN classes!)
    # ZERO peeking at any of the 10 unseen classes for scale or target selection!
    # =========================================================================
    print("\n[PILOT - STRICT SEEN-ONLY] Split 0: 30 seen -> 10 held-out SEEN classes (ZERO unseen peeking!)...", flush=True)
    sp0 = splits[0]
    rng_pilot = np.random.default_rng(77700)
    seen0_perm = rng_pilot.permutation(sp0["seen_classes"])
    pilot_val_cls = sorted(int(c) for c in seen0_perm[:10])
    pilot_tr_cls = sorted(int(c) for c in seen0_perm[10:])
    assert set(pilot_val_cls).isdisjoint(set(sp0["unseen_classes"]))
    assert set(pilot_tr_cls).isdisjoint(set(sp0["unseen_classes"]))

    # Use 100 balanced clips (10 per pilot_val_cls) strictly from seen classes
    val_idx0 = np.concatenate([
        rng_pilot.permutation(np.flatnonzero(esc["y"] == c))[:10] for c in pilot_val_cls
    ])
    X_val0 = esc["dasheng"][val_idx0]
    c2l0 = {int(c): i for i, c in enumerate(pilot_val_cls)}
    y_val0_local = np.array([c2l0[int(c)] for c in esc["y"][val_idx0]], dtype=np.int64)
    val0_names = [classes[c] for c in pilot_val_cls]
    val0_toks = [targets["plain_tok_lists"][c] for c in pilot_val_cls]
    # Derangement on the 30 pilot training classes
    p_tr_arr = np.array(pilot_tr_cls, dtype=np.int64)
    while True:
        p_shuf = rng_pilot.permutation(p_tr_arr)
        if not np.any(p_shuf == p_tr_arr):
            break
    pilot_shuf_map = {int(a): int(b) for a, b in zip(p_tr_arr, p_shuf)}

    pilot_results = {}
    for tgt_name in ["embed_mean", "embed_unit_avg"]:
        t_vecs = targets[tgt_name]
        maps0 = build_maps_for_split(
            synth_dash_protos, real_dash_cents_all, t_vecs, pilot_tr_cls, pilot_shuf_map
        )
        for scale in [1.0, 1.5, 2.0]:
            key = f"{tgt_name}_s{scale:.1f}"
            pilot_results[key] = {}
            for mname in ["synth_procrustes", "synth_ridge", "synth_shuffled_procrustes", "real_procrustes", "real_ridge"]:
                q_vecs = apply_map_scaled(X_val0, maps0[mname], target_norm=scale * med_norm)
                m_mcq, _ = evaluator.eval_cyclic_mcq(
                    q_vecs, y_val0_local, val0_names, "Which of the following 10 sounds is it?", LETTERS_10
                )
                suf_dir = (
                    f". Identify this sound from these 10 possibilities: {', '.join(val0_names)}. "
                    "Answer with only the exact sound name."
                )
                m_dir, _ = evaluator.eval_seq_logprob(q_vecs, suf_dir, val0_toks, y_val0_local)
                pilot_results[key][mname] = dict(
                    mcq_top1=m_mcq["top1"],
                    mcq_top3=m_mcq["top3"],
                    mcq_rank=m_mcq["mean_rank"],
                    dir_top1=m_dir["top1"],
                    dir_sum_top1=m_dir["sum_top1"],
                    dir_rank=m_dir["mean_rank"],
                )
            sp_p = pilot_results[key]["synth_procrustes"]
            sp_r = pilot_results[key]["synth_ridge"]
            rp_r = pilot_results[key]["real_ridge"]
            sh_p = pilot_results[key]["synth_shuffled_procrustes"]
            print(
                f"  {key:<22} | synth_proc MCQ={sp_p['mcq_top1']:.3f} DIR={sp_p['dir_top1']:.3f} | "
                f"synth_ridge MCQ={sp_r['mcq_top1']:.3f} DIR={sp_r['dir_top1']:.3f} | "
                f"shuf MCQ={sh_p['mcq_top1']:.3f} | real_ridge MCQ={rp_r['mcq_top1']:.3f} DIR={rp_r['dir_top1']:.3f}",
                flush=True,
            )

    # Pick scales to run across ALL 6 splits: always 1.0x, plus best pilot scale if > 1.0x improves synth avg by >=1pp
    def pilot_score(k):
        d = pilot_results[k]
        return 0.25 * (
            d["synth_procrustes"]["mcq_top1"]
            + d["synth_procrustes"]["dir_top1"]
            + d["synth_ridge"]["mcq_top1"]
            + d["synth_ridge"]["dir_top1"]
        )

    best_pilot_key = max(pilot_results.keys(), key=pilot_score)
    best_tgt_name, best_scale_str = best_pilot_key.rsplit("_s", 1)
    best_scale = float(best_scale_str)
    scales_to_run = [1.0] if abs(best_scale - 1.0) < 1e-6 else [1.0, best_scale]
    print(f"[PILOT BEST] {best_pilot_key} (score={pilot_score(best_pilot_key):.4f}) -> running scales {scales_to_run} with {best_tgt_name}", flush=True)

    # =========================================================================
    # MAIN EVALUATION ACROSS ALL 6 SPLITS (5 RANDOM CV + SEMANTIC_BRIDGE)
    # =========================================================================
    MAP_NAMES = [
        "synth_procrustes",
        "synth_ridge",
        "synth_shuffled_procrustes",
        "synth_shuffled_ridge",
        "real_procrustes",
        "real_ridge",
    ]
    primary_target_vecs = targets[best_tgt_name]
    all_split_results = {}
    per_clip_records = []  # For exact bootstrap CIs & unseen_results.csv

    for sp in splits:
        sid = sp["split_id"]
        seen_cls = sp["seen_classes"]
        unseen_cls = sp["unseen_classes"]
        u_idx = sp["unseen_idx"]
        h_idx = sp["heldout_seen_idx"]
        r_tr_idx = sp["real_fit_train_idx"]

        # Fit maps on 40 seen classes ONLY (for Tasks 1, 2, 3 on 10 unseen classes)
        maps_embed = build_maps_for_split(
            synth_dash_protos, real_dash_cents_all, primary_target_vecs, seen_cls, sp["shuffled_class_map"]
        )
        # Mid-layer (layer-14) maps for direct-cosine diagnostic
        maps_l14 = build_maps_for_split(
            synth_dash_protos, real_dash_cents_all, targets["hidden_l14"], seen_cls, sp["shuffled_class_map"]
        )
        # Disjoint real centroids for Task 4 (30 train clips/class, disjoint from 10 heldout_seen_idx clips/class!)
        real_dash_cents_disjoint = np.zeros_like(real_dash_cents_all)
        for c in seen_cls:
            mask = r_tr_idx[esc["y"][r_tr_idx] == c]
            real_dash_cents_disjoint[c] = l2_norm(esc["dasheng"][mask].mean(0))
        maps_task4 = build_maps_for_split(
            synth_dash_protos, real_dash_cents_disjoint, primary_target_vecs, seen_cls, sp["shuffled_class_map"]
        )

        # Unseen test set data
        X_u = esc["dasheng"][u_idx]
        y_u = esc["y"][u_idx]
        c2l_u = {int(c): i for i, c in enumerate(unseen_cls)}
        y_u_local = np.array([c2l_u[int(c)] for c in y_u], dtype=np.int64)
        u_names = [classes[c] for c in unseen_cls]
        u_toks = [targets["plain_tok_lists"][c] for c in unseen_cls]
        y_u_macro = esc["macro_y"][u_idx]
        y_u_living = esc["living_y"][u_idx]
        # Sensitivity mask excluding borderline crickets(13) & chirping birds(14)
        no_borderline_mask = ~np.isin(y_u, [13, 14])

        # Held-out seen test set data (Task 4: 400 clips = 10 per seen class)
        X_h = esc["dasheng"][h_idx]
        y_h = esc["y"][h_idx]
        c2l_s = {int(c): i for i, c in enumerate(seen_cls)}
        y_h_local = np.array([c2l_s[int(c)] for c in y_h], dtype=np.int64)
        s_toks = [targets["plain_tok_lists"][c] for c in seen_cls]

        sp_out = dict(
            split_id=sid,
            is_random_cv=sp["is_random_cv"],
            seen_classes=seen_cls,
            unseen_classes=unseen_cls,
            unseen_class_names=u_names,
            ridge_best_lambdas={
                k: maps_embed[k]["best_lambda"]
                for k in ["synth_ridge", "synth_shuffled_ridge", "real_ridge"]
            },
            cosine_embed_10way_unseen={},
            cosine_l14_10way_unseen={},
            cosine_embed_5way_macro={},
            cosine_embed_40way_seen={},
            llm_by_scale={},
        )

        # Direct cosine lookup diagnostics (NO LLM!)
        for mname in MAP_NAMES:
            sp_out["cosine_embed_10way_unseen"][mname] = eval_direct_cosine(
                X_u, y_u_local, primary_target_vecs[unseen_cls], maps_embed[mname]
            )
            sp_out["cosine_l14_10way_unseen"][mname] = eval_direct_cosine(
                X_u, y_u_local, targets["hidden_l14"][unseen_cls], maps_l14[mname]
            )
            sp_out["cosine_embed_5way_macro"][mname] = eval_direct_cosine(
                X_u, y_u_macro, targets["macro_embed"], maps_embed[mname]
            )
            sp_out["cosine_embed_40way_seen"][mname] = eval_direct_cosine(
                X_h, y_h_local, primary_target_vecs[seen_cls], maps_task4[mname]
            )

        # LLM zero-example evaluation for each selected scale
        for scale in scales_to_run:
            skey = f"s{scale:.1f}"
            sp_out["llm_by_scale"][skey] = {}
            is_primary_scale = abs(scale - best_scale) < 1e-6

            suf_t1_listed = (
                f". Identify this sound from these 10 possibilities: {', '.join(u_names)}. "
                "Answer with only the exact sound name."
            )
            suf_t1_open = ". What sound is this? Answer with only the exact sound name."
            suf_t2_direct = (
                f". Classify this sound into one of these 5 categories: {', '.join(MACRO_CATEGORIES)}. "
                "Answer with only the exact category name."
            )
            suf_t3_living = (
                ". Was this sound produced by a living creature (animal or human)? Answer Yes or No."
            )
            suf_t4_seen = ". What sound is this? Answer with only the exact sound name."

            for mname in MAP_NAMES:
                q_u = apply_map_scaled(X_u, maps_embed[mname], target_norm=scale * med_norm)

                # Task 1a: 10-way UNSEEN cyclic MCQ
                t1_mcq, sc_t1_mcq = evaluator.eval_cyclic_mcq(
                    q_u, y_u_local, u_names, "Which of the following 10 sounds is it?", LETTERS_10
                )
                # Task 1b: 10-way UNSEEN direct listed seq log-prob
                t1_dir, sc_t1_dir = evaluator.eval_seq_logprob(q_u, suf_t1_listed, u_toks, y_u_local)
                # Task 1c: 10-way UNSEEN direct open (unlisted) seq log-prob
                t1_open, _ = evaluator.eval_seq_logprob(q_u, suf_t1_open, u_toks, y_u_local)

                # Task 2a & 2b: 5-way Macro-Category on UNSEEN clips
                t2_mcq, sc_t2_mcq = evaluator.eval_cyclic_mcq(
                    q_u,
                    y_u_macro,
                    MACRO_CATEGORIES,
                    "Which of the following 5 broad sound categories does it belong to?",
                    LETTERS_5,
                )
                t2_dir, _ = evaluator.eval_seq_logprob(
                    q_u, suf_t2_direct, targets["macro_plain_toks"], y_u_macro
                )

                # Task 3: Binary Living-Creature Reasoning on UNSEEN clips
                yn_sc = evaluator.eval_single_token_choices(
                    q_u, suf_t3_living, [evaluator.yes_id, evaluator.no_id], batch_size=32
                )
                yn_diff = yn_sc[:, 0] - yn_sc[:, 1]
                t3_bin = eval_binary_scores(yn_diff, y_u_living)
                if np.any(no_borderline_mask):
                    t3_nb = eval_binary_scores(yn_diff[no_borderline_mask], y_u_living[no_borderline_mask])
                    t3_bin["excl_borderline_acc"] = t3_nb["acc"]
                    t3_bin["excl_borderline_bal_acc"] = t3_nb["bal_acc"]
                    t3_bin["excl_borderline_auc"] = t3_nb["roc_auc"]

                # Task 4: 40-way SEEN real-audio zero-shot naming (only run once at primary scale or both!)
                q_h = apply_map_scaled(X_h, maps_task4[mname], target_norm=scale * med_norm)
                t4_seen, _ = evaluator.eval_seq_logprob(q_h, suf_t4_seen, s_toks, y_h_local, batch_size=16)

                sp_out["llm_by_scale"][skey][mname] = dict(
                    task1_mcq=t1_mcq,
                    task1_direct_listed=t1_dir,
                    task1_direct_open=t1_open,
                    task2_macro_mcq=t2_mcq,
                    task2_macro_direct=t2_dir,
                    task3_living=t3_bin,
                    task4_40way_seen=t4_seen,
                )

                if is_primary_scale:
                    pred_t1_mcq = np.argmax(sc_t1_mcq, axis=1)
                    pred_t1_dir = np.argmax(sc_t1_dir, axis=1)
                    pred_t2_mcq = np.argmax(sc_t2_mcq, axis=1)
                    pred_t3 = (yn_diff > 0.0).astype(np.int64)
                    for i in range(len(u_idx)):
                        per_clip_records.append(
                            dict(
                                split_id=sid,
                                is_random_cv=int(sp["is_random_cv"]),
                                scale=scale,
                                method=mname,
                                clip_idx=int(u_idx[i]),
                                true_class_id=int(y_u[i]),
                                true_class=classes[int(y_u[i])],
                                true_macro_id=int(y_u_macro[i]),
                                true_living=int(y_u_living[i]),
                                t1_mcq_correct=int(pred_t1_mcq[i] == y_u_local[i]),
                                t1_dir_correct=int(pred_t1_dir[i] == y_u_local[i]),
                                t2_macro_mcq_correct=int(pred_t2_mcq[i] == y_u_macro[i]),
                                t3_living_correct=int(pred_t3[i] == y_u_living[i]),
                                t3_yes_minus_no=round(float(yn_diff[i]), 5),
                            )
                        )

        all_split_results[sid] = sp_out
        s_p = sp_out["llm_by_scale"][f"s{best_scale:.1f}"]
        print(
            f"[SPLIT {sid:<15}] "
            f"T1-MCQ: synth_P={s_p['synth_procrustes']['task1_mcq']['top1']:.3f} "
            f"synth_R={s_p['synth_ridge']['task1_mcq']['top1']:.3f} "
            f"shuf_P={s_p['synth_shuffled_procrustes']['task1_mcq']['top1']:.3f} "
            f"real_P={s_p['real_procrustes']['task1_mcq']['top1']:.3f} "
            f"real_R={s_p['real_ridge']['task1_mcq']['top1']:.3f} | "
            f"T2-Macro: synth_R={s_p['synth_ridge']['task2_macro_mcq']['top1']:.3f} "
            f"real_R={s_p['real_ridge']['task2_macro_mcq']['top1']:.3f} | "
            f"T3-LivAUC: synth_R={s_p['synth_ridge']['task3_living']['roc_auc']:.3f} | "
            f"T4-40Seen: synth_R={s_p['synth_ridge']['task4_40way_seen']['top1']:.3f}",
            flush=True,
        )

    # =========================================================================
    # BONUS A: SongMAE vs Dasheng on 10-way UNSEEN (5 CV splits, primary scale)
    # =========================================================================
    print("\n[BONUS A] SongMAE (1536d) on 5 CV splits (10-way UNSEEN)...", flush=True)
    songmae_cv = {}
    for sp in splits[:5]:
        sid = sp["split_id"]
        seen_cls = sp["seen_classes"]
        unseen_cls = sp["unseen_classes"]
        u_idx = sp["unseen_idx"]
        maps_sm = build_maps_for_split(
            synth_song_protos, real_song_cents_all, primary_target_vecs, seen_cls, sp["shuffled_class_map"]
        )
        X_u = esc["songmae"][u_idx]
        c2l_u = {int(c): i for i, c in enumerate(unseen_cls)}
        y_u_local = np.array([c2l_u[int(c)] for c in esc["y"][u_idx]], dtype=np.int64)
        u_names = [classes[c] for c in unseen_cls]
        u_toks = [targets["plain_tok_lists"][c] for c in unseen_cls]
        suf_t1_listed = (
            f". Identify this sound from these 10 possibilities: {', '.join(u_names)}. "
            "Answer with only the exact sound name."
        )
        songmae_cv[sid] = {}
        for mname in ["synth_procrustes", "synth_ridge", "synth_shuffled_procrustes", "real_procrustes", "real_ridge"]:
            cos_m = eval_direct_cosine(X_u, y_u_local, primary_target_vecs[unseen_cls], maps_sm[mname])
            q_u = apply_map_scaled(X_u, maps_sm[mname], target_norm=best_scale * med_norm)
            t1_mcq, _ = evaluator.eval_cyclic_mcq(
                q_u, y_u_local, u_names, "Which of the following 10 sounds is it?", LETTERS_10
            )
            t1_dir, _ = evaluator.eval_seq_logprob(q_u, suf_t1_listed, u_toks, y_u_local)
            songmae_cv[sid][mname] = dict(cosine=cos_m, task1_mcq=t1_mcq, task1_direct_listed=t1_dir)
        print(
            f"  SongMAE {sid}: synth_P MCQ={songmae_cv[sid]['synth_procrustes']['task1_mcq']['top1']:.3f} "
            f"synth_R MCQ={songmae_cv[sid]['synth_ridge']['task1_mcq']['top1']:.3f} "
            f"real_R MCQ={songmae_cv[sid]['real_ridge']['task1_mcq']['top1']:.3f}",
            flush=True,
        )

    # =========================================================================
    # BONUS B: BIOACOUSTICS STRESS TEST (4-way Taxon: bird / frog / insect / mammal)
    # =========================================================================
    print("\n[BONUS B] Bioacoustics 4-Way Taxon Stress Test (BEANS-Next 200 + ESC-50 animals)...", flush=True)
    bio_synth_protos = l2_norm(np.stack([bio_synth_dash[bio_synth_y == t].mean(0) for t in range(4)]))
    bio_Y = targets["bio_embed"]  # (4, D)
    bio_toks = targets["bio_plain_toks"]

    # Derangement for 4 taxa: cyclic shift by 1 (0->1, 1->2, 2->3, 3->0)
    bio_Y_shuf = np.roll(bio_Y, -1, axis=0)

    bio_map_synth = fit_procrustes(bio_synth_protos, bio_Y)
    bio_map_shuf = fit_procrustes(bio_synth_protos, bio_Y_shuf)

    # Also build ESC-50 4-taxon wildlife test set (balanced 40 clips per taxon = 160 clips!)
    rng_bio = np.random.default_rng(20261223)
    esc_bio_idx_list, esc_bio_y_list = [], []
    by_tax = {t: [] for t in range(4)}
    for cid, cname in enumerate(classes):
        if cname in ESC50_BIO_CLASS_TO_TAXON:
            by_tax[ESC50_BIO_CLASS_TO_TAXON[cname]].extend(np.flatnonzero(esc["y"] == cid).tolist())
    for t in range(4):
        pick = rng_bio.choice(by_tax[t], size=40, replace=False)
        esc_bio_idx_list.append(pick)
        esc_bio_y_list.append(np.full(40, t, dtype=np.int64))
    esc_bio_idx = np.concatenate(esc_bio_idx_list)
    esc_bio_X = esc["dasheng"][esc_bio_idx]
    esc_bio_y = np.concatenate(esc_bio_y_list)

    def eval_bio_dataset(X_real, y_real, ds_name):
        out = {}
        suf_dir = ". Identify the animal taxon from these 4 options: bird, frog, insect, mammal. Answer with one word."
        for mname, fmap in [("synth_procrustes", bio_map_synth), ("synth_shuffled_procrustes", bio_map_shuf)]:
            cos_m = eval_direct_cosine(X_real, y_real, bio_Y, fmap)
            q_v = apply_map_scaled(X_real, fmap, target_norm=best_scale * med_norm)
            mcq_m, _ = evaluator.eval_cyclic_mcq(
                q_v, y_real, BIO_TAXA, "Which of the following 4 wildlife taxa produced this sound?", LETTERS_4
            )
            dir_m, _ = evaluator.eval_seq_logprob(q_v, suf_dir, bio_toks, y_real)
            out[mname] = dict(cosine=cos_m, mcq=mcq_m, direct=dir_m)

        # Real-audio 5-fold CV Procrustes reference on the same dataset (in-domain upper bound)
        n_per = len(y_real) // 4
        mcq_preds_all, dir_preds_all, cos_preds_all = [], [], []
        y_ordered = []
        for fold in range(5):
            te_mask = np.zeros(len(y_real), dtype=bool)
            for t in range(4):
                t_idx = np.flatnonzero(y_real == t)
                f_sz = len(t_idx) // 5
                te_mask[t_idx[fold * f_sz : (fold + 1) * f_sz]] = True
            tr_mask = ~te_mask
            r_cents = l2_norm(np.stack([X_real[tr_mask & (y_real == t)].mean(0) for t in range(4)]))
            fmap_r = fit_procrustes(r_cents, bio_Y)
            X_te, y_te = X_real[te_mask], y_real[te_mask]
            cos_f = eval_direct_cosine(X_te, y_te, bio_Y, fmap_r)
            q_te = apply_map_scaled(X_te, fmap_r, target_norm=best_scale * med_norm)
            _, sc_mcq = evaluator.eval_cyclic_mcq(
                q_te, y_te, BIO_TAXA, "Which of the following 4 wildlife taxa produced this sound?", LETTERS_4
            )
            _, sc_dir = evaluator.eval_seq_logprob(q_te, suf_dir, bio_toks, y_te)
            mcq_preds_all.append(np.argmax(sc_mcq, axis=1) == y_te)
            dir_preds_all.append(np.argmax(sc_dir, axis=1) == y_te)
            # Cosine pred
            Y_c = l2_norm((X_te - fmap_r["mu_x"]) @ fmap_r["W"])
            C_c = l2_norm(bio_Y - fmap_r["mu_y"][None, :])
            cos_preds_all.append(np.argmax(Y_c @ C_c.T, axis=1) == y_te)
            y_ordered.append(y_te)
        out["real_5fold_procrustes"] = dict(
            cosine_top1=float(np.mean(np.concatenate(cos_preds_all))),
            mcq_top1=float(np.mean(np.concatenate(mcq_preds_all))),
            direct_top1=float(np.mean(np.concatenate(dir_preds_all))),
            n_queries=int(len(y_real)),
        )
        print(
            f"  BIO [{ds_name}, N={len(y_real)}]: "
            f"synth_P MCQ={out['synth_procrustes']['mcq']['top1']:.3f} DIR={out['synth_procrustes']['direct']['top1']:.3f} COS={out['synth_procrustes']['cosine']['top1']:.3f} | "
            f"shuf MCQ={out['synth_shuffled_procrustes']['mcq']['top1']:.3f} | "
            f"real_5fold MCQ={out['real_5fold_procrustes']['mcq_top1']:.3f} DIR={out['real_5fold_procrustes']['direct_top1']:.3f}",
            flush=True,
        )
        return out

    bio_results = dict(
        beans_next_200=eval_bio_dataset(beans_real_dash, beans_real_y, "BEANS-Next"),
        esc50_animals_160=eval_bio_dataset(esc_bio_X, esc_bio_y, "ESC-50 Animals"),
    )

    # =========================================================================
    # AGGREGATE 5-SPLIT RANDOM CV SUMMARY WITH 95% BOOTSTRAP CIs
    # =========================================================================
    cv_summary = {}
    for scale in scales_to_run:
        skey = f"s{scale:.1f}"
        cv_summary[skey] = {}
        for mname in MAP_NAMES:
            agg = {}
            for metric_path in [
                ("task1_mcq", "top1"),
                ("task1_mcq", "top3"),
                ("task1_mcq", "mean_rank"),
                ("task1_mcq", "cal_top1"),
                ("task1_direct_listed", "top1"),
                ("task1_direct_listed", "sum_top1"),
                ("task1_direct_listed", "mean_rank"),
                ("task1_direct_open", "top1"),
                ("task2_macro_mcq", "top1"),
                ("task2_macro_mcq", "macro_acc"),
                ("task2_macro_mcq", "cal_top1"),
                ("task2_macro_direct", "top1"),
                ("task3_living", "acc"),
                ("task3_living", "bal_acc"),
                ("task3_living", "cal_bal_acc"),
                ("task3_living", "roc_auc"),
                ("task4_40way_seen", "top1"),
                ("task4_40way_seen", "sum_top1"),
                ("task4_40way_seen", "top3"),
            ]:
                vals = [all_split_results[f"split_{i}"]["llm_by_scale"][skey][mname][metric_path[0]][metric_path[1]] for i in range(5)]
                agg[f"{metric_path[0]}.{metric_path[1]}"] = dict(
                    mean=float(np.mean(vals)),
                    std=float(np.std(vals, ddof=1)),
                    per_split=[round(float(v), 4) for v in vals],
                )
            # Cosine lookups
            for ckey in ["cosine_embed_10way_unseen", "cosine_l14_10way_unseen", "cosine_embed_5way_macro", "cosine_embed_40way_seen"]:
                vals = [all_split_results[f"split_{i}"][ckey][mname]["top1"] for i in range(5)]
                agg[f"{ckey}.top1"] = dict(
                    mean=float(np.mean(vals)),
                    std=float(np.std(vals, ddof=1)),
                    per_split=[round(float(v), 4) for v in vals],
                )
            # Exact clip-level 95% bootstrap CIs across all 2,000 CV unseen clips at primary scale
            if abs(scale - best_scale) < 1e-6:
                recs = [r for r in per_clip_records if r["is_random_cv"] == 1 and r["method"] == mname]
                assert len(recs) == 2000
                for col in ["t1_mcq_correct", "t1_dir_correct", "t2_macro_mcq_correct", "t3_living_correct"]:
                    lo, hi = bootstrap_ci([r[col] for r in recs])
                    agg[f"ci95.{col}"] = [round(lo, 4), round(hi, 4)]
            cv_summary[skey][mname] = agg

    # Save CSV of all per-clip unseen predictions (2,400 clips x 6 methods = 14,400 rows)
    import csv
    csv_path = OUT_DIR / "unseen_results.csv"
    if per_clip_records:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_clip_records[0].keys()))
            writer.writeheader()
            writer.writerows(per_clip_records)

    scores_obj = dict(
        model=MODEL_REPO,
        dtype="bfloat16",
        parity_max_abs_diff=parity_diff,
        median_native_norm=med_norm,
        best_pilot_key=best_pilot_key,
        primary_target_type=best_tgt_name,
        primary_scale=best_scale,
        scales_evaluated=scales_to_run,
        pilot_split0=pilot_results,
        cv_5split_summary=cv_summary,
        splits=all_split_results,
        songmae_cv=songmae_cv,
        bioacoustics=bio_results,
        elapsed_seconds=round(time.time() - t0, 1),
    )
    save_json(OUT_DIR / "scores.json", scores_obj)

    # Free GPU & IMMEDIATELY wipe Qwen2.5-7B from _hf_cache!
    del model, tokenizer, evaluator
    gc.collect()
    torch.cuda.empty_cache()
    wipe_hf_cache()
    print(f"\n[STEP2 DONE] Saved scores.json & unseen_results.csv, wiped _hf_cache. Elapsed: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
