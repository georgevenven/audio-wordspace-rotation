"""Core utilities for beans_bridge/first_contact_v3/:
  - Zero fitted map, zero audio-text pairs, zero solved examples in any prompt.
  - Brand-new Haar-random orthogonal rotation Q per trial (shared by all signals in that trial).
  - Exact same L2 norm size across all 6 cells of {word, random, lowest_variance} x {with_mean, without_mean}.
  - Primary task: ABX ("Is X more like Y or Z?") with balanced positions & BOTH orders scored.
  - Secondary task: Odd-One-Out of 4 (signals W, X, Y, Z; options 1..4; balanced odd slots).
  - Multi-LLM injector supporting Qwen2.5-7B, Llama-3.1-8B, Mistral-7B-v0.3, Gemma-2-9B (all uncached,
    final-token-only lm_head, explicit hook-parity verification).
"""
import gc
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
V3_DIR = BASE / "beans_bridge" / "first_contact_v3"
QWEN_CACHE = BASE / "beans_bridge" / "icl_alignment" / "_hf_cache" / "hub"
SEED = 20261226

LLM_SPECS = {
    "qwen25_7b": {
        "repo": "Qwen/Qwen2.5-7B-Instruct",
        "cache_dir": str(QWEN_CACHE),
        "local_only": True,
        "temp_cache": False,
        "dtype": torch.bfloat16,
        "batch_size": 32,
        "placeholder": " something",
    },
    "llama31_8b": {
        "repo": "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "cache_dir": str(V3_DIR / "_tmp_llama31_8b"),
        "local_only": False,
        "temp_cache": True,
        "dtype": torch.bfloat16,
        "batch_size": 32,
        "placeholder": " something",
    },
    "mistral_7b": {
        "repo": "mistralai/Mistral-7B-Instruct-v0.3",
        "cache_dir": str(V3_DIR / "_tmp_mistral_7b"),
        "local_only": False,
        "temp_cache": True,
        "dtype": torch.bfloat16,
        "batch_size": 32,
        "placeholder": " something",
    },
    "gemma2_9b": {
        "repo": "unsloth/gemma-2-9b-it",
        "cache_dir": str(V3_DIR / "_tmp_gemma2_9b"),
        "local_only": False,
        "temp_cache": True,
        "dtype": torch.bfloat16,
        "batch_size": 16,
        "placeholder": " something",
    },
}

MODEL_ORDER = ["qwen25_7b", "llama31_8b", "mistral_7b", "gemma2_9b"]


def l2_norm(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def bootstrap_ci(vals, n_boot=10000, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, dtype=np.float64)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    se = float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
    return float(vals.mean()), se, [float(lo), float(hi)]


def paired_stat(a, b, seed=SEED):
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    m, se, ci = bootstrap_ci(d, seed=seed)
    p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return {"diff": m, "se": se, "ci95": ci, "wilcoxon_p": p, "n": int(len(d))}


def tie_aware_hits(scores_2d, y_true):
    scores_2d = np.asarray(scores_2d, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    mx = np.max(scores_2d, axis=1, keepdims=True)
    is_max = np.abs(scores_2d - mx) <= 1e-12
    n_ties = np.sum(is_max, axis=1).astype(np.float64)
    hit_true = is_max[np.arange(len(y_true)), y_true].astype(np.float64)
    return hit_true / np.maximum(n_ties, 1.0)


def class_level_summary(hits, class_ids, n_classes=None, seed=SEED):
    """Aggregate trial hits to per-class means (n = classes) and compute 95% class-level bootstrap CI."""
    hits = np.asarray(hits, dtype=np.float64)
    class_ids = np.asarray(class_ids, dtype=np.int64)
    uniq = np.arange(n_classes) if n_classes is not None else np.unique(class_ids)
    per_c = np.array([hits[class_ids == c].mean() for c in uniq], dtype=np.float64)
    m, se, ci = bootstrap_ci(per_c, seed=seed)
    return {"mean": m, "se": se, "ci95": ci, "n_classes": int(len(uniq)), "per_class": per_c.tolist()}


# ===========================================================================
# GEOMETRY: 3 SUBSPACES x 2 MEAN CONDITIONS, ALL AT EXACT SAME NORM SIZE
# ===========================================================================

def build_subspaces_v3(embed_weight_np, d_in=768, seed=SEED):
    """Build all three d_in-D orthonormal subspaces from the LLM's own vocabulary ONLY:
      - word:            top-d_in PCA singular vectors of centered vocabulary embeddings Ec
      - random:          Haar-random d_in-D orthonormal subspace in R^{D_llm}
      - lowest_variance: bottom-d_in PCA singular vectors of centered vocabulary embeddings Ec
    Also computes mu_w (mean word embedding) and med_dev_norm (median L2 norm of Ec).
    """
    E = np.asarray(embed_weight_np, dtype=np.float64)
    D_llm = E.shape[1]
    assert d_in <= D_llm, f"d_in={d_in} > D_llm={D_llm}"
    rng = np.random.default_rng(seed)
    idx = rng.choice(E.shape[0], size=min(20000, E.shape[0]), replace=False)
    E_sub = E[idx]
    mu_w = E_sub.mean(axis=0)
    Ec = E_sub - mu_w[None, :]
    _, svals, Vt = np.linalg.svd(Ec, full_matrices=False)
    U_word = Vt[:d_in].T.copy()
    U_low = Vt[-d_in:].T.copy()

    # Haar-random d_in-D orthonormal basis in R^{D_llm}
    G = rng.standard_normal((D_llm, d_in))
    Q_rand, R_rand = np.linalg.qr(G)
    signs = np.sign(np.diag(R_rand))
    signs[signs == 0] = 1.0
    U_rand = (Q_rand * signs[None, :]).copy()

    med_total_norm = float(np.median(np.linalg.norm(E_sub, axis=1)))
    med_dev_norm = float(np.median(np.linalg.norm(Ec, axis=1)))
    mu_norm = float(np.linalg.norm(mu_w))
    return {
        "d_in": int(d_in),
        "D_llm": int(D_llm),
        "mu_w": mu_w,
        "mu_norm": mu_norm,
        "med_total_norm": med_total_norm,
        "med_dev_norm": med_dev_norm,
        "word": U_word,
        "random": U_rand,
        "lowest_variance": U_low,
        "var_frac_word": float(np.sum(svals[:d_in] ** 2) / np.sum(svals ** 2)),
        "var_frac_low": float(np.sum(svals[-d_in:] ** 2) / np.sum(svals ** 2)),
    }


def draw_random_orthogonal(d, rng):
    A = rng.standard_normal((d, d))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    return Q * signs[None, :]


def rotate_trial_v3(vecs_k, sub, rng, subspace_kind="word", with_mean=True, scale_mult=1.0, Q=None):
    """Draw ONE new Haar-random orthogonal Q (or reuse provided Q when scoring both orders of one trial)
    and embed all K clip vectors at the EXACT SAME L2 norm size across all 6 cells of:
        subspace_kind in {"word", "random", "lowest_variance"} x with_mean in {True, False}.
    Exact target norm: target_norm = sqrt(||mu_w||^2 + (med_dev_norm * scale_mult)^2).
      - with_mean=True:  v_raw = mu_w + dev_scale * (V_unit @ Q) @ U.T; rescaled to exact ||v||_2 = target_norm.
      - with_mean=False: v     = target_norm * (V_unit @ Q) @ U.T  (exact ||v||_2 = target_norm).
    """
    V = l2_norm(vecs_k)
    d = V.shape[1]
    assert d == sub["d_in"], f"Vector dim {d} != sub d_in {sub['d_in']}"
    if Q is None:
        Q = draw_random_orthogonal(d, rng)
    U = sub[subspace_kind]
    dev_scale = sub["med_dev_norm"] * float(scale_mult)
    target_norm = float(np.sqrt(sub["mu_norm"] ** 2 + dev_scale ** 2))
    proj = (V @ Q) @ U.T  # unit vectors in R^{D_llm}
    if with_mean:
        v_raw = sub["mu_w"][None, :] + dev_scale * proj
        norms = np.maximum(np.linalg.norm(v_raw, axis=1, keepdims=True), 1e-12)
        out = v_raw * (target_norm / norms)
    else:
        out = target_norm * proj
    return out, Q


def add_calibrated_noise(v, target_cos=0.85, rng=None):
    v = l2_norm(v)
    z = rng.standard_normal(v.shape)
    z = z - np.dot(z, v) * v
    z = z / max(float(np.linalg.norm(z)), 1e-12)
    alpha = float(target_cos)
    beta = float(np.sqrt(max(0.0, 1.0 - alpha * alpha)))
    return l2_norm(alpha * v + beta * z)


# ===========================================================================
# PROMPT TEMPLATES (CANDIDATES FOR WORDS-ONLY VERIFICATION — NO AUDIO PEEKING!)
# ===========================================================================

ABX_TEMPLATES = {
    "chat_clean": {
        "use_chat": True,
        "options": ["1", "2"],
        "text": (
            "Compare X to Y and Z.\n"
            "X:{s0}\n"
            "Y:{s1}\n"
            "Z:{s2}\n"
            "Is X more like Y or Z?\n"
            "1. Y\n"
            "2. Z\n"
            "Answer with only 1 or 2."
        ),
        "assistant_prefix": "",
    },
    "chat_direct_YZ": {
        "use_chat": True,
        "options": ["Y", "Z"],
        "text": (
            "Compare X to Y and Z.\n"
            "X:{s0}\n"
            "Y:{s1}\n"
            "Z:{s2}\n"
            "Is X more like Y or Z?\n"
            "Answer with only a single letter: Y or Z."
        ),
        "assistant_prefix": "",
    },
    "chat_direct_12": {
        "use_chat": True,
        "options": ["1", "2"],
        "text": (
            "Compare X to Option 1 (Y) and Option 2 (Z).\n"
            "X:{s0}\n"
            "1 (Y):{s1}\n"
            "2 (Z):{s2}\n"
            "Is X more like 1 (Y) or 2 (Z)?\n"
            "Reply with only 1 or 2."
        ),
        "assistant_prefix": "",
    },
    "plain_direct_YZ": {
        "use_chat": False,
        "options": ["Y", "Z"],
        "text": (
            "Compare X to Y and Z.\n"
            "X:{s0}\n"
            "Y:{s1}\n"
            "Z:{s2}\n"
            "Question: Is X more like Y or Z?\n"
            "Answer (Y or Z):\n"
        ),
        "assistant_prefix": "",
    },
}

ODD4_TEMPLATES = {
    "chat_prefill_WXYZ": {
        "use_chat": True,
        "options": ["W", "X", "Y", "Z"],
        "text": (
            "Three of the four items below belong to the same category, and one is the odd one out.\n"
            "W:{s0}\n"
            "X:{s1}\n"
            "Y:{s2}\n"
            "Z:{s3}\n"
            "Which item (W, X, Y, or Z) is the odd one out? Reply with only the single letter."
        ),
        "assistant_prefix": "The odd one out is:\n",
    },
    "chat_prefill_1234": {
        "use_chat": True,
        "options": ["1", "2", "3", "4"],
        "text": (
            "Three of the four items below belong to the same category, and one is the odd one out.\n"
            "1:{s0}\n"
            "2:{s1}\n"
            "3:{s2}\n"
            "4:{s3}\n"
            "Which number (1, 2, 3, or 4) is the odd one out? Reply with only the single digit."
        ),
        "assistant_prefix": "The odd one out is:\n",
    },
    "chat_direct_WXYZ": {
        "use_chat": True,
        "options": ["W", "X", "Y", "Z"],
        "text": (
            "Three of the four items below belong together, and one is the odd one out.\n"
            "W:{s0}\n"
            "X:{s1}\n"
            "Y:{s2}\n"
            "Z:{s3}\n"
            "Which item (W, X, Y, or Z) is the odd one out? Reply with only the single letter."
        ),
        "assistant_prefix": "",
    },
    "plain_items": {
        "use_chat": False,
        "options": ["1", "2", "3", "4"],
        "text": (
            "Three of the four items below belong together, and one does not belong.\n"
            "Item W:{s0}\n"
            "Item X:{s1}\n"
            "Item Y:{s2}\n"
            "Item Z:{s3}\n"
            "Question: Which item does not belong?\n"
            "1) W\n"
            "2) X\n"
            "3) Y\n"
            "4) Z\n"
            "Answer (1, 2, 3, or 4): "
        ),
        "assistant_prefix": "",
    },
    "chat_mcq_ABCD": {
        "use_chat": True,
        "options": ["A", "B", "C", "D"],
        "text": (
            "Three of the four items below belong to the same category, and one is the odd one out.\n"
            "A:{s0}\n"
            "B:{s1}\n"
            "C:{s2}\n"
            "D:{s3}\n"
            "Which option (A, B, C, or D) is the odd one out? Answer with only a single letter (A, B, C, or D)."
        ),
        "assistant_prefix": "",
    },
    "chat_mcq_ABCD_prefill": {
        "use_chat": True,
        "options": ["A", "B", "C", "D"],
        "text": (
            "Three of the four items below belong to the same category, and one is the odd one out.\n"
            "A:{s0}\n"
            "B:{s1}\n"
            "C:{s2}\n"
            "D:{s3}\n"
            "Which option (A, B, C, or D) is the odd one out? Answer with only a single letter (A, B, C, or D)."
        ),
        "assistant_prefix": "The odd one out is:\n",
    },
    "plain_prefill_WXYZ": {
        "use_chat": False,
        "options": ["W", "X", "Y", "Z"],
        "text": (
            "Four items (three are in the same category, one is the odd one out):\n"
            "W:{s0}\n"
            "X:{s1}\n"
            "Y:{s2}\n"
            "Z:{s3}\n"
            "The odd one out is:\n"
        ),
        "assistant_prefix": "",
    },
}


# ===========================================================================
# MULTI-MODEL LOAD / CLEANUP / INJECTION ENGINE
# ===========================================================================

def load_llm_v3(model_key):
    spec = LLM_SPECS[model_key]
    repo = spec["repo"]
    cache_dir = spec["cache_dir"]
    os.makedirs(cache_dir, exist_ok=True)
    kw = {"cache_dir": cache_dir, "local_files_only": spec["local_only"]}
    tok = AutoTokenizer.from_pretrained(repo, **kw)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        repo,
        dtype=spec["dtype"],
        device_map="cuda:0",
        attn_implementation="sdpa",
        **kw,
    )
    model.eval()
    return model, tok, spec


def unload_llm_v3(model, tok, model_key, delete_temp_cache=False):
    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    spec = LLM_SPECS[model_key]
    if delete_temp_cache and spec["temp_cache"]:
        p = Path(spec["cache_dir"])
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
            print(f"  [disk cleanup] deleted {p}", flush=True)


class V3Injector:
    """Exact uncached single-token-placeholder embedding/hidden injector with verified parity."""

    def __init__(self, model, tok, placeholder=" something", batch_size=32):
        self.model = model
        self.tok = tok
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.batch_size = int(batch_size)

        # Find a guaranteed single-token placeholder (never split across BPE tokens)
        cand_phs = [placeholder, " apple", " zebra", " item", " banana"]
        self.placeholder = None
        self.ph_id = None
        for ph in cand_phs:
            ids = tok.encode(ph, add_special_tokens=False)
            if len(ids) == 1:
                self.placeholder = ph
                self.ph_id = int(ids[0])
                break
        assert self.ph_id is not None, "Could not find single-token placeholder!"

        # Resolve bare single-token option IDs (handles SentencePiece dummy prefix on Mistral!)
        self.opt_ids = {}
        for s in ["1", "2", "3", "4", "5", "6", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "W", "X", "Y", "Z"]:
            ids = tok.encode("\n" + s, add_special_tokens=False)
            tid = int(ids[-1])
            assert tok.decode([tid]).strip() == s, f"Failed single-token option lookup for {s!r}: {ids} -> {tok.decode([tid])!r}"
            self.opt_ids[s] = tid

    def render_prompt(self, template_cfg, slot_strings):
        fmt_map = {f"s{i}": s for i, s in enumerate(slot_strings)}
        body = template_cfg["text"].format(**fmt_map)
        if template_cfg["use_chat"]:
            msgs = [{"role": "user", "content": body}]
            prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            if template_cfg.get("assistant_prefix"):
                prompt += template_cfg["assistant_prefix"]
        else:
            prompt = body
        return prompt

    def build_template_ids_and_slots(self, template_cfg, n_slots):
        """Tokenize the placeholder prompt and locate the exact token indices of the n_slots placeholders."""
        # Use unique sentinel words during construction, verify exact count of placeholder token ID
        prompt = self.render_prompt(template_cfg, [self.placeholder] * n_slots)
        ids = self.tok.encode(prompt, add_special_tokens=False)
        # Ensure BOS if tokenizer expects it and not already present (plain templates only)
        if (not template_cfg["use_chat"]) and self.tok.bos_token_id is not None:
            if not ids or ids[0] != self.tok.bos_token_id:
                ids = [int(self.tok.bos_token_id)] + ids
        slot_pos = [i for i, tid in enumerate(ids) if tid == self.ph_id]
        assert len(slot_pos) == n_slots, (
            f"Expected {n_slots} placeholder occurrences for {self.placeholder!r} (id={self.ph_id}), "
            f"found {len(slot_pos)} in prompt:\n{prompt}"
        )
        return ids, slot_pos

    @torch.inference_mode()
    def verify_hook_parity(self, template_cfg, n_slots=3):
        """Verify that injecting the placeholder's own embedding via inputs_embeds produces
        identical final-token logits (< 1e-3 in bf16) to a standard input_ids forward pass!"""
        ids, slot_pos = self.build_template_ids_and_slots(template_cfg, n_slots)
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        hs_ref = self.model.model(input_ids=inp, use_cache=False).last_hidden_state
        logits_ref = self.model.lm_head(hs_ref[:, -1, :]).float()

        emb = self.model.model.embed_tokens(inp).clone()
        ph_vec = self.model.model.embed_tokens.weight[self.ph_id].detach().clone()
        for p in slot_pos:
            emb[0, p, :] = ph_vec
        hs_inj = self.model.model(inputs_embeds=emb, use_cache=False).last_hidden_state
        logits_inj = self.model.lm_head(hs_inj[:, -1, :]).float()
        max_diff = float(torch.max(torch.abs(logits_ref - logits_inj)).item())
        assert max_diff < 1e-3, f"Hook parity FAILED: max_diff={max_diff}"
        return max_diff

    @torch.inference_mode()
    def score_injected_batch(self, ids, slot_pos, vecs_array, option_keys, head_ablation_map=None):
        """Score N trials where vecs_array has shape (N, n_slots, D_llm) (or None for no-signal single run).
        Returns float64 logits array of shape (N, len(option_keys)).
        Always uncached (use_cache=False), final-token-only lm_head!
        Optionally applies head zero-ablation via forward_pre_hook on o_proj:
          head_ablation_map: dict[layer_idx -> list[q_head_idx]]
        """
        opt_tids = torch.tensor([self.opt_ids[k] for k in option_keys], dtype=torch.long, device=self.device)
        hooks = []
        if head_ablation_map:
            n_heads = self.model.config.num_attention_heads
            head_dim = getattr(self.model.config, "head_dim", self.model.config.hidden_size // n_heads)
            for l_idx, h_list in head_ablation_map.items():
                def _make_pre(hs=tuple(h_list), hd=head_dim):
                    def _pre(_mod, args):
                        x = args[0].clone()
                        for h in hs:
                            x[:, :, h * hd : (h + 1) * hd] = 0.0
                        return (x,) + args[1:]
                    return _pre
                hooks.append(self.model.model.layers[l_idx].self_attn.o_proj.register_forward_pre_hook(_make_pre()))

        try:
            inp_1 = torch.tensor([ids], dtype=torch.long, device=self.device)
            base_emb_1 = self.model.model.embed_tokens(inp_1)  # (1, L, D)
            if vecs_array is None:
                hs = self.model.model(inputs_embeds=base_emb_1, use_cache=False).last_hidden_state
                logits = self.model.lm_head(hs[:, -1, :])[:, opt_tids].float().cpu().numpy().astype(np.float64)
                return logits  # (1, K)

            N = vecs_array.shape[0]
            out = np.empty((N, len(option_keys)), dtype=np.float64)
            bs = self.batch_size
            for s in range(0, N, bs):
                e = min(N, s + bs)
                B = e - s
                emb = base_emb_1.expand(B, -1, -1).clone()
                v_t = torch.as_tensor(vecs_array[s:e], dtype=self.dtype, device=self.device)
                for j, p in enumerate(slot_pos):
                    emb[:, p, :] = v_t[:, j, :]
                hs = self.model.model(inputs_embeds=emb, use_cache=False).last_hidden_state
                lg = self.model.lm_head(hs[:, -1, :])[:, opt_tids].float().cpu().numpy()
                out[s:e] = lg
            return out
        finally:
            for hk in hooks:
                hk.remove()

    @torch.inference_mode()
    def score_text_prompts(self, prompts, option_keys, head_ablation_map=None):
        """Score variable-length text prompts with ZERO padding by bucketing identical token lengths!
        Avoids left-padding RoPE/SDPA drift completely (exact parity with bs=1).
        """
        opt_tids = torch.tensor([self.opt_ids[k] for k in option_keys], dtype=torch.long, device=self.device)
        hooks = []
        if head_ablation_map:
            n_heads = self.model.config.num_attention_heads
            head_dim = getattr(self.model.config, "head_dim", self.model.config.hidden_size // n_heads)
            for l_idx, h_list in head_ablation_map.items():
                def _make_pre(hs=tuple(h_list), hd=head_dim):
                    def _pre(_mod, args):
                        x = args[0].clone()
                        for h in hs:
                            x[:, :, h * hd : (h + 1) * hd] = 0.0
                        return (x,) + args[1:]
                    return _pre
                hooks.append(self.model.model.layers[l_idx].self_attn.o_proj.register_forward_pre_hook(_make_pre()))

        try:
            N = len(prompts)
            out = np.empty((N, len(option_keys)), dtype=np.float64)
            by_len = {}
            for idx, p in enumerate(prompts):
                tids = self.tok.encode(p, add_special_tokens=False)
                by_len.setdefault(len(tids), []).append((idx, tids))
            bs = self.batch_size
            for L_tok, items in by_len.items():
                for s in range(0, len(items), bs):
                    chunk = items[s : s + bs]
                    idxs = [c[0] for c in chunk]
                    input_ids = torch.tensor([c[1] for c in chunk], dtype=torch.long, device=self.device)
                    hs = self.model.model(input_ids=input_ids, use_cache=False).last_hidden_state
                    lg = self.model.lm_head(hs[:, -1, :])[:, opt_tids].float().cpu().numpy()
                    out[idxs] = lg
            return out
        finally:
            for hk in hooks:
                hk.remove()


# ===========================================================================
# SHARED ABX & ODD-ONE-OUT SCORING HELPERS (BOTH ORDERS, ZERO BIAS)
# ===========================================================================

def score_abx_both_orders_metrics(l1_o1, l2_o1, l1_o2, l2_o2, y_true_o1, class_ids, nosig_logits, n_classes=None):
    """Compute complete ABX metrics from BOTH orders of every trial:
      - Order 1: (X, Y=candA, Z=candB), true_slot_o1 in {0 (Y), 1 (Z)}.
      - Order 2: (X, Y=candB, Z=candA), true_slot_o2 = 1 - true_slot_o1.
    Returns:
      - paired_acc: order-averaged margin 0.5*((l1_o1 - l2_o1) + (l2_o2 - l1_o2)) vs y_true_o1 (EXACTLY cancels
        both option bias AND slot/recency bias! Primary metric.)
      - single_raw_acc: average accuracy across Order 1 and Order 2 scored individually (raw logits)
      - single_cal_acc: average accuracy across Order 1 and Order 2 scored individually (minus no_signal logits)
      - All with class-level mean, SE, and 95% bootstrap CI (n = classes).
    """
    l1_o1 = np.asarray(l1_o1, dtype=np.float64)
    l2_o1 = np.asarray(l2_o1, dtype=np.float64)
    l1_o2 = np.asarray(l1_o2, dtype=np.float64)
    l2_o2 = np.asarray(l2_o2, dtype=np.float64)
    y1 = np.asarray(y_true_o1, dtype=np.int64)
    y2 = 1 - y1
    ns = np.asarray(nosig_logits, dtype=np.float64)  # (2,)

    # Paired order-averaged scores for candA (slot 0 in o1) vs candB (slot 1 in o1)
    # Note: (l1_o1 - l2_o1) + (l2_o2 - l1_o2) cancels BOTH token bias AND slot bias identically!
    margin_A = 0.5 * ((l1_o1 - l2_o1) + (l2_o2 - l1_o2))
    paired_scores = np.stack([margin_A, -margin_A], axis=1)
    hits_paired = tie_aware_hits(paired_scores, y1)

    # Single-order raw
    s1_raw = np.stack([l1_o1, l2_o1], axis=1)
    s2_raw = np.stack([l1_o2, l2_o2], axis=1)
    hits_single_raw = 0.5 * (tie_aware_hits(s1_raw, y1) + tie_aware_hits(s2_raw, y2))

    # Single-order calibrated
    s1_cal = s1_raw - ns[None, :]
    s2_cal = s2_raw - ns[None, :]
    hits_single_cal = 0.5 * (tie_aware_hits(s1_cal, y1) + tie_aware_hits(s2_cal, y2))

    return {
        "paired": class_level_summary(hits_paired, class_ids, n_classes=n_classes),
        "single_raw": class_level_summary(hits_single_raw, class_ids, n_classes=n_classes),
        "single_cal": class_level_summary(hits_single_cal, class_ids, n_classes=n_classes),
        "hits_paired": hits_paired,
        "hits_single_raw": hits_single_raw,
        "hits_single_cal": hits_single_cal,
    }
