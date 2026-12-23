"""Job 4 (overnight_dec23): Main GPU test on ESC-50 (n=50 classes, 25 pairs) and FSD50K
(n=90 classes, 16 same-parent pairs) using the locked PROTOCOL.md primary recipe:
  - Centered orthogonal Procrustes on cleaned synthetic concepts (163 ESC-50; per-group 205-236 FSD50K)
  - Layer L* and injection scale recipe chosen per LLM STRICTLY on held-out synthetic concepts
  - Mode (b) cross-dataset unlabeled centering (PRIMARY) + Mode (c) strict zero-real-audio
  - All required arms: primary mid-layer (b & c), input-layer embed_tokens, 5 name shuffles,
    no-audio null, text oracle (L* & embed), CPU lookup (L* & embed), and 2-way same-category pairs
    (both sliced from 10-way and dedicated 2-way pair-alone AB+BA).
  - Runs Dasheng (primary) and SongMAE (secondary replication) in one model load.
"""
import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b")
OUT = BASE / "beans_bridge" / "overnight_dec23" / "job4_main_test"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261223

LLM_CONFIGS = {
    "qwen25_7b": {
        "repo": "Qwen/Qwen2.5-7B-Instruct",
        "cache_dir": str(BASE / "beans_bridge" / "icl_alignment" / "_hf_cache" / "hub"),
        "local_only": True,
        "cleanup_cache": False,
        "max_scan_layer": 16,  # Embed + L0..L15
        "use_chat_template": False,
    },
    "llama31_8b": {
        "repo": "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "cache_dir": str(BASE / "beans_bridge" / "overnight_dec23" / "_tmp_llama_cache"),
        "local_only": True,  # already downloaded to _tmp_llama_cache!
        "cleanup_cache": True,
        "max_scan_layer": 16,  # Embed + L0..L14 (cliff is L9->L11!)
        "use_chat_template": True,
    },
    "mistral_7b": {
        "repo": "mistralai/Mistral-7B-Instruct-v0.3",
        "cache_dir": str(BASE / "beans_bridge" / "overnight_dec23" / "_tmp_mistral_cache"),
        "local_only": False,
        "cleanup_cache": True,
        "max_scan_layer": 20,
        "use_chat_template": True,
    },
}

LETTERS_10 = list("ABCDEFGHIJ")
LETTERS_2 = ["A", "B"]
RECIPES = ["raw", "dev_match_norm", "dev_s1.5_norm", "radial_s1.5", "radial_s2.0_norm", "radial_s3.0_norm"]


def l2_norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def bootstrap_ci(vals, n_boot=10000, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, dtype=np.float64)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(len(vals))), [float(lo), float(hi)]


def paired_stat(a, b):
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    m, se, ci = bootstrap_ci(d)
    p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return {"diff": m, "se": se, "ci95": ci, "wilcoxon_p": p}


def fit_procrustes(X_tr, Y_tr):
    mu_x = X_tr.mean(axis=0)
    mu_y = Y_tr.mean(axis=0)
    Xc = X_tr - mu_x
    Yc = Y_tr - mu_y
    U, S, Vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    R = U @ Vt
    scale = float(np.sum(S) / max(float(np.sum(Xc * Xc)), 1e-12))
    target_norm = float(np.mean(np.linalg.norm(Y_tr, axis=1)))
    dev_norm = float(np.mean(np.linalg.norm(Yc, axis=1)))
    return {
        "mu_x": mu_x,
        "mu_y": mu_y,
        "R": R,
        "scale": scale,
        "target_norm": target_norm,
        "dev_norm": dev_norm,
    }


def project_for_injection(Xc, fit_obj, recipe):
    """Map centered audio features Xc into LLM vector space according to recipe."""
    mu_y = fit_obj["mu_y"]
    dev = (Xc @ fit_obj["R"]) * fit_obj["scale"]  # natural Procrustes deviation
    if recipe == "raw":
        return mu_y + dev
    elif recipe == "dev_match_norm":
        dev_n = l2_norm(dev) * fit_obj["dev_norm"]
        return mu_y + dev_n
    elif recipe == "dev_s1.5_norm":
        dev_n = l2_norm(dev) * (1.5 * fit_obj["dev_norm"])
        v = mu_y + dev_n
        return l2_norm(v) * fit_obj["target_norm"]
    elif recipe == "radial_s1.5":
        return mu_y + 1.5 * dev
    elif recipe == "radial_s2.0_norm":
        v = mu_y + 2.0 * dev
        return l2_norm(v) * fit_obj["target_norm"]
    elif recipe == "radial_s3.0_norm":
        v = mu_y + 3.0 * dev
        return l2_norm(v) * fit_obj["target_norm"]
    else:
        raise ValueError(f"Unknown recipe {recipe}")


def resolve_letter_token_ids(tok, letters):
    """Find single-token IDs for choice letters (try 'A' vs ' A', prefer what follows 'Answer:')."""
    # Check prompt ending with 'Answer:\n' or 'Answer:' -> usually bare 'A' or ' A'.
    # Test which token IDs are strictly 1-token.
    ids_bare = [tok.encode(ch, add_special_tokens=False) for ch in letters]
    ids_sp = [tok.encode(" " + ch, add_special_tokens=False) for ch in letters]
    if all(len(x) == 1 for x in ids_bare):
        bare = [x[0] for x in ids_bare]
    else:
        bare = None
    if all(len(x) == 1 for x in ids_sp):
        sp = [x[0] for x in ids_sp]
    else:
        sp = None
    return bare, sp


def find_placeholder_pos(tok, prompt_text, placeholder_word="something"):
    """Find the exact single-token position of placeholder in prompt_text."""
    prefix = "You hear a single sound:"
    assert prompt_text.startswith(prefix), prompt_text[:60]
    p_ids = tok.encode(prefix, add_special_tokens=True)
    full_ids = tok.encode(prompt_text, add_special_tokens=True)
    # Placeholder is right after prefix
    pos = len(p_ids)
    # Sanity check that the token at pos decodes to placeholder
    dec = tok.decode([full_ids[pos]]).strip().lower()
    assert placeholder_word in dec, f"Placeholder mismatch at pos={pos}: decoded='{dec}', ids={full_ids[pos-1:pos+3]}"
    return full_ids, pos


class LLMInjector:
    def __init__(self, model, tok, placeholder="something", use_chat_template=False):
        self.model = model
        self.tok = tok
        self.placeholder = placeholder
        self.use_chat_template = use_chat_template
        self.E_layer = model.get_input_embeddings()
        self.E_cpu = self.E_layer.weight.detach().float().cpu().numpy()
        self.n_layers = len(model.model.layers)
        self.dim = self.E_cpu.shape[1]

        if self.use_chat_template:
            raw_pref = tok.apply_chat_template(
                [{"role": "user", "content": "You hear a single sound:"}],
                tokenize=False,
                add_generation_prompt=False,
            )
            # Strip trailing end-of-turn marker so prefix ends right at 'You hear a single sound:'
            idx_end = raw_pref.rfind("You hear a single sound:")
            self.prefix_text = raw_pref[: idx_end + len("You hear a single sound:")]
            self.add_special = False
        else:
            self.prefix_text = "You hear a single sound:"
            self.add_special = True

        # Determine exact prompt ending + letter token IDs
        bare10, sp10 = resolve_letter_token_ids(tok, LETTERS_10)
        test_prompt = self.build_10way_prompt([f"sound {i}" for i in range(10)])
        inp_ids = torch.tensor([tok.encode(test_prompt, add_special_tokens=self.add_special)], device="cuda")
        with torch.no_grad():
            logits = model(input_ids=inp_ids).logits[0, -1].float().cpu().numpy()
        s_bare = float(np.max(logits[bare10])) if bare10 else -1e9
        s_sp = float(np.max(logits[sp10])) if sp10 else -1e9
        if s_bare >= s_sp and bare10 is not None:
            self.letter10_ids = bare10
            self.letter2_ids = bare10[:2]
            self.letter_mode = "bare"
        else:
            self.letter10_ids = sp10
            self.letter2_ids = sp10[:2]
            self.letter_mode = "space"
        print(f"  [LLM] dim={self.dim}, n_layers={self.n_layers}, chat={self.use_chat_template}, letter_mode={self.letter_mode} (bare={s_bare:.2f}, sp={s_sp:.2f})", flush=True)

    def _find_pos(self, prompt_text):
        assert prompt_text.startswith(self.prefix_text), f"Prefix mismatch: {prompt_text[:80]!r} vs {self.prefix_text!r}"
        p_ids = self.tok.encode(self.prefix_text, add_special_tokens=self.add_special)
        full_ids = self.tok.encode(prompt_text, add_special_tokens=self.add_special)
        pos = len(p_ids)
        dec = self.tok.decode([full_ids[pos]]).strip().lower()
        assert self.placeholder in dec, f"Placeholder mismatch at pos={pos}: decoded={dec!r}"
        return full_ids, pos

    def build_10way_prompt(self, option_names):
        lines = [f"You hear a single sound: {self.placeholder}.", "Which of the following 10 sounds is this?"]
        for ch, name in zip(LETTERS_10, option_names):
            lines.append(f"{ch}. {name}")
        if self.use_chat_template:
            lines.append("Reply with only the single letter (A-J).")
            return self.tok.apply_chat_template(
                [{"role": "user", "content": "\n".join(lines)}],
                tokenize=False,
                add_generation_prompt=True,
            )
        lines.append("Answer with only the letter:\n")
        return "\n".join(lines)

    def build_2way_prompt(self, name_a, name_b):
        if self.use_chat_template:
            body = (
                f"You hear a single sound: {self.placeholder}.\n"
                f"Which of these 2 sounds is this?\n"
                f"A. {name_a}\n"
                f"B. {name_b}\n"
                f"Reply with only the single letter (A or B)."
            )
            return self.tok.apply_chat_template(
                [{"role": "user", "content": body}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return (
            f"You hear a single sound: {self.placeholder}.\n"
            f"Which of these 2 sounds is this?\n"
            f"A. {name_a}\n"
            f"B. {name_b}\n"
            f"Answer with only the letter:\n"
        )

    @torch.no_grad()
    def extract_prompt_ctx_reps(self, names, max_layer_count):
        """Extract [embed_tokens, L0, ..., L_{max_layer_count-2}] for list of concept names."""
        reps = np.zeros((max_layer_count, len(names), self.dim), dtype=np.float32)
        for ci, name in enumerate(names):
            c_ids = self.tok.encode(" " + name, add_special_tokens=False)
            reps[0, ci] = self.E_cpu[c_ids].mean(axis=0)
            ids = torch.tensor([self.tok.encode(f"{self.prefix_text} {name}", add_special_tokens=self.add_special)], device="cuda")
            out = self.model(input_ids=ids, output_hidden_states=True)
            for l_idx in range(max_layer_count - 1):
                reps[l_idx + 1, ci] = out.hidden_states[l_idx + 1][0, -1, :].float().cpu().numpy()
        return reps

    @torch.no_grad()
    def verify_hook_parity(self):
        """Verify 0.00e+00 max logit diff when hooking embed and layers[L] with self-states."""
        prompt = self.build_10way_prompt(["dog", "cat", "rain", "wind", "pig", "cow", "frog", "hen", "crow", "sheep"])
        prompt_real = prompt.replace(f": {self.placeholder}.", ": dog.")
        ids = self.tok.encode(prompt_real, add_special_tokens=self.add_special)
        pos = len(self.tok.encode(self.prefix_text, add_special_tokens=self.add_special))
        inp_t = torch.tensor([ids], device="cuda")
        out_ref = self.model(input_ids=inp_t, output_hidden_states=True)
        logits_ref = out_ref.logits[0, -1].float()

        # Check embed parity
        embs = self.E_layer(inp_t).clone()
        out_emb = self.model(inputs_embeds=embs)
        diff_emb = float((out_emb.logits[0, -1].float() - logits_ref).abs().max().item())

        # Check layer parity at L0, L7, L14
        diffs = {"embed_tokens": diff_emb}
        for l_idx in [0, 7, 14]:
            h_self = out_ref.hidden_states[l_idx + 1][:, pos, :].clone()
            def _hook(module, args, output, _pos=pos, _h=h_self):
                if isinstance(output, tuple):
                    hs = output[0].clone()
                    hs[:, _pos, :] = _h
                    return (hs,) + output[1:]
                hs = output.clone()
                hs[:, _pos, :] = _h
                return hs
            handle = self.model.model.layers[l_idx].register_forward_hook(_hook)
            try:
                out_h = self.model(input_ids=inp_t)
            finally:
                handle.remove()
            diffs[f"L{l_idx}"] = float((out_h.logits[0, -1].float() - logits_ref).abs().max().item())
        print(f"  [Parity] max abs logit diff: {diffs}", flush=True)
        assert max(diffs.values()) < 1e-4, f"Parity check failed: {diffs}"
        return diffs

    @torch.no_grad()
    def score_batch_single_prompt(self, prompt_text, inject_vecs, layer_idx, letter_ids, batch_size=32):
        """Run one fixed prompt text with N different injected vectors at layer_idx (-1=embed, 0..=layer output, None=no injection).
        Returns (N, len(letter_ids)) float32 logits.
        """
        full_ids, pos = self._find_pos(prompt_text)
        N = len(inject_vecs) if inject_vecs is not None else 1
        out_logits = np.zeros((N, len(letter_ids)), dtype=np.float32)
        base_ids = torch.tensor(full_ids, device="cuda", dtype=torch.long)

        if inject_vecs is None or layer_idx is None:
            logits = self.model(input_ids=base_ids[None]).logits[0, -1, letter_ids].float().cpu().numpy()
            out_logits[:] = logits[None, :]
            return out_logits

        vecs_t = torch.from_numpy(np.asarray(inject_vecs, dtype=np.float32)).to(device="cuda", dtype=self.model.dtype)
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            bs = end - start
            b_ids = base_ids[None, :].expand(bs, -1)
            b_vecs = vecs_t[start:end]
            if layer_idx == -1:
                embs = self.E_layer(b_ids).clone()
                embs[:, pos, :] = b_vecs
                logits = self.model(inputs_embeds=embs).logits[:, -1, letter_ids]
            else:
                def _hook(module, args, output, _pos=pos, _v=b_vecs):
                    if isinstance(output, tuple):
                        hs = output[0].clone()
                        hs[:, _pos, :] = _v
                        return (hs,) + output[1:]
                    hs = output.clone()
                    hs[:, _pos, :] = _v
                    return hs
                handle = self.model.model.layers[layer_idx].register_forward_hook(_hook)
                try:
                    logits = self.model(input_ids=b_ids).logits[:, -1, letter_ids]
                finally:
                    handle.remove()
            out_logits[start:end] = logits.float().cpu().numpy()
        return out_logits

    def eval_10way_group(self, option_names, inject_vecs, layer_idx, batch_size=32):
        """Evaluate N clips on a 10-way group using balanced 10-way cyclic option rotations!
        Clip i uses cyclic shift r = i % 10, so every class appears equally at every letter A..J.
        Returns (raw_class_logits (N, 10), cal_class_logits (N, 10)) mapped back to canonical class order 0..9!
        """
        N = len(inject_vecs)
        raw_cls = np.zeros((N, 10), dtype=np.float32)
        cal_cls = np.zeros((N, 10), dtype=np.float32)
        for r in range(10):
            idx = np.arange(r, N, 10)
            if len(idx) == 0:
                continue
            # Rotation r: letter j holds canonical class (j + r) % 10
            rot_names = [option_names[(j + r) % 10] for j in range(10)]
            prompt = self.build_10way_prompt(rot_names)
            # Null prompt logits for calibration (zero audio, zero test leakage!)
            null_l = self.score_batch_single_prompt(prompt, None, None, self.letter10_ids)[0]  # (10,)
            sub_l = self.score_batch_single_prompt(prompt, inject_vecs[idx], layer_idx, self.letter10_ids, batch_size=batch_size)
            # Un-rotate letter j -> canonical class (j + r) % 10
            for j in range(10):
                c_canon = (j + r) % 10
                raw_cls[idx, c_canon] = sub_l[:, j]
                cal_cls[idx, c_canon] = sub_l[:, j] - null_l[j]
        return raw_cls, cal_cls

    def eval_2way_pair(self, name0, name1, inject_vecs, layer_idx, batch_size=32):
        """Evaluate N clips on dedicated 2-way pair (name0, name1) in BOTH orders AB and BA.
        Returns dict with ab_diff, ba_diff, raw_bal_diff (>0 favors class 0), cal_bal_diff (>0 favors class 0).
        """
        p_ab = self.build_2way_prompt(name0, name1)
        p_ba = self.build_2way_prompt(name1, name0)
        null_ab = self.score_batch_single_prompt(p_ab, None, None, self.letter2_ids)[0]
        null_ba = self.score_batch_single_prompt(p_ba, None, None, self.letter2_ids)[0]
        null_bal = 0.5 * ((null_ab[0] - null_ab[1]) + (null_ba[1] - null_ba[0]))

        l_ab = self.score_batch_single_prompt(p_ab, inject_vecs, layer_idx, self.letter2_ids, batch_size=batch_size)
        l_ba = self.score_batch_single_prompt(p_ba, inject_vecs, layer_idx, self.letter2_ids, batch_size=batch_size)
        diff_ab = l_ab[:, 0] - l_ab[:, 1]  # >0 favors class 0
        diff_ba = l_ba[:, 1] - l_ba[:, 0]  # >0 favors class 0
        raw_bal = 0.5 * (diff_ab + diff_ba)
        cal_bal = raw_bal - null_bal
        return {
            "diff_ab": diff_ab,
            "diff_ba": diff_ba,
            "raw_bal": raw_bal,
            "cal_bal": cal_bal,
            "null_bal": float(null_bal),
        }


def synth_select_layer_and_scale(inj, X_clean, Y_clean_all, names_clean, max_scan_layer):
    """Strictly synthetic-only selection of readable window, top candidate layers, and (L*, scale*)."""
    # 1. Synthetic Oracle scan across all scanned layers using 10 deterministic synthetic concepts
    rng = np.random.default_rng(SEED)
    M = len(names_clean)
    perm = rng.permutation(M)
    ora_idx = perm[:10]
    ora_names = [names_clean[i] for i in ora_idx]
    layer_names = ["embed_tokens"] + [f"L{i}" for i in range(max_scan_layer - 1)]
    oracle_by_layer = {}
    for li, lname in enumerate(layer_names):
        hook_l = -1 if li == 0 else (li - 1)
        raw_c, cal_c = inj.eval_10way_group(ora_names, Y_clean_all[ora_idx, li, :], hook_l, batch_size=10)
        r_acc = float(np.mean(np.argmax(raw_c, axis=1) == np.arange(10)))
        c_acc = float(np.mean(np.argmax(cal_c, axis=1) == np.arange(10)))
        oracle_by_layer[lname] = {"raw": r_acc, "cal": c_acc}
    readable_li = [li for li, ln in enumerate(layer_names) if oracle_by_layer[ln]["cal"] >= 0.80]
    readable_names = [layer_names[li] for li in readable_li]
    print(f"  [Synth Oracle] Readable layers (cal>=80%): {readable_names}", flush=True)

    # 2. 5-fold synthetic CPU Procrustes CV across readable hidden layers to find top-3 candidate hidden layers
    folds = np.array_split(perm, 5)
    cpu_cv = {}
    for li in readable_li:
        lname = layer_names[li]
        Y = Y_clean_all[:, li, :]
        ok_all = []
        for f in range(5):
            val = folds[f]
            tr = np.concatenate([folds[j] for j in range(5) if j != f])
            fit = fit_procrustes(X_clean[tr], Y[tr])
            pred = (X_clean[val] - fit["mu_x"]) @ fit["R"]
            Yc = Y[val] - fit["mu_y"]
            sims = l2_norm(pred) @ l2_norm(Yc).T
            rng_g = np.random.default_rng(SEED + 77 + f)
            vp = rng_g.permutation(len(val))
            for g in range(len(val) // 10):
                grp = vp[g * 10 : (g + 1) * 10]
                sub = sims[np.ix_(grp, grp)]
                ok_all.extend((np.argmax(sub, axis=1) == np.arange(10)).astype(float).tolist())
        cpu_cv[lname] = float(np.mean(ok_all))

    hidden_readable = [li for li in readable_li if li > 0]
    top3_hidden = sorted(hidden_readable, key=lambda li: -cpu_cv[layer_names[li]])[:3]
    print(f"  [Synth CPU CV] Top-3 hidden layers: {[(layer_names[li], round(cpu_cv[layer_names[li]]*100,1)) for li in top3_hidden]} | embed={cpu_cv.get('embed_tokens',0)*100:.1f}%", flush=True)

    # 3. Synthetic-only LLM validation across top-3 hidden layers x 6 recipes (3 folds x 30 held-out synth = 90 queries!)
    # AND independently for embed_tokens (li=0) x 6 recipes
    grid_results = {}
    best_hidden = None
    best_hidden_score = (-1.0, -1.0, 999)
    for li in top3_hidden:
        lname = layer_names[li]
        hook_l = li - 1
        Y = Y_clean_all[:, li, :]
        for rec in RECIPES:
            raw_oks, cal_oks = [], []
            for f in range(3):
                val = folds[f]
                tr = np.concatenate([folds[j] for j in range(5) if j != f])
                fit = fit_procrustes(X_clean[tr], Y[tr])
                rng_g = np.random.default_rng(SEED + 77 + f)
                vp = rng_g.permutation(len(val))
                for g in range(len(val) // 10):
                    grp_local = vp[g * 10 : (g + 1) * 10]
                    grp_idx = val[grp_local]
                    opt_names = [names_clean[i] for i in grp_idx]
                    vecs = project_for_injection(X_clean[grp_idx] - fit["mu_x"], fit, rec)
                    rc, cc = inj.eval_10way_group(opt_names, vecs, hook_l, batch_size=10)
                    raw_oks.extend((np.argmax(rc, axis=1) == np.arange(10)).astype(float).tolist())
                    cal_oks.extend((np.argmax(cc, axis=1) == np.arange(10)).astype(float).tolist())
            rm, cm = float(np.mean(raw_oks)), float(np.mean(cal_oks))
            grid_results[f"{lname}__{rec}"] = {"raw": rm, "cal": cm, "n_synth": len(cal_oks)}
            key = (cm, rm, -li)
            if key > best_hidden_score:
                best_hidden_score = key
                best_hidden = (li, lname, rec, cm, rm)

    # Also select best recipe for embed_tokens (li=0) strictly on synthetic CV
    best_emb = None
    best_emb_score = (-1.0, -1.0)
    Y0 = Y_clean_all[:, 0, :]
    for rec in RECIPES:
        raw_oks, cal_oks = [], []
        for f in range(3):
            val = folds[f]
            tr = np.concatenate([folds[j] for j in range(5) if j != f])
            fit = fit_procrustes(X_clean[tr], Y0[tr])
            rng_g = np.random.default_rng(SEED + 77 + f)
            vp = rng_g.permutation(len(val))
            for g in range(len(val) // 10):
                grp_local = vp[g * 10 : (g + 1) * 10]
                grp_idx = val[grp_local]
                opt_names = [names_clean[i] for i in grp_idx]
                vecs = project_for_injection(X_clean[grp_idx] - fit["mu_x"], fit, rec)
                rc, cc = inj.eval_10way_group(opt_names, vecs, -1, batch_size=10)
                raw_oks.extend((np.argmax(rc, axis=1) == np.arange(10)).astype(float).tolist())
                cal_oks.extend((np.argmax(cc, axis=1) == np.arange(10)).astype(float).tolist())
        rm, cm = float(np.mean(raw_oks)), float(np.mean(cal_oks))
        grid_results[f"embed_tokens__{rec}"] = {"raw": rm, "cal": cm, "n_synth": len(cal_oks)}
        if (cm, rm) > best_emb_score:
            best_emb_score = (cm, rm)
            best_emb = (0, "embed_tokens", rec, cm, rm)

    print(f"  [Synth LLM Selection] LOCKED Hidden: {best_hidden[1]} + {best_hidden[2]} (synth cal={best_hidden[3]*100:.1f}%, raw={best_hidden[4]*100:.1f}%)", flush=True)
    print(f"  [Synth LLM Selection] LOCKED Embed:  embed_tokens + {best_emb[2]} (synth cal={best_emb[3]*100:.1f}%, raw={best_emb[4]*100:.1f}%)", flush=True)
    return {
        "oracle_by_layer": oracle_by_layer,
        "readable_layers": readable_names,
        "cpu_cv_by_layer": cpu_cv,
        "grid_results": grid_results,
        "locked_hidden": {"li": best_hidden[0], "layer": best_hidden[1], "hook_l": best_hidden[0] - 1, "recipe": best_hidden[2], "synth_cal": best_hidden[3], "synth_raw": best_hidden[4]},
        "locked_embed": {"li": 0, "layer": "embed_tokens", "hook_l": -1, "recipe": best_emb[2], "synth_cal": best_emb[3], "synth_raw": best_emb[4]},
    }


def summarize_10way(raw_scores, cal_scores, y_true_local, global_cids, n_classes):
    """Aggregate per-class 10-way accuracy & 95% bootstrap CI (n = n_classes)."""
    p_raw = np.argmax(raw_scores, axis=1)
    p_cal = np.argmax(cal_scores, axis=1)
    raw_cls = np.zeros(n_classes, dtype=np.float64)
    cal_cls = np.zeros(n_classes, dtype=np.float64)
    for c in range(n_classes):
        m = global_cids == c
        raw_cls[c] = float(np.mean(p_raw[m] == y_true_local[m]))
        cal_cls[c] = float(np.mean(p_cal[m] == y_true_local[m]))
    rm, rse, rci = bootstrap_ci(raw_cls)
    cm, cse, cci = bootstrap_ci(cal_cls)
    return {
        "raw": {"mean": rm, "se": rse, "ci95": rci, "n": n_classes, "per_class": raw_cls.tolist()},
        "cal": {"mean": cm, "se": cse, "ci95": cci, "n": n_classes, "per_class": cal_cls.tolist()},
    }


def run_dataset_eval(inj, llm_tag, enc_name, ds_name, X300, Y300, X_test, y_test, Y_test, mu_other_ds, groups_spec, sel, files_test, names_test):
    """Run all required Job 4 arms on ESC-50 or FSD50K and save per-clip CSVs."""
    n_classes = len(names_test)
    N = len(y_test)
    li_h = sel["locked_hidden"]["li"]
    hook_h = sel["locked_hidden"]["hook_l"]
    rec_h = sel["locked_hidden"]["recipe"]
    rec_e = sel["locked_embed"]["recipe"]

    # Pre-allocate per-clip arrays for 10-way arms
    arm_names = [
        "primary_mid_mode_b",
        "primary_mid_mode_c_zero_real",
        "input_embed_mode_b",
        "no_audio_null",
        "text_oracle_mid",
        "text_oracle_embed",
        "cpu_lookup_mid_mode_b",
        "cpu_lookup_mid_mode_c_zero_real",
        "cpu_lookup_embed_mode_b",
    ] + [f"shuffled_{k}_mid" for k in range(5)]

    raw_scores_10 = {a: np.zeros((N, 10), dtype=np.float32) for a in arm_names}
    cal_scores_10 = {a: np.zeros((N, 10), dtype=np.float32) for a in arm_names}
    y_local_10 = np.zeros(N, dtype=np.int64)
    grp_of_clip = np.zeros(N, dtype=np.int64)

    # Also collect 2-way pair-alone results across all same-category / same-parent pairs
    pair_rows_csv = []
    pair_arms = [
        "primary_mid_mode_b",
        "primary_mid_mode_c_zero_real",
        "input_embed_mode_b",
        "no_audio_null",
        "text_oracle_mid",
        "cpu_lookup_mid_mode_b",
    ] + [f"shuffled_{k}_mid" for k in range(5)]
    pair_acc_raw = {a: [] for a in pair_arms}
    pair_acc_cal = {a: [] for a in pair_arms}
    pair_acc_sliced_cal = {a: [] for a in arm_names}
    pair_meta_list = []

    for g_spec in groups_spec:
        gid = g_spec["group_id"]
        cids = g_spec["class_ids"]  # length 10
        opt_names = [names_test[c] for c in cids]
        kept_idx = g_spec["kept_synth_idx"]
        tidx = np.where(np.isin(y_test, cids))[0]
        grp_of_clip[tidx] = gid
        cid_to_loc = {c: j for j, c in enumerate(cids)}
        yloc = np.array([cid_to_loc[int(y_test[i])] for i in tidx], dtype=np.int64)
        y_local_10[tidx] = yloc

        # Fit Procrustes at hidden L* and embed_tokens strictly on group's clean synthetic concepts
        fit_h = fit_procrustes(X300[kept_idx], Y300[kept_idx, li_h, :])
        fit_e = fit_procrustes(X300[kept_idx], Y300[kept_idx, 0, :])

        Xc_b = X_test[tidx] - mu_other_ds
        Xc_c = X_test[tidx] - fit_h["mu_x"]
        Xc_e_b = X_test[tidx] - mu_other_ds

        # 1. Primary mid-layer Mode (b) & Mode (c)
        vecs_h_b = project_for_injection(Xc_b, fit_h, rec_h)
        vecs_h_c = project_for_injection(Xc_c, fit_h, rec_h)
        rc, cc = inj.eval_10way_group(opt_names, vecs_h_b, hook_h)
        raw_scores_10["primary_mid_mode_b"][tidx] = rc
        cal_scores_10["primary_mid_mode_b"][tidx] = cc

        rc, cc = inj.eval_10way_group(opt_names, vecs_h_c, hook_h)
        raw_scores_10["primary_mid_mode_c_zero_real"][tidx] = rc
        cal_scores_10["primary_mid_mode_c_zero_real"][tidx] = cc

        # 2. Input-layer embed_tokens Mode (b)
        vecs_e_b = project_for_injection(Xc_e_b, fit_e, rec_e)
        rc, cc = inj.eval_10way_group(opt_names, vecs_e_b, -1)
        raw_scores_10["input_embed_mode_b"][tidx] = rc
        cal_scores_10["input_embed_mode_b"][tidx] = cc

        # 3. No-audio null (use zeroed/null prompt directly)
        rc, cc = inj.eval_10way_group(opt_names, np.zeros((len(tidx), 1), dtype=np.float32), None)
        raw_scores_10["no_audio_null"][tidx] = rc
        cal_scores_10["no_audio_null"][tidx] = cc

        # 4. Text Oracle at L* and embed_tokens (10 unique class vectors, broadcast to clips)
        ora_h_vecs = Y_test[cids, li_h, :]
        ora_e_vecs = Y_test[cids, 0, :]
        # Evaluate oracle on all clips (uses same cyclic rotations!)
        rc, cc = inj.eval_10way_group(opt_names, ora_h_vecs[yloc], hook_h)
        raw_scores_10["text_oracle_mid"][tidx] = rc
        cal_scores_10["text_oracle_mid"][tidx] = cc

        rc, cc = inj.eval_10way_group(opt_names, ora_e_vecs[yloc], -1)
        raw_scores_10["text_oracle_embed"][tidx] = rc
        cal_scores_10["text_oracle_embed"][tidx] = cc

        # 5. CPU nearest-word lookup (Mode b & Mode c at L*, Mode b at embed)
        Yc_h = Y_test[cids, li_h, :] - fit_h["mu_y"]
        Yc_e = Y_test[cids, 0, :] - fit_e["mu_y"]
        s_hb = (l2_norm(Xc_b @ fit_h["R"]) @ l2_norm(Yc_h).T).astype(np.float32)
        s_hc = (l2_norm(Xc_c @ fit_h["R"]) @ l2_norm(Yc_h).T).astype(np.float32)
        s_eb = (l2_norm(Xc_e_b @ fit_e["R"]) @ l2_norm(Yc_e).T).astype(np.float32)
        raw_scores_10["cpu_lookup_mid_mode_b"][tidx] = s_hb
        cal_scores_10["cpu_lookup_mid_mode_b"][tidx] = s_hb
        raw_scores_10["cpu_lookup_mid_mode_c_zero_real"][tidx] = s_hc
        cal_scores_10["cpu_lookup_mid_mode_c_zero_real"][tidx] = s_hc
        raw_scores_10["cpu_lookup_embed_mode_b"][tidx] = s_eb
        cal_scores_10["cpu_lookup_embed_mode_b"][tidx] = s_eb

        # 6. 5 independent name shuffles at L* (Mode b)
        shuf_fits = []
        for k in range(5):
            rng_s = np.random.default_rng(SEED + 5000 + gid * 100 + k)
            perm_s = rng_s.permutation(len(kept_idx))
            Y_shuf = Y300[np.array(kept_idx)[perm_s], li_h, :]
            fit_s = fit_procrustes(X300[kept_idx], Y_shuf)
            shuf_fits.append(fit_s)
            vecs_s = project_for_injection(Xc_b, fit_s, rec_h)
            rc, cc = inj.eval_10way_group(opt_names, vecs_s, hook_h)
            raw_scores_10[f"shuffled_{k}_mid"][tidx] = rc
            cal_scores_10[f"shuffled_{k}_mid"][tidx] = cc

        # 7. Same-category / same-parent 2-way pairs (both sliced from 10-way AND dedicated pair-alone AB+BA!)
        for pr in g_spec["pairs"]:
            c0, c1 = pr["c0_id"], pr["c1_id"]
            i0, i1 = cid_to_loc[c0], cid_to_loc[c1]
            m0 = y_test[tidx] == c0
            m1 = y_test[tidx] == c1
            pmask = m0 | m1
            p_clip_idx = tidx[pmask]
            p_y0 = (y_test[p_clip_idx] == c0)  # True if class 0
            n0, n1 = names_test[c0], names_test[c1]
            pair_id = len(pair_meta_list)
            pair_meta_list.append({"pair_id": pair_id, "group_id": gid, "c0": c0, "c1": c1, "name0": n0, "name1": n1, "label": pr.get("parent", "")})

            # Sliced 2-way from 10-way calibrated scores
            for a in arm_names:
                sc = cal_scores_10[a][p_clip_idx]
                ok0 = sc[p_y0, i0] > sc[p_y0, i1]
                ok1 = sc[~p_y0, i1] > sc[~p_y0, i0]
                pair_acc_sliced_cal[a].append(float(0.5 * (np.mean(ok0) + np.mean(ok1))))

            # Dedicated 2-way pair-alone AB+BA
            p_sub_b = vecs_h_b[pmask]
            p_sub_c = vecs_h_c[pmask]
            p_sub_e = vecs_e_b[pmask]
            p_ora = np.where(p_y0[:, None], ora_h_vecs[i0][None, :], ora_h_vecs[i1][None, :])

            d_b = inj.eval_2way_pair(n0, n1, p_sub_b, hook_h)
            d_c = inj.eval_2way_pair(n0, n1, p_sub_c, hook_h)
            d_e = inj.eval_2way_pair(n0, n1, p_sub_e, -1)
            d_null = inj.eval_2way_pair(n0, n1, np.zeros((len(p_clip_idx), 1), dtype=np.float32), None)
            d_ora = inj.eval_2way_pair(n0, n1, p_ora, hook_h)
            # CPU 2-way
            s_p = s_hb[pmask]
            cpu_diff = s_p[:, i0] - s_p[:, i1]
            d_cpu = {"raw_bal": cpu_diff, "cal_bal": cpu_diff}

            pair_evals = {
                "primary_mid_mode_b": d_b,
                "primary_mid_mode_c_zero_real": d_c,
                "input_embed_mode_b": d_e,
                "no_audio_null": d_null,
                "text_oracle_mid": d_ora,
                "cpu_lookup_mid_mode_b": d_cpu,
            }
            for k in range(5):
                vs = project_for_injection(Xc_b[pmask], shuf_fits[k], rec_h)
                pair_evals[f"shuffled_{k}_mid"] = inj.eval_2way_pair(n0, n1, vs, hook_h)

            for a, dobj in pair_evals.items():
                ok_r0 = dobj["raw_bal"][p_y0] > 0
                ok_r1 = dobj["raw_bal"][~p_y0] < 0
                ok_c0 = dobj["cal_bal"][p_y0] > 0
                ok_c1 = dobj["cal_bal"][~p_y0] < 0
                pair_acc_raw[a].append(float(0.5 * (np.mean(ok_r0) + np.mean(ok_r1))))
                pair_acc_cal[a].append(float(0.5 * (np.mean(ok_c0) + np.mean(ok_c1))))

            for j_clip, g_ci in enumerate(p_clip_idx):
                tc = int(y_test[g_ci])
                is_c0 = 1 if tc == c0 else 0
                pb_r = c0 if d_b["raw_bal"][j_clip] > 0 else c1
                pb_c = c0 if d_b["cal_bal"][j_clip] > 0 else c1
                pc_c = c0 if d_c["cal_bal"][j_clip] > 0 else c1
                pe_c = c0 if d_e["cal_bal"][j_clip] > 0 else c1
                pcpu = c0 if cpu_diff[j_clip] > 0 else c1
                pair_rows_csv.append(
                    f"{int(g_ci)},{files_test[g_ci]},{gid},{pair_id},{tc},{names_test[tc]},{c0},{c1},"
                    f"{pb_r},{int(pb_r==tc)},{pb_c},{int(pb_c==tc)},{pc_c},{int(pc_c==tc)},{pe_c},{int(pe_c==tc)},{pcpu},{int(pcpu==tc)}"
                )

    # Summarize all 10-way arms
    arms_10_summary = {}
    for a in arm_names:
        arms_10_summary[a] = summarize_10way(raw_scores_10[a], cal_scores_10[a], y_local_10, y_test, n_classes)

    # Aggregate 5 shuffles (mean across 5 shuffles per class, then class-level CI!)
    shuf_raw_cls = np.mean([arms_10_summary[f"shuffled_{k}_mid"]["raw"]["per_class"] for k in range(5)], axis=0)
    shuf_cal_cls = np.mean([arms_10_summary[f"shuffled_{k}_mid"]["cal"]["per_class"] for k in range(5)], axis=0)
    arms_10_summary["shuffled_5x_mid_mean"] = {
        "raw": {"mean": bootstrap_ci(shuf_raw_cls)[0], "se": bootstrap_ci(shuf_raw_cls)[1], "ci95": bootstrap_ci(shuf_raw_cls)[2], "n": n_classes, "per_class": shuf_raw_cls.tolist()},
        "cal": {"mean": bootstrap_ci(shuf_cal_cls)[0], "se": bootstrap_ci(shuf_cal_cls)[1], "ci95": bootstrap_ci(shuf_cal_cls)[2], "n": n_classes, "per_class": shuf_cal_cls.tolist()},
    }

    # Paired contrasts (n = n_classes)
    p_b = arms_10_summary["primary_mid_mode_b"]["cal"]["per_class"]
    p_c = arms_10_summary["primary_mid_mode_c_zero_real"]["cal"]["per_class"]
    p_e = arms_10_summary["input_embed_mode_b"]["cal"]["per_class"]
    p_cpu = arms_10_summary["cpu_lookup_mid_mode_b"]["cal"]["per_class"]
    contrasts_10 = {
        "primary_b_minus_shuf5": paired_stat(p_b, shuf_cal_cls),
        "primary_c_minus_shuf5": paired_stat(p_c, shuf_cal_cls),
        "primary_b_minus_embed": paired_stat(p_b, p_e),
        "primary_b_minus_cpu": paired_stat(p_b, p_cpu),
        "primary_c_minus_b": paired_stat(p_c, p_b),
    }

    # Summarize 2-way pairs
    n_pairs = len(pair_meta_list)
    pairs_summary = {"n_pairs": n_pairs, "pair_alone": {}, "sliced_from_10way_cal": {}}
    if n_pairs > 0:
        for a in pair_arms:
            rm, rse, rci = bootstrap_ci(pair_acc_raw[a])
            cm, cse, cci = bootstrap_ci(pair_acc_cal[a])
            pairs_summary["pair_alone"][a] = {
                "raw_bal": {"mean": rm, "se": rse, "ci95": rci, "n": n_pairs, "per_pair": pair_acc_raw[a]},
                "cal_bal": {"mean": cm, "se": cse, "ci95": cci, "n": n_pairs, "per_pair": pair_acc_cal[a]},
            }
        shuf_p_raw = np.mean([pair_acc_raw[f"shuffled_{k}_mid"] for k in range(5)], axis=0)
        shuf_p_cal = np.mean([pair_acc_cal[f"shuffled_{k}_mid"] for k in range(5)], axis=0)
        pairs_summary["pair_alone"]["shuffled_5x_mid_mean"] = {
            "raw_bal": {"mean": bootstrap_ci(shuf_p_raw)[0], "se": bootstrap_ci(shuf_p_raw)[1], "ci95": bootstrap_ci(shuf_p_raw)[2], "n": n_pairs},
            "cal_bal": {"mean": bootstrap_ci(shuf_p_cal)[0], "se": bootstrap_ci(shuf_p_cal)[1], "ci95": bootstrap_ci(shuf_p_cal)[2], "n": n_pairs},
        }
        for a in ["primary_mid_mode_b", "primary_mid_mode_c_zero_real", "input_embed_mode_b", "cpu_lookup_mid_mode_b"]:
            cm, cse, cci = bootstrap_ci(pair_acc_sliced_cal[a])
            pairs_summary["sliced_from_10way_cal"][a] = {"mean": cm, "se": cse, "ci95": cci, "n": n_pairs}

    # Save per-clip CSVs (compact, 100% auditable!)
    gid_to_cids = {g["group_id"]: g["class_ids"] for g in groups_spec}
    csv10 = ["clip_idx,file,group_id,true_class,true_name,pred_b_raw,ok_b_raw,pred_b_cal,ok_b_cal,pred_c_raw,ok_c_raw,pred_c_cal,ok_c_cal,pred_emb_cal,ok_emb_cal,pred_cpu_b,ok_cpu_b,pred_shuf0_cal,ok_shuf0_cal,pred_null_cal,ok_null_cal,pred_ora_cal,ok_ora_cal"]
    for i in range(N):
        gid = int(grp_of_clip[i])
        cids = gid_to_cids[gid]
        tc = int(y_test[i])
        def gp(arm, use_cal=True):
            arr = cal_scores_10[arm][i] if use_cal else raw_scores_10[arm][i]
            return cids[int(np.argmax(arr))]
        pbr, pbc = gp("primary_mid_mode_b", False), gp("primary_mid_mode_b", True)
        pcr, pcc = gp("primary_mid_mode_c_zero_real", False), gp("primary_mid_mode_c_zero_real", True)
        pec = gp("input_embed_mode_b", True)
        pcpu = gp("cpu_lookup_mid_mode_b", True)
        psh0 = gp("shuffled_0_mid", True)
        pnu = gp("no_audio_null", True)
        pora = gp("text_oracle_mid", True)
        csv10.append(
            f"{i},{files_test[i]},{gid},{tc},{names_test[tc]},"
            f"{pbr},{int(pbr==tc)},{pbc},{int(pbc==tc)},"
            f"{pcr},{int(pcr==tc)},{pcc},{int(pcc==tc)},"
            f"{pec},{int(pec==tc)},{pcpu},{int(pcpu==tc)},"
            f"{psh0},{int(psh0==tc)},{pnu},{int(pnu==tc)},{pora},{int(pora==tc)}"
        )
    (OUT / f"per_clip_{llm_tag}_{enc_name}_{ds_name}_10way.csv").write_text("\n".join(csv10) + "\n")

    if pair_rows_csv:
        hdr2 = "clip_idx,file,group_id,pair_id,true_class,true_name,c0,c1,pred_b_raw,ok_b_raw,pred_b_cal,ok_b_cal,pred_c_cal,ok_c_cal,pred_emb_cal,ok_emb_cal,pred_cpu_b,ok_cpu_b"
        (OUT / f"per_clip_{llm_tag}_{enc_name}_{ds_name}_2way.csv").write_text(hdr2 + "\n" + "\n".join(pair_rows_csv) + "\n")

    # Print crisp console table
    print(f"\n  === {llm_tag} | {enc_name} | {ds_name} (n={n_classes} classes, {n_pairs} pairs; L*={sel['locked_hidden']['layer']} + {rec_h}) ===", flush=True)
    for label, key in [
        ("Primary Mid Mode (b)", "primary_mid_mode_b"),
        ("Primary Mid Mode (c) [ZERO REAL]", "primary_mid_mode_c_zero_real"),
        ("Input Embed Mode (b)", "input_embed_mode_b"),
        ("CPU Lookup Mid Mode (b)", "cpu_lookup_mid_mode_b"),
        ("CPU Lookup Mid Mode (c)", "cpu_lookup_mid_mode_c_zero_real"),
        ("Shuffled 5x Mid Mean", "shuffled_5x_mid_mean"),
        ("No-Audio Null", "no_audio_null"),
        ("Text Oracle Mid", "text_oracle_mid"),
        ("Text Oracle Embed", "text_oracle_embed"),
    ]:
        r = arms_10_summary[key]["raw"]
        c = arms_10_summary[key]["cal"]
        print(f"    {label:34s} | raw={r['mean']*100:5.2f}% [{r['ci95'][0]*100:4.1f},{r['ci95'][1]*100:4.1f}] | cal={c['mean']*100:5.2f}% [{c['ci95'][0]*100:4.1f},{c['ci95'][1]*100:4.1f}]", flush=True)
    if n_pairs > 0:
        pb2 = pairs_summary["pair_alone"]["primary_mid_mode_b"]
        pc2 = pairs_summary["pair_alone"]["primary_mid_mode_c_zero_real"]
        pe2 = pairs_summary["pair_alone"]["input_embed_mode_b"]
        ps2 = pairs_summary["pair_alone"]["shuffled_5x_mid_mean"]
        print(f"    2-Way Pair-Alone (n={n_pairs:2d}) | Mode(b) raw={pb2['raw_bal']['mean']*100:5.1f}% cal={pb2['cal_bal']['mean']*100:5.1f}% {np.round(np.array(pb2['cal_bal']['ci95'])*100,1).tolist()} | Mode(c) cal={pc2['cal_bal']['mean']*100:5.1f}% | Emb cal={pe2['cal_bal']['mean']*100:5.1f}% | Shuf5 cal={ps2['cal_bal']['mean']*100:5.1f}%", flush=True)

    return {
        "n_classes": n_classes,
        "n_clips": N,
        "arms_10way": arms_10_summary,
        "contrasts_10way": contrasts_10,
        "pairs": pairs_summary,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True, choices=list(LLM_CONFIGS.keys()))
    ap.add_argument("--encoders", nargs="+", default=["dasheng", "songmae"])
    args = ap.parse_args()

    t0 = time.time()
    cfg = LLM_CONFIGS[args.llm]
    print(f"\n================ [Job 4] LLM: {args.llm} ({cfg['repo']}) ================", flush=True)

    # Load audio features & manifests
    f300 = np.load(BASE / "beans_bridge" / "concept_scaling_tta" / "audioldm2_300concepts_feats.npz", allow_pickle=True)
    esc_real = np.load(BASE / "esc" / "feats.npz", allow_pickle=True)
    fsd_real = np.load(BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "fsd50k_eval_feats.npz", allow_pickle=True)

    clean_manifest = json.loads((BASE / "beans_bridge" / "overnight_dec23" / "job1_clean_concepts" / "cleaned_concepts_manifest.json").read_text())
    esc_clean_idx = [r["orig_idx"] for r in clean_manifest["kept_concepts"]]
    concepts_300 = [str(c) for c in f300["concepts"]]
    clean_names = [concepts_300[i] for i in esc_clean_idx]

    fsd_masks = json.loads((BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "fsd50k_group_clean_masks.json").read_text())
    locked_fsd = json.loads((BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "fsd50k_groups_locked.json").read_text())

    esc_classes = [str(c) for c in esc_real["classes"]]
    esc_files = [str(f) for f in esc_real["files"]]
    y_esc = np.asarray(esc_real["target"], dtype=np.int64)

    fsd_names = [str(c) for c in fsd_real["prompt_names"]]
    fsd_files = [str(f) for f in fsd_real["fnames"]]
    y_fsd = np.asarray(fsd_real["class_id"], dtype=np.int64)

    X300 = {
        "dasheng": l2_norm(np.array([f300["dasheng"][f300["concept_id"] == i].mean(axis=0) for i in range(300)], dtype=np.float64)),
        "songmae": l2_norm(np.array([f300["songmae"][f300["concept_id"] == i].mean(axis=0) for i in range(300)], dtype=np.float64)),
    }
    Xesc = {
        "dasheng": l2_norm(np.asarray(esc_real["dasheng"], dtype=np.float64).mean(axis=1)),
        "songmae": l2_norm(np.asarray(esc_real["songmae"], dtype=np.float64).mean(axis=1)),
    }
    Xfsd = {
        "dasheng": l2_norm(np.asarray(fsd_real["dasheng"], dtype=np.float64)),
        "songmae": l2_norm(np.asarray(fsd_real["songmae"], dtype=np.float64)),
    }

    # Build group specs for ESC-50 and FSD50K
    esc_groups = []
    for s in range(5):
        cids = [c for c in range(50) if c % 5 == s]
        pairs = []
        for cat in range(5):
            cp = [c for c in cids if c // 10 == cat]
            pairs.append({"c0_id": cp[0], "c1_id": cp[1], "parent": f"cat_{cat}"})
        esc_groups.append({"group_id": s, "class_ids": cids, "kept_synth_idx": esc_clean_idx, "pairs": pairs})

    fsd_groups = []
    for g in range(9):
        cids = list(range(g * 10, (g + 1) * 10))
        raw_to_cid = {locked_fsd["groups"][g]["classes"][k]["raw_label"]: cids[k] for k in range(10)}
        pairs = [{"c0_id": raw_to_cid[pr["c0"]], "c1_id": raw_to_cid[pr["c1"]], "parent": pr["parent"]} for pr in locked_fsd["groups"][g]["same_parent_pairs"]]
        fsd_groups.append({"group_id": g, "class_ids": cids, "kept_synth_idx": fsd_masks[g]["final_kept_idx"], "pairs": pairs})

    # Load LLM
    Path(cfg["cache_dir"]).mkdir(parents=True, exist_ok=True)
    print(f"  Loading {cfg['repo']} (local_only={cfg['local_only']})...", flush=True)
    tok = AutoTokenizer.from_pretrained(cfg["repo"], cache_dir=cfg["cache_dir"], local_files_only=cfg["local_only"])
    model = AutoModelForCausalLM.from_pretrained(
        cfg["repo"], dtype=torch.bfloat16, device_map="cuda", cache_dir=cfg["cache_dir"], local_files_only=cfg["local_only"]
    ).eval()

    inj = LLMInjector(model, tok, use_chat_template=cfg["use_chat_template"])
    parity = inj.verify_hook_parity()

    max_l = cfg["max_scan_layer"]
    # Reuse cached Qwen reps if qwen25_7b, else extract cleanly for Llama/Mistral!
    if args.llm == "qwen25_7b":
        q300 = np.load(BASE / "beans_bridge" / "concept_scaling_tta" / "qwen_300concepts_reps.npz", allow_pickle=True)
        qesc = np.load(BASE / "beans_bridge" / "zero_example_align" / "all_layers_class_reps.npz", allow_pickle=True)
        qfsd = np.load(BASE / "beans_bridge" / "overnight_dec23" / "job2_second_dataset" / "qwen_fsd50k_reps.npz", allow_pickle=True)
        Y300 = np.asarray(q300["prompt_ctx"], dtype=np.float64)[:max_l].transpose(1, 0, 2)
        Yesc = np.asarray(qesc["prompt_ctx"], dtype=np.float64)[:max_l].transpose(1, 0, 2)
        Yfsd = np.asarray(qfsd["prompt_ctx"], dtype=np.float64)[:max_l].transpose(1, 0, 2)
    else:
        print(f"  Extracting prompt_ctx reps ({max_l} layers) for 300 synth + 50 ESC + 90 FSD...", flush=True)
        Y300 = inj.extract_prompt_ctx_reps(concepts_300, max_l).transpose(1, 0, 2).astype(np.float64)
        Yesc = inj.extract_prompt_ctx_reps(esc_classes, max_l).transpose(1, 0, 2).astype(np.float64)
        Yfsd = inj.extract_prompt_ctx_reps(fsd_names, max_l).transpose(1, 0, 2).astype(np.float64)
        # Save compactly for Job 5 / audit
        np.savez_compressed(
            OUT / f"{args.llm}_prompt_ctx_reps.npz",
            Y300=Y300.astype(np.float16),
            Yesc=Yesc.astype(np.float16),
            Yfsd=Yfsd.astype(np.float16),
        )

    full_out = {"llm": args.llm, "repo": cfg["repo"], "parity": parity, "encoders": {}}

    for enc in args.encoders:
        print(f"\n--- [{args.llm}] Encoder: {enc} ---", flush=True)
        # Strictly synthetic-only layer & scale selection on clean_163!
        sel = synth_select_layer_and_scale(inj, X300[enc][esc_clean_idx], Y300[esc_clean_idx], clean_names, max_l)

        # Evaluate ONCE on ESC-50 and ONCE on FSD50K with frozen locked recipe!
        res_esc = run_dataset_eval(inj, args.llm, enc, "esc50", X300[enc], Y300, Xesc[enc], y_esc, Yesc, Xfsd[enc].mean(axis=0), esc_groups, sel, esc_files, esc_classes)
        res_fsd = run_dataset_eval(inj, args.llm, enc, "fsd50k", X300[enc], Y300, Xfsd[enc], y_fsd, Yfsd, Xesc[enc].mean(axis=0), fsd_groups, sel, fsd_files, fsd_names)

        full_out["encoders"][enc] = {
            "synthetic_selection": sel,
            "esc50": res_esc,
            "fsd50k": res_fsd,
        }

    full_out["elapsed_sec"] = round(time.time() - t0, 2)
    (OUT / f"job4_{args.llm}_results.json").write_text(json.dumps(full_out, indent=2))
    print(f"\n[Job 4] {args.llm} COMPLETE in {full_out['elapsed_sec']}s!", flush=True)

    # Cleanup GPU & temporary download cache (never touch Qwen's icl_alignment/_hf_cache)
    del model, tok, inj
    gc.collect()
    torch.cuda.empty_cache()
    if cfg["cleanup_cache"]:
        shutil.rmtree(cfg["cache_dir"], ignore_errors=True)
        print(f"  Cleaned temporary cache {cfg['cache_dir']}", flush=True)


if __name__ == "__main__":
    main()
