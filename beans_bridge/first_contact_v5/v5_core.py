"""v5 trials, injection and scoring. Reuses v4_core for models, subspaces, prompt header and ablation hooks."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; BB = HERE.parent
sys.path.insert(0, str(BB / "first_contact_v4"))
import v4_core as v4
from v4_core import V4Injector, build_abx_question_template, build_subspaces_v4, draw_random_orthogonal, l2_norm

SEED = 20261228
SUBSPACE_SEED = v4.SEED                     # the word subspace is bit-identical to v4
MODELS = ["gemma2_9b", "llama31_8b", "mistral_7b", "qwen25_7b"]
for k in ("gemma2_9b", "llama31_8b", "mistral_7b"):
    v4.LLM_SPECS[k]["cache_dir"] = str(HERE / f"_tmp_{k}")
QUESTIONS = {"more": "Which is more similar to X, Y or Z?", "less": "Which is less similar to X, Y or Z?"}
DATASETS = ["fsd50k", "birdsong", "images"]
V4_MECH = json.loads((BB / "first_contact_v4/test6_gemma_mechanism.json").read_text())
HELD = set(V4_MECH["heldout_classes"])      # classes never used to choose the Gemma heads


def build_trials(name):
    """10 trials per class. Returns dict(vec_idx (N,3)=X,match,foil ; class_id ; match_first ; ...)."""
    d = np.load(HERE / f"new_{name}.npz"); X, y, src = d["X"].astype(np.float64), d["y"], d["src"]
    rng = np.random.default_rng(SEED + 100 + DATASETS.index(name))
    if name == "fsd50k":                             # different file ids can still be near-copies of v3/v4 clips: drop them
        old = l2_norm(np.load(BB / "fix_dec23/fsd50k_dev_dasheng_feats.npz")["dasheng"])
        keep = (X @ old.T).max(1) < .99; X, y, src = X[keep], y[keep], src[keep]
    by = {int(c): np.flatnonzero(y == c) for c in np.unique(y)}
    if name == "fsd50k": by = {c: p for c, p in by.items() if len(p) >= 5}
    idx, cid = [], []
    if name == "fsd50k":
        L = json.loads((BB / "fix_dec23/fsd50k_dev_groups_locked.json").read_text())
        parent = [c["immediate_parent"] for g in L["groups"] for c in g["classes"]]
        for c, pool in by.items():
            pairs = [(a, b) for i, a in enumerate(pool) for b in pool[i + 1:]]; rng.shuffle(pairs)
            use = defaultdict(int)
            foils = [o for o in by if parent[o] != parent[c] and (o in HELD) == (c in HELD)]
            for t in range(10):                      # distinct pairs, least-used clips first
                k = min(range(len(pairs)), key=lambda i: use[pairs[i][0]] + use[pairs[i][1]])
                a, b = pairs.pop(k); use[a] += 1; use[b] += 1
                if rng.random() < .5: a, b = b, a
                idx.append((a, b, rng.choice(by[int(rng.choice(foils))]))); cid.append(c)
    elif name == "images":
        for c, pool in by.items():
            p = rng.permutation(pool)
            for t in range(10):
                o = int(rng.choice([k for k in by if k != c]))
                idx.append((p[2 * t], p[2 * t + 1], rng.choice(by[o]))); cid.append(c)
    else:                                            # match: other recording; foil: other syllable, SAME bird and SAME recording as X
        names = d["class_names"]; in_rec = defaultdict(list)
        for i, s in enumerate(src): in_rec[s].append(i)
        for c, pool in by.items():
            q = [(i, [j for j in pool if src[j] != src[i]], [j for j in in_rec[src[i]] if y[j] != c]) for i in pool]
            q = [r for r in q if r[1] and r[2]]
            if len(q) < 10: continue
            for k in rng.permutation(len(q))[:10]:
                i, m, f = q[k]; idx.append((i, rng.choice(m), rng.choice(f))); cid.append(c)
    idx = np.array(idx, dtype=np.int64); cid = np.array(cid)
    assert (idx[:, 0] != idx[:, 1]).all() and (y[idx[:, 0]] == y[idx[:, 1]]).all() and (y[idx[:, 0]] != y[idx[:, 2]]).all()
    cos = np.stack([(X[idx[:, 0]] * X[idx[:, k]]).sum(1) for k in (1, 2)], 1)
    out = dict(name=name, idx=idx, class_id=cid, match_first=np.tile([1, 0], len(cid) // 2), src=src[idx], cos_match=cos[:, 0], cos_foil=cos[:, 1], X=X)
    if name == "birdsong": out["bird"] = np.array([d["class_names"][c].split("_")[0] for c in cid])
    return out


def rotated(tr):
    """One fresh Haar rotation per trial, cached so every model, question, order and ablation sees the same rotated vectors."""
    p = HERE / f"_rot_{tr['name']}.npy"
    if p.exists(): return np.load(p)
    rng = np.random.default_rng(SEED + 200 + DATASETS.index(tr["name"])); dim = tr["X"].shape[1]
    out = np.empty((len(tr["idx"]), 3, dim), np.float32)
    for i, ix in enumerate(tr["idx"]): out[i] = l2_norm(tr["X"][ix]) @ draw_random_orthogonal(dim, rng)
    np.save(p, out); return out


def random_triplets(dim, n=2000):
    """Three independent isotropic unit vectors per trial (already rotation-invariant). No real data."""
    return l2_norm(np.random.default_rng(SEED + 300 + dim).standard_normal((n, 3, dim))).astype(np.float32)


def embed(rot, sub, scale):
    """Same formula as v4.rotate_trial_v4 (word subspace, with mean, fixed norm), after the rotation."""
    s = sub["med_dev_norm"] * scale; tgt = np.sqrt(sub["mu_norm"] ** 2 + s ** 2)
    v = sub["mu_w"] + s * (rot.astype(np.float64) @ sub["word"].T)
    return (v * (tgt / np.linalg.norm(v, axis=-1, keepdims=True))).astype(np.float32)


class Runner(V4Injector):
    @torch.inference_mode()
    def _forward(self, get_batch, n, heads):
        W = self.model.lm_head.weight; o = torch.tensor([self.opt_ids["1"], self.opt_ids["2"]], device=self.device)
        Wo = W[o].float(); out = np.empty((n, 4)); hooks = []
        if heads:
            hd = getattr(self.model.config, "head_dim", None) or self.model.config.hidden_size // self.model.config.num_attention_heads
            by = defaultdict(list)
            for l, h in heads: by[l].append(h)
            for l, hs in by.items():
                def pre(_m, a, hs=tuple(hs)):
                    x = a[0].clone()
                    for h in hs: x[:, :, h * hd:(h + 1) * hd] = 0
                    return (x,) + a[1:]
                hooks.append(self.model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(pre))
        try:
            for s in range(0, n, self.batch_size):
                h = self.model.model(use_cache=False, **get_batch(s, min(n, s + self.batch_size))).last_hidden_state[:, -1]
                full = self.model.lm_head(h)          # would greedy decoding really say "1" or "2"?
                out[s:s + len(h), :2] = (h.float() @ Wo.T).cpu().numpy()
                out[s:s + len(h), 2] = (full[:, o].max(1).values >= full.max(1).values).cpu().numpy()
                out[s:s + len(h), 3] = full.argmax(1).cpu().numpy()
        finally:
            for k in hooks: k.remove()
        return out      # logit(1), logit(2), is one of them the top token of the whole vocabulary, id of the top token

    def to_input(self, v):
        """V is in raw embedding-weight units. In transformers 5 Gemma's embed_tokens multiplies by sqrt(hidden) itself, so injected vectors need it too."""
        k = getattr(self.model.model.embed_tokens, "embed_scale", None)
        return v if k is None else v * k.to(v.dtype)

    @torch.inference_mode()
    def parity(self):
        """Injecting the placeholder's own embedding weight must reproduce the plain text prompt."""
        w = self.model.model.embed_tokens.weight[self.ph_id].float().cpu().numpy(); d = []
        for q in QUESTIONS:
            a = self.score_vecs(q, np.tile(w, (1, 3, 1))); b = self.score_words(q, [(self.placeholder.strip(),) * 3]); d.append(np.abs(a[:, :2] - b[:, :2]).max())
        assert max(d) < 1e-3, f"injection parity failed: {d}"; return float(max(d))

    def score_vecs(self, q, V, heads=None, suffix=()):
        ids, pos = self.build_template_ids_and_slots(build_abx_question_template("xyz_12", QUESTIONS[q]), 3); ids = ids + list(suffix)
        base = self.model.model.embed_tokens(torch.tensor([ids], device=self.device))
        def gb(s, e):
            emb = base.expand(e - s, -1, -1).clone(); emb[:, pos] = self.to_input(torch.as_tensor(V[s:e], dtype=self.dtype, device=self.device))
            return dict(inputs_embeds=emb)
        return self._forward(gb, len(V), heads)

    def score_words(self, q, trials, heads=None, suffix=()):
        """trials: (x, a, b) strings. One at a time, no padding."""
        t = build_abx_question_template("xyz_12", QUESTIONS[q])
        ids = [self.tok.encode(self.render_prompt(t, [" " + w for w in tr]), add_special_tokens=False) + list(suffix) for tr in trials]
        bs, self.batch_size = self.batch_size, 1
        try: return self._forward(lambda s, e: dict(input_ids=torch.tensor([ids[s]], device=self.device)), len(ids), heads)
        finally: self.batch_size = bs


def readouts(mk, tok):
    """(name, tokens the model says before its digit). Mistral always says a bare space token first; v3/v4 read its options one token too early."""
    return [("v3v4", ())] + ([("answer", (tok.convert_tokens_to_ids("\u2581"),))] if mk == "mistral_7b" else [])


def hit(margin):                                      # margin toward the match; ties count one half
    return np.where(np.abs(margin) <= 1e-9, .5, (margin > 0).astype(float))

def scores(o1, o2, match_first, bias):
    """o1: (X,A,B), o2: (X,B,A), rows (l1,l2,...). Returns P(choose the MATCH) per trial under each rule."""
    s = np.where(match_first == 1, 1., -1.)
    a, b = (o1[:, 0] - o1[:, 1]), (o2[:, 0] - o2[:, 1])
    return dict(both_orders=hit(s * (a - b) / 2), margin=s * (a - b) / 2,
                asked_once=(hit(s * a) + hit(-s * b)) / 2,
                asked_once_corrected=(hit(s * (a - bias)) + hit(-s * (b - bias))) / 2)

def class_ci(h, c, n_boot=10000, seed=SEED):
    u = np.unique(c); pc = np.array([h[c == k].mean() for k in u])
    b = pc[np.random.default_rng(seed).integers(0, len(u), (n_boot, len(u)))].mean(1)
    return [float(pc.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
