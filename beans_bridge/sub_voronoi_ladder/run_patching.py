"""Causal activation patching of the 16 pure-text-selected induction heads & 3 control groups.

Uses the exact pre-gate attention-head hook runtime (`beans_bridge/pathway/hooks.so`,
`exchange_range`) on the exact `style='knn'` (204-token) prompt:
  - query site: position 175 (the continuous query vector slot)
  - last site:  position 203 (the final assistant output position)
  - both site:  positions 175..203 (query through final position)

Runs two counterfactual causal patching tests per pair (n=100 pairs):
  - Patch A (Query-Swap, q1 <-> q2 on identical text prompt & references)
  - Patch B (Label-Swap, L_a <-> L_b on identical continuous vectors)
across all 4 head groups from `beans_bridge/heads/`:
  - selected (16 pure-text-selected induction heads)
  - matched  (16 layer+KV-group location-matched heads)
  - random   (16 random layer+KV-group heads)
  - mass     (16 high-attention unselective heads)

MUST be invoked under `flock /tmp/beans_bridge_gpu.lock`.
"""
import argparse, ctypes as ct, hashlib, json, sys, time
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bridge"))
sys.path.insert(0, str(ROOT / "speak"))
sys.path.insert(0, str(ROOT / "tools/llama/gguf-py"))

import gguf
from common import H, jread
from glimmer import MODEL
from prompt import layout
from vectors import Vectors
from experiment import existing, write
from run_sweep import make_stimuli

FP, IP, UP = ct.POINTER(ct.c_float), ct.POINTER(ct.c_int), ct.POINTER(ct.c_uint8)
FULL = np.ones((52, 32), np.uint8)
SHAPE = (52, 29, 32, 128)
SITES = dict(query=(175, 176), last=(203, 204), both=(175, 204))
GROUPS = ("selected", "matched", "random", "mass")


def ptr(a, typ=FP):
    return None if a is None else a.ctypes.data_as(typ)


def load_head_masks():
    sel = jread(ROOT / "heads/selection.json")["heads"]
    mass_heads = jread(ROOT / "heads/mass-control.json")["heads"]
    raw = dict(
        selected=sel["selected"],
        matched=sel["matched"],
        random=sel["random"],
        mass=mass_heads,
    )
    masks = {}
    for name in GROUPS:
        z = np.zeros((52, 32), np.uint8)
        for l, h in raw[name]:
            z[l, h] = 1
        assert int(z.sum()) == 16, (name, int(z.sum()))
        masks[name] = z
    for other in ("matched", "random", "mass"):
        assert not np.any(masks["selected"] & masks[other]), other
    return masks


class PatchMonitor(Vectors):
    """Exact copy of pathway/transfer_sites.py Monitor using compiled pathway/hooks.so."""
    def __init__(self):
        self.context = 4096
        self.closed = False
        self.lib = lib = ct.CDLL(str(ROOT / "pathway/hooks.so"))
        lib.begin_model.argtypes = [ct.c_char_p, ct.c_int]
        lib.tokenize.argtypes = [ct.c_char_p, IP, ct.c_int, ct.c_bool]
        lib.piece.argtypes = [ct.c_int, ct.c_char_p, ct.c_int]
        lib.exchange_range.argtypes = [FP, ct.c_int, ct.c_int, FP, ct.c_int, ct.c_int, ct.c_int, FP, FP, UP]
        self.n = lib.begin_model(str(ROOT / "models" / MODEL).encode(), self.context)
        assert self.n == 202048
        self.out = np.empty(self.n, np.float32)
        self.previously = self.tokens = self.calls = self.cached = 0
        self.t0 = time.monotonic()
        self.reader = gguf.GGUFReader(str(ROOT / "models" / MODEL))
        self.emb = next(t for t in self.reader.tensors if t.name == "token_embd.weight")
        self.dim = 6656

    @lru_cache(maxsize=8192)
    def row(self, token):
        return gguf.dequantize(self.emb.data[token : token + 1], self.emb.tensor_type)[0]

    @lru_cache(maxsize=64)
    def blank_knn(self, binding):
        raw, ids, where, choices = layout(self, "knn", binding)
        assert len(ids) == 204 and where.tolist() == [163, 166, 169, 172, 175]
        base = np.stack([self.row(int(t)) for t in ids]).astype(np.float32)
        return base, where, choices, H(raw)

    def build_input(self, binding, v5):
        base, where, choices, label = self.blank_knn(binding)
        x = base.copy()
        x[where] = v5
        return np.ascontiguousarray(x, dtype=np.float32), choices, label

    def run_pass(self, x, choices_orig, site="both", donor=None, mask=None):
        assert x.shape == (204, 6656) and x.dtype == np.float32 and x.flags.c_contiguous
        if donor is not None:
            assert donor.shape == SHAPE and donor.dtype == np.float32 and donor.flags.c_contiguous
            assert mask.shape == (52, 32) and mask.dtype == np.uint8 and mask.flags.c_contiguous
        else:
            assert mask is None
        capture = np.empty(SHAPE, np.float32) if donor is None else None
        rc = self.lib.exchange_range(
            ptr(x), *x.shape, ptr(self.out), 175, *SITES[site],
            ptr(capture), ptr(donor), ptr(mask, UP),
        )
        assert rc == 0 and np.isfinite(self.out).all(), rc
        if capture is not None:
            assert np.isfinite(capture).all()
        self.tokens += len(x)
        self.calls += 1
        winner = int(self.out.argmax())
        vals = self.out[choices_orig].astype(float)
        mass = float(np.exp(logsumexp(vals) - logsumexp(self.out.astype(float))))
        rec = dict(
            logits=vals.tolist(),
            mass=mass,
            token=winner,
            piece=self.piece(winner).decode(errors="replace"),
            pred=choices_orig.index(winner) if winner in choices_orig else -1,
            forced=int(vals.argmax()),
        )
        return rec, capture


def max_logit_diff(r1, r2):
    return float(np.max(np.abs(np.asarray(r1["logits"]) - np.asarray(r2["logits"]))))


def run_smoke(audit, bases, masks, sites):
    print("=== SMOKE TEST: Parity, Self-Patch, Full-Donor, & Site Diagnostic (4 pairs, arm1 word_axes a=0.85) ===", flush=True)
    pairs = audit["pairs_meta"][:4]
    arr = make_stimuli(bases, audit["pairs_meta"], "arm1", "word_axes", 0.85, audit["scale"])

    # Optional: compare against sweep_outputs.jsonl if it already exists
    sweep_path = OUT / "sweep_outputs.jsonl"
    prior_sweep = existing(sweep_path) if sweep_path.exists() else {}

    t0 = time.monotonic()
    with PatchMonitor() as g:
        for p in pairs:
            lid = p["local_id"]
            a, b = p["a"], p["b"]
            order, swap_order = p["order"], p["swapped_order"]
            refs = arr[lid, :4]
            x_q1, ch, _ = g.build_input(order, np.vstack([refs, arr[lid, 4:5]]))
            x_q2, _, _ = g.build_input(order, np.vstack([refs, arr[lid, 5:6]]))
            x_q1s, _, _ = g.build_input(swap_order, np.vstack([refs, arr[lid, 4:5]]))
            x_q2s, _, _ = g.build_input(swap_order, np.vstack([refs, arr[lid, 5:6]]))

            r_q1, h_q1 = g.run_pass(x_q1, ch)
            r_q2, h_q2 = g.run_pass(x_q2, ch)
            r_q1s, h_q1s = g.run_pass(x_q1s, ch)
            r_q2s, h_q2s = g.run_pass(x_q2s, ch)

            # 1) Self-patch check (FULL heads across ALL 29 positions 175..203!)
            r_self, _ = g.run_pass(x_q1, ch, "both", h_q1, FULL)
            self_err = max_logit_diff(r_q1, r_self)
            assert self_err < 1e-4, f"Self-patch mismatch: {self_err}"

            # 2) Full-donor last-pos check (q1 <- q1_swap and q1 <- q2)
            r_fl_swap, _ = g.run_pass(x_q1, ch, "last", h_q1s, FULL)
            r_fl_q2, _ = g.run_pass(x_q1, ch, "last", h_q2, FULL)
            fl_swap_err = max_logit_diff(r_q1s, r_fl_swap)
            fl_q2_err = max_logit_diff(r_q2, r_fl_q2)
            assert fl_swap_err < 0.015 and fl_q2_err < 0.015, (fl_swap_err, fl_q2_err)

            # 3) Sweep parity check if available
            sw_str = ""
            k_sw = ("arm1", "word_axes", "0.85", lid, "q1")
            if k_sw in prior_sweep:
                sw_err = max_logit_diff(r_q1, prior_sweep[k_sw])
                assert sw_err < 0.01, sw_err
                sw_str = f" sweep_parity={sw_err:.2e}"

            print(f"\nPair {lid} (a={a}:{order[a]}, b={b}:{order[b]}): self_err={self_err:.2e} full_last_swap={fl_swap_err:.2e} full_last_q2={fl_q2_err:.2e}{sw_str}")
            print(f"  base: q1->pred={r_q1['pred']} (c={r_q1['logits'][b]-r_q1['logits'][a]:+.2f}), "
                  f"q2->pred={r_q2['pred']} (c={r_q2['logits'][a]-r_q2['logits'][b]:+.2f}), "
                  f"q1_swap->pred={r_q1s['pred']} (c={r_q1s['logits'][b]-r_q1s['logits'][a]:+.2f})")

            # Print Patch A (q1 <- q2) and Patch B (q1 <- q1_swap) shifts for all 4 groups x 3 sites!
            base_c1 = r_q1["logits"][b] - r_q1["logits"][a]
            for pname, donor_h in (("PatchA(q1<-q2)", h_q2), ("PatchB(q1<-swap)", h_q1s)):
                row_s = []
                for site in sites:
                    g_s = []
                    for grp in GROUPS:
                        rp, _ = g.run_pass(x_q1, ch, site, donor_h, masks[grp])
                        sh = (rp["logits"][b] - rp["logits"][a]) - base_c1
                        g_s.append(f"{grp[:3]}={sh:+.2f}")
                    row_s.append(f"{site}:[{', '.join(g_s)}]")
                print(f"  {pname:17s} " + " | ".join(row_s))

        elapsed = time.monotonic() - t0
        print(f"\nSMOKE PASSED! {g.calls} forward passes in {elapsed:.2f}s ({elapsed/g.calls*1000:.1f} ms/pass)", flush=True)


def run_full(audit, bases, masks, conditions, sites, n_pairs, out_name):
    pairs = audit["pairs_meta"][:n_pairs]
    out_path = OUT / out_name
    done = existing(out_path)
    print(f"Patching run: {len(conditions)} conditions x {len(pairs)} pairs, sites={sites}, groups={GROUPS}, existing={len(done)}", flush=True)

    t0 = time.monotonic()
    with PatchMonitor() as g, out_path.open("a") as out:
        for c_idx, cond_spec in enumerate(conditions, 1):
            arm, fam, a_key = cond_spec.split("/")
            alpha = float(a_key)
            arr = make_stimuli(bases, audit["pairs_meta"], arm, fam, alpha, audit["scale"])
            c_t0 = time.monotonic()
            c_pairs = 0
            for p in pairs:
                lid = p["local_id"]
                key = (arm, fam, a_key, lid)
                if key in done:
                    continue
                order, swap_order = p["order"], p["swapped_order"]
                refs = arr[lid, :4]
                x_q1, ch, _ = g.build_input(order, np.vstack([refs, arr[lid, 4:5]]))
                x_q2, _, _ = g.build_input(order, np.vstack([refs, arr[lid, 5:6]]))
                x_q1s, _, _ = g.build_input(swap_order, np.vstack([refs, arr[lid, 4:5]]))
                x_q2s, _, _ = g.build_input(swap_order, np.vstack([refs, arr[lid, 5:6]]))

                r_q1, h_q1 = g.run_pass(x_q1, ch)
                r_q2, h_q2 = g.run_pass(x_q2, ch)
                r_q1s, h_q1s = g.run_pass(x_q1s, ch)
                r_q2s, h_q2s = g.run_pass(x_q2s, ch)

                checks = {}
                if lid < 4 or lid % 25 == 0:
                    r_self, _ = g.run_pass(x_q1, ch, "both", h_q1, FULL)
                    r_fl_s, _ = g.run_pass(x_q1, ch, "last", h_q1s, FULL)
                    r_fl_q, _ = g.run_pass(x_q1, ch, "last", h_q2, FULL)
                    checks["self_both_max_diff"] = max_logit_diff(r_q1, r_self)
                    checks["full_last_swap_diff"] = max_logit_diff(r_q1s, r_fl_s)
                    checks["full_last_q2_diff"] = max_logit_diff(r_q2, r_fl_q)
                    assert checks["self_both_max_diff"] < 1e-4, checks
                    assert checks["full_last_swap_diff"] < 0.015 and checks["full_last_q2_diff"] < 0.015, checks

                scores = dict(
                    q1_orig=r_q1,
                    q2_orig=r_q2,
                    q1_swap=r_q1s,
                    q2_swap=r_q2s,
                )
                # Patch A (Query-Swap: q1 <- q2 and q2 <- q1) & Patch B (Label-Swap: q1 <- q1_swap and q2 <- q2_swap)
                for site in sites:
                    for grp in GROUPS:
                        m = masks[grp]
                        scores[f"patchA_q1/{site}/{grp}"] = g.run_pass(x_q1, ch, site, h_q2, m)[0]
                        scores[f"patchA_q2/{site}/{grp}"] = g.run_pass(x_q2, ch, site, h_q1, m)[0]
                        scores[f"patchB_q1/{site}/{grp}"] = g.run_pass(x_q1, ch, site, h_q1s, m)[0]
                        scores[f"patchB_q2/{site}/{grp}"] = g.run_pass(x_q2, ch, site, h_q2s, m)[0]

                row = dict(
                    key=list(key),
                    arm=arm,
                    family=fam,
                    alpha=alpha,
                    alpha_key=a_key,
                    local_id=lid,
                    orig_pair_id=p["orig_pair_id"],
                    domain=p["domain"],
                    a=p["a"],
                    b=p["b"],
                    order=order,
                    swapped_order=swap_order,
                    checks=checks,
                    scores=scores,
                )
                write(out, row)
                c_pairs += 1
                if c_pairs == 1 or c_pairs % 20 == 0:
                    print(f"  [{c_idx}/{len(conditions)}] {cond_spec} pair {lid+1}/{len(pairs)} | {g.report()}", flush=True)
            print(f"Finished {cond_spec}: {c_pairs} new pairs in {time.monotonic()-c_t0:.1f}s (total elapsed {time.monotonic()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--sites", nargs="+", default=["query", "last", "both"])
    ap.add_argument("--conditions", nargs="+", default=[
        "arm1/word_axes/0.85",
        "arm2/word_axes/0.85",
        "arm1/vocab_pca_axes/0.85",
        "arm1/vocab_manifold_axes/0.85",
        "arm1/word_axes/0.50",
        "arm1/random_axes/0.85",
    ])
    ap.add_argument("--n-pairs", type=int, default=100)
    ap.add_argument("--out", default="patching_outputs.jsonl")
    args = ap.parse_args()

    audit = json.loads((OUT / "geometry_audit.json").read_text())
    bases_path = OUT / "bases.npz"
    assert hashlib.sha256(bases_path.read_bytes()).hexdigest() == audit["bases_sha256"]
    bases = np.load(bases_path)
    masks = load_head_masks()

    if args.smoke:
        run_smoke(audit, bases, masks, args.sites)
    else:
        run_full(audit, bases, masks, args.conditions, args.sites, args.n_pairs, args.out)


if __name__ == "__main__":
    main()
