"""GPU sweep runner for Experiment 1 (Top-K Ladder) & Experiment 2 (Full alpha phase-transition).

MUST be invoked under `flock /tmp/beans_bridge_gpu.lock`.
Runs unconstrained full-vocabulary (202,048-token) inference via OpenReader (style='knn')
across all (arm, family, alpha) conditions, writing resumable `sweep_outputs.jsonl`.
Supports optional `--arms`, `--families`, `--alphas`, `--end` flags for staged runs.
"""
import argparse, sys, json, time, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bridge"))
sys.path.insert(0, str(ROOT / "speak"))

from common import H
from experiment import OpenReader, existing, write


def unit64(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def make_stimuli(bases, pairs, arm, fam, alpha, scale):
    X3 = bases["X3"]
    w_lake = bases["w_lake"]
    e_wood = bases["e_wood"]
    e_moon = bases["e_moon"]
    Q = bases[f"Q_{arm}_{fam}"]
    V64 = w_lake[None, None, :] + float(alpha) * np.einsum("nid,dj->nij", X3, Q)
    V64 = unit64(V64) * float(scale)
    if arm == "arm1":
        for i, p in enumerate(pairs):
            a, b = p["a"], p["b"]
            others = [j for j in range(4) if j not in (a, b)]
            V64[i, others[0]] = float(scale) * e_wood
            V64[i, others[1]] = float(scale) * e_moon
    return V64.astype(np.float32)


def default_schedule(audit):
    """Build ordered list of (arm, family, alpha) conditions."""
    sweep9 = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    word_alphas = [0.05, 0.10, 0.16, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90]
    main_alphas = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90]
    bundle_alphas = [0.10, 0.30, 0.50, 0.70, 0.80, 0.85, 0.90]

    sched = []
    for arm in ("arm1", "arm2"):
        for a in word_alphas:
            sched.append((arm, "word_axes", a))
        for a in main_alphas:
            sched.append((arm, "vocab_pca_axes", a))
        for a in main_alphas:
            sched.append((arm, "vocab_manifold_axes", a))
        for a in bundle_alphas:
            sched.append((arm, "word_bundle_axes", a))
        for a in main_alphas:
            sched.append((arm, "random_axes", a))
    return sched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--alphas", nargs="*", type=float, default=None)
    ap.add_argument("--n-pairs", type=int, default=None)
    ap.add_argument("--end", action="store_true", help="Also run EOS check second pass (default False for speed)")
    ap.add_argument("--out", default="sweep_outputs.jsonl")
    args = ap.parse_args()

    audit = json.loads((OUT / "geometry_audit.json").read_text())
    bases_path = OUT / "bases.npz"
    assert hashlib.sha256(bases_path.read_bytes()).hexdigest() == audit["bases_sha256"]
    bases = np.load(bases_path)
    pairs = audit["pairs_meta"]
    if args.n_pairs is not None:
        pairs = pairs[: args.n_pairs]

    sched = default_schedule(audit)
    if args.arms:
        sched = [x for x in sched if x[0] in args.arms]
    if args.families:
        sched = [x for x in sched if x[1] in args.families]
    if args.alphas:
        allowed = {round(a, 2) for a in args.alphas}
        sched = [x for x in sched if round(x[2], 2) in allowed]

    out_path = OUT / args.out
    done = existing(out_path)
    total_target = len(sched) * len(pairs) * 2
    print(f"Schedule: {len(sched)} conditions x {len(pairs)} pairs x 2 = {total_target} turns (existing in file: {len(done)})", flush=True)

    t0 = time.monotonic()
    gpu_runs = 0
    skipped = 0
    with OpenReader() as g, out_path.open("a") as out:
        for c_idx, (arm, fam, alpha) in enumerate(sched, 1):
            a_key = f"{alpha:.2f}"
            arr = make_stimuli(bases, audit["pairs_meta"], arm, fam, alpha, audit["scale"])
            c_t0 = time.monotonic()
            c_gpu = 0
            for p in pairs:
                lid = p["local_id"]
                binding = p["order"]
                refs = arr[lid, :4]
                for qslot, qidx in (("q1", 4), ("q2", 5)):
                    key = (arm, fam, a_key, lid, qslot)
                    if key in done:
                        skipped += 1
                        continue
                    v5 = np.vstack([refs, arr[lid, qidx : qidx + 1]])
                    res = g.run("knn", binding, v5, args.end)
                    row = dict(
                        key=list(key),
                        arm=arm,
                        family=fam,
                        alpha=float(alpha),
                        alpha_key=a_key,
                        local_id=lid,
                        orig_pair_id=p["orig_pair_id"],
                        query_slot=qslot,
                        **res,
                    )
                    write(out, row)
                    gpu_runs += 1
                    c_gpu += 1
            if c_gpu > 0:
                elapsed = time.monotonic() - t0
                rate = gpu_runs / max(elapsed, 1e-6)
                rem = (total_target - skipped - gpu_runs) / max(rate, 1e-6)
                print(
                    f"[{c_idx:2d}/{len(sched)}] {arm} {fam:20s} a={a_key}: "
                    f"{c_gpu} turns in {time.monotonic()-c_t0:.1f}s | total={gpu_runs} ({rate:.2f} t/s, ETA={rem/60:.1f}m)",
                    flush=True,
                )

    print(f"\nDONE! gpu_runs={gpu_runs}, skipped={skipped}, elapsed={time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
