"""GPU inference runner for 'Same Nearest Word, Different Nearest Reference'.

MUST be invoked under `flock /tmp/beans_bridge_gpu.lock`.
Runs unconstrained full-vocab A/B/C/D + EOS decoding via OpenReader (style='knn', end=True)
on all 10 conditions x 200 pairs x 2 queries = 4,000 turns, writing resumable outputs.jsonl.
"""
import sys, json, time, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bridge"))
sys.path.insert(0, str(ROOT / "speak"))

from common import H
from experiment import OpenReader, existing, write

CONDITIONS = [
    ("arm1_word",        "arm1_word",        "order",         False),
    ("arm1_random",      "arm1_random",      "order",         False),
    ("arm1_snapped",     "arm1_snapped",     "order",         True),
    ("arm2_a050_word",   "arm2_a050_word",   "order",         False),
    ("arm2_a050_random", "arm2_a050_random", "order",         False),
    ("arm2_a085_word",   "arm2_a085_word",   "order",         False),
    ("arm2_a085_random", "arm2_a085_random", "order",         False),
    ("arm2_snapped",     "arm2_snapped",     "order",         True),
    ("arm3_arm1_swap",   "arm1_word",        "swapped_order", False),
    ("arm3_arm2_swap",   "arm2_a085_word",   "swapped_order", False),
]


def main():
    audit = json.loads((OUT / "geometry_audit.json").read_text())
    pairs = audit["pairs_meta"]
    stim_path = OUT / "stimuli.npz"
    assert hashlib.sha256(stim_path.read_bytes()).hexdigest() == audit["stimuli_sha256"]
    stim = np.load(stim_path)

    out_path = OUT / "outputs.jsonl"
    done = existing(out_path)
    print(f"Loaded stimuli ({len(pairs)} pairs, {len(CONDITIONS)} conditions = {len(pairs)*len(CONDITIONS)*2} turns). Already completed: {len(done)}")

    total_turns = len(pairs) * len(CONDITIONS) * 2
    t_start = time.monotonic()
    gpu_runs = 0
    reused_snapped = 0

    with OpenReader() as g, out_path.open("a") as out:
        for cond_name, stim_key, order_field, is_snapped in CONDITIONS:
            arr = stim[stim_key]  # (200, 6, 6656) float32
            assert arr.shape == (len(pairs), 6, 6656) and arr.dtype == np.float32
            sha_cache = {}
            cond_t0 = time.monotonic()
            cond_gpu = 0
            for p in pairs:
                pid = p["pair_id"]
                binding = p[order_field]
                refs = arr[pid, :4]  # (4, 6656)
                for qslot, qidx in (("q1", 4), ("q2", 5)):
                    key = (cond_name, pid, qslot)
                    if key in done:
                        rec = done.pop(key)
                        if is_snapped:
                            sha_cache[rec["vector_sha"]] = {
                                k: v for k, v in rec.items()
                                if k not in ("key", "condition", "pair_id", "query_slot", "reused_exact_vector_sha")
                            }
                        continue

                    v5 = np.vstack([refs, arr[pid, qidx:qidx+1]])  # (5, 6656) float32
                    base, pos, keys, _ = g.blank_input("knn", binding)
                    x_full = base.copy()
                    x_full[pos] = v5
                    vsha = H(x_full.tobytes())

                    # For snapped controls, explicitly verify determinism on first 10 pairs, then cache exact bitwise-identical inputs
                    if is_snapped and pid >= 10 and vsha in sha_cache:
                        res = dict(sha_cache[vsha])
                        reused = True
                        reused_snapped += 1
                    else:
                        res = g.run("knn", binding, v5, True)
                        assert res["vector_sha"] == vsha
                        if is_snapped and vsha in sha_cache:
                            prev = sha_cache[vsha]
                            assert res["prediction"] == prev["prediction"]
                            assert res.get("stopped") == prev.get("stopped")
                            np.testing.assert_allclose(res["logits"], prev["logits"], rtol=0, atol=0.005)
                        if is_snapped:
                            sha_cache[vsha] = dict(res)
                        reused = False
                        gpu_runs += 1
                        cond_gpu += 1

                    row = dict(
                        key=list(key),
                        condition=cond_name,
                        pair_id=pid,
                        query_slot=qslot,
                        reused_exact_vector_sha=reused,
                        **res,
                    )
                    write(out, row)
                    if gpu_runs > 0 and not reused and gpu_runs % 200 == 0:
                        elapsed = time.monotonic() - t_start
                        print(f"[GPU {gpu_runs}] cond={cond_name} pid={pid} {g.report()} reused_snapped={reused_snapped}", flush=True)
            print(f"Finished {cond_name:18s}: gpu_turns={cond_gpu:3d}, cond_elapsed={time.monotonic()-cond_t0:.1f}s, total_elapsed={time.monotonic()-t_start:.1f}s", flush=True)

    assert not done, f"Unexpected extra keys in outputs.jsonl: {len(done)}"
    final_rows = existing(out_path)
    assert len(final_rows) == total_turns, (len(final_rows), total_turns)
    print(f"\nCOMPLETE! {len(final_rows)}/{total_turns} turns recorded (gpu_turns={gpu_runs}, reused_snapped={reused_snapped}) in {time.monotonic()-t_start:.1f}s")


if __name__ == "__main__":
    main()
