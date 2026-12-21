"""Run Glimmer inference for Benchmark 1: Spoken Digits (1A Recognition, 1B Addition, 1C Comparison).
Must be executed under `flock /tmp/beans_bridge_gpu.lock`.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bridge"))
sys.path.insert(0, str(ROOT / "spoken_digits"))
from align_and_audit import CMPS, DIGITS, SUMS, prompt_spec
from common import H, jread
from vectors import Vectors

HERE = ROOT / "spoken_digits"


def load_existing(path):
    seen = {}
    if path.exists():
        with path.open() as f:
            for line in f:
                r = json.loads(line)
                k = tuple(r["key"])
                assert k not in seen
                seen[k] = r
    return seen


def eval_call(g, base, loc, opt_tokens, slots, check_end=False):
    x = base.copy()
    x[loc] = slots
    z = g.forward(x).astype(np.float64)
    opt_logits = z[opt_tokens]
    norm = float(logsumexp(z))
    top = int(z.argmax())
    unconstrained = opt_tokens.index(top) if top in opt_tokens else -1
    forced = int(opt_logits.argmax())
    mass = float(np.exp(logsumexp(opt_logits) - norm))
    row = dict(
        slot_shas=[H(s.tobytes()) for s in slots],
        vector_sha=H(x.tobytes()),
        top=top,
        piece=g.piece(top).decode(errors="replace"),
        unconstrained=unconstrained,
        forced=forced,
        logits=opt_logits.tolist(),
        lognorm=norm,
        mass=mass,
    )
    if check_end and unconstrained >= 0:
        nxt = int(g.forward(np.vstack([x, g.row(top)])).argmax())
        row["next_token"] = nxt
        row["next_piece"] = g.piece(nxt).decode(errors="replace")
        row["stopped"] = bool(g.lib.is_end(nxt))
    return row


def schedule(slots_npz, single_plan, pair_plan):
    keys = [str(k) for k in slots_npz["keys"]]
    idx = {k: i for i, k in enumerate(keys)}
    lex = slots_npz["lexicon"]
    centroid = slots_npz["centroid"]

    # 1A: literal digits (10) + centroid (1) + 500 human clips x 3 arms
    for d in range(10):
        yield ("single", "literal", str(d)), "single", lex[d : d + 1], True
    yield ("single", "centroid", "c"), "single", centroid[None, :], False
    for item in single_plan:
        i = idx[item["key"]]
        for arm in ("mapped", "scrambled", "shifted"):
            yield ("single", arm, item["trial_id"]), "single", slots_npz[arm][i : i + 1], (arm == "mapped")

    # 1B & 1C: all 100 literal pairs + 400 human pairs x 3 arms (mapped, scrambled_b, shifted)
    # Note: 1B and 1C use BYTE-IDENTICAL slot vectors for every pair and arm!
    for task in ("add", "compare"):
        for a in range(10):
            for b in range(10):
                yield (task, "literal", f"{a}_{b}"), task, np.stack([lex[a], lex[b]]), False
        for pair in pair_plan:
            ia = idx[pair["a_key"]]
            ib = idx[pair["b_key"]]
            a_map = slots_npz["mapped"][ia]
            b_map = slots_npz["mapped"][ib]
            b_scr = slots_npz["scrambled"][ib]
            a_shf = slots_npz["shifted"][ia]
            b_shf = slots_npz["shifted"][ib]
            arms = [
                ("mapped", np.stack([a_map, b_map]), True),
                ("scrambled_b", np.stack([a_map, b_scr]), False),
                ("shifted", np.stack([a_shf, b_shf]), False),
            ]
            for arm, vecs, chk in arms:
                yield (task, arm, pair["pair_id"]), task, vecs, chk


def main():
    single_plan = jread(HERE / "single_plan.json")
    pair_plan = jread(HERE / "pair_plan.json")
    with np.load(HERE / "slots.npz") as f:
        slots_npz = {k: f[k] for k in f.files}

    out_path = HERE / "outputs.jsonl"
    done = load_existing(out_path)
    jobs = list(schedule(slots_npz, single_plan, pair_plan))
    total = len(jobs)
    print(f"Total scheduled Glimmer jobs for spoken_digits: {total} (already done: {len(done)})", flush=True)

    with Vectors() as g, out_path.open("a", buffering=1) as fout:
        # Verify exact lexicon match with live GGUF embedding table
        live_lex = g.embed([g.token(" " + w) for w in DIGITS])
        assert np.array_equal(live_lex, slots_npz["lexicon"])

        templates = {}
        for task in ("single", "add", "compare"):
            raw, options, n_slots = prompt_spec(task)
            ids = g.toks(raw)
            loc = np.flatnonzero(ids == g.token(" @"))
            assert len(loc) == n_slots
            opt_tokens = [g.token(o) for o in options]
            templates[task] = (g.embed(ids), loc, opt_tokens, H(raw))

        for step, (key, task, vecs, chk_end) in enumerate(jobs, 1):
            if key in done:
                assert done[key]["slot_shas"] == [H(s.tobytes()) for s in vecs]
                continue
            base, loc, opt_tokens, p_sha = templates[task]
            res = eval_call(g, base, loc, opt_tokens, vecs, check_end=chk_end)
            rec = dict(key=list(key), task=task, prompt_sha=p_sha, **res)
            print(json.dumps(rec, allow_nan=False, separators=(",", ":")), file=fout)
            if step == 1 or step % 200 == 0 or step == total:
                print(f"[{step}/{total}] {g.report()}", flush=True)

    final = load_existing(out_path)
    assert len(final) == total, (len(final), total)
    print(f"Completed all {total} spoken_digits Glimmer evaluations.", flush=True)


if __name__ == "__main__":
    main()
