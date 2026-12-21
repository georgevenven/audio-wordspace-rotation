"""Run Glimmer inference for Benchmark 2: Paralinguistic 4-Way Matching
(2A Cross-Word Speaker [AST + HuBERT Base], 2B Cross-Speaker Emotion [HuBERT Base])
using the EXACT matched ordinary chat prompt from question/REPORT.md (knn style, full-vocab A/B/C/D + EOS).
Must be executed under `flock /tmp/beans_bridge_gpu.lock`.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bridge"))
sys.path.insert(0, str(ROOT / "speak"))
from common import H, jread
from experiment import OpenReader, existing, write

HERE = ROOT / "paralinguistic"
TASKS = ("speaker_ast", "speaker_hubert", "emotion_hubert")
ARMS = ("random", "word", "broken")


def main():
    metas = {t: jread(HERE / f"{t}_geometry.json") for t in TASKS}
    with np.load(HERE / "slots.npz") as f:
        slots = {k: f[k] for k in f.files}

    out_path = HERE / "outputs.jsonl"
    done = existing(out_path)

    jobs = []
    for task in TASKS:
        for idx, m in enumerate(metas[task]):
            for arm in ARMS:
                jobs.append((task, idx, m, arm))

    total = len(jobs)
    print(f"Total scheduled Glimmer jobs for paralinguistic: {total} (already done: {len(done)})", flush=True)

    with OpenReader() as g, out_path.open("a") as fout:
        for step, (task, idx, m, arm) in enumerate(jobs, 1):
            key = (task, m["episode_id"], arm)
            v = slots[f"{task}_{arm}"][idx]
            expected_sha = m[f"{arm}_sha"]
            assert H(v.tobytes()) == expected_sha
            if key in done:
                rec = done[key]
                assert rec["slot_sha"] == expected_sha and rec["order"] == m["order"]
                continue
            r = g.run("knn", m["order"], v, True)
            assert r["slot_sha"] == expected_sha
            write(fout, dict(key=list(key), **r))
            if step == 1 or step % 160 == 0 or step == total:
                print(f"[{step}/{total}] {g.report()}", flush=True)

    final = existing(out_path)
    assert len(final) == total, (len(final), total)
    print(f"Completed all {total} paralinguistic Glimmer evaluations.", flush=True)


if __name__ == "__main__":
    main()
