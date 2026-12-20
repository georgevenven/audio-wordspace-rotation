"""Independent checks of the code strings, order controls and blind prompts."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from format import Clip, DETECT, episodes, distances, timeline
from readout import trace_scores, decide


def subsequence(a, b):
    # Compare with the bit-parallel implementation using textbook DP.
    prev = [0] * (len(b) + 1)
    for x in a:
        current = [0]
        for j, y in enumerate(b):
            value = prev[j] + 1 if x == y else max(current[-1], prev[j+1])
            current.append(value)
        prev = current
    return 2 * prev[-1] / (len(a)+len(b))


def control():
    decisions = {r["id"]: r for r in csv.DictReader((ROOT / "decisions.csv").open())}
    compact = {r["id"]: r for r in map(json.loads, (ROOT / "compact.jsonl").read_text().splitlines())}
    payloads = {r["id"]: r for r in map(json.loads, (ROOT / "payloads.jsonl").read_text().splitlines())}
    assert decisions.keys() == compact.keys() == payloads.keys() and len(decisions) == 1040
    pilot = ROOT / "pilot"
    mapping = json.loads((pilot / "mapping.json").read_text())
    old = (pilot / "scores.txt").read_text().split("\n\n")[1].splitlines()
    new = (pilot / "strings.txt").read_text().split("\n\n")[1].splitlines()
    assert len(mapping) == len(old) == len(new) == len(set(mapping.values())) == 72
    expected = {k for k,r in decisions.items() if r["task"] in ("crow","otter","unseen")
                and r["lcs"] != r["local"]}
    assert set(mapping.values()) == expected
    for tag, a, b in zip(mapping, old, new, strict=True):
        assert tag == a.split()[0] == b.split()[0]
        *refs, query = [s.split()[1] for s in compact[mapping[tag]]["compact"].splitlines()]
        scores = a.split(" ", 1)[1].split(" | ")
        assert b == tag + " " + " | ".join(v+" "+s for v,s in zip(scores,refs)) + " Q " + query
    reversal = {}
    for task, key, clips in episodes():
        r = decisions[key]
        sequence = [s.split()[1] for s in compact[key]["compact"].splitlines()]
        n = DETECT.get(task, 4)
        assert [len(s) for s in sequence] == [len(c.time) for c in clips]
        independent = []
        for i, ref in enumerate(sequence[:n]):
            value = subsequence(ref, sequence[-1])
            if task in DETECT:
                value -= max(subsequence(ref, s) for j,s in enumerate(sequence[:-1]) if i != j)
            independent.append(value)
        assert decide(np.array(independent), task in DETECT) == r["lcs"]
        pairs = distances(task, clips)
        baseline = np.array([(v+signal.mean())/2 for _, v, signal, _ in pairs])
        assert decide(baseline, task in DETECT) == r["local"], key
        if task in DETECT:
            continue
        # Rebuild the trace after actually reversing the frozen reference blocks.
        # No raw waveform is reversed. Position ties are handled by the encoder.
        index = "ABCD".index(r["gold"])
        c = clips[index]
        clips[index] = Clip(c.frames[::-1], c.length-1-c.time[::-1], c.length)
        changed = distances(task, clips)
        after = np.array([(v+signal.mean())/2 for _, v, signal, _ in changed])
        assert np.allclose(after, baseline, atol=1e-6, rtol=0)
        result = timeline(clips[-1], changed, 12)
        fwd = float(r["trace12_order"])
        rev = trace_scores(result)[1][index]
        stats = reversal.setdefault(task, Counter())
        stats["forward" if fwd > rev else "reverse" if fwd < rev else "tie"] += 1
    print("All 1,040 independent LCS and continuous decisions, 72 matched prompts verified.")
    print(reversal)
    (ROOT / "reversal.json").write_text(json.dumps(reversal, indent=2)+"\n")


if __name__ == "__main__":
    control()
