"""Generate three matched prompts for the 72 disagreements, without the key."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from evaluate import ENC, CROW, TIER
from readout import alphabet_scores
from control import compact

COMMON = """Blind recording comparison. C = crow call type, O = giant otter call type, U = unseen species. In each independent row choose the single reference A, B, C or D matching the query. The four references are always in A | B | C | D order. Each pair of numbers is scaled by 1000. The first measures continuous acoustic similarity, averaging best matches between loud 50 ms blocks in both directions. The second measures similarity of discrete acoustic sequences using twice the longest common subsequence length divided by the combined lengths. Larger is better within each measure. These rules picked different answers before display rounding, with ties broken in A to D order. You may choose any of the four options."""
DETAILS = """Each reference also has its sound sequence. Q is the query sequence. Each character is one loud 50 ms block. Quiet gaps are omitted. Symbols 0 through 9 and a through f are arbitrary sound identities shared inside one row only. Identical characters indicate similar local acoustic features. They have no numerical order. Consider distinctive shared patterns, repetitions and duration. A repeated common sound may be less informative than a rarer ordered match."""
OUTPUT = """Return only one line per row with the exact row ID, one space and one uppercase answer letter. No tools or explanations."""


def main():
    local = {key: np.array(row["similarity"])[:, 2]
             for name, rows in json.loads((TIER / "blind.json").read_text()).items()
             if name in ("otter", "unseen") for key, row in rows.items()}
    with np.load(CROW / "blind.npz") as z:
        local.update(dict(zip(z["ids"], z["scores"][:, :, 2])))
    payloads = {r["id"]: r for r in map(json.loads, (ROOT / "payloads.jsonl").read_text().splitlines())}
    sequence_intro = COMMON.split(" Each pair of numbers")[0]
    out = {"scores": [COMMON, OUTPUT, ""], "strings": [COMMON, DETAILS, OUTPUT, ""],
           "sequences": [sequence_intro, DETAILS.replace("also has", "has"), OUTPUT, ""]}
    mapping = {}
    for task in ("crow", "otter", "unseen"):
        index = 0
        for key in sorted(k for k in local if payloads[k]["task"] == task):
            text = compact(payloads[key]["alphabet"], False)
            lcs = alphabet_scores(text, False)["lcs"]
            if lcs.argmax() == local[key].argmax():
                continue
            index += 1
            tag = f"{task[0].upper()}{index:02d}"
            mapping[tag] = key
            *refs, q = [s.split()[1] for s in text.splitlines()]
            values = [f"{round(a*1000)} {round(b*1000)}" for a,b in zip(local[key], lcs)]
            out["scores"].append(tag + " " + " | ".join(values))
            with_codes = [v + " " + s for v, s in zip(values, refs)]
            out["strings"].append(tag + " " + " | ".join(with_codes) + " Q " + q)
            out["sequences"].append(tag + " " + " | ".join(refs) + " Q " + q)
        print(task, index)
    dest = ROOT / "pilot"
    dest.mkdir(exist_ok=True)
    assert len(mapping) == 72
    (dest / "mapping.json").write_text(json.dumps(mapping, indent=2) + "\n")
    for name, lines in out.items():
        text = "\n".join(lines) + "\n"
        (dest / f"{name}.txt").write_text(text)
        print(name, len(ENC.encode_ordinary(text)), "o200k_base tokens")


if __name__ == "__main__":
    main()
