"""Serialize disagreements only. The model never receives paths, IDs or labels."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from predict import DETECT

INSTRUCTIONS = """You are in a blinded audio experiment. Only the numeric evidence in this file is allowed. Work through each decision in order. No other tools, code, data, or explanations.

Matching tasks O (giant otter call type), U (unseen species), Z (zebra finch call type). For each row choose ONE of A B C D in that order, separated by |. Each candidate has 3 SongMAE cosine similarities to the query times 1000: whole clip mean, loud portions mean, and symmetric nearest 50 ms matching of loud portions. Larger means more similar within that column. Background, silence and call variability can affect these differently. Decide which recording matches the query best.

Detection tasks G (gibbon sounds) and D (DCASE animal sounds). Each row is ONE independent yes/no decision: is a particular reference sound present in the query? Answer Y for present or N for absent. Other sounds or none may occur. Each row has 3 signed margins times 1000: loud portions mean, nearest 50 ms matching, and the same matching after subtracting each recording's quiet background. Each margin is similarity of this reference to the query MINUS the highest similarity of this reference to the known different sounds (including a background example when supplied). Positive supports Y, negative supports N. Consider magnitudes, conflicting evidence and background noise. Only disputed decisions are shown; no constraints on the balance.

Give one line per block using its ID followed by a space and the answer letters together. Replace every ? in each block header with one answer in order. Blocks have ten decisions except the last of each task, which can be shorter. Return ALL blocks, including the final D block. No other text."""


def main():
    blind = json.loads((ROOT / "blind.json").read_text())
    lines, blocks = [INSTRUCTIONS], {}
    for name, rows in blind.items():
        decisions = []
        for key, row in rows.items():
            if not row["contested"]:
                continue
            if name in DETECT:
                for j, numbers in enumerate(row["shown"]):
                    if 0 < np.count_nonzero(np.array(numbers) > 0) < 3:
                        decisions.append([key, j, " ".join(map(str, numbers))])
            else:
                line = " | ".join(" ".join(map(str, x)) for x in row["shown"])
                decisions.append([key, None, line])
        print(name, len(decisions))
        for start in range(0, len(decisions), 10):
            group = decisions[start:start+10]
            tag = f"{name[0].upper()}{start//10+1:02d}"
            blocks[tag] = [[key, j] for key, j, _ in group]
            lines.append(f"\n{tag} " + "?" * len(group))
            lines.extend(f"{i} {line}" for i, (_, _, line) in enumerate(group, 1))
    lines.append(f"\nEnd. Return exactly {len(blocks)} lines from O01 to {tag}, no explanation.")
    (ROOT / "prompt.txt").write_text("\n".join(lines) + "\n")
    (ROOT / "mapping.json").write_text(json.dumps(blocks, indent=1))
    for filename in ("blind.json", "mapping.json", "prompt.txt", "trials.json"):
        print(sha256((ROOT / filename).read_bytes()).hexdigest(), filename)


if __name__ == "__main__":
    main()
