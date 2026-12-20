"""Compare the third, sequences-only response with the locked paired pilot."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score import ROOT, PILOT, TASKS, METHODS, read_arm, verify, compare


def main():
    verify()
    for name, folder in [("sequence_inputs", ROOT), ("sequence_response", HERE)]:
        for line in (HERE / f"{name}.sha256").read_text().splitlines():
            digest, path = line.split()
            assert sha256((folder / path).read_bytes()).hexdigest() == digest
    mapping = json.loads((PILOT / "mapping.json").read_text())
    choices = read_arm("sequences", mapping)
    original, stripped = [(PILOT / f"{name}.txt").read_text().split("\n\n")[1].splitlines()
                          for name in ("strings", "sequences")]
    rows = list(csv.DictReader((HERE / "predictions.csv").open()))
    assert len(rows) == len(mapping) == 72
    for r, a, b in zip(rows, original, stripped, strict=True):
        tag = r["tag"]
        assert r["id"] == mapping[tag]
        refs, query = a.split(" Q ")
        codes = [x.split()[-1] for x in refs.split(" | ")]
        assert len(codes) == 4 and a.startswith(tag + " ")
        assert b == tag + " " + " | ".join(codes) + " Q " + query
        r["sequences"] = choices[tag]
    columns = ["tag", "id", "task", "gold", *METHODS, "sequences"]
    with (HERE / "all_arms.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    prior = json.loads((HERE / "results.json").read_text())
    data = list(csv.DictReader((ROOT / "decisions.csv").open()))
    all_tasks = {}
    for name in [*TASKS.values(), "total"]:
        tasks = set(TASKS.values()) if name == "total" else {name}
        sample = [r for r in rows if r["task"] in tasks]
        shared = [r for r in data if r["task"] in tasks and r["local"] == r["lcs"]]
        fixed = sum(r["local"] == r["gold"] for r in shared)
        assert fixed == prior[name]["shared_correct"]
        hits = {m: sum(r[m] == r["gold"] for r in sample) for m in (*METHODS, "sequences")}
        assert all(hits[m] == prior[name]["hits"][m] for m in METHODS)
        full = {m: v + fixed for m, v in hits.items()}
        pairs = {m: compare(sample, "sequences", m) for m in METHODS}
        all_tasks[name] = dict(n=len(sample), hits=hits, full_n=len(sample)+len(shared),
                               full_hits=full, sequences_vs=pairs)
        print(name, len(sample), hits["sequences"], full["sequences"])
    (HERE / "all_arms.json").write_text(json.dumps(all_tasks, indent=2) + "\n")


if __name__ == "__main__":
    main()
