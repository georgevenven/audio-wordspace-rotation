"""Make one table linking every model call to its inputs, response and scores."""
from pathlib import Path
import csv
import json

D = Path(__file__).resolve().parent


def load(name):
    return json.loads((D / name).read_text())


def main():
    manifest = load("manifest.json")
    notes = load("neighbors/manifest.json")
    raw = load("details.json")
    labels = load("neighbors/details.json")
    rows = []
    for line in (D / "neighbors/order.txt").read_text().splitlines():
        i, block, trial, c, arm = line.split()
        graph = arm == "neighbors"
        base = "neighbors/" if graph else ""
        meta = notes[c] if graph else manifest[c]["runs"][arm]
        assert meta["trial"] == trial
        audit = load(f"{base}responses/{trial}.json")
        assert int(i) == audit["number"]
        stats = (labels[c] if graph else raw[c]["predictions"])[arm]["metrics"]
        record = raw[c]["record"]
        rows.append(
            dict(
                number=int(i),
                trial=trial,
                batch=block,
                clip=c,
                recording=record["name"],
                bird=record["bird"],
                arm=arm,
                prompt=base + "inputs/" + trial + ".txt",
                response=base + "responses/" + trial + ".txt",
                model=audit["model"],
                effort=audit["effort"],
                estimated_tokens=meta["tokens"],
                started=audit["started"],
                ended=audit["ended"],
                **{
                    k: stats[k]
                    for k in (
                        "n_ref",
                        "n_units",
                        "ref_types",
                        "n_types",
                        "f1_20",
                        "f1_50",
                        "event_f1",
                        "joint_f1",
                        "ari",
                        "nmi",
                        "voiced_iou",
                    )
                },
            )
        )
    assert len(set(r["trial"] for r in rows)) == len(rows) == 60
    with (D / "trials.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
