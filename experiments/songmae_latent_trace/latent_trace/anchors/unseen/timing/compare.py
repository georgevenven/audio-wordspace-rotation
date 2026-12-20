"""Apply a frozen energy-based boundary rule and compare with independent local clustering."""
import json
from pathlib import Path
import sys
import numpy as np

D = Path(__file__).resolve().parent
sys.path[:0] = [str(D), str(D.parent)]
from note_events import detect, transfer, ward
from score import ARMS, score, verify, write_csv


def main():
    verify(D)
    verify()
    records = json.loads((D.parent / "details.json").read_text())
    out = {}
    rows = []
    for c, v in records.items():
        with np.load(D / "acoustic" / (c + ".npz")) as z:
            events = detect(np.load(D.parent / "cache" / (c + ".npy")))
            assert np.array_equal(z["bounds"], events)
            local = ward(z["means"])
        runs = {key: transfer(events, v["predictions"][key]["units"]) for key in ARMS}
        runs["ward"] = [(a, b, str(t)) for (a, b), t in zip(events, local, strict=True)]
        out[c] = {}
        for arm, units in runs.items():
            sc, meta = score(units, v["ref"], np.arange(0, 5001, 5))
            row = dict(
                clip=c,
                species=v["species"],
                bird=v["record"]["bird"],
                arm=arm,
                events=len(events),
                **sc,
            )
            rows.append(row)
            out[c][arm] = dict(units=units, metrics=row, **meta)
        print(c, " ".join(f"{k} {p['metrics']['joint_f1']:.3f}" for k, p in out[c].items()))
    write_csv(D / "metrics.csv", rows)
    (D / "details.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for key in [*ARMS, "ward"]:
        print(
            key,
            {
                m: round(float(np.mean([row[m] for row in rows if row["arm"] == key])), 3)
                for m in ("f1_20", "joint_f1", "ari", "event_f1")
            },
        )


if __name__ == "__main__":
    main()
