"""Clip-level summaries and fixed-frame sensitivity checks. No model calls."""
from pathlib import Path
from itertools import product
import json
import csv
import numpy as np
from sklearn.metrics import adjusted_rand_score

D = Path(__file__).resolve().parent
ARMS = ("codes", "full", "anchors", "shuffle")


def load(path):
    return json.loads((D / path).read_text())


def read_csv(path):
    with (D / path).open() as f:
        return list(csv.DictReader(f))


def frames(units):
    grid = np.arange(1000) * 5 + 2.5
    result = np.full(1000, "-", dtype="<U12")
    for a, b, t in units:
        result[(grid >= a) & (grid < b)] = str(t)
    return result


def summarize(items):
    out = {}
    for name in [
        "joint_f1",
        "f1_20",
        "f1_50",
        "event_f1",
        "ari",
        "nmi",
        "voiced_iou",
        "common_ari",
        "human_ari",
        "tokens",
        "grid_f1_20",
        "common_fraction",
    ]:
        vals = [float(r[name]) for r in items if r.get(name) is not None]
        if vals:
            out[name] = float(np.mean(vals))
    out.update(
        n=len(items),
        hits=sum(r["joint_hits"] for r in items),
        predicted=sum(r["n_units"] for r in items),
        reference=sum(r["n_ref"] for r in items),
        exact=sum(int(r["exact_sequence"]) for r in items),
    )
    out["micro_joint"] = 2 * out["hits"] / (out["predicted"] + out["reference"])
    return out


def contrast(a, b, metric, birds):
    delta = np.array([a[c][metric] - b[c][metric] for c in birds])
    ids = np.array(list(birds.values()))
    # A block is an individual. Flip the two llb3 recordings together.
    by_bird = np.array([delta[ids == bird].sum() for bird in sorted(set(ids))])
    patterns = np.asarray(list(product((-1, 1), repeat=len(by_bird))))
    swaps = patterns @ by_bird / len(ids)
    loo = [float(delta[ids != bird].mean()) for bird in set(ids)]
    return dict(
        mean=float(delta.mean()),
        wins=int((delta > 1e-9).sum()),
        ties=int((abs(delta) <= 1e-9).sum()),
        losses=int((delta < -1e-9).sum()),
        leave_one_bird_out=[min(loo), max(loo)],
        two_sided_swap_fraction=float(np.mean(abs(swaps) >= abs(delta.mean()) - 1e-12)),
    )


def main():
    src = load("details.json")
    timing = load("timing/details.json")
    graph = load("neighbors/details.json")
    birds = {c: d["record"]["bird"] for c, d in src.items()}
    cols = {}
    fixed = []
    for c, v in src.items():
        human = frames(v["ref"])
        voiced = human != "-"
        tracks = {a: frames(v["predictions"][a]["units"]) for a in ARMS}
        common = voiced & np.all(np.stack(list(tracks.values())) != "-", axis=0)
        for a, y in tracks.items():
            met = v["predictions"][a]["metrics"]
            assert (
                abs(
                    met["ari"]
                    - adjusted_rand_score(human[voiced & (y != "-")], y[voiced & (y != "-")])
                )
                < 1e-10
            )
            check = dict(
                common_ari=float(adjusted_rand_score(human[common], y[common])),
                human_ari=float(adjusted_rand_score(human[voiced], y[voiced])),
                common_fraction=float(common.sum() / voiced.sum()),
            )
            fixed.append(
                dict(
                    clip=c,
                    arm=a,
                    common_frames=int(common.sum()),
                    human_frames=int(voiced.sum()),
                    **check
                )
            )
            cols.setdefault(a, {})[c] = {**met, **check}
            cols.setdefault("retime_" + a, {})[c] = timing[c][a]["metrics"]
        for a, rec in graph[c].items():
            cols.setdefault(a, {})[c] = rec["metrics"]
    for row in read_csv("neighbors/sensitivity.csv"):
        cols.setdefault(row["arm"], {})[row["clip"]] = {
            k: (float(v) if k not in ("clip", "arm", "exact_sequence", "cutoff") else v == "True")
            for k, v in row.items()
        }
    with (D / "fixed_frames.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fixed[0])
        w.writeheader()
        w.writerows(fixed)
    groups = dict(
        all=list(src),
        primary=["C1", "C2"],
        initial=[c for c in src if c[1] in "12"],
        replication=[c for c in src if c[1] in "34"],
        **{
            key: [c for c, d in src.items() if d["species"] == key]
            for key in ("canary", "bf", "zf")
        }
    )
    output = {
        g: {a: summarize([metrics[c] for c in clips]) for a, metrics in cols.items()}
        for g, clips in groups.items()
    }
    pairs = [
        ("full", "codes"),
        ("full", "shuffle"),
        ("full", "anchors"),
        ("anchors", "codes"),
        ("retime_full", "full"),
        ("retime_anchors", "retime_full"),
        ("retime_full", "ward"),
        ("neighbors", "ward"),
        ("neighbors", "threshold"),
        ("neighbors", "calibrated"),
        ("neighbors", "retime_full"),
    ]
    output["paired"] = {
        a
        + "-"
        + b: {
            m: contrast(cols[a], cols[b], m, birds)
            for m in ["joint_f1", "ari", "f1_20", "common_ari", "human_ari"]
            if m in cols[a]["C1"] and m in cols[b]["C1"]
        }
        for a, b in pairs
    }
    local = read_csv("timing/local.csv")
    output["local"] = {}
    for k in ("all", "canary", "bf", "zf"):
        sub = [r for r in local if k == "all" or r["species"] == k]
        output["local"][k] = dict(
            n=len(sub),
            birds=len(set(r["bird"] for r in sub)),
            human=sum(int(r["reference"]) for r in sub),
            wins=sum(float(r["f1_20"]) > float(r["grid_f1_20"]) + 1e-9 for r in sub),
            below_half=sum(float(r["f1_20"]) < 0.5 for r in sub),
            **{
                m: float(np.mean([float(r[m]) for r in sub]))
                for m in (
                    "grid_recall20",
                    "grid_f1_20",
                    "f1_20",
                    "f1_50",
                    "event_f1",
                    "ward_joint_f1",
                )
            }
        )
    output["eligible_overlap"] = [c for c, d in src.items() if "overlap" in d["predictions"]]
    (D / "summary.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    for key, row in output["all"].items():
        print(
            key,
            *[
                round(row[v], 4)
                for v in ("joint_f1", "f1_20", "ari", "nmi", "event_f1", "micro_joint")
            ]
        )
    for p in output["paired"]:
        print(p, output["paired"][p]["joint_f1"])
    print(output["paired"]["full-shuffle"]["common_ari"])


if __name__ == "__main__":
    main()
