"""Pack the charts and time-aligned annotations into one offline HTML file."""
import base64
from pathlib import Path
import json
import sys
import numpy as np

D = Path(__file__).resolve().parent
sys.path[:0] = [str(D), str(D / "neighbors")]
from summarize import load, read_csv
from score import score, canonical
from baselines import neighbors
from scipy.sparse.csgraph import connected_components


def spectrogram(c):
    spec = np.load(D / "cache" / (c + ".npy"))
    # 1000 exact time bins, max-pool neighboring frequencies for display only.
    compact = spec.reshape(64, 2, 1000).max(1)[::-1]
    low, high = np.percentile(compact, [10, 99.7])
    shade = np.rint(15 * np.clip((compact - low) / (high - low), 0, 1)).astype("uint8").ravel()
    return base64.b64encode((shade[::2] << 4) | shade[1::2]).decode("ascii")


def prepare():
    data = load("details.json")
    retimed = load("timing/details.json")
    graph = load("neighbors/details.json")
    sums = load("summary.json")
    fixed = {(r["clip"], r["arm"]): r for r in read_csv("fixed_frames.csv")}
    sensitivity = read_csv("neighbors/sensitivity.csv")
    output = {}
    for c, row in data.items():
        methods = {a: v for a, v in row["predictions"].items() if a != "overlap"}
        methods.update({"retime_" + a: retimed[c][a] for a in ("full", "anchors", "codes")})
        methods.update({a: graph[c][a] for a in ("neighbors", "ward", "threshold")})
        source = next(r for r in sensitivity if r["clip"] == c and r["arm"] == "calibrated")
        feat = np.load(D / "timing" / "acoustic" / (c + ".npz"))
        lab = connected_components(
            neighbors(feat["means"]) >= int(source["cutoff"]), directed=False
        )[1]
        bounds = feat["bounds"].tolist()
        intervals = [(a, b, str(l)) for (a, b), l in zip(bounds, lab, strict=True)]
        sc, extra = score(intervals, row["ref"], np.arange(0, 5001, 5))
        assert abs(sc["joint_f1"] - float(source["joint_f1"])) < 1e-10
        methods["calibrated"] = dict(units=intervals, metrics=sc, **extra)
        human = canonical(row["ref"]).upper()
        tracks = {
            "human": dict(
                units=[[round(a, 2), round(b, 2), t] for (a, b, _), t in zip(row["ref"], human)]
            )
        }
        for a, v in methods.items():
            m = v["metrics"]
            metrics = {k: round(m[k], 7) for k in ("f1_20", "joint_f1", "event_f1", "ari")}
            if (c, a) in fixed:
                metrics["common_ari"] = float(fixed[c, a]["common_ari"])
            tracks[a] = dict(
                units=[[x, y, v["color"][l].upper()] for x, y, l in v["units"]], scores=metrics
            )
        output[c] = dict(
            tracks=tracks,
            pixels=spectrogram(c),
            bird=row["record"]["bird"].replace("_annot", ""),
            types=len(set(human)),
        )
    metrics = ["joint_f1", "f1_20", "event_f1", "ari", "common_ari", "tokens"]
    stats = {
        g: {a: {k: round(float(m[k]), 7) for k in metrics if k in m} for a, m in sums[g].items()}
        for g in ["all", "primary", "initial", "replication", "canary", "bf", "zf"]
    }
    local = {
        s: [
            [round(float(v["grid_f1_20"]), 5), round(float(v["f1_20"]), 5)]
            for v in read_csv("timing/local.csv")
            if v["species"] == s
        ]
        for s in ("canary", "bf", "zf")
    }
    return dict(clips=output, stats=stats, local=local, localStats=sums["local"])


if __name__ == "__main__":
    template = (D / "view.template.html").read_text()
    payload = json.dumps(prepare(), separators=(",", ":"), allow_nan=False)
    (D / "explorer.html").write_text(template.replace("__DATA__", payload))
