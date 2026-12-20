"""Compare each locked raw transcript with human units on the identical five seconds."""
from hashlib import sha256
from pathlib import Path
import csv
import json
import sys
import string

import numpy as np
from scipy.optimize import linear_sum_assignment
from songmae_lab import presets
from songmae_lab.annotations import find_recording, gt_units, load_annotations
from songmae_lab.score import score_units
from songmae_lab.spectra import load_spec

HERE = Path(__file__).resolve().parent
ARMS = ("codes", "full", "anchors", "shuffle")


def verify(folder=HERE):
    for line in (folder / "frozen.sha256").read_text().splitlines():
        h, rel = line.split(maxsplit=1)
        assert sha256((folder / rel).read_bytes()).hexdigest() == h, rel


def read_trial(meta, folder=HERE):
    trial = meta["trial"]
    response = (folder / "responses" / f"{trial}.txt").read_bytes()
    audit = json.loads((folder / "responses" / f"{trial}.json").read_text())
    assert audit["inputs_sha256"] == meta["sha256"]
    assert audit["responses_sha256"] == sha256(response).hexdigest()
    assert audit["model"] == "gpt-6.3-astra" and audit["effort"] == "low"
    assert audit["passed_prompt_check"] and audit["command_count"] == 1 and audit["final_matched"]
    return response.decode()


def validate(units):
    assert all(0 <= a < b <= 5000 and str(t).strip() for a, b, t in units), units
    assert all(a[1] <= b[0] + 1e-6 for a, b in zip(units, units[1:])), units


def parse(raw):
    units = [
        (int(a), int(b), t)
        for a, b, t in (line.split() for line in raw.splitlines() if line.strip())
    ]
    validate(units)
    return units


def canonical(units):
    letters = {}
    return "".join(letters.setdefault(t, string.ascii_letters[len(letters)]) for _, _, t in units)


def overlap(full, anchors):
    if canonical(full) != canonical(anchors):
        return None
    joined = [(max(a, c), min(b, d), t) for (a, b, t), (c, d, _) in zip(full, anchors, strict=True)]
    return joined if all(a < b for a, b, _ in joined) else None


def endpoints(units):
    return np.asarray([(a, b) for a, b, _ in units], dtype=float).reshape((-1, 2))


def f1(true_positive, n_pred, n_ref):
    return float(2 * true_positive / (n_pred + n_ref)) if n_pred + n_ref else 1.0


def pair(mask, tiebreak):
    # Any extra valid match is worth more than all tie-breaks combined.
    val = np.where(mask, 1.0 + tiebreak / (1 + min(mask.shape)), 0)
    i, j = linear_sum_assignment(val, maximize=True)
    return [(int(x), int(y)) for x, y in zip(i, j) if mask[x, y]]


def oracle(ref, edges, tol):
    # dp[k] is the earliest possible end after matching k reference events.
    # Endpoints may touch. The predicted events must have positive length.
    dp = [0]
    for a, b, _ in ref:
        left = edges[np.abs(edges - a) <= tol]
        right = edges[np.abs(edges - b) <= tol]
        prev = dp.copy()
        for k, end in enumerate(prev):
            start = next((s for s in left if s >= end), None)
            if start is None:
                continue
            last = next((z for z in right if z > start), None)
            if last is not None:
                if len(dp) == k + 1:
                    dp.append(last)
                else:
                    dp[k + 1] = min(dp[k + 1], last)
    return len(dp) - 1


def score(pred, ref, edges):
    validate(pred)
    x, y = endpoints(pred), endpoints(ref)
    n, m = len(x), len(y)
    common = np.maximum(0, np.minimum(x[:, 1, None], y[:, 1]) - np.maximum(x[:, 0, None], y[:, 0]))
    iou = common / (x[:, 1, None] - x[:, 0, None] + y[:, 1] - y[:, 0] - common)
    temporal = pair(iou > 0.5, iou)
    delta = abs(x[:, None, :] - y[None, :, :]).max(axis=2)
    pu = [dict(start_s=a / 1000, end_s=b / 1000, label=t) for a, b, t in pred]
    scores = score_units(pu, [(a / 1000, b / 1000, t) for a, b, t in ref])
    scores.update(
        n_ref=m,
        n_types=len({u[2] for u in pred}),
        ref_types=len({u[2] for u in ref}),
        exact_sequence=canonical(pred) == canonical(ref),
        offgrid=int((~np.isin(x, edges)).sum()),
        iou_hits=len(temporal),
        event_f1=f1(len(temporal), n, m),
    )
    for tol in [20, 50]:
        hits = len(pair(delta <= tol, iou))
        maximum = oracle(ref, edges, tol)
        scores.update(
            {
                f"hits{tol}": hits,
                f"f1_{tol}": f1(hits, n, m),
                f"max_hits{tol}": maximum,
                f"grid_f1_{tol}": f1(maximum, maximum, m),
            }
        )
        if scores["offgrid"] == 0:
            assert hits <= maximum
    # Each type can map to at most one reference type within one recording.
    ptypes = list(dict.fromkeys(t for _, _, t in pred))
    rtypes = list(dict.fromkeys(t for _, _, t in ref))
    table = np.zeros((len(ptypes), len(rtypes)), dtype=int)
    for i, j in temporal:
        table[ptypes.index(pred[i][2]), rtypes.index(ref[j][2])] += 1
    pi, ri = linear_sum_assignment(table, maximize=True)
    joint = int(table[pi, ri].sum())
    scores.update(joint_hits=joint, joint_f1=f1(joint, n, m))
    # For figures only, choose colors using total temporal overlap, including
    # short notes. A color match alone does not imply a counted event match.
    masses = np.zeros_like(table, dtype=float)
    for i, j in zip(*np.where(common > 0)):
        masses[ptypes.index(pred[i][2]), rtypes.index(ref[j][2])] += common[i, j]
    pi, ri = linear_sum_assignment(masses, maximize=True)
    color = {ptypes[i]: string.ascii_letters[j] for i, j in zip(pi, ri) if masses[i, j] > 0}
    for t in ptypes:
        if t not in color:
            color[t] = string.ascii_letters[
                max(
                    len(rtypes), len(set(color.values()) | set(string.ascii_letters[: len(rtypes)]))
                )
            ]
    notes = dict(temporal=temporal, color=color)
    return scores, notes


def load_reference(key, record, ann):
    cfg = presets.SPECIES[key]
    fp = presets.DEFAULT_SPEC_ROOT / cfg.spec_dir / (record["name"] + ".npy")
    spec = load_spec(fp)[:, :1000]
    assert np.array_equal(spec, np.load(HERE / "cache" / (record["id"] + ".npy")))
    r = find_recording(ann, record["name"])
    assert r["recording"]["bird_id"] == record["bird"]
    truth = sorted((1000 * a, 1000 * b, t) for a, b, t in gt_units(r, 5, start_frame=0))
    assert truth
    validate(truth)
    return truth


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    verify()
    selection = json.loads((HERE / "selection.json").read_text())
    manifest = json.loads((HERE / "manifest.json").read_text())
    rows = []
    details = {}
    for key, group in selection.items():
        ann = None
        for r in group["held_out"]:
            clip = r["id"]
            trials = manifest[clip]["runs"]
            exists = [(HERE / "responses" / (trials[a]["trial"] + ".json")).is_file() for a in ARMS]
            if not any(exists):
                continue
            assert all(exists[:3]), "Finish the three main arms before scoring " + clip
            if ann is None:
                ann = load_annotations(
                    presets.DEFAULT_ANNOTATIONS_DIR / presets.SPECIES[key].annotations
                )
            ref = load_reference(key, r, ann)
            spans = json.loads((HERE / "cache" / (clip + ".json")).read_text())["code_spans"]
            edges = np.array([round(s["start_s"] * 1000) for s in spans] + [5000])
            runs = {a: parse(read_trial(trials[a])) for a, done in zip(ARMS, exists) if done}
            joined = overlap(runs["full"], runs["anchors"])
            if joined is not None:
                runs["overlap"] = joined
            details[clip] = dict(
                species=key, record=r, ref=ref, edges=edges.tolist(), predictions={}
            )
            for a, pred in runs.items():
                scores, notes = score(pred, ref, edges)
                meta = trials.get(a, {})
                row = dict(
                    clip=clip,
                    species=key,
                    bird=r["bird"],
                    arm=a,
                    trial=meta.get("trial"),
                    tokens=meta.get("tokens"),
                    spans=len(spans),
                    **scores,
                )
                rows.append(row)
                details[clip]["predictions"][a] = dict(units=pred, **notes, metrics=row)
                print(
                    f'{clip} {a:8} n {len(pred):2}/{len(ref):2} timing {scores["f1_20"]:.3f}/{scores["grid_f1_20"]:.3f} 50ms {scores["f1_50"]:.3f} event {scores["event_f1"]:.3f} joint {scores["joint_f1"]:.3f} ARI {scores["ari"]:.3f} voice {scores["voiced_iou"]:.3f} offgrid {scores["offgrid"]}'
                )
    write_csv(HERE / "metrics.csv", rows)
    (HERE / "details.json").write_text(json.dumps(details, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
