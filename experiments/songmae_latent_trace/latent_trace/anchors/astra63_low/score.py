"""Evaluate the two saved blind canary runs on the original five-second window."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from songmae_lab import presets
from songmae_lab.annotations import find_recording, gt_units, load_annotations
from songmae_lab.score import score_units
from songmae_lab.spectra import load_spec

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from evaluate import ENC

SOURCE = Path(presets.__file__).resolve().parents[1] / "out"
INPUTS = {"exact": "canary_exact.txt", "anchors": "canary_example.txt"}


def verify():
    for manifest, folder in [("inputs.sha256", HERE.parent), ("responses.sha256", HERE)]:
        for line in (HERE / manifest).read_text().splitlines():
            digest, name = line.split()
            assert sha256((folder / name).read_bytes()).hexdigest() == digest
    spans = json.loads((SOURCE / "canary_spans.json").read_text())
    matrix = np.array(spans["span_similarity"])
    times = []
    for method, file in INPUTS.items():
        lines = (HERE.parent / file).read_text().splitlines()
        rows = [line.split(" | ") for line in lines if line[0].isdigit()]
        assert len(rows) == len(spans["code_spans"]) == 58
        for i, (header, scores) in enumerate(rows):
            index, start, end, code, level, pitch = header.split()
            s = spans["code_spans"][i]
            assert i == int(index) and s["code"] == code
            assert int(start) == round(1000*s["start_s"]) and int(end) == round(1000*s["end_s"])
            assert float(level) == s["mean_level"] and int(pitch) == s["peak_mel_bin"]
            if method == "exact":
                times.append(int(start))
                assert np.array_equal(matrix[i, :i+1], np.array(scores.split(), int)/100)
            else:
                cols = list(map(int, lines[4].split()[1:]))
                prev, j, score, *values = scores.split()
                assert len(cols) == 8 and np.array_equal(matrix[i, cols], np.array(values, int)/100)
                assert prev == "-" if i == 0 else float(prev)/100 == matrix[i, i-1]
                assert abs(i-int(j)) > 1
                assert matrix[i, int(j)] == float(score)/100 == matrix[i, abs(np.arange(58)-i)>1].max()
    return np.array(times + [5000])


def endpoints(units):
    return np.array([u[:2] for u in units], float)


def main():
    grid = verify()
    cfg = presets.SPECIES["canary"]
    rec = find_recording(load_annotations(presets.DEFAULT_ANNOTATIONS_DIR / cfg.annotations), cfg.demo)
    spec = load_spec(presets.DEFAULT_SPEC_ROOT / cfg.spec_dir / (cfg.demo+".npy"))
    prep = np.load(SOURCE / "canary_prep.npz")
    assert np.array_equal(spec[:, :1000], prep["spec"])
    assert np.array_equal(prep["spec"], np.load(SOURCE / "canary_data.npz")["spec"])
    truth = gt_units(rec, 5, start_frame=0)
    human = [(1000*a, 1000*b, int(t)) for a, b, t in truth]
    labels = {label: chr(65+i) for i, label in enumerate(dict.fromkeys(r[2] for r in human))}
    label_string = "".join(labels[r[2]] for r in human)
    target = endpoints(human)
    assert np.all(target[:-1,1] < target[1:,0])
    # The 20 events are ordered and nonoverlapping. At 50 ms or less no
    # adjacent reference endpoints can be confused in this recording.
    assert np.all(np.diff(target, axis=0) > 100)
    snapped = grid[np.argmin(abs(target[:, :, None]-grid), axis=2)]
    assert np.all(snapped[:,0] < snapped[:,1]) and np.all(snapped[1:,0] >= snapped[:-1,1])
    nearest = abs(target-snapped)
    report = dict(recording=cfg.demo, human_units=len(human), labels=labels, human_sequence=label_string,
                  grid_upper_bound_20ms=int(sum(nearest.max(1) <= 20)),
                  grid_infeasible_onsets_20ms=(np.flatnonzero(nearest[:,0] > 20)+1).tolist(),
                  grid_minimum_boundary_mae_ms=float(nearest.mean()))
    detail = [dict(index=i+1, human_id=t, human_label=labels[t], human_start=a, human_end=b)
              for i, (a, b, t) in enumerate(human)]
    runs = {}
    for method in INPUTS:
        runs[method] = [(int(a), int(b), t) for a, b, t in
                        (line.split() for line in (HERE / f"{method}.txt").read_text().splitlines())]
    # Exploratory overlap of corresponding predictions. Only defined here
    # because the outputs agree on the entire ordered sequence of labels.
    assert [u[2] for u in runs["exact"]] == [u[2] for u in runs["anchors"]]
    runs["intersection"] = [(max(a,c), min(b,d), t)
                            for (a,b,t),(c,d,_) in zip(runs["exact"],runs["anchors"],strict=True)]
    for method, units in runs.items():
        pred = endpoints(units)
        assert len(units) == len(human) and np.isin(pred, grid).all()
        assert np.all(pred[:, 0] < pred[:, 1]) and np.all(pred[1:, 0] >= pred[:-1, 1])
        signed = pred-target
        err = np.abs(signed)
        intersection = np.minimum(pred[:, 1], target[:, 1])-np.maximum(pred[:, 0], target[:, 0])
        union = np.maximum(pred[:, 1], target[:, 1])-np.minimum(pred[:, 0], target[:, 0])
        iou = intersection/union
        assert np.all(iou > .5)
        # On this clip every positive predicted gap overlaps its human gap.
        gaps = pred[1:,0] > pred[:-1,1]
        gap_overlap = np.minimum(pred[1:,0],target[1:,0])-np.maximum(pred[:-1,1],target[:-1,1])
        assert np.array_equal(gaps, gap_overlap > 0)
        for d, (a,b,label), delta, overlap in zip(detail, units, signed, iou, strict=True):
            d.update({f"{method}_start": a, f"{method}_end": b, f"{method}_label": label,
                      f"{method}_onset_error": delta[0], f"{method}_offset_error": delta[1],
                      f"{method}_iou": overlap})
        prediction = [dict(start_s=a/1000, end_s=b/1000, label=t) for a,b,t in units]
        scores = score_units(prediction, truth)
        sequence = "".join(t for _, _, t in units)
        canonical = {label: chr(65+i) for i, label in enumerate(dict.fromkeys(sequence))}
        scores.update(sequence=sequence, types=len(canonical),
                      positive_gaps=int(gaps.sum()),
                      label_sequence_match="".join(canonical[t] for t in sequence) == label_string,
                      nearest_grid_edges=int(np.sum(pred == snapped)),
                      mean_event_iou=float(iou.mean()), boundary_mae_ms=err.mean(),
                      onset_mae_ms=err[:,0].mean(), offset_mae_ms=err[:,1].mean())
        if method in INPUTS:
            scores["prompt_tokens"] = len(ENC.encode_ordinary((HERE.parent/INPUTS[method]).read_text()))
        else:
            scores["post_hoc"] = True
        for tol in (20, 50):
            # Cross-check the row-wise event counts against all possible matches.
            feasible = np.max(np.abs(pred[:,None,:]-target[None,:,:]),axis=2) <= tol
            assert np.array_equal(feasible, np.diag(np.max(err,axis=1) <= tol))
            scores[f"within_{tol}ms"] = dict(onsets=int(sum(err[:,0]<=tol)),
                offsets=int(sum(err[:,1]<=tol)), both=int(feasible.sum()))
        report[method] = scores
    with (HERE / "syllables.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
    (HERE / "results.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
