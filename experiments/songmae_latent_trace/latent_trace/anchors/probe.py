"""What survives when the LLM input contains only selected similarity columns?"""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from evaluate import ENC

ORIGINAL = Path("/home/george-vengrovski/Documents/projects/songmae-song-lab/out")


def pivots(gram, n):
    # Pivoted Cholesky. Pick the largest remaining unexplained norm.
    residual = gram.copy()
    chosen = []
    for _ in range(n):
        i = int(residual.diagonal().argmax())
        if residual[i, i] < 1e-7:
            break
        chosen.append(i)
        v = residual[:, i] / np.sqrt(residual[i, i])
        residual -= np.outer(v, v)
        residual[i, :] = 0
        residual[:, i] = 0
    return chosen


def pack(sim, ids):
    return "anchors " + " ".join(map(str, ids)) + "\n" + "\n".join(
        " ".join(map(str, row)) for row in np.rint(sim * 100).astype(int))


def links(matrix):
    n = len(matrix)
    far = np.abs(np.subtract.outer(np.arange(n), np.arange(n))) > 1
    best = np.where(far, matrix, -np.inf).argmax(1)
    return [(int(j), int(round(matrix[i, j]*100))) for i, j in enumerate(best)]


def unpack(text):
    head, *lines = text.splitlines()
    ids = [int(i) for i in head.split()[1:]]
    x = np.array([list(map(int, r.split())) for r in lines]) / 100
    landmarks = x[ids]
    assert np.allclose(landmarks, landmarks.T)
    # Pseudoinverse of the anchor Gram matrix with a rounding noise cutoff.
    values, vectors = np.linalg.eigh(landmarks)
    keep = values > .02
    basis = x @ (vectors[:, keep] / np.sqrt(values[keep]))
    return basis @ basis.T


def metrics(true, pred, idx):
    a = true[np.ix_(idx, idx)]
    b = pred[np.ix_(idx, idx)]
    upper = np.triu_indices(len(idx), 1)
    corr = np.corrcoef(a[upper], b[upper])[0, 1]
    error = np.abs(a[upper]-b[upper]).mean()
    # Test finding repeats away from immediate time neighbours. Credit ties.
    far = np.abs(np.subtract.outer(idx, idx)) > 1
    a[~far] = -np.inf
    b[~far] = -np.inf
    hit = a[np.arange(len(idx)), b.argmax(1)] == a.max(1)
    return dict(correlation=float(corr), mae=float(error), repeat_top1=float(hit.mean()))


def row_summary(name, matrix, demo):
    n = len(matrix)
    ids = pivots(matrix, 16)
    if len(ids) != 16:
        raise ValueError((name, ids))
    test = np.setdiff1d(np.arange(n), ids)
    original = "[\n" + ",\n".join(json.dumps(r) for r in matrix.tolist()) + "\n]"
    triangle = "\n".join(" ".join(map(str, row[:i+1])) for i, row in
                         enumerate(np.rint(matrix * 100).astype(int)))
    restored = np.zeros_like(matrix)
    restored[np.tril_indices(n)] = np.fromstring(triangle, sep=" ")/100
    restored += np.tril(restored, -1).T
    assert np.array_equal(restored, matrix)
    output = dict(name=name, n=n, full_tokens=len(ENC.encode_ordinary(original)),
                  triangle_tokens=len(ENC.encode_ordinary(triangle)))
    for k in (8,16):
        selected = ids[:k]
        text = pack(matrix[:, selected], selected)
        rebuilt = unpack(text)
        output[f"tokens{k}"] = len(ENC.encode_ordinary(text))
        for key, value in metrics(matrix, rebuilt, test).items():
            output[f"{key}_{k}"] = value
        if demo:
            (HERE / f"{name}_{k}.txt").write_text(text+"\n")
    output["tokens8_with_links"] = len(ENC.encode_ordinary(
        pack(matrix[:, ids[:8]], ids[:8]) + "\nlinks\n" +
        "\n".join(f"{j} {score}" for j, score in links(matrix))))
    return output


def export_demo(species, source):
    matrix = np.array(source["span_similarity"])
    selected = pivots(matrix, 8)
    cols = np.rint(matrix[:,selected]*100).astype(int)
    common = [
        "Find repeated syllables in this five-second " + species + " recording.",
        "Each row starts with span ID (from 0), start ms, end ms, arbitrary acoustic code, loudness z-score and peak mel bin. Several codes can make one syllable. A code can appear in different syllables.",
        "Similarities are mean centered SongMAE frame cosines multiplied by 100. A high nonadjacent match can also be shared background. Check loudness and neighbouring spans.",
    ]
    lines = common + [
        "After | come similarity to the previous span, best nonadjacent span ID and its similarity, then similarities to eight anchors.",
        "Anchors " + " ".join(map(str, selected)),
    ]
    exact = common + [
        "After | on row i are similarities to spans 0 through i in order. The last value is internal coherence. To compare spans i and j, look on the later row at the earlier index (starting at 0)."
    ]
    for i, (s, (j, score)) in enumerate(zip(source["code_spans"],links(matrix),strict=True)):
        prev = "-" if i==0 else str(round(100*matrix[i,i-1]))
        head = [i, round(1000*s["start_s"]), round(1000*s["end_s"]),
                s["code"], s["mean_level"], s["peak_mel_bin"], "|"]
        lines.append(" ".join(map(str,[*head, prev, j, score, *cols[i]])))
        exact.append(" ".join(map(str,[*head, *np.rint(matrix[i,:i+1]*100).astype(int)])))
    for name, rows in [("example",lines), ("exact",exact)]:
        rows.append("Group adjacent spans into syllables. Skip background. Reuse a label for repeats of the same type. Give start ms, end ms and label for each syllable.")
        txt = "\n".join(rows)+"\n"
        (HERE / f"{species}_{name}.txt").write_text(txt)
        print(name, len(ENC.encode_ordinary(txt)), "tokens including metadata")


def main():
    rows = []
    skips = Counter()
    for path in sorted((ROOT.parent / "multi").glob("*/*/*/spans.json")):
        with np.load(path.parent/"arrays.npz") as z:
            if z["spec"].shape[1] != 1000:
                skips["short"] += 1
                continue
        matrix = np.array(json.loads(path.read_text())["span_similarity"])
        # Both sizes use exactly the same held-out pairs of at least 8 spans.
        if len(matrix) < 24:
            skips["under_24_spans"] += 1
            continue
        rows.append(row_summary(str(path.parent.relative_to(ROOT.parent / "multi")), matrix, False))
    with (HERE / "windows.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(excluded=skips, demos={}, medians={})
    for species in ("canary", "zf", "bf"):
        source = json.loads((ORIGINAL / f"{species}_spans.json").read_text())
        matrix = np.array(source["span_similarity"])
        report["demos"][species] = row_summary(species, matrix, True)
        if species == "canary":
            export_demo(species, source)
    for species in ("canary", "zf", "bf", "all"):
        sub = [r for r in rows if species=="all" or r["name"].startswith(species+"/")]
        report["medians"][species] = {"windows":len(sub), **{
            key:float(np.median([r[key] for r in sub])) for key in rows[0] if key!="name"}}
    (HERE/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(skips, report["medians"]["all"], report["demos"]["canary"])


if __name__ == "__main__":
    main()
