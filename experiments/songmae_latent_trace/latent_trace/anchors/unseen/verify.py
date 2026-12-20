"""Independent checks of the saved prompts, trial metadata, matching and timing bounds."""
import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
import networkx as nx
import numpy as np

D = Path(__file__).resolve().parent


def read(name):
    return json.loads((D / name).read_text())


def check_file_hashes():
    for name in (
        "frozen.sha256",
        "responses.sha256",
        "timing/frozen.sha256",
        "neighbors/frozen.sha256",
        "neighbors/responses.sha256",
    ):
        file = D / name
        for line in file.read_text().splitlines():
            expected, rel = line.split(maxsplit=1)
            assert sha256((file.parent / rel).read_bytes()).hexdigest() == expected, rel
    print("Verified every stored input, response, audit record and selection hash.")


def check_selection():
    selection = read("selection.json")
    extra = read("timing/sample.json")
    seen = set()
    for k, v in selection.items():
        previous = set(v["previous_windows"] + v["previous_fit"] + [r["name"] for r in v["fit"]])
        names = [r["name"] for r in v["held_out"] + extra[k]]
        assert len(set(names)) == 104 and not set(names) & previous
        assert not set(names) & seen
        seen.update(names)
    assert len(seen) == 312
    with (D / "timing/local.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert {r["name"] for r in rows} == {r["name"] for g in extra.values() for r in g}
    assert len(rows) == 300
    assert sum(int(r["ignored"]) for r in rows) == 1
    assert sum(int(r["reference"]) for r in rows) == 8859
    print("Verified disjoint sets of 12 model clips and 300 local checks.")


def check_trials():
    records = read("manifest.json")
    graphs = read("neighbors/manifest.json")
    main = read("details.json")
    notes = read("neighbors/details.json")
    numbers = []
    for clip, rec in records.items():
        values = read(f"cache/{clip}.json")
        n = rec["spans"]
        P = np.array(rec["shuffle"])
        assert sorted(P) == list(range(n)) and not np.any(P == np.arange(n))
        matrix = np.rint(np.array(values["span_similarity"]) * 100).astype(int)
        assert matrix.shape == (n, n) and np.array_equal(matrix, matrix.T)
        assert rec["runs"]["full"]["tokens"] == rec["runs"]["shuffle"]["tokens"]
        for arm, meta in {**rec["runs"], "neighbors": graphs[clip]}.items():
            folder = D / "neighbors" if arm == "neighbors" else D
            t = meta["trial"]
            audit = json.loads((folder / "responses" / (t + ".json")).read_text())
            numbers.append(audit["number"])
            assert (
                audit["model"] == "gpt-6.3-astra"
                and audit["effort"] == "low"
                and audit["tier"] == "default"
            )
            assert (
                audit["command_count"] == 1
                and audit["final_matched"]
                and audit["passed_prompt_check"]
            )
            payload = (folder / "inputs" / (t + ".txt")).read_bytes()
            response = (folder / "responses" / (t + ".txt")).read_bytes()
            assert meta["sha256"] == audit["inputs_sha256"] == sha256(payload).hexdigest()
            assert sha256(response).hexdigest() == audit["responses_sha256"]
            lines = payload.decode().splitlines()
            rows = [l for l in lines if l[0].isdigit()]
            if arm == "neighbors":
                units = notes[clip]["neighbors"]["units"]
                assert response.decode().splitlines() == [
                    f"{i+1} {x[2]}" for i, x in enumerate(units)
                ]
                x = np.load(D / "timing" / "acoustic" / (clip + ".npz"))["means"].astype(float)
                x -= x.mean(0)
                x /= np.linalg.norm(x, axis=1)[:, None]
                assert len(rows) == len(x) == len(units)
                for i, row in enumerate(rows):
                    ids = row.split()
                    assert int(ids[0]) == i + 1 and len(ids) == 5
                    expected = sorted(
                        [j for j in range(len(x)) if j != i], key=lambda j: -float(x[i] @ x[j])
                    )[:4]
                    assert ids[1:] == [f"{j+1}={round(100*(x[i]@x[j]))}" for j in expected]
                continue
            units = main[clip]["predictions"][arm]["units"]
            assert response.decode().splitlines() == [f"{a} {b} {l}" for a, b, l in units]
            assert len(rows) == n
            for i, row in enumerate(rows):
                head, _, tail = row.partition(" | ")
                s = values["code_spans"][i]
                assert head.split() == list(
                    map(
                        str,
                        [
                            i,
                            round(1000 * s["start_s"]),
                            round(1000 * s["end_s"]),
                            s["code"],
                            s["mean_level"],
                            s["peak_mel_bin"],
                        ],
                    )
                )
                if arm == "codes":
                    assert not tail
                elif arm in ("full", "shuffle"):
                    indices = P if arm == "shuffle" else np.arange(n)
                    assert (
                        list(map(int, tail.split()))
                        == matrix[indices[i], indices[: i + 1]].tolist()
                    )
                else:
                    cols = list(map(int, lines[4].split()[1:]))
                    prev, j, sim, *entries = tail.split()
                    assert len(cols) == len(set(cols)) == 8
                    assert list(map(int, entries)) == matrix[i, cols].tolist()
                    assert prev == ("-" if i == 0 else str(matrix[i, i - 1]))
                    assert abs(i - int(j)) > 1 and int(sim) == matrix[i, int(j)] == max(
                        matrix[i, k] for k in range(n) if abs(i - k) > 1
                    )
    assert sorted(numbers) == list(range(1, 61))
    print(
        "Verified 60 Astra Low trials, unchanged span descriptors, matrices, anchors and nearest-neighbor lists."
    )


def check_stats():
    all_clips = read("details.json")
    timed = read("timing/details.json")
    graph = read("neighbors/details.json")
    verified = 0
    for c, item in all_clips.items():
        ref = item["ref"]
        for r in [*item["predictions"].values(), *timed[c].values(), *graph[c].values()]:
            units = r["units"]
            m = r["metrics"]
            # A separate graph matching algorithm checks interval and label counts.
            for tol in (20, 50):
                edges = [
                    (i, len(units) + j)
                    for i, (a, b, t) in enumerate(units)
                    for j, (s, e, l) in enumerate(ref)
                    if abs(a - s) <= tol and abs(b - e) <= tol
                ]
                assert (
                    len(nx.max_weight_matching(nx.Graph(edges), maxcardinality=True))
                    == m["hits" + str(tol)]
                )
            hits = Counter()
            for a, b, t in units:
                for s, e, l in ref:
                    if (min(b, e) - max(a, s)) > 0.5 * (max(b, e) - min(a, s)):
                        hits[t, l] += 1
            assert sum(hits.values()) == m["iou_hits"]
            labels = nx.Graph()
            for (t, l), n in hits.items():
                labels.add_edge(("pred", t), ("ref", l), weight=n)
            correct = sum(labels[a][b]["weight"] for a, b in nx.max_weight_matching(labels))
            assert correct == m["joint_hits"]
            assert abs(2 * correct / (len(units) + len(ref)) - m["joint_f1"]) < 1e-12
            verified += 1
        # Different DP state from the scorer. Store best count by ending grid position.
        grid = np.array(item["edges"])
        for tol in (20, 50):
            best = np.zeros(len(grid), int)
            for a, b, _ in ref:
                nxt = best.copy()
                for start in np.flatnonzero(abs(grid - a) <= tol):
                    end = (grid > grid[start]) & (abs(grid - b) <= tol)
                    nxt[end] = np.maximum(nxt[end], best[start] + 1)
                best = np.maximum.accumulate(nxt)
            assert best[-1] == item["predictions"]["full"]["metrics"]["max_hits" + str(tol)]
    print(
        "Independently confirmed timing, IoU and label matching on",
        verified,
        "tracks and all 24 timing bounds.",
    )


if __name__ == "__main__":
    check_file_hashes()
    check_selection()
    check_trials()
    check_stats()
