"""Shared-vocabulary annotation: stage 1 with a memory, no clustering.

  seed       pick seed songs (most finely segmented stage-1 outputs), build the
             local-type x local-type similarity matrix, write the reconcile prompt
  reconcile  one LLM call: map every seed-song local letter to a global label
  build      prototypes per global label; per-song spans.json gets a second matrix,
             span x vocabulary similarity, plus the reference sequences
  annotate   one LLM call per song (parallel, independent given the frozen vocabulary)
  eval       pooled frame-level agreement with human types vs. baselines
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HUNDRED = Path("/home/george-vengrovski/.t3/scratch/2026-12-17-using-the-audio-encoders-we-24938ad1/hundred")
CORPUS, RAW1 = HUNDRED / "corpus", HUNDRED / "raw"
BASE = Path(__file__).resolve().parent / os.environ.get("VOCAB_DIR", "vocab")
BASE.mkdir(exist_ok=True)
MODEL = os.environ.get("LLM_MODEL", "opencode-go/deepseek-v4.1-flash")
T, MS = 1000, 5.0
LLM_CWD = Path(__file__).resolve().parent / "llm_cwd"
N_SEED = int(os.environ.get("N_SEED", "5"))
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVW"


# ---------------------------------------------------------------- helpers
def parse_json(path):
    try:
        m = re.search(r"\{.*\}", Path(path).read_text(), re.S)
        return json.loads(m.group(0)) if m else None
    except Exception:
        return None


def parse_units(path):
    d = parse_json(path)
    if not d or not isinstance(d.get("units"), list) or not d["units"]:
        return None
    out = []
    for u in d["units"]:
        try:
            a = max(0, min(T, int(round(float(u["start_s"]) * 1000 / MS))))
            b = max(0, min(T, int(round(float(u["end_s"]) * 1000 / MS))))
        except Exception:
            continue
        if b - a >= 2:
            out.append((a, b, str(u["label"])))
    return sorted(out) or None


def labelled_songs():
    songs = sorted((d.name for d in CORPUS.iterdir() if d.is_dir()), key=lambda s: int(s.split("_")[0]))
    return [s for s in songs if parse_units(RAW1 / f"{s}.txt")]


def load(song):
    arr = np.load(CORPUS / song / "arrays.npz")
    return arr["feat6"].astype(np.float32), arr["spec"], arr["annot"]


def unit_frames(feat, mu):
    f = feat - mu
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def type_stats(spec, spans):
    z = (spec - spec.mean()) / spec.std()
    seg = np.concatenate([z[:, a:b] for a, b in spans], axis=1)
    return round(float(seg.mean()), 2), int(seg.mean(1).argmax())


def fmt_matrix(m):
    return "[\n" + ",\n".join(json.dumps([round(float(x), 2) for x in row]) for row in m) + "\n]"


def call_llm(run_dir, attach, prompt, out_path, valid, timeout=1200, attempts=3, model=None):
    for attempt in range(1, attempts + 1):
        try:
            with open(out_path, "w") as fo, open(str(out_path) + ".err", "w") as fe:
                # one shared working folder for every call: opencode keeps a server instance (and its MCP
                # helpers) alive per distinct folder, which exhausted memory when each window had its own
                subprocess.run(["opencode", "run", "-m", model or MODEL, "-f", str(Path(run_dir) / attach), prompt],
                               cwd=LLM_CWD, stdout=fo, stderr=fe, timeout=timeout)
            if valid(out_path):
                return attempt
        except subprocess.TimeoutExpired:
            pass
        Path(out_path).write_text("")
        time.sleep(5 * attempt)
    return 0


# ---------------------------------------------------------------- seed
RECONCILE_PROMPT = """You are building a shared syllable vocabulary for one bengalese finch. {k} five-second recordings of the same bird were each annotated independently, so each recording uses its own arbitrary letters: letter A in recording s1 is unrelated to letter A in recording s2.

One input is attached: types.json. "recordings": for each recording, "sequence" is its syllable units in time order written in its local letters, and "types" lists its local types with id "<recording>:<letter>", n_units, mean_duration_ms, mean_level (z-scored loudness) and peak_mel_bin (0-127, higher = higher pitch). "type_ids" gives the row/column order of "type_similarity", a {m}x{m} matrix of mean bird-song audio encoder cosine similarity between the frames of two local types (diagonal = self coherence; the same syllable in two recordings typically scores close to the diagonal values, different syllables near 0 or negative).

Task: assign every local type id a global label (A, B, C, ...) so that local types that are the same syllable get the same global label and different syllables get different global labels.
- Use type_similarity first, then duration and pitch, then order: the bird sings the same stereotyped phrase in every recording, so after mapping the recordings' sequences should read alike.
- Local types inside one recording normally map to different global labels. Map two of them to the same global label only if they are mutually very similar (the recording over-split one syllable).
- If one recording merged two syllables that another recording keeps apart, keep two global labels and map the merged type to the closer one.
- Expect roughly 8-16 global labels.

Output ONLY a JSON object, no prose, no code fences:
{{"mapping": {{"s1:A": "A", "s1:B": "B", "s2:A": "C"}}}}
with one entry for every id in type_ids.

Do not run any tools or read any other files; answer directly from the attached input only.
"""


def cmd_seed():
    songs = labelled_songs()
    units = {s: parse_units(RAW1 / f"{s}.txt") for s in songs}
    # label-free seed choice: the most finely segmented songs (merges cannot be undone later)
    rank = sorted(songs, key=lambda s: (-len({u[2] for u in units[s]}), -len(units[s]), s))
    seeds = rank[:N_SEED]
    mu = np.concatenate([load(s)[0] for s in seeds]).mean(0)
    np.save(BASE / "mu.npy", mu)
    recs, ids, protos = [], [], []
    for i, s in enumerate(seeds, 1):
        feat, spec, _ = load(s)
        fn = unit_frames(feat, mu)
        by = {}
        for a, b, lab in units[s]:
            by.setdefault(lab, []).append((a, b))
        types = []
        for lab in sorted(by):
            spans = by[lab]
            level, peak = type_stats(spec, spans)
            types.append({"id": f"s{i}:{lab}", "n_units": len(spans),
                          "mean_duration_ms": int(round(np.mean([b - a for a, b in spans]) * MS)),
                          "mean_level": level, "peak_mel_bin": peak})
            ids.append(f"s{i}:{lab}")
            protos.append(np.concatenate([fn[a:b] for a, b in spans]).mean(0))
        recs.append({"recording": f"s{i}", "sequence": " ".join(u[2] for u in units[s]), "types": types})
    P = np.stack(protos)
    sim = P @ P.T
    d = BASE / "reconcile"
    d.mkdir(exist_ok=True)
    body = ('{\n"recordings": [\n' + ",\n".join(json.dumps(r) for r in recs) + '\n],\n"type_ids": '
            + json.dumps(ids) + ',\n"type_similarity": ' + fmt_matrix(sim) + "\n}\n")
    (d / "types.json").write_text(body)
    (d / "prompt.txt").write_text(RECONCILE_PROMPT.format(k=len(seeds), m=len(ids)))
    (BASE / "seeds.json").write_text(json.dumps({"seeds": seeds, "type_ids": ids}, indent=1))
    if len(seeds) == 1:  # one song is the vocabulary: nothing to reconcile, no LLM call
        (BASE / "mapping.json").write_text(json.dumps({i: LETTERS[j] for j, i in enumerate(ids)}, indent=1))
    print("labelled songs", len(songs), "| seeds", seeds, "| local types", len(ids), flush=True)


def cmd_reconcile():
    d = BASE / "reconcile"
    ids = json.loads((BASE / "seeds.json").read_text())["type_ids"]

    def valid(p):
        m = parse_json(p)
        return bool(m and isinstance(m.get("mapping"), dict) and all(i in m["mapping"] for i in ids))

    out = d / "raw.txt"
    t0 = time.time()
    ok = 1 if valid(out) else call_llm(d, "types.json", (d / "prompt.txt").read_text(), out, valid)
    mapping = parse_json(out)["mapping"] if ok else None
    print("reconcile ok", bool(ok), f"{time.time() - t0:.0f}s", flush=True)
    if not ok:
        sys.exit(1)
    # canonical global labels A, B, ... in order of first appearance
    canon = {}
    for i in ids:
        canon.setdefault(str(mapping[i]), LETTERS[len(canon)])
    mapping = {i: canon[str(mapping[i])] for i in ids}
    (BASE / "mapping.json").write_text(json.dumps(mapping, indent=1))
    print("global labels", len(canon), Counter(mapping.values()).most_common(), flush=True)


# ---------------------------------------------------------------- build
ANNOTATE_PROMPT = """You are annotating bengalese finch song. Segment the 5-second recording into syllable units and label every unit with a syllable type from this bird's shared vocabulary, so that a label means the same syllable in every recording.

One input is attached: spans.json. There is NO image input in this test. "code_spans" is a discrete code from k-means over bird-song audio encoder frames (layer 6): consecutive spans with start_s/end_s (seconds), an arbitrary code id (c0..c15; same id = similar encoder state, but one syllable is often split across several codes, and different syllables can share a code), mean_level (z-scored loudness; <= -0.5 is usually silence/background) and peak_mel_bin (0-127, higher = higher pitch). "span_similarity" is a {n}x{n} matrix, row i / column j = mean encoder cosine similarity between span i and span j (same order as code_spans). Use it to decide which spans belong to the same syllable (high similarity, adjacent in time) and which separate units are repeats of the same type (high similarity but far apart in time).

"vocabulary" lists this bird's {m} known syllable types, built from other recordings: label, typical_duration_ms, peak_mel_bin, mean_level. "vocab_similarity" has one entry per span (same order as code_spans): the 3 vocabulary types most similar to that span, as {{label: mean encoder cosine similarity between the span and that type's prototype}}, best first. It is on the same scale as span_similarity: a span that is part of a type scores clearly higher on that type than on the others; silence scores low on every type. "reference_sequences" are other recordings of this bird written in the vocabulary labels; the phrase order is stereotyped, so use them as a prior on which label follows which.

Task:
- Merge adjacent spans into syllable units (a unit is one continuous vocalised element, typically 40-220 ms). Do not label silent / background gaps as units.
- Label each unit with the vocabulary label it matches, weighing vocab_similarity, duration, pitch and phrase order together. Units that are repeats of the same syllable within this recording must share a label. Two units that are clearly different syllables within this recording (low span_similarity) must not share a label even if both resemble the same vocabulary type.
- If a unit matches no vocabulary type, label it X1 (X2, ... for further distinct new syllables; repeats share the X label). Use X labels sparingly.
- Unit boundaries must be at span boundaries from the JSON.

Output ONLY a JSON object, no prose, no code fences:
{{"units": [{{"start_s": 0.0, "end_s": 0.0, "label": "A"}}, ...], "motif": "<the repeating label sequence, e.g. ABCD>"}}

Do not run any tools or read any other files; answer directly from the attached inputs only.
"""


def vocabulary():
    """Prototypes per global label from the seed songs' stage-1 units."""
    seeds = json.loads((BASE / "seeds.json").read_text())["seeds"]
    mapping = json.loads((BASE / "mapping.json").read_text())
    mu = np.load(BASE / "mu.npy")
    frames, durs, specs, seqs = {}, {}, {}, []
    for i, s in enumerate(seeds, 1):
        feat, spec, _ = load(s)
        fn = unit_frames(feat, mu)
        z = (spec - spec.mean()) / spec.std()
        seq = []
        for a, b, lab in parse_units(RAW1 / f"{s}.txt"):
            g = mapping[f"s{i}:{lab}"]
            frames.setdefault(g, []).append(fn[a:b])
            durs.setdefault(g, []).append((b - a) * MS)
            specs.setdefault(g, []).append(z[:, a:b])
            seq.append(g)
        seqs.append(" ".join(seq))
    labels = sorted(frames)
    protos = np.stack([np.concatenate(frames[g]).mean(0) for g in labels])
    info = []
    for g in labels:
        seg = np.concatenate(specs[g], axis=1)
        info.append({"label": g, "typical_duration_ms": int(round(np.median(durs[g]))),
                     "peak_mel_bin": int(seg.mean(1).argmax()), "mean_level": round(float(seg.mean()), 2),
                     "n_examples": len(durs[g])})
    return labels, protos, info, seqs, mu


def cmd_build():
    labels, protos, info, seqs, mu = vocabulary()
    np.savez(BASE / "vocabulary.npz", labels=np.array(labels), protos=protos, mu=mu)
    songs = labelled_songs()
    for s in songs:
        d = BASE / "songs" / s
        d.mkdir(parents=True, exist_ok=True)
        payload = json.loads((CORPUS / s / "spans.json").read_text())
        fn = unit_frames(load(s)[0], mu)
        rows = []
        for sp in payload["code_spans"]:
            a, b = int(round(sp["start_s"] * 1000 / MS)), int(round(sp["end_s"] * 1000 / MS))
            sim = fn[a:b].mean(0) @ protos.T
            rows.append({labels[j]: round(float(sim[j]), 2) for j in np.argsort(-sim)[:3]})
        body = ('{\n"song": ' + json.dumps(payload["song"]) + ',\n"n_codes_total": ' + json.dumps(payload["n_codes_total"])
                + ',\n"code_spans": [\n' + ",\n".join(json.dumps(x) for x in payload["code_spans"])
                + '\n],\n"span_similarity": ' + fmt_matrix(payload["span_similarity"])
                + ',\n"vocabulary": [\n' + ",\n".join(json.dumps(x) for x in info)
                + '\n],\n"vocab_similarity": [\n' + ",\n".join(json.dumps(x) for x in rows) + "\n]"
                + ',\n"reference_sequences": ' + json.dumps(seqs) + "\n}\n")
        (d / "spans.json").write_text(body)
        (d / "prompt.txt").write_text(ANNOTATE_PROMPT.format(n=len(payload["code_spans"]), m=len(labels)))
    print("vocabulary", labels, "| songs built", len(songs), flush=True)
    for x in info:
        print(" ", x, flush=True)
    for q in seqs:
        print("  ref:", q, flush=True)


# ---------------------------------------------------------------- annotate
def cmd_annotate(workers=20):
    songs = labelled_songs()
    out_dir = BASE / "raw"
    out_dir.mkdir(exist_ok=True)

    def one(s):
        out = out_dir / f"{s}.txt"
        if parse_units(out):
            return s, "cached", 0.0
        d = BASE / "songs" / s
        t0 = time.time()
        n = call_llm(d, "spans.json", (d / "prompt.txt").read_text(), out, lambda p: bool(parse_units(p)))
        return s, f"ok attempt {n}" if n else "FAILED", time.time() - t0

    t0, done = time.time(), 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(one, s) for s in songs]):
            s, msg, dt = fut.result()
            done += 1
            print(f"[{done:2d}/{len(songs)}] {s:10s} {msg} {dt:.0f}s elapsed={time.time() - t0:.0f}s", flush=True)
    ok = sum(1 for s in songs if parse_units(out_dir / f"{s}.txt"))
    print("ANNOTATE_DONE", ok, "/", len(songs), flush=True)


if __name__ == "__main__":
    {"seed": cmd_seed, "reconcile": cmd_reconcile, "build": cmd_build, "annotate": cmd_annotate}[sys.argv[1]]()
