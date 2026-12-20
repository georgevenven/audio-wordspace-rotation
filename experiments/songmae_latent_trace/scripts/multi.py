"""Stage 1 at scale: many birds, two species.

  build <species>   pick recordings per bird, embed, write spans.json + prompt per window
  label             run the LLM on every window that has no valid output yet (parallel)
"""
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vocab import call_llm, parse_units

REPO = Path("/home/george-vengrovski/Documents/projects/songmae-song-lab")
BASE = HERE / "multi"
ANN_DIR = Path("/home/george-vengrovski/Documents/projects/TinyBird/files/annotation jsons")
SPEC_ROOT = Path("/media/george-vengrovski/disk2/specs")
MODEL = os.environ.get("LLM_MODEL", "opencode-go/deepseek-v4.1-flash")
T, K, NPC, FIT_N, SEED, MS = 1000, 16, 64, 20, 0, 5.0

SPECIES = {
    "bf": dict(name="bengalese finch", ann="bf_annotations.json", specs="bengalese_finch_5ms", per_bird=16,
               skip_birds={"bird10"}, random_start=False,
               unit="a unit is one continuous vocalised element, typically 40-220 ms",
               prior="A Bengalese finch phrase is a stereotyped sequence of roughly 8-16 syllable units that repeats, and some syllable types occur as short trills (the same type repeated 2-4 times in a row). The phrase usually repeats within the 5 s window."),
    "zf": dict(name="zebra finch", ann="zf_annotations.json", specs="zebra_finch_5ms", per_bird=16,
               skip_birds=set(), random_start=False, event_start=True,
               only_birds={"S389", "B402", "Y389", "G413", "B447", "R425"},
               unit="a unit is one continuous vocalised element, typically 30-300 ms",
               prior="A zebra finch motif is a short stereotyped sequence of about 3-8 syllable types that repeats."),
    "canary": dict(name="canary", ann="canary_annotations.json", specs="canary_5ms", per_bird=32,
                   skip_birds=set(), random_start=True,
                   unit="a unit is one continuous vocalised element, typically 80-350 ms, though some canary syllables can be longer, up to about 550 ms",
                   prior="Canary song contains repeated syllables and trills: the same syllable type often occurs several times in a row, and a short phrase of a few types may repeat."),
}

PROMPT = """You are annotating {name} song. Segment the 5-second recording into syllable units and give each unit a type label.

One input is attached: spans.json. There is NO image input in this test. "code_spans" is a discrete code from k-means over bird-song audio encoder frames (layer 6): consecutive spans with start_s/end_s (seconds), an arbitrary code id (c0..c15; same id = similar encoder state, but one syllable is often split across several codes, and different syllables can share a code), mean_level (z-scored loudness; <= -0.5 is usually silence/background) and peak_mel_bin (0-127, higher = higher pitch). "span_similarity" is a {n}x{n} matrix, row i / column j = mean encoder cosine similarity between span i and span j (same order as code_spans). Use it to decide which spans belong to the same syllable (high similarity, adjacent in time) and which separate units are repeats of the same type (high similarity but far apart in time).

Task:
- Merge adjacent spans into syllable units ({unit}). Do not label silent / background gaps as units.
- Give units that are repeats of the same syllable the same single-letter label (A, B, C, ...), different syllables different letters. Use as few distinct letters as the evidence supports. {prior}
- Unit boundaries must be at span boundaries from the JSON.

Output ONLY a JSON object, no prose, no code fences:
{{"units": [{{"start_s": 0.0, "end_s": 0.0, "label": "A"}}, ...], "motif": "<the repeating label sequence, e.g. ABCD>"}}

Do not run any tools or read any other files; answer directly from the attached inputs only.
"""


def cmd_build(species):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    sys.path.insert(0, str(REPO))
    from songmae_lab.annotations import frame_labels, load_annotations, recording_stem
    from songmae_lab.model import SongMAEBackend
    from songmae_lab.prep import build_span_payload, code_spans, smooth_mode, write_spans_json
    from songmae_lab.spectra import load_spec
    from songmae_lab.ssm import similarity_matrix

    cfg = SPECIES[species]
    spec_dir = SPEC_ROOT / cfg["specs"]
    ann = load_annotations(ANN_DIR / cfg["ann"])
    rng = np.random.default_rng(SEED)
    by_bird = defaultdict(list)
    for r in ann["recordings"]:
        p = spec_dir / f"{recording_stem(r)}.npy"
        if r.get("detected_events") and p.exists() and np.load(p, mmap_mode="r").shape[0] >= T:
            by_bird[r["recording"]["bird_id"]].append(r)

    def window_start(r):
        n = np.load(spec_dir / f"{recording_stem(r)}.npy", mmap_mode="r").shape[0]
        if cfg.get("event_start"):
            return max(0, min(int(r["detected_events"][0]["onset_ms"] / MS) - 20, n - T))
        if not cfg["random_start"]:
            return 0
        units = [u for e in r["detected_events"] for u in e["units"]]
        lo = max(0, int(units[0]["onset_ms"] / MS) - 20)
        hi = max(lo, min(n - T, int(units[-1]["offset_ms"] / MS) - T))
        return int(rng.integers(lo, hi + 1))

    chosen, pool = {}, []
    for bird, recs in sorted(by_bird.items()):
        recs = sorted(recs, key=recording_stem)
        if bird in cfg["skip_birds"] or (cfg.get("only_birds") and bird not in cfg["only_birds"]):
            continue
        idx = np.unique(np.linspace(0, len(recs) - 1, cfg["per_bird"]).round().astype(int))
        chosen[bird] = [recs[i] for i in idx]
        taken = set(idx.tolist())
        pool += [recs[i] for i in range(len(recs)) if i not in taken]
    fit_recs = [pool[i] for i in rng.permutation(len(pool))[:FIT_N]]
    print(species, "birds", {b: len(v) for b, v in chosen.items()}, "| code-fit windows", len(fit_recs), flush=True)

    backend = SongMAEBackend(layers=(5,))
    fit = []
    for r in fit_recs:
        s = window_start(r)
        fit.append(backend.embed_spectrogram(load_spec(spec_dir / f"{recording_stem(r)}.npy")[:, s:s + T], layers=(5,))[0])
    fit = np.concatenate(fit)
    pca = PCA(NPC, whiten=True, random_state=SEED).fit(fit)
    km = KMeans(K, n_init=5, random_state=SEED).fit(pca.transform(fit))

    t0, n = time.time(), 0
    for bird, recs in chosen.items():
        for r in recs:
            stem = recording_stem(r)
            d = BASE / species / bird / stem
            n += 1
            if (d / "arrays.npz").exists():
                continue
            d.mkdir(parents=True, exist_ok=True)
            s = window_start(r)
            spec = load_spec(spec_dir / f"{stem}.npy")[:, s:s + T]
            feat = backend.embed_spectrogram(spec, layers=(5,))[0]
            code = km.predict(pca.transform(feat))
            spans = code_spans(smooth_mode(code, K, half_width=5), K, min_frames=6)
            payload = build_span_payload(spec, spans, similarity_matrix(feat), K, f"{cfg['name']}, 5.0 s window, 5 ms per frame", T, MS)
            write_spans_json(d / "spans.json", payload)
            (d / "prompt.txt").write_text(PROMPT.format(name=cfg["name"], n=len(spans), unit=cfg["unit"], prior=cfg["prior"]))
            np.savez(d / "arrays.npz", feat6=feat.astype(np.float16), spec=spec.astype(np.float16),
                     annot=frame_labels(r, s, T, MS), start=s)
    print("BUILD_DONE", species, n, f"{time.time() - t0:.0f}s", flush=True)


def windows():
    return sorted(d.parent for d in BASE.glob("*/*/*/spans.json"))


def cmd_label(workers=64, species=None):
    todo = [d for d in windows() if not parse_units(d / "raw.txt") and (species is None or d.parent.parent.name in species.split(","))]
    todo.sort(key=lambda d: (species or "").split(",").index(d.parent.parent.name) if species else 0)
    print("windows", len(windows()), "to label", len(todo), "workers", workers, "model", MODEL, flush=True)

    def one(d):
        t0 = time.time()
        n = call_llm(d, "spans.json", (d / "prompt.txt").read_text(), d / "raw.txt",
                     lambda p: bool(parse_units(p)), model=MODEL, timeout=1800, attempts=2)
        return d, n, time.time() - t0

    t0, done, ok = time.time(), 0, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(one, d) for d in todo]):
            d, n, dt = fut.result()
            done += 1
            ok += bool(n)
            print(f"[{done:3d}/{len(todo)}] {d.parent.parent.name}/{d.parent.name}/{d.name[:28]:28s} "
                  f"{'ok attempt ' + str(n) if n else 'FAILED'} {dt:.0f}s elapsed={time.time() - t0:.0f}s", flush=True)
    print("LABEL_DONE", ok, "/", len(todo), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        cmd_build(sys.argv[2])
    else:
        cmd_label(int(sys.argv[2]) if len(sys.argv) > 2 else 64, sys.argv[3] if len(sys.argv) > 3 else None)
