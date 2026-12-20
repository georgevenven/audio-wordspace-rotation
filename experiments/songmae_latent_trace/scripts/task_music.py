"""Music structure analysis (SALAMI, Internet Archive audio) with the birdsong stage-1 recipe.

  build            embed whole tracks with Dasheng (1 s steps), write spans.json + prompt
  label [workers]  run the LLM
  eval             boundary hit rate (3 s) and section-label agreement against no-LLM references
Run with python -I (reads downloaded data).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tasks_common import RAW, DATA, HERE, TAIL, boundary_prf, build_payload, grid_labels, label_dirs, parse_units_s, step_logmel, ward_labels, write_window

BASE = HERE / "tasks" / "music"
SAL = DATA / "salami"
SR, STEP, K = 16000, 1.0, 12

PROMPT = """You are doing music structure analysis: dividing a {dur}-second music recording into its large sections (such as intro, verse, chorus, bridge, solo, outro) and marking which sections are repeats of the same material.

One input is attached: spans.json. There is NO audio or image input. "code_spans" is a discrete code from k-means over the embeddings of a frozen audio encoder, averaged over 1 s steps: consecutive spans with start_s/end_s (seconds), an arbitrary code id (c0..c11; same id = similar encoder state, but one section is often split across several codes, and different sections can share a code), mean_level (z-scored loudness; clearly negative values are quiet passages or silence) and peak_mel_bin (0-127, higher = higher pitch). "span_similarity" is a {n}x{n} matrix: row i / column j = mean encoder cosine similarity between span i and span j (same order as code_spans). Use it to decide which adjacent spans belong to one section (high similarity) and which separate sections repeat the same material (high similarity, apart in time).

Task:
- Merge adjacent spans into sections. Sections typically last 10-60 s, and a track usually has 5-15 of them.
- Give sections that repeat the same musical material the same single-letter label (A, B, C, ...) and different material different letters. Use as few letters as the evidence supports.
- Label the whole track, except silence at the very start or end. Section boundaries must be at span boundaries from the JSON.
""" + TAIL


def reference(track_id):
    for f in ("textfile1_uppercase.txt", "textfile2_uppercase.txt"):
        p = SAL / "salami-data-public" / "annotations" / track_id / "parsed" / f
        if p.exists():
            rows = [l.split("\t") for l in p.read_text().splitlines() if "\t" in l]
            rows = [(float(t), lab.strip()) for t, lab in rows]
            return [(a, b, lab.rstrip("'")) for (a, lab), (b, _) in zip(rows, rows[1:]) if b > a and lab.lower() not in ("silence", "end")]
    return None


def cmd_build():
    import dasheng
    import librosa
    import torch

    model = dasheng.dasheng_base().eval().cuda()
    for mp3 in sorted((SAL / "audio_ia").glob("*.mp3"), key=lambda p: int(p.stem)):
        ref = reference(mp3.stem)
        if not ref:
            continue
        y, _ = librosa.load(str(mp3), sr=SR, mono=True)
        n = int(len(y) / SR / STEP)
        if n < 60 or n > 600:
            print("skip", mp3.stem, n, "s")
            continue
        frames = []
        with torch.no_grad():
            for a in range(0, len(y), 10 * SR):
                seg = y[a:a + 10 * SR]
                if len(seg) < SR // 2:
                    break
                frames.append(model(torch.from_numpy(seg).float().cuda()[None])[0].cpu().numpy())
        frames = np.concatenate(frames)
        t = (np.arange(len(frames)) + 0.5) * 0.04
        feat = np.stack([frames[(t >= i * STEP) & (t < (i + 1) * STEP)].mean(0) for i in range(n)])
        mel = step_logmel(y, SR, STEP)
        names = sorted({l for _, _, l in ref})
        grid = np.full(n, -1)
        for a, b, l in ref:
            grid[int(round(a / STEP)):min(n, int(round(b / STEP)))] = names.index(l)
        bounds = sorted({round(x, 2) for a, b, _ in ref for x in (a, b)})
        payload, spans, _ = build_payload(feat, mel, K, 1, 3, STEP * 1000, f"music recording, {n} s, 1 s per step")
        write_window(BASE / mp3.stem, payload, PROMPT.replace("{n}", str(len(spans))).replace("{dur}", str(n)),
                     feat=feat.astype(np.float16), ref=grid, bounds=np.array(bounds))
        print(mp3.stem, f"{n}s sections={len(ref)} types={len(names)} spans={len(spans)}", flush=True)
    print("BUILD_DONE")


def dirs():
    return sorted(d.parent for d in BASE.glob("*/spans.json"))


def novelty_peaks(feat, count, half=8):
    """Foote novelty: checkerboard kernel along the diagonal of the self-similarity matrix; top `count` peaks."""
    f = feat - feat.mean(0)
    f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-9
    s = f @ f.T
    n = len(s)
    g = np.exp(-0.5 * (np.arange(-half, half) + 0.5) ** 2 / (half / 2) ** 2)
    kern = np.outer(g, g) * np.outer(np.sign(np.arange(-half, half) + 0.5), np.sign(np.arange(-half, half) + 0.5))
    pad = np.pad(s, half, mode="edge")
    nov = np.array([(pad[i:i + 2 * half, i:i + 2 * half] * kern).sum() for i in range(n)])
    peaks = [i for i in range(1, n - 1) if nov[i] >= nov[i - 1] and nov[i] >= nov[i + 1]]
    return sorted(sorted(peaks, key=lambda i: -nov[i])[:count])


def cmd_eval():
    from scipy.ndimage import uniform_filter1d
    from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi

    rows = []
    for d in dirs():
        units = parse_units_s(d / RAW)
        if not units:
            continue
        arr = np.load(d / "arrays.npz")
        ref, refb, n = arr["ref"], arr["bounds"].tolist(), len(arr["ref"])
        feat = arr["feat"].astype(np.float32)
        hyp, names = grid_labels(units, n, STEP)
        spans = json.loads((d / "spans.json").read_text())["code_spans"]
        code = np.full(n, -1)
        for s in spans:
            code[int(round(s["start_s"] / STEP)):int(round(s["end_s"] / STEP))] = int(s["code"][1:])
        inner = [b for b in refb if 2 < b < n - 2]          # the first and last boundary are trivial
        llm_b = [b for b in sorted({x for a, b, _ in units for x in (a, b)}) if 2 < b < n - 2]
        code_b = [s["start_s"] for s in spans if 2 < s["start_s"] < n - 2]
        nov_b = [float(i) for i in novelty_peaks(feat, len(inner))]
        lab = ref >= 0
        both = lab & (hyp >= 0)
        if both.sum() < 20:
            continue
        k_true = len(set(ref[lab].tolist()))
        ward = np.full(n, -1)
        ward[lab] = ward_labels(uniform_filter1d(feat, 9, axis=0)[lab], k_true)
        row = {}
        for key, b in (("llm", llm_b), ("codes", code_b), ("novelty", nov_b)):
            p, r, f1 = boundary_prf(b, inner, 3.0)
            row.update({f"{key}_p": p, f"{key}_r": r, f"{key}_f": f1, f"{key}_nb": len(b)})
        row.update(nb_ref=len(inner), llm_nmi=nmi(ref[both], hyp[both]), llm_ari=ari(ref[both], hyp[both]),
                   codes_nmi=nmi(ref[both], code[both]), codes_ari=ari(ref[both], code[both]),
                   ward_nmi=nmi(ref[both], ward[both]), ward_ari=ari(ref[both], ward[both]),
                   kept=both.sum() / lab.sum(), types_llm=len(names), types_true=k_true)
        rows.append(row)
    if not rows:
        print("music: no answers yet")
        return
    m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    m["n"] = len(rows)
    m["llm_nmi_better_than_ward"] = float(np.mean([r["llm_nmi"] > r["ward_nmi"] for r in rows]))
    print(f"\n== music structure: {len(rows)} tracks (boundary tolerance 3 s)")
    print(f"   {'':<40} {'P':>5} {'R':>5} {'F1':>5} {'boundaries':>10}")
    for key, name in (("llm", "LLM"), ("codes", "code spans given"), ("novelty", "novelty peaks, true count given")):
        print(f"   {name:<40} {m[key + '_p']:>5.2f} {m[key + '_r']:>5.2f} {m[key + '_f']:>5.2f} {m[key + '_nb']:>10.1f}")
    print(f"   reference boundaries per track {m['nb_ref']:.1f}")
    print(f"   section-label agreement on the frames the LLM labelled (NMI / ARI): LLM {m['llm_nmi']:.3f}/{m['llm_ari']:.3f} | codes given {m['codes_nmi']:.3f}/{m['codes_ari']:.3f} | "
          f"Ward true K, 9 s smoothing {m['ward_nmi']:.3f}/{m['ward_ari']:.3f}")
    print(f"   LLM NMI above Ward in {m['llm_nmi_better_than_ward']:.2f} of tracks; frames labelled {m['kept']:.2f}; section types LLM {m['types_llm']:.1f} vs true {m['types_true']:.1f}")
    (HERE / "out" / f"task_music_{RAW[:-4]}.json").write_text(json.dumps(m, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        cmd_build()
    elif sys.argv[1] == "label":
        label_dirs(dirs(), int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    else:
        cmd_eval()
