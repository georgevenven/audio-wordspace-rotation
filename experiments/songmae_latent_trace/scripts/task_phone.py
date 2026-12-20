"""Phone segmentation and per-utterance phone typing (LibriSpeech dev-clean, forced-alignment reference).

  build            pick short utterances, embed with HuBERT base layer 9 (20 ms frames), write spans.json + prompt
  label [workers]  run the LLM
  eval             boundary scores and frame label agreement against no-LLM references
Run with python -I (reads downloaded data).
"""
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tasks_common import RAW, DATA, HERE, TAIL, boundary_prf, build_payload, grid_labels, label_dirs, parse_units_s, step_logmel, ward_labels, write_window

BASE = HERE / "tasks" / "phone"
SR, STEP, K, N_UTT, N_FIT = 16000, 0.02, 32, 40, 60
SIL = {"", "sil", "sp", "spn"}

PROMPT = """You are segmenting a short English utterance ({dur} s) into phones: the individual speech sounds, single vowels and single consonants. Segment the utterance into phone units and give each unit a type label.

One input is attached: spans.json. There is NO audio, text or image input. "code_spans" is a discrete code from k-means over the frames of a frozen speech encoder (20 ms per frame): consecutive spans with start_s/end_s (seconds), an arbitrary code id (c0..c31; same id = similar encoder state, but one phone is often split across several codes, and different phones can share a code), mean_level (z-scored loudness; clearly negative values are usually silence or pauses) and peak_mel_bin (0-127, higher = higher pitch). "span_similarity" is a {n}x{n} matrix: row i / column j = mean encoder cosine similarity between span i and span j (same order as code_spans). Use it to decide which adjacent spans belong to the same phone (high similarity) and which separate units are the same speech sound occurring again (high similarity, apart in time).

Task:
- Merge adjacent spans into phone units. A phone typically lasts 30-200 ms; speech has roughly 10-15 phones per second. Do not label silence or pauses as units.
- Give units that are the same speech sound the same label and different sounds different labels. Use single capital letters A-Z, then lower-case letters if you need more than 26. The letters are arbitrary: do not try to guess which English sound a unit is.
- Unit boundaries must be at span boundaries from the JSON.
""" + TAIL


def load_rows():
    import pyarrow.parquet as pq

    return pq.read_table(str(DATA / "librispeech_alignments" / "data" / "dev_clean-00000-of-00001.parquet"),
                         columns=["id", "audio", "phonemes"]).to_pylist()


def cmd_build():
    import soundfile as sf
    import torch
    from transformers import AutoFeatureExtractor, HubertModel

    fe = AutoFeatureExtractor.from_pretrained("facebook/hubert-base-ls960")
    hub = HubertModel.from_pretrained("facebook/hubert-base-ls960").eval().cuda()

    def embed(row):
        y, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        assert sr == SR
        with torch.no_grad():
            inp = fe(y, sampling_rate=SR, return_tensors="pt")
            h = hub(inp["input_values"].cuda(), output_hidden_states=True).hidden_states[9][0].cpu().numpy()
        return y, h

    rows = sorted(load_rows(), key=lambda r: r["id"])
    chosen, seen, rest = [], set(), []
    for r in rows:
        dur = r["phonemes"][-1]["end"] if r["phonemes"] else 0
        spk = r["id"].split("-")[0]
        if 2.0 <= dur <= 3.2 and spk not in seen and len(chosen) < N_UTT:
            chosen.append(r)
            seen.add(spk)
        else:
            rest.append(r)
    rng = np.random.default_rng(0)
    fit = np.concatenate([embed(rest[i])[1] for i in rng.permutation(len(rest))[:N_FIT]])
    print("utterances", len(chosen), "| code-fit frames", len(fit), flush=True)
    for r in chosen:
        y, h = embed(r)
        mel = step_logmel(y, SR, STEP)
        n = min(len(h), mel.shape[1])
        ref, names = np.full(n, -1), sorted({p["phoneme"].rstrip("012") for p in r["phonemes"]} - SIL)
        bounds = set()
        for p in r["phonemes"]:
            ph = p["phoneme"].rstrip("012")
            if ph in SIL:
                continue
            ref[int(round(p["start"] / STEP)):int(round(p["end"] / STEP))] = names.index(ph)
            bounds |= {round(p["start"], 3), round(p["end"], 3)}
        payload, spans, _ = build_payload(h[:n], mel, K, 1, 2, STEP * 1000, f"English utterance, {n * STEP:.2f} s, 20 ms per frame", fit=fit)
        write_window(BASE / r["id"], payload, PROMPT.replace("{n}", str(len(spans))).replace("{dur}", f"{n * STEP:.1f}"),
                     feat=h[:n].astype(np.float16), ref=ref, bounds=np.array(sorted(bounds)))
        print(r["id"], f"{n * STEP:.2f}s phones={len(bounds) - 1} types={len(names)} spans={len(spans)}", flush=True)
    print("BUILD_DONE")


def dirs():
    return sorted(d.parent for d in BASE.glob("*/spans.json"))


def r_value(p, r):
    if p == 0:
        return 0.0
    os_ = r / p - 1
    return 1 - (np.sqrt((1 - r) ** 2 + os_ ** 2) + abs((-os_ + r - 1) / np.sqrt(2))) / 2


def cmd_eval(out_name=RAW, quiet=False):
    from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi

    rows = []
    for d in dirs():
        units = parse_units_s(d / out_name)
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
        llm_b = sorted({round(x, 3) for a, b, _ in units for x in (a, b)})
        code_b = sorted({round(s["start_s"], 3) for s in spans} | {round(spans[-1]["end_s"], 3)})
        # peak picking on the distance between neighbouring frames, given the true number of boundaries
        f = feat - feat.mean(0)
        f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-9
        dist = 1 - (f[1:] * f[:-1]).sum(1)
        peaks = [i for i in range(len(dist)) if dist[i] >= dist[max(0, i - 1)] and dist[i] >= dist[min(len(dist) - 1, i + 1)]]
        peaks = sorted(sorted(peaks, key=lambda i: -dist[i])[:len(refb)])
        peak_b = [(i + 1) * STEP for i in peaks]
        voiced = ref >= 0
        both = voiced & (hyp >= 0)
        if both.sum() < 20:
            continue
        k_true = len(set(ref[voiced].tolist()))
        ward = np.full(n, -1)
        ward[voiced] = ward_labels(feat[voiced], k_true)
        row = {}
        for key, b in (("llm", llm_b), ("codes", code_b), ("peaks", peak_b)):
            p, r, f1 = boundary_prf(b, refb, 0.02)
            row.update({f"{key}_p": p, f"{key}_r": r, f"{key}_f": f1, f"{key}_rval": r_value(p, r), f"{key}_nb": len(b)})
        row.update(nb_ref=len(refb), llm_nmi=nmi(ref[both], hyp[both]), llm_ari=ari(ref[both], hyp[both]),
                   codes_nmi=nmi(ref[both], code[both]), codes_ari=ari(ref[both], code[both]),
                   ward_nmi=nmi(ref[both], ward[both]), ward_ari=ari(ref[both], ward[both]),
                   kept=both.sum() / voiced.sum(), types_llm=len(names), types_true=k_true)
        rows.append(row)
    if not rows:
        print("phone: no answers yet")
        return None
    m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    m["n"] = len(rows)
    if not quiet:
        print(f"\n== phone segmentation: {len(rows)} utterances (boundary tolerance 20 ms)")
        print(f"   {'':<34} {'P':>5} {'R':>5} {'F1':>5} {'R-val':>6} {'boundaries':>10}")
        for key, name in (("llm", "LLM"), ("codes", "code spans given"), ("peaks", "peak picking, true count given")):
            print(f"   {name:<34} {m[key + '_p']:>5.2f} {m[key + '_r']:>5.2f} {m[key + '_f']:>5.2f} {m[key + '_rval']:>6.2f} {m[key + '_nb']:>10.1f}")
        print(f"   reference boundaries per utterance {m['nb_ref']:.1f}")
        print(f"   phone-type agreement on the frames the LLM labelled (NMI / ARI): LLM {m['llm_nmi']:.3f}/{m['llm_ari']:.3f} | codes given {m['codes_nmi']:.3f}/{m['codes_ari']:.3f} | "
              f"Ward true K {m['ward_nmi']:.3f}/{m['ward_ari']:.3f}")
        print(f"   speech frames labelled {m['kept']:.2f}; types LLM {m['types_llm']:.1f} vs true {m['types_true']:.1f}")
        (HERE / "out" / f"task_phone_{RAW[:-4]}.json").write_text(json.dumps(m, indent=1))
    return m


if __name__ == "__main__":
    if sys.argv[1] == "build":
        cmd_build()
    elif sys.argv[1] == "label":
        label_dirs(dirs(), int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    else:
        cmd_eval()
