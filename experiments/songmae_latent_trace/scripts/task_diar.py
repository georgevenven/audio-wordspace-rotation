"""Speaker diarization (VoxConverse dev) with the birdsong stage-1 recipe.

  build            pick 60 s excerpts, embed with two frozen encoders, write spans.json + prompt
  label [workers]  run the LLM
  eval             diarization error and like-for-like speaker confusion against no-LLM clustering

Encoders: wavlm_sv = WavLM base+ with speaker-verification head (trained with speaker labels on VoxCeleb);
          wavlm_ssl = WavLM base+ self-supervised only, layer 4, mean over the same 1.5 s window.
Run with python -I (reads downloaded data).
"""
import glob
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tasks_common import RAW, DATA, HERE, TAIL, build_payload, grid_labels, hungarian_hits, label_dirs, parse_units_s, step_logmel, ward_labels, ward_silhouette, write_window

BASE = HERE / "tasks" / "diar"
SR, EXC, STEP, WIN, GRID = 16000, 60.0, 0.25, 1.5, 0.05
K, N_REC = 8, 40
ENCODERS = ("wavlm_sv", "wavlm_ssl")

PROMPT = """You are doing speaker diarization: deciding who speaks when in a 60-second excerpt of a recording with several speakers (for example a debate, an interview or a news programme). Segment the excerpt into speaker turns and give each turn a speaker label.

One input is attached: spans.json. There is NO audio or image input. "code_spans" is a discrete code from k-means over the embeddings of a frozen speech encoder, computed on 1.5 s of audio around each 0.25 s step: consecutive spans with start_s/end_s (seconds), an arbitrary code id (c0..c7; same id = similar encoder state, but one speaker is often split across several codes, and two speakers can share a code), mean_level (z-scored loudness; clearly negative values are usually pauses, silence or quiet background) and peak_mel_bin (0-127, higher = higher pitch). "span_similarity" is a {n}x{n} matrix: row i / column j = mean encoder cosine similarity between span i and span j (same order as code_spans). Spans spoken by the same person have high similarity even when they are far apart in time.

Task:
- Merge adjacent spans that belong to the same speaker into one turn. Give all turns of the same speaker the same single-letter label (A, B, C, ...) and different speakers different letters. Use as few speakers as the evidence supports; most excerpts have 2 to 5.
- Do not label silence, music, noise or applause as a turn. Short pauses inside one speaker's turn stay part of that turn.
- Turn boundaries must be at span boundaries from the JSON.
""" + TAIL


def reference_grid(starts, ends, speakers, t0):
    """Per 0.05 s frame: speaker index, -1 = no speech, -2 = overlapped speech. Also boundary times."""
    n = int(EXC / GRID)
    names = sorted(set(speakers))
    count, who, bounds = np.zeros(n, int), np.full(n, -1), []
    for s, e, sp in zip(starts, ends, speakers):
        a, b = s - t0, e - t0
        if b <= 0 or a >= EXC:
            continue
        bounds += [x for x in (a, b) if 0 < x < EXC]
        i, j = max(0, int(round(a / GRID))), min(n, int(round(b / GRID)))
        count[i:j] += 1
        who[i:j] = names.index(sp)
    who[count > 1] = -2
    return who, bounds


def cmd_build():
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from transformers import AutoFeatureExtractor, WavLMForXVector, WavLMModel

    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval().cuda()
    ssl = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").eval().cuda()
    n_steps, done = int(EXC / STEP), 0
    for path in sorted(glob.glob(str(DATA / "voxconverse" / "data" / "dev-*.parquet"))):
        pf = pq.ParquetFile(path)
        for ri, batch in enumerate(pf.iter_batches(batch_size=1)):
            if done >= N_REC:
                break
            row = batch.to_pylist()[0]
            y, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            y = y.mean(1) if y.ndim > 1 else y
            assert sr == SR
            dur = len(y) / SR
            pick = None
            for t0 in np.arange(0, dur - EXC + 1e-6, 30.0):
                who, bounds = reference_grid(row["timestamps_start"], row["timestamps_end"], row["speakers"], t0)
                per = np.bincount(who[who >= 0], minlength=1) * GRID
                if (per >= 5.0).sum() >= 2:
                    pick = (float(t0), who, bounds)
                    break
            if pick is None:
                continue
            t0, who, bounds = pick
            name = f"{Path(path).stem.split('-of-')[0]}_r{ri:02d}"
            x = y[int(t0 * SR):int((t0 + EXC) * SR)]
            pad = int((WIN - STEP) / 2 * SR)
            xp = np.pad(x, (pad, pad))
            wins = np.stack([xp[int(i * STEP * SR):int(i * STEP * SR) + int(WIN * SR)] for i in range(n_steps)])
            with torch.no_grad():
                emb = []
                for b in range(0, n_steps, 48):
                    inp = fe(list(wins[b:b + 48]), sampling_rate=SR, return_tensors="pt", padding=True)
                    emb.append(sv(**{k: v.cuda() for k, v in inp.items()}).embeddings.cpu().numpy())
                inp = fe(x, sampling_rate=SR, return_tensors="pt")
                hs = ssl(**{k: v.cuda() for k, v in inp.items()}, output_hidden_states=True).hidden_states[4][0].cpu().numpy()
            t = (np.arange(len(hs)) + 0.5) * 0.02
            feats = {"wavlm_sv": np.concatenate(emb),
                     "wavlm_ssl": np.stack([hs[(t >= i * STEP - (WIN - STEP) / 2) & (t < i * STEP + (WIN + STEP) / 2)].mean(0) for i in range(n_steps)])}
            mel = step_logmel(x, SR, STEP)
            for enc in ENCODERS:
                payload, spans, _ = build_payload(feats[enc], mel, K, 2, 3, STEP * 1000, "multi-speaker recording, 60 s excerpt, 0.25 s per step")
                write_window(BASE / enc / name, payload, PROMPT.replace("{n}", str(len(spans))),
                             feat=feats[enc].astype(np.float16), ref=who, bounds=np.array(bounds), t0=t0,
                             level=(mel - mel.mean()).mean(0) / mel.std())
            done += 1
            print(done, name, f"t0={t0:.0f}s speakers={len(set(who[who >= 0].tolist()))} spans={len(spans)}", flush=True)
    print("BUILD_DONE", done)


def dirs(enc=None):
    return sorted(d.parent for d in BASE.glob(f"{enc or '*'}/*/spans.json"))


def cmd_eval():
    out = {}
    for enc in ENCODERS:
        rows = []
        for d in dirs(enc):
            units = parse_units_s(d / RAW)
            if not units:
                continue
            arr = np.load(d / "arrays.npz")
            ref, n = arr["ref"], len(arr["ref"])
            hyp, names = grid_labels(units, n, GRID)
            collar = np.zeros(n, bool)
            for b in arr["bounds"]:
                collar[max(0, int(round((b - 0.25) / GRID))):int(round((b + 0.25) / GRID))] = True
            speech, nonspeech = (ref >= 0) & ~collar, (ref == -1) & ~collar
            total = speech.sum()
            both = speech & (hyp >= 0)
            if total == 0 or both.sum() < 20:
                continue
            miss, fa = (speech & (hyp < 0)).sum(), (nonspeech & (hyp >= 0)).sum()
            conf = both.sum() - hungarian_hits(hyp[both], ref[both])
            # no-LLM references on the same step embeddings; every 0.25 s step covers 5 grid frames
            feat = arr["feat"].astype(np.float32)
            step_of = np.minimum((np.arange(n) * GRID / STEP).astype(int), len(feat) - 1)
            step_speech = np.array([speech[step_of == s].any() for s in range(len(feat))])
            k_true = len(set(ref[speech].tolist()))
            x = feat[step_speech]
            x = x - x.mean(0)
            full = np.full(len(feat), -1)

            def on_grid(lab):
                f = full.copy()
                f[step_speech] = lab
                return f[step_of]

            code = np.full(n, -1)
            for s in json.loads((d / "spans.json").read_text())["code_spans"]:
                code[int(round(s["start_s"] / GRID)):int(round(s["end_s"] / GRID))] = int(s["code"][1:])
            cand = {"codes": code, "ward_true": on_grid(ward_labels(x, k_true)), "ward_sil": on_grid(ward_silhouette(x))}
            same = {k: 1 - hungarian_hits(v[both], ref[both]) / both.sum() for k, v in cand.items()}
            oracle_vad = {k: 1 - hungarian_hits(v[speech], ref[speech]) / total for k, v in cand.items() if k != "codes"}
            rows.append(dict(der=(miss + fa + conf) / total, miss=miss / total, fa=fa / total, conf=conf / total,
                             llm_same=conf / both.sum(), codes_same=same["codes"], ward_true_same=same["ward_true"], ward_sil_same=same["ward_sil"],
                             ward_true_oracle_vad=oracle_vad["ward_true"], ward_sil_oracle_vad=oracle_vad["ward_sil"],
                             speakers_llm=len(names), speakers_true=k_true, exact_count=float(len(names) == k_true)))
        if not rows:
            print(enc, "no answers yet")
            continue
        m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        m["n"] = len(rows)
        m["llm_better_than_ward_true"] = float(np.mean([r["llm_same"] < r["ward_true_same"] for r in rows]))
        out[enc] = m
        print(f"\n== diarization, {enc}: {len(rows)} excerpts")
        print(f"   LLM diarization error {m['der']:.3f} = missed speech {m['miss']:.3f} + false alarm {m['fa']:.3f} + speaker confusion {m['conf']:.3f}")
        print(f"   speaker confusion on the frames the LLM labelled (same frames for all): LLM {m['llm_same']:.3f} | codes given {m['codes_same']:.3f} | "
              f"Ward true K {m['ward_true_same']:.3f} | Ward silhouette K {m['ward_sil_same']:.3f}")
        print(f"   LLM lower confusion than Ward(true K) in {m['llm_better_than_ward_true']:.2f} of excerpts")
        print(f"   clustering with the true speech mask, all speech frames: Ward true K {m['ward_true_oracle_vad']:.3f} | Ward silhouette K {m['ward_sil_oracle_vad']:.3f}")
        print(f"   speakers: LLM {m['speakers_llm']:.1f} vs true {m['speakers_true']:.1f}; exact count in {m['exact_count']:.2f} of excerpts")
    (HERE / "out" / f"task_diar_{RAW[:-4]}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        cmd_build()
    elif sys.argv[1] == "label":
        label_dirs(dirs(), int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    else:
        cmd_eval()
