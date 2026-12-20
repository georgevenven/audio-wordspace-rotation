"""Encoder axis of the encoder-by-LLM matrix: the 32 birdsong benchmark windows, described by different
frozen encoders, with everything else identical (window-local k-means codes, spans, prompt, scoring).

  build          embed each window with each encoder and write enc_axis/<encoder>/<window>/spans.json + prompt
  label [n]      DeepSeek (opencode) on every payload without an answer
  eval           per encoder and per LLM answer file: LLM vs the codes it was given vs Ward on the same frames

Encoders (all frozen, none trained on these birds' labels):
  songmae   SongMAE base, layer 6, 5 ms frames (bird song, self-supervised)
  mel       no encoder: the 128-bin log-mel frames themselves, 5 ms
  dasheng   Dasheng base, 40 ms frames (general audio, self-supervised)
  hubert    HuBERT base, layer 9, 20 ms (speech, self-supervised)
  wavlm     WavLM base+, layer 9, 20 ms (speech, self-supervised)
  whisper   Whisper base encoder, last layer, 20 ms (speech recognition, supervised)
Coarser encoders are repeated onto the 5 ms grid so spans, prompt and scoring do not change.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tasks_common import RAW, build_payload, label_dirs, parse_units_s, ward_labels, write_window
from llm_axis import MULTI, windows
from multi import PROMPT, SPECIES

BASE = HERE / "enc_axis"
WAVS = Path("/media/george-vengrovski/disk2/raw_data/wav_files_canary_zf_bf_songmae")
ENCODERS = ("songmae", "mel", "dasheng", "hubert", "wavlm", "whisper")
T, MS, K = 1000, 5.0, 16
DEV = os.environ.get("ENC_DEVICE", "cpu")


def to_grid(feat, period_ms):
    idx = np.minimum(((np.arange(T) * MS + MS / 2) / period_ms).astype(int), len(feat) - 1)
    return feat[idx]


def cmd_build():
    import dasheng
    import librosa
    import torch
    from transformers import AutoFeatureExtractor, HubertModel, WavLMModel, WhisperFeatureExtractor, WhisperModel

    dash = dasheng.dasheng_base().eval().to(DEV)
    fe = AutoFeatureExtractor.from_pretrained("facebook/hubert-base-ls960")
    hub = HubertModel.from_pretrained("facebook/hubert-base-ls960").eval().to(DEV)
    wav = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").eval().to(DEV)
    wfe = WhisperFeatureExtractor.from_pretrained("openai/whisper-base")
    whi = WhisperModel.from_pretrained("openai/whisper-base").eval().to(DEV)
    for d in windows():
        sp, bird, stem = d.relative_to(MULTI).parts
        arr = np.load(d / "arrays.npz")
        s, spec = int(arr["start"]), arr["spec"].astype(np.float32)
        y, _ = librosa.load(str(WAVS / sp / f"{stem}.wav"), sr=16000, mono=True, offset=s * MS / 1000, duration=5.0)
        y = np.pad(y, (0, max(0, 80000 - len(y))))
        with torch.no_grad():
            x = torch.from_numpy(y).float().to(DEV)[None]
            inp = fe(y, sampling_rate=16000, return_tensors="pt")["input_values"].to(DEV)
            w = wfe(y, sampling_rate=16000, return_tensors="pt")["input_features"].to(DEV)
            feats = {
                "songmae": arr["feat6"].astype(np.float32),
                "mel": spec.T.copy(),
                "dasheng": to_grid(dash(x)[0].cpu().numpy(), 40.0),
                "hubert": to_grid(hub(inp, output_hidden_states=True).hidden_states[9][0].cpu().numpy(), 20.0),
                "wavlm": to_grid(wav(inp, output_hidden_states=True).hidden_states[9][0].cpu().numpy(), 20.0),
                "whisper": to_grid(whi.encoder(w).last_hidden_state[0, :250].cpu().numpy(), 20.0),
            }
        cfg = SPECIES[sp]
        line = []
        for enc in ENCODERS:
            payload, spans, _ = build_payload(feats[enc], spec, K, 5, 6, MS, f"{cfg['name']}, 5.0 s window, 5 ms per frame")
            write_window(BASE / enc / "__".join((sp, bird, stem)), payload,
                         PROMPT.format(name=cfg["name"], n=len(spans), unit=cfg["unit"], prior=cfg["prior"]),
                         feat=feats[enc].astype(np.float16), annot=arr["annot"])
            line.append(f"{enc}={len(spans)}")
        print(stem, " ".join(line), flush=True)
    print("BUILD_DONE")


def dirs(enc="*"):
    return sorted(p.parent for p in BASE.glob(f"{enc}/*/spans.json"))


def cmd_eval():
    from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi

    out = {}
    print(f"answers: {RAW}")
    print(f"{'encoder':<9} {'n':>3} | {'LLM NMI/ARI':>12} | {'codes given':>12} | {'Ward true K':>12} | {'IoU':>4} | {'spans':>5} | LLM > Ward | NMI bf / zf / canary")
    for enc in ENCODERS:
        rows, by_sp = [], {}
        for d in dirs(enc):
            units = parse_units_s(d / RAW)
            if not units:
                continue
            arr = np.load(d / "arrays.npz")
            annot, feat = arr["annot"], arr["feat"].astype(np.float32)
            llm = np.full(T, -1)
            names = sorted({l for _, _, l in units})
            for a, b, l in units:
                llm[max(0, int(round(a * 1000 / MS))):min(T, int(round(b * 1000 / MS)))] = names.index(l)
            spans = json.loads((d / "spans.json").read_text())["code_spans"]
            code = np.full(T, -1)
            for s in spans:
                code[int(round(s["start_s"] * 1000 / MS)):int(round(s["end_s"] * 1000 / MS))] = int(s["code"][1:])
            voiced = annot >= 0
            both = voiced & (llm >= 0)
            if both.sum() < 30 or len(set(annot[voiced].tolist())) < 2:
                continue
            ward = np.full(T, -1)
            ward[voiced] = ward_labels(feat[voiced], len(set(annot[voiced].tolist())))
            r = dict(llm_nmi=nmi(annot[both], llm[both]), llm_ari=ari(annot[both], llm[both]),
                     code_nmi=nmi(annot[both], code[both]), code_ari=ari(annot[both], code[both]),
                     ward_nmi=nmi(annot[both], ward[both]), ward_ari=ari(annot[both], ward[both]),
                     iou=both.sum() / (voiced | (llm >= 0)).sum(), spans=len(spans))
            rows.append(r)
            by_sp.setdefault(d.name.split("__")[0], []).append(r["llm_nmi"])
        if not rows:
            continue
        m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        m.update(n=len(rows), llm_beats_ward=float(np.mean([r["llm_nmi"] > r["ward_nmi"] for r in rows])),
                 by_species={k: float(np.mean(v)) for k, v in by_sp.items()})
        out[enc] = m
        sp = " / ".join(f"{np.mean(by_sp[k]):.2f}" if k in by_sp else "  - " for k in ("bf", "zf", "canary"))
        print(f"{enc:<9} {len(rows):>3} | {m['llm_nmi']:.3f}/{m['llm_ari']:.3f}  | {m['code_nmi']:.3f}/{m['code_ari']:.3f}  | {m['ward_nmi']:.3f}/{m['ward_ari']:.3f}  | "
              f"{m['iou']:.2f} | {m['spans']:>5.1f} | {m['llm_beats_ward']:>10.2f} | {sp}")
    (HERE / "out" / f"enc_axis_{RAW[:-4]}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        cmd_build()
    elif sys.argv[1] == "label":
        label_dirs(dirs(), int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    else:
        cmd_eval()
