"""Prepare 35-word Speech Commands v0.02 + eSpeak NG synthetic HuBERT Base features
for Run 4's Synthetic-TTS Capacity Curve (V = 4 -> 10 -> 20 -> 35).

Saves tts_capacity_acoustics.npz and tts_capacity_meta.json under overnight_bf16/.
Zero real human speech is used to construct prototypes.
"""
import glob
import io
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

OVERNIGHT_DIR = Path(__file__).resolve().parent
ROOT = OVERNIGHT_DIR.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "compass"))
sys.path.insert(0, str(OVERNIGHT_DIR))

from common import H, rank
from common_overnight import CAPACITY_WORDS_35
import features as hubert
import speech

PARQUET_GLOB = str(ROOT / "spoken_digits/cache/data/test/*.parquet")
OUT_NPZ = OVERNIGHT_DIR / "tts_capacity_acoustics.npz"
OUT_META = OVERNIGHT_DIR / "tts_capacity_meta.json"


def load_human_35(per_word=20, seed=20261221):
    files = sorted(glob.glob(PARQUET_GLOB))
    assert len(files) == 6, f"Expected 6 parquet shards, found {len(files)}"
    word_set = set(CAPACITY_WORDS_35)
    word_to_idx = {w: i for i, w in enumerate(CAPACITY_WORDS_35)}

    clips = {}
    meta = {}
    seen_sha = set()
    for fpath in files:
        pf = pq.ParquetFile(fpath)
        tbl = pf.read(columns=["audio", "label", "file", "speaker_id", "utterance_id"])
        for row in tbl.to_pylist():
            word = row["label"]
            if word not in word_set:
                continue
            raw = row["audio"]["bytes"]
            sha = H(raw)
            if sha in seen_sha:
                continue
            y, sr = sf.read(io.BytesIO(raw), dtype="float32")
            if sr != 16000 or y.ndim != 1 or not (500 <= len(y) <= 16000):
                continue
            if not np.isfinite(y).all() or float(np.max(np.abs(y))) <= 0.0001:
                continue
            seen_sha.add(sha)
            key = rank("sc35-clip", sha + row["file"])[:24]
            assert key not in clips
            clips[key] = y
            meta[key] = dict(
                word=word,
                label=word_to_idx[word],
                speaker=row["speaker_id"],
                file=row["file"],
                sha=sha,
            )

    # Select `per_word` clips per word prioritizing distinct speakers
    rng = np.random.default_rng(seed)
    by_word_spk = defaultdict(lambda: defaultdict(list))
    for k, m in sorted(meta.items()):
        by_word_spk[m["word"]][m["speaker"]].append(k)

    spk_used = Counter()
    chosen_keys = []
    chosen_meta = []
    for w_idx, w in enumerate(CAPACITY_WORDS_35):
        spks = sorted(by_word_spk[w].keys())
        rng.shuffle(spks)
        spks.sort(key=lambda s: spk_used[s])
        assert len(spks) >= per_word, (w, len(spks))
        for s in spks[:per_word]:
            ks = sorted(by_word_spk[w][s])
            k = ks[int(rng.integers(len(ks)))]
            chosen_keys.append(k)
            chosen_meta.append(dict(key=k, **meta[k]))
            spk_used[s] += 1

    print(
        f"Selected {len(chosen_keys)} human clips ({per_word}/word x {len(CAPACITY_WORDS_35)} words, "
        f"{len(set(m['speaker'] for m in chosen_meta))} distinct speakers)",
        flush=True,
    )
    return {k: clips[k] for k in chosen_keys}, chosen_meta


@torch.inference_mode()
def extract_hubert_dict(model, wav_dict, device):
    by_length = defaultdict(list)
    for k in sorted(wav_dict.keys()):
        y = hubert.normalize(wav_dict[k])
        by_length[len(y)].append((k, y))
    bank = {}
    for _, items in sorted(by_length.items()):
        for i in range(0, len(items), 16):
            keys, batch = zip(*items[i : i + 16])
            inp = torch.as_tensor(np.stack(batch), device=device)
            v = model.extract_features(inp, num_layers=9)[0][-1]
            codes = hubert.pool(v.cpu().numpy())
            assert codes.shape == (len(keys), 2304)
            for k, z in zip(keys, codes, strict=True):
                bank[k] = z
    return bank


def main():
    if OUT_NPZ.exists() and OUT_META.exists():
        print(f"Already exists: {OUT_NPZ}, skipping extraction.", flush=True)
        return

    t0 = time.monotonic()
    # 1. Synthesize 35 words x 36 eSpeak NG clips = 1,260 synthetic prototypes
    speech.LEX = CAPACITY_WORDS_35
    synth_wavs, synth_meta = speech.dictionary()
    assert len(synth_wavs) == len(CAPACITY_WORDS_35) * 36
    print(f"Synthesized {len(synth_wavs)} eSpeak NG clips in {time.monotonic()-t0:.1f}s", flush=True)

    # 2. Load 700 balanced human test clips (20/word)
    human_wavs, human_meta = load_human_35(per_word=20)

    # 3. Extract frozen HuBERT Base (layer 9) features
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert hubert.hashfile(hubert.HUBERT) == hubert.MODEL_HASH
    model = hubert.wav2vec2_model(**hubert.HUBERT_BASE._params)
    model.load_state_dict(torch.load(hubert.HUBERT, map_location="cpu", weights_only=True), strict=True)
    model = model.eval().requires_grad_(False).to(device)

    synth_feats = extract_hubert_dict(model, synth_wavs, device)
    human_feats = extract_hubert_dict(model, human_wavs, device)

    prototypes = hubert.unit(
        np.stack(
            [
                np.mean([synth_feats[k] for k in sorted(synth_feats) if synth_meta[k]["word"] == w], axis=0)
                for w in CAPACITY_WORDS_35
            ]
        )
    ).astype(np.float32)

    keys = [m["key"] for m in human_meta]
    labels = np.array([m["label"] for m in human_meta], dtype=np.int64)
    speakers = np.array([m["speaker"] for m in human_meta])
    signals = np.stack([human_feats[k] for k in keys]).astype(np.float32)

    assert prototypes.shape == (35, 2304) and signals.shape == (700, 2304)
    assert np.isfinite(prototypes).all() and np.isfinite(signals).all()

    # Diagnostic acoustic prototype ceilings for V = 4, 10, 20, 35
    diag = {}
    for V in (4, 10, 20, 35):
        mask = labels < V
        P = prototypes[:V].astype(np.float64)
        X = signals[mask].astype(np.float64)
        y = labels[mask]
        mu = P.mean(axis=0)
        cos = hubert.unit(X - mu) @ hubert.unit(P - mu).T
        acc = float(np.mean(cos.argmax(axis=1) == y))
        diag[str(V)] = dict(n=int(mask.sum()), cosine_proto_acc=acc)
        print(f"  Acoustic ceiling V={V:2d} (n={int(mask.sum()):3d}): {acc*100:.2f}%", flush=True)

    np.savez(
        OUT_NPZ,
        words=np.asarray(CAPACITY_WORDS_35),
        prototypes=prototypes,
        signals=signals,
        labels=labels,
        speakers=speakers,
        keys=np.asarray(keys),
    )
    OUT_META.write_text(
        json.dumps(
            dict(
                words=CAPACITY_WORDS_35,
                n_words=len(CAPACITY_WORDS_35),
                n_clips=len(keys),
                per_word=20,
                n_speakers=len(set(speakers.tolist())),
                acoustic_ceilings=diag,
                elapsed_sec=time.monotonic() - t0,
            ),
            indent=2,
        )
        + "\n"
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Saved {OUT_NPZ} in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
