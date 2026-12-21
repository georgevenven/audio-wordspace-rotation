"""Prepare Speech Commands v0.02 spoken digits (0-9) and eSpeak NG synthetic dictionary."""
import glob
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "compass"))
from common import H, rank, save
import speech

HERE = ROOT / "spoken_digits"
CACHE = HERE / "cache"
DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def load_human_digits():
    files = sorted(glob.glob(str(CACHE / "data/test/*.parquet")))
    assert len(files) == 6, f"Expected 6 parquet shards, found {len(files)}"
    clips = {}
    meta = {}
    seen_sha = set()
    dup_count = 0
    for f in files:
        tbl = pq.read_table(f, columns=["audio", "label", "file", "speaker_id", "utterance_id"])
        for row in tbl.to_pylist():
            word = row["label"]
            if word not in DIGITS:
                continue
            raw = row["audio"]["bytes"]
            sha = H(raw)
            if sha in seen_sha:
                dup_count += 1
                continue
            y, sr = sf.read(io.BytesIO(raw), dtype="float32")
            if sr != 16000 or y.ndim != 1 or not (500 <= len(y) <= 16000):
                continue
            if not np.isfinite(y).all() or float(np.max(np.abs(y))) <= 0.0001:
                continue
            seen_sha.add(sha)
            key = rank("spoken-digit-clip", sha + row["file"])[:24]
            assert key not in clips
            clips[key] = y
            meta[key] = dict(
                word=word,
                digit=DIGITS.index(word),
                speaker=row["speaker_id"],
                file=row["file"],
                sha=sha,
                samples=int(len(y)),
            )
    print(f"Loaded {len(clips)} unique human digit clips (skipped {dup_count} exact duplicates)")
    print("Counts per digit:", dict(Counter(m["word"] for m in meta.values())))
    return clips, meta


def plan_single_slot(meta, per_digit=50, seed=20261220):
    rng = np.random.default_rng(seed)
    by_digit_spk = defaultdict(lambda: defaultdict(list))
    for k, m in sorted(meta.items()):
        by_digit_spk[m["digit"]][m["speaker"]].append(k)
    spk_used = Counter()
    chosen = []
    for d in range(10):
        spks = sorted(by_digit_spk[d].keys())
        rng.shuffle(spks)
        # Prioritize speakers used least so far for maximum speaker diversity
        spks.sort(key=lambda s: spk_used[s])
        assert len(spks) >= per_digit, (d, len(spks))
        picked_spks = spks[:per_digit]
        for s in picked_spks:
            ks = sorted(by_digit_spk[d][s])
            k = ks[int(rng.integers(len(ks)))]
            chosen.append(dict(key=k, digit=d, word=DIGITS[d], speaker=s, sha=meta[k]["sha"]))
            spk_used[s] += 1
    rng.shuffle(chosen)
    for idx, item in enumerate(chosen):
        item["trial_id"] = f"s{idx:04d}"
    assert len(chosen) == 10 * per_digit
    assert all(Counter(c["digit"] for c in chosen)[d] == per_digit for d in range(10))
    print(
        f"Planned {len(chosen)} single-slot trials across {len(set(c['speaker'] for c in chosen))} distinct speakers"
    )
    return chosen


def plan_pairs(meta, seed=20261221):
    """Build 400 distinct-speaker pairs covering sums 0..18: 160 First, 160 Second, 80 Equal."""
    rng = np.random.default_rng(seed)
    all_speakers = sorted({m["speaker"] for m in meta.values()})
    rng.shuffle(all_speakers)
    mid = len(all_speakers) // 2
    spk_a = set(all_speakers[:mid])
    spk_b = set(all_speakers[mid:])
    assert spk_a.isdisjoint(spk_b)

    pool_a = defaultdict(list)
    pool_b = defaultdict(list)
    for k, m in sorted(meta.items()):
        if m["speaker"] in spk_a:
            pool_a[m["digit"]].append(k)
        else:
            pool_b[m["digit"]].append(k)
    for d in range(10):
        assert len(pool_a[d]) >= 50 and len(pool_b[d]) >= 50, (d, len(pool_a[d]), len(pool_b[d]))
        rng.shuffle(pool_a[d])
        rng.shuffle(pool_b[d])

    # Build balanced ordered digit pairs:
    # - 80 Equal: each (d, d) x 8
    # - 160 First (a > b): all 45 pairs x 3 = 135, plus 25 stratified pairs (+1 each)
    # - 160 Second (a < b): exact mirrored (b, a) of First
    digit_pairs = []
    for d in range(10):
        for _ in range(8):
            digit_pairs.append((d, d))
    gt_pairs = [(a, b) for a in range(10) for b in range(a)]
    assert len(gt_pairs) == 45
    extra_idx = rng.choice(len(gt_pairs), size=25, replace=False)
    gt_full = gt_pairs * 3 + [gt_pairs[i] for i in extra_idx]
    assert len(gt_full) == 160
    lt_full = [(b, a) for a, b in gt_full]
    digit_pairs.extend(gt_full)
    digit_pairs.extend(lt_full)
    assert len(digit_pairs) == 400
    rng.shuffle(digit_pairs)

    use_a = Counter()
    use_b = Counter()
    spk_use_a = Counter()
    spk_use_b = Counter()

    def pick_clip(pool, digit, clip_use, spk_use):
        cands = pool[digit]
        best = min(cands, key=lambda k: (clip_use[k], spk_use[meta[k]["speaker"]], k))
        clip_use[best] += 1
        spk_use[meta[best]["speaker"]] += 1
        return best

    pairs = []
    for idx, (da, db) in enumerate(digit_pairs):
        ka = pick_clip(pool_a, da, use_a, spk_use_a)
        kb = pick_clip(pool_b, db, use_b, spk_use_b)
        sa = meta[ka]["speaker"]
        sb = meta[kb]["speaker"]
        assert sa != sb and sa in spk_a and sb in spk_b
        cmp_label = "First" if da > db else ("Second" if da < db else "Equal")
        pairs.append(
            dict(
                pair_id=f"p{idx:04d}",
                a_key=ka,
                b_key=kb,
                a_digit=da,
                b_digit=db,
                a_word=DIGITS[da],
                b_word=DIGITS[db],
                a_speaker=sa,
                b_speaker=sb,
                a_sha=meta[ka]["sha"],
                b_sha=meta[kb]["sha"],
                sum=da + db,
                compare=cmp_label,
            )
        )

    sums = Counter(p["sum"] for p in pairs)
    cmps = Counter(p["compare"] for p in pairs)
    assert set(sums.keys()) == set(range(19)), f"Missing sums: {set(range(19)) - set(sums.keys())}"
    print(f"Planned {len(pairs)} pairs | compare: {dict(cmps)}")
    print(f"Sums 0..18 min/max count: {min(sums.values())}/{max(sums.values())}")
    print(
        f"Unique A-clips: {len(set(p['a_key'] for p in pairs))} ({len(set(p['a_speaker'] for p in pairs))} spks) | "
        f"Unique B-clips: {len(set(p['b_key'] for p in pairs))} ({len(set(p['b_speaker'] for p in pairs))} spks)"
    )
    return pairs


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    # 1. Synthesize 10-digit eSpeak NG dictionary using exact compass/speech.py helper
    speech.LEX = DIGITS
    synth_wavs, synth_meta = speech.dictionary()
    assert len(synth_wavs) == 10 * 36
    print(f"Synthesized {len(synth_wavs)} eSpeak NG digit prototypes (36 per digit)")

    # 2. Load real human Speech Commands v0.02 test digits
    human_wavs, human_meta = load_human_digits()

    # 3. Plan Task 1A (500 single clips) & Tasks 1B/1C (400 distinct-speaker pairs)
    single_plan = plan_single_slot(human_meta, per_digit=50)
    pair_plan = plan_pairs(human_meta)

    needed_keys = sorted(
        {c["key"] for c in single_plan}
        | {p["a_key"] for p in pair_plan}
        | {p["b_key"] for p in pair_plan}
    )
    print(f"Total unique human clips needed for Tasks 1A+1B+1C: {len(needed_keys)}")

    np.savez(CACHE / "synthetic.npz", **{k: synth_wavs[k] for k in sorted(synth_wavs)})
    np.savez(CACHE / "human.npz", **{k: human_wavs[k] for k in needed_keys})
    save(HERE / "synthetic_meta.json", synth_meta, True)
    save(HERE / "human_meta.json", {k: human_meta[k] for k in needed_keys}, True)
    save(HERE / "single_plan.json", single_plan, True)
    save(HERE / "pair_plan.json", pair_plan, True)
    print("Saved spoken_digits audio caches and episode plans successfully.")


if __name__ == "__main__":
    main()
