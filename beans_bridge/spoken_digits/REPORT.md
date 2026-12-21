# Zero-Human-Speech Spoken Digits: Arithmetic & Comparison via Orthogonal Procrustes Rotation

A single closed-form orthogonal Procrustes / polar map fitted **exclusively from 360 synthetic eSpeak NG pronunciations** of the ten English digit words (`zero`–`nine`) into frozen Muse Glimmer 1.5 30B INT4's ten written digit word embeddings enables zero-human-speech spoken digit recognition, two-slot spoken addition, and two-slot spoken comparison from **one continuous vector per utterance**—with **zero audio-to-text training, zero human speech in fitting, and zero decoding constraints**.

Across all 1,300 mapped human evaluations (`500` single-slot + `400` addition + `400` comparison), **100.0% of Glimmer's unconstrained full-vocabulary (202,048-token) outputs were legal target tokens followed immediately by an end-of-turn stop token** (`<|eot|>`), placing **98.8%–99.8%** probability mass on the valid answer set.

## Method & Experimental Controls

- **Audio encoder**: Frozen `HuBERT Base` (`models/hubert_fairseq_base_ls960.pth`, layer 9, whole + two 60% overlapping halves → 2,304-d unit vector; exact `compass/features.py` recipe).
- **Zero-human-speech dictionary**: 10 digits × 6 eSpeak NG voices × 3 speaking rates × 2 pitches = **360 synthetic clips**, averaged per word into 10 prototypes.
- **Closed-form alignment**: Exact rank-9 orthogonal polar frame (`switch/align.py`) mapping centered synthetic HuBERT prototypes into Glimmer's 10 single-token input embeddings (`' zero'`..`' nine'`), scaled to the native word embedding radius (`4.82`). Verified invariant under arbitrary shared coordinate permutations (`max diff = 1.16e-10`).
- **Evaluation corpus**: Real human recordings from the official Speech Commands v0.02 test split (`pollen-robotics/speech-commands-v0.02`, deduplicated by WAV SHA-256).
  - **Task 1A**: `500` balanced human clips (`50/digit`, `240` distinct speakers, zero speaker repeats per digit).
  - **Tasks 1B & 1C**: `400` balanced distinct-speaker human pairs (`400` unique A-clips from `120` A-speakers × `400` unique B-clips from `121` B-speakers; **disjoint speaker halves** guaranteeing zero speaker overlap between slots across the entire benchmark; covering all sums `0–18` and balanced comparison classes `160 First / 160 Second / 80 Equal`).
  - **Byte identity**: Tasks 1B and 1C inject the **exact byte-identical pair of continuous vectors** (verified by SHA-256 assertion on every pair and arm) and change only the user chat prompt.
- **Uncertainty**: 95% confidence intervals use 9,999-replicate speaker-clustered bootstrap (by `speaker` for 1A; two-way resampling of `a_speaker` and `b_speaker` simultaneously for 1B/1C).

---

## Task 1A — Single-Slot 10-Way Digit Recognition (`n = 500`, `240` speakers)

Prompt (ordinary chat, no assistant prefix): *"What digit is this number word? Reply with only a single digit from 0 to 9.\nNumber: @"*

| Condition | Exact Complete Accuracy (Unconstrained + EOS) | Speaker-Clustered 95% CI | Notes |
|---|---:|---:|---|
| **Mapped human audio (1 continuous slot)** | **73.60%** (368/500) | **[69.8%, 77.3%]** | 100% valid, 100% EOS, 99.67% vocab mass |
| Nearest synthetic prototype (plain cosine) | 76.60% (383/500) | [72.8%, 80.3%] | Acoustic ceiling (diff: −3.00 pp, CI [−5.1, −1.0]) |
| Nearest synthetic prototype (polar frame) | 76.00% (380/500) | [72.3%, 79.6%] | Glimmer agrees with polar on **91.80%** (459/500) |
| Literal written words (`' zero'`..`' nine'`) | 100.00% (10/10) | — | Text-token ceiling |
| Scrambled coordinates control | 8.20% (41/500) | [5.8%, 10.9%] | Chance = 10% (`mapped − scrambled = +65.4 pp`, CI [+61.0, +69.7]) |
| Shifted dictionary (`d → (d+1) mod 10`) vs original `d` | 3.00% (15/500) | [1.6%, 4.6%] | Collapses below chance (`mapped − shifted = +70.6 pp`) |
| Shifted dictionary (`d → (d+1) mod 10`) vs shifted `(d+1) mod 10` | **74.80%** (374/500) | [71.0%, 78.5%] | Proves causal dictionary binding |

Per-digit mapped accuracy (50 clips/digit): `zero` 68%, `one` 70%, `two` 84%, `three` 94%, `four` 80%, `five` 92%, `six` 92%, `seven` 80%, `eight` 70%, `nine` 6% (mean across `0–8` is **81.1%**; synthetic eSpeak `"nine"` clusters near human `"five"` in frozen HuBERT layer 9, accounting for most of the remaining acoustic ceiling error).

---

## Task 1B — Two-Slot Spoken Addition (`[spoken A] + [spoken B] = ?`, `n = 400`, sums `0–18`)

Prompt (ordinary chat, no assistant prefix): *"Add the two spoken numbers. Reply with only the integer sum.\nFirst number: @\nSecond number: @"*

| Condition | Exact Integer Match (0–18, Unconstrained + EOS) | Two-Way Speaker 95% CI | A-Speaker 95% CI |
|---|---:|---:|---:|
| **Two continuous rotated slots (`[A, B]`)** | **60.25%** (241/400) | **[51.7%, 68.6%]** | [55.2%, 65.4%] |
| Nearest synthetic prototype → add in code (plain) | 60.50% (242/400) | [51.7%, 68.7%] | [55.4%, 65.5%] |
| Nearest synthetic prototype → add in code (polar) | 59.75% (239/400) | [51.1%, 68.0%] | [54.6%, 64.9%] |
| Literal written words (`"seven"`, `"four"` → `11`) | 100.00% (400/400; 100/100 pairs) | — | — |
| Scrambled second digit (`[A, scrambled(B)]`) | 10.25% (41/400) | [5.6%, 15.7%] | [7.6%, 13.1%] |
| Shifted dictionary vs original sum `a + b` | 7.00% (28/400) | [3.2%, 11.9%] | [4.7%, 9.4%] |
| Shifted dictionary vs shifted sum `(a+1)%10 + (b+1)%10` | **59.50%** (238/400) | [50.6%, 67.8%] | [54.3%, 64.6%] |

- **Glimmer matches the acoustic code ceiling** (`60.25%` vs `60.50%` plain code, paired diff `−0.25 pp`, two-way CI `[−6.2, +5.7] pp`; and `+0.50 pp` above polar code `59.75%`), with mean absolute sum error **MAE = 1.30** (vs ~4.5 random).
- **Causal sensitivity**: Scrambling only the second digit drops exact sum accuracy by **−50.00 pp** (two-way CI `[+39.8, +59.9] pp`). Cyclically shifting the synthetic dictionary drops original-sum accuracy to **7.00%** while raising shifted-sum accuracy to **59.50%**.

---

## Task 1C — Two-Slot Spoken Comparison (`First` / `Second` / `Equal`, `n = 400`, Byte-Identical Vectors)

Prompt (ordinary chat, no assistant prefix): *"Compare the two spoken numbers. Which spoken number is larger? Reply with only one word: First, Second, or Equal.\nFirst number: @\nSecond number: @"*

| Condition | Exact 3-Way Match (Unconstrained + EOS) | Two-Way Speaker 95% CI | First / Second / Equal |
|---|---:|---:|---|
| **Byte-identical two continuous slots (`[A, B]`)** | **67.75%** (271/400, macro **68.33%**) | **[59.5%, 75.5%]** | 86.3% / 47.5% / **71.3%** |
| Nearest prototype → literal prompting | 69.25% (277/400) | [61.5%, 76.5%] | — |
| Nearest prototype → compare in code (plain) | 80.25% (321/400) | [73.2%, 86.7%] | 85.0% / 80.0% / 71.3% |
| Literal written words (`a`, `b` → `First/Second/Equal`) | 83.75% (335/400; 82/100 pairs) | [77.0%, 89.7%] | 100.0% / 59.4% / 100.0% |
| Scrambled second digit (`[A, scrambled(B)]`) | 40.00% (160/400) | [31.7%, 48.4%] | 67.5% / 28.8% / **7.5%** |

- **One pair of continuous vectors serves multiple tasks**: Using the **exact same byte-identical rotated vectors** as Task 1B, Glimmer achieves **67.75%** on 3-way comparison (nearly matching the `69.25%` ceiling of nearest-prototype literal prompting, since frozen INT4 Glimmer exhibits a literal-text `First` bias on `Second` pairs: `59.4%` literal vs `47.5%` continuous), and **71.25%** on `Equal` (exact match to the `71.25%` acoustic code ceiling, collapsing to **7.5%** when the second digit is scrambled).
- **Joint 1B + 1C accuracy** (exact sum *and* exact comparison simultaneously from the same byte-identical slots): **48.25%** (193/400, two-way speaker 95% CI `[39.6%, 57.0%]`).
- **Note on shifted dictionary for comparison**: Adding `+1 mod 10` to both digits preserves the ordering `a ⋚ b` on `338/400` pairs (where neither digit is 9), so shifted-dictionary accuracy remains `69.50%` overall; the causal dictionary shift is cleanly isolated by Task 1A (`3.00%` original → `74.80%` shifted) and Task 1B (`7.00%` original → `59.50%` shifted).

## Artifacts

- Scripts: [prepare_audio.py](prepare_audio.py), [extract_hubert.py](extract_hubert.py), [align_and_audit.py](align_and_audit.py), [run_glimmer.py](run_glimmer.py), [grade.py](grade.py)
- Outputs: [audit.json](audit.json), [scores.json](scores.json), [single_scored.csv](single_scored.csv), [pairs_scored.csv](pairs_scored.csv), [outputs.jsonl](outputs.jsonl)
