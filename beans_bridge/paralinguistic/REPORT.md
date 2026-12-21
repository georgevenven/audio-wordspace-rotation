# Zero-Semantics Human Paralinguistic 4-Way Matching via Arbitrary-Word Procrustes Rotation

Rotating five frozen audio vectors toward **four semantically unrelated English words (`lake`, `salt`, `rope`, `tank`)**—while preserving **all ten pairwise cosines to `< 3.8e-9`**—unlocks zero-training 4-way **cross-word speaker matching** and **cross-speaker emotion matching** in a frozen text-only language model (Muse Glimmer 1.5 30B INT4), using an ordinary chat prompt with **no decoding restrictions, no audio-to-text connector, and no semantic labels**.

Across all `2,880` evaluations (`3` task/encoder banks × `320` episodes × `3` arms), **100.0% of replies were a single legal letter (`A`, `B`, `C`, or `D`) followed immediately by an end-of-turn stop token** (`<|eot|>`), competing freely against all `202,048` vocabulary tokens.

## Protocol & Leakage Controls

- **Exact `question/REPORT.md` prompt & geometry**:
  - Ordinary user chat prompt (`knn` style, no assistant prefix) pairing 4 reference vectors with cyclically balanced label orders (`BDAC`, `CABD`, `DBCA`, `ACDB`), followed by the 5th query vector.
  - All 5 embeddings are centered on the reference mean, L2-normalized, and the query is projected onto the 3D reference span and re-normalized (preserving the exact nearest reference).
  - **`word`**: rank-3 orthogonal Procrustes `Carrier` (`orient/rotate.py`) into the centered span of `[' lake', ' salt', ' rope', ' tank']`, scaled by `5 × NATIVE` (`25.657`). None of those four words appear anywhere in the prompt.
  - **`random`**: random orthogonal 3D frame in `R^6656` at the exact same scale; verified **`max |cos_word − cos_random| ≤ 3.73e-9`** across every episode.
  - **`query_broken`**: turns only the query vector within the 3D span while keeping all 4 reference vectors byte-identical.
- **Task 2A — 4-Way Cross-Word Speaker Matching (`n = 320`, `241` unique query speakers)**:
  - Source: Speech Commands v0.02 official test split (`pollen-robotics/speech-commands-v0.02`, 35 words).
  - **Zero lexical leakage**: In every episode, the 4 reference clips come from **4 distinct speakers**, and the query clip comes from one of those 4 speakers speaking a **strictly different word from all 4 reference words** (`word(query) ∉ {word(ref_0..3)}`), with 5 distinct audio SHA-256 hashes.
  - Frozen encoders (selected on a separate 20-episode pilot):
    1. **AST** (`models/ast`, pooler output; `85%` pilot cosine).
    2. **HuBERT Base** (`models/hubert_fairseq_base_ls960.pth`, layers 1–6 mean+std; `65%` pilot cosine).
- **Task 2B — 4-Way Cross-Speaker Emotion Matching (`n = 320`, `24` actors)**:
  - Source: **RAVDESS** speech (`xbgoose/ravdess`, 4 emotions: `angry`, `happy`, `sad`, `neutral`; strong intensity for `angry/happy/sad` + normal for `neutral`, 96 balanced clips per emotion).
  - **Zero speaker, gender, or lexical leakage**: In every episode, all 5 clips come from **5 strictly distinct actors of the same gender** speaking the **exact same sentence** (`"Dogs are sitting by the door"` or `"Kids are talking by the door"`). The only shared signal between query and target reference is emotional prosody.
  - Frozen encoder: **HuBERT Base** (`layers 1–6 mean+std`; `65%` on the 20-episode pilot).

---

## Main Outcomes (`n = 320` per bank; chance = `25.0%`)

All counts are unconstrained full-vocabulary top-1 single letters followed immediately by `<|eot|>`.

| Task & Frozen Encoder | `random` | `word` (`lake, salt, rope, tank`) | `query_broken` | `exact_cosine` ceiling | `word − random` gain (95% CI) | `word` agrees w/ `cosine` |
|---|---:|---:|---:|---:|---:|---:|
| **2A Speaker (Cross-Word, AST)** | 119/320 (37.19%) | **235/320 (73.44%)** | 76/320 (23.75%) | 244/320 (76.25%) | **+36.25 pp** [+30.3, +41.9] (+125 / −9) | **298/320 (93.12%)** |
| **2A Speaker (Cross-Word, HuBERT)** | 115/320 (35.94%) | **195/320 (60.94%)** | 81/320 (25.31%) | 199/320 (62.19%) | **+25.00 pp** [+19.1, +31.2] (+100 / −20) | **291/320 (90.94%)** |
| **2B Emotion (Cross-Speaker, HuBERT)** | 100/320 (31.25%) | **164/320 (51.25%)** | 76/320 (23.75%) | 167/320 (52.19%) | **+20.00 pp** [+13.4, +26.6] (+95 / −31) | **287/320 (89.69%)** |

Cluster-bootstrapped 95% CIs (resampling `241` query speakers for 2A and `24` query actors for 2B, 9,999 replicates) closely match episode CIs:
- **2A Speaker (AST)**: `word` **73.44%** (cluster CI `[68.1%, 78.4%]`), gain **+36.25 pp** (cluster CI `[+30.0, +42.4] pp`), `word − broken` = **+49.69 pp** (`[+42.9, +56.2] pp`).
- **2A Speaker (HuBERT)**: `word` **60.94%** (cluster CI `[55.5%, 66.1%]`), gain **+25.00 pp** (cluster CI `[+19.0, +31.0] pp`), `word − broken` = **+35.62 pp** (`[+28.8, +42.4] pp`).
- **2B Emotion (HuBERT)**: `word` **51.25%** (cluster CI `[46.4%, 56.6%]`), gain **+20.00 pp** (cluster CI `[+13.2, +26.6] pp`), `word − broken` = **+27.50 pp** (`[+21.9, +33.4] pp`), trailing `exact_cosine` by only `−0.94 pp` (cluster CI `[−3.5, +1.5] pp`).

---

## Deterministic Additive-Bias Contradiction Bounds (`limits/` Proof)

Following `limits/check.py`, we test whether any fixed additive adjustment to the four letter logits (allowed to vary freely per label order and even chosen with oracle access to all ground-truth answers) could reproduce `word`-frame accuracy from the `random`-frame logits. Using exact `Fraction` arithmetic and maximum-cardinality blossom matching over clip-disjoint conflicting pairs with identical prompt conditions:

| Task & Encoder | Target | `random` | Disjoint Conflicts | Fixed-Bias Ceiling | `word` Observed | Above Ceiling | Matched-Pair Exchange (`random` → `word` / `broken`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **2A Speaker (AST)** | Ground truth | 119 | 127 | 193 | **235** | **+42** | 77.14% → **90.85%** / 47.05% (9,552 pairs) |
| **2A Speaker (AST)** | Exact cosine | 145 | 102 | 218 | **298** | **+80** | 85.74% → **99.70%** / 47.48% (9,515 pairs) |
| **2A Speaker (HuBERT)** | Ground truth | 115 | 147 | 173 | **195** | **+22** | 67.88% → **81.91%** / 52.10% (9,552 pairs) |
| **2A Speaker (HuBERT)** | Exact cosine | 130 | 117 | 203 | **291** | **+88** | 83.66% → **99.61%** / 52.95% (9,486 pairs) |
| **2B Emotion (HuBERT)** | Ground truth | 100 | 152 | 168 | 164 | −4 | 65.27% → **74.92%** / 48.72% (9,074 pairs) |
| **2B Emotion (HuBERT)** | Exact cosine | 119 | 115 | 205 | **287** | **+82** | 81.91% → **99.00%** / 49.75% (9,065 pairs) |

- On **Cross-Word Speaker Matching**, `word`-frame rotation strictly beats the deterministic oracle additive-bias ceiling on **ground truth** for *both* encoders (`+42` for AST, `+22` for HuBERT) and by **`+80` / `+88`** on exact cosine agreement.
- On **Cross-Speaker Emotion Matching**, `word`-frame rotation reaches `164/320` (within 3 episodes of the `167/320` exact-cosine acoustic ceiling, which sits 1 below the `168` truth fixed-bias ceiling), while exceeding the exact-cosine fixed-bias ceiling by **`+82`** (`287` vs `205`) and lifting bias-free matched-pair exchange from `65.27%` → **`74.92%`** on truth and `81.91%` → **`99.00%`** on cosine.
- **Position bias equalization**: Random coordinates induced severe position collapse (`{0:161, 1:20, 2:36, 3:103}` on AST speaker; `{0:167, 1:14, 2:37, 3:102}` on RAVDESS emotion), which word-space rotation normalized to near-uniform selections (`{0:84, 1:71, 2:77, 3:88}` and `{0:97, 1:67, 2:76, 3:80}`).

## Artifacts

- Scripts: [prepare_episodes.py](prepare_episodes.py), [extract_features.py](extract_features.py), [extract_ast_speaker.py](extract_ast_speaker.py), [align_and_audit.py](align_and_audit.py), [run_glimmer.py](run_glimmer.py), [grade.py](grade.py)
- Outputs: [geometry_audit.json](geometry_audit.json), [scores.json](scores.json), [contradiction_bounds.json](contradiction_bounds.json), [speaker_ast_scored.csv](speaker_ast_scored.csv), [speaker_hubert_scored.csv](speaker_hubert_scored.csv), [emotion_hubert_scored.csv](emotion_hubert_scored.csv), [outputs.jsonl](outputs.jsonl)
