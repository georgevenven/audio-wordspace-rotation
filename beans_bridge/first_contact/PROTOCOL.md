# Pre-Registered Protocol — PROJECT: First Contact (`beans_bridge/first_contact/`)

**LOCKED AND PUSHED BEFORE ANY ESC-50 TEST!**  
**Question:** Can a frozen LLM tell what a sound is from its temporal self-similarity pattern alone, with **no fitted audio-text map**, **no audio-text pairs**, and **no solved examples in any prompt**?

---

## 0. Hard Rules & Unit Tests

- **Zero training / zero cross-modal fitting:** Nothing is trained or fitted across audio and text; zero solved examples in any prompt.
- **Development set:** Strictly `50` temporally varied non-ESC-50 AudioLDM2 concepts × `4` clips (`200` generated clips; `synth_dev_dasheng_steps.npz`). **ESC-50 real clips (`2,000` clips, `50` classes) are the test and are run ONCE.**
- **Evaluation:** Every question is scored under **ALL 10 answer rotations (`r = 0..9`)** with exact `1/k` tie-splitting. Report **raw AND calibrated** (minus arm `e` no-pattern / arm `f` no-signal score), `n = 50` classes, 95% class-level bootstrap CIs, and per-clip CSVs.
- **Unit tests ([test_first_contact.py](test_first_contact.py) → `unit_test_results.json`, PASSED before any ESC-50 test):**
  1. Fixed-letter fake model scores **exact `10.000000%`** for each of the 10 letters `A..J` (raw and calibrated).
  2. Random orthogonal rotation `Q` into the LLM word subspace (`U_in`) and outside (`U_out`) preserves all pairwise cosine similarities between steps to **`max_err <= 1.33e-15` (`< 1e-12`)**.
  3. Digital silence trimming, order-of-appearance clustering (`first non-quiet = 'A'`), and shuffle multiset invariance all pass.

---

## 1. Stage 1 — Letters (Text Only, No Injection)

### Locked Settings (Selected Strictly on 200 Synthetic Dev Clips — ZERO ESC-50 Peeking)
- **Digital silence trim:** Trim leading/trailing samples with `|y| <= 1e-4` on 16 kHz waveform (min `0.2 s`, max `5.0 s`).
- **Frame features:** Frozen `dasheng_base()` on trimmed audio, frames averaged into `0.1 s` steps (`1..50` steps), L2-normalized.
- **Within-clip clustering:** Single-pass greedy cosine clustering within each clip only (`cos_thresh = 0.70`, median `K = 4.0` on synth dev), running L2-normalized mean centroids, named strictly by order of first appearance (`A, B, C, ...`). Letters carry zero meaning across clips.
- **Prompt format:** `prompt_style = "descriptive"`, `spacing_format = "unspaced"`.
- **Arm `b` quiet threshold:** `quiet_db = -25.0 dB` relative to the clip's loudest `0.1 s` step (emits `.`; explicitly reported as extra loudness information).
- **Synthetic dev selection scores *(selection only, NOT a test result)*:** `a_cal = 12.79%`, `c_cal = 11.44%`, `a - c = +1.35 pp`, `b_cal = 12.14%`.

### Fixed ESC-50 10-Way Groups & Arms
- **Groups:** Canonical 5 disjoint 10-way ESC-50 splits (`c % 5 == s`, 2 classes per ESC-50 category per group, `50` classes, `2,000` clips).
- **LLMs:** `Qwen/Qwen2.5-7B-Instruct` (plain prompt) and `NousResearch/Meta-Llama-3.1-8B-Instruct` (chat template).
- **Arms (all scored under ALL 10 rotations):**
  - `a.` **letters only (PRIMARY)**
  - `b.` **letters + `.` for quiet steps (`< -25 dB`)** *(extra loudness info, explicitly noted)*
  - `c.` **same letters in shuffled order** (identical length & letter counts)
  - `d.` **string from a clip of another class** (same 10-way group)
  - `e.` **no pattern** (calibration baseline)
- **Reading check:** `"steady, regularly repeating, or one-off?"` on `60` made-up strings (`20` per category) scored under all `6` (`3!`) option permutations (chance = `33.33%`).
- **Ceiling (reference only, NEVER part of the method):** Logistic Regression & HistGradientBoosting trained on labeled ESC-50 clips using **only within-clip self-similarity features** (bag-of-letters `c`, discrete string `a`, string+quiet `b`, continuous `T × T` self-similarity matrix `S`), 5-fold CV by official ESC-50 fold on the exact same 5 × 10-way groups.

---

## 2. Gate 1 Decision Rule

- **Primary Test:** **`(a) minus (c)`, calibrated 10-way, per LLM (`n = 50` classes, 95% class-level bootstrap CI)**.
- **Continue to Stage 2 ONLY IF** the 95% CI of `(a) - (c)` is strictly above `0` for at least one LLM (`Qwen2.5-7B` or `Llama-3.1-8B`).
- **If Gate 1 fails for both LLMs:**
  - Optionally test one larger text-only LLM in 4-bit (`unsloth/Qwen2.5-32B-Instruct-bnb-4bit` or `unsloth/Qwen2.5-14B-Instruct-bnb-4bit`) to diagnose whether model size is the bottleneck.
  - Use the Ceiling and Reading Check to distinguish whether the pattern lacks class information or the LLM cannot use it, skip Stages 2–3 cleanly, and write `REPORT.md`.

---

## 3. Stage 2 — Raw Vectors (ONLY if Gate 1 Passes)

- Replace each 0.1 s step with its actual L2-normalized 768-D Dasheng vector (one placeholder token per step).
- On every trial draw a **NEW Haar-random orthogonal rotation `Q`** shared across all steps in that trial, and project into the LLM's own vocabulary word subspace (`U_in`, built from `embed_tokens` PCA only) with word-like mean (`mu_w`) and norm (`med_dev_norm`). Injection layer chosen strictly on synthetic dev clips!
- **Arms (all 10 rotations):** `a.` true order (PRIMARY); `b.` shuffled order; `c.` clean symbols (one random vector per Stage 1 letter, repeated exactly — positive control); `d.` outside word subspace (`U_out`); `e.` frames from another class; `f.` no signal.

## 4. Stage 3 — Head Attribution (ONLY if Stage 2a Beats Stage 2b)

- Compute `M = W_Q^T W_K` per head (expanding GQA KV heads properly), rank by `trace(M_sub) / ||M_sub||_F` inside the word subspace `U_in`, and ablate top 20 vs 20 random heads from the same layers (`10` random draws) on Stage 2a and positive control Stage 2c.
