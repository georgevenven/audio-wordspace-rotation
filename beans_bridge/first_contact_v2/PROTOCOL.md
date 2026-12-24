# Pre-Registered Protocol — `beans_bridge/first_contact_v2/` (EXPLORATORY)

**LOCKED AND PUSHED BEFORE ANY ESC-50 TEST!**  
**Role:** Two exploratory zero-training follow-up tests after Stage 1 Gate 1 & Reading Check failed in `beans_bridge/first_contact/`.  
**Hard Rules:** ZERO fitted audio-text maps, ZERO audio-text pairs, ZERO solved examples in prompts. All settings below were chosen **strictly on the 200 generated non-ESC-50 synthetic dev clips** (`first_contact/synth_dev_dasheng_steps.npz`). ESC-50 (`n = 50` classes, `2,000` clips) is evaluated ONCE per test with class-level 95% bootstrap CIs and per-clip/trial CSVs.

---

## 0. Unit Tests (`test_v2_invariants.py` → `unit_test_v2_results.json`, PASSED)
- Fixed-option fake models score exact `10.0%` (10-way), `50.0%` (Same/Diff), and `25.0%` (Odd-One-Out of 4).
- Per-trial Haar-random orthogonal rotation into `U_in` and `U_out` preserves pairwise cosine similarities to `< 1e-12`.
- Calibrated noise helper hits exact `cos = 0.85` (`< 1e-12`).
- Fixed rhythm-to-sentence rules cleanly separate `steady`, `regularly repeating`, and `one-off` archetypes with zero class information.

---

## 1. TEST A — Rhythm in Words (Exploratory)
- **Locked Fixed Rules (selected on 200 synthetic dev clips):** `quiet_db = -18.0 dB` (relative to clip peak RMS), `steady_cos_thresh = 0.78`, `onset_nov_thresh = 0.35`. Turns each trimmed ESC-50 clip's 0.1 s Dasheng steps + RMS dB into a plain-English sentence reporting duration, pattern type, event count, event duration, gap duration, regularity, and steadiness (ZERO class info).
- **Mandatory Reading Check (60 plain-English descriptions × all 6 permutations, chance = `33.3%`):**
  - Pre-checked cleanly: Qwen2.5-7B **`88.9%` raw / `91.7%` cal**; Llama-3.1-8B **`91.5%` raw / `84.6%` cal** — passes before Step 2 is interpreted!
- **Forward 10-way on ESC-50 (`n = 50` classes, `2,000` clips, ALL 10 answer rotations):**
  - `a.` true description (PRIMARY), `b.` description from another class in the same 10-way group, `c.` no description (calibration baseline).
- **Reverse (Name → Rhythm → CPU Match):**
  - Give each LLM ONLY each of the 50 ESC-50 class NAMES (zero audio!) and ask for its typical rhythm in the exact same structured fields. Standardize measured clips & LLM profiles using unlabeled group means/stds only, match each clip to the 10 candidates on CPU, and compare against **5 independent name shuffles** (`n = 50` classes, 95% CI).

---

## 2. TEST B — Relations From Raw Vectors (Exploratory, Independent of Test A)
- **Setup:** Clip-mean L2-normalized 768-D Dasheng vectors. On **EVERY trial**, draw a **NEW Haar-random orthogonal rotation `Q`** shared across the clip vectors in that trial, placed into the LLM's own vocabulary word subspace `U_in` (top 768 PCA directions of `embed_tokens`, mean `mu_w`, scale `med_dev_norm * scale_mult`). ZERO fitted map, ZERO labels, ZERO examples.
- **Locked Synthetic-Dev Settings (selection scores only, NOT test results):**
  - **Qwen2.5-7B-Instruct:** `layer_idx = -1` (`embed_tokens`), `scale_mult = 1.5` *(synth dev Odd4 `L1_identical = 92.0%`, `L3_same_class = 38.0%`)*.
  - **Llama-3.1-8B-Instruct:** `layer_idx = -1` (`embed_tokens`), `scale_mult = 2.0` *(synth dev Odd4 `L1_identical = 38.0%`, `L3_same_class = 26.0%`; swept `0.5..8.0`)*.
- **No Label Collision:** Task 1 uses signals **`X, Y`** and options **`1, 2`** (both orders `(1=Same, 2=Diff)` & `(1=Diff, 2=Same)` balanced & calibrated; chance = `50.0%`). Task 2 uses signals **`W, X, Y, Z`** and options **`1, 2, 3, 4`** (exact 3 trials per odd-one-out slot per class; chance = `25.0%`).
- **5-Step Similarity Ladder (ZERO clip reuse inside any trial except `L1_identical`!):**
  1. `L1_identical` *(sanity gate: if this fails, flag broken setup!)*
  2. `L2_noisy` (`cos = 0.85`)
  3. `L3_same_class` *(PASS CONDITION: different clips of same ESC-50 class)*
  4. `L4_same_category` (different classes in same ESC-50 major category)
  5. `L5_diff_category` (all different categories)
- **All 6 Required Arms:** `rotated_in_subspace` (PRIMARY), `outside_subspace` (`U_out`, no `mu_w`), `destroyed_class_structure` (random distinct classes inside `U_in`), `no_signal` (calibration baseline), `real_words` (text-only ceiling), `cpu_cosine` (exact Dasheng cosine reference).
- **Pass Criterion:** `L1_identical` passes sanity check AND on `L3_same_class`, `rotated_in_subspace` beats `destroyed_class_structure` with **95% class-level CI strictly above `0`**.
