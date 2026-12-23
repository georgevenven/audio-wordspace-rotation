# Pre-Registered Protocol — `beans_bridge/fix_dec23/` (LOCKED BEFORE ANY REAL-AUDIO TEST)

**Timestamp:** 2026-12-23  
**Scope:** Bug-fix rerun of `overnight_dec23` + truly fresh holdout test on unused FSD50K dev leaf classes.  
**Hard Lock Rule:** **No setting below may be modified after this commit is pushed, regardless of how ESC-50 or any other real-audio test looks.**

---

## 0. Bug Fixed & Unit Test Verification

- **Bug in `overnight_dec23/job4_main_test/run_job4_llm.py`:** In `synth_select_layer_and_scale`, `eval_10way_group` received 1 item per class in class order (`0..9`) and assigned clip `i` cyclic rotation `r = i % 10`, placing true class `(0 + i) % 10 = i` at letter `A` on every single clip. A constant-`A` fake model scored `100.0%` raw and constant `B..J` models scored `0.0%` raw, corrupting both the synthetic Oracle layer scan and all recipe/layer choices in Jobs 4–7. Real-audio callers also used global index `i % 10` rather than per-class balanced rotations (leaving `1..8` letter imbalances per class on ESC-50).
- **Fix (`eval_core.py`):**
  1. Synthetic Oracle scans and synthetic selection score **every item under ALL 10 cyclic rotations (`r = 0..9`)** and average per class (`eval_10way_all_rotations`), with exact `1/k` uniform tie-splitting on ties.
  2. Real-audio 10-way evaluation (`eval_10way_group_balanced`) assigns balanced cyclic rotations **within each class** (`true_letter = (k + offset_c) % 10`, accumulating remainders across classes in each group).
  3. 2-way tie-breaking uses exact `0.5` credit on `0.0` differences identically in JSON and CSVs.
- **Unit Test (`test_rotation_invariance.py` → `unit_test_results.json`, PASSED before any GPU run):**
  - Old bug reproduced: `A = 100.0%`, `B..J = 0.0%`.
  - Fixed `eval_10way_all_rotations`: **exact `10.000000%`** for each of the 10 fixed-letter fake models `A..J` (both raw and calibrated, class-ordered and uneven).
  - Fixed `eval_10way_group_balanced`: **exact `10.000000%`** for each letter `A..J` on ESC-50 (`n_c = 40`), and **exact `10.000000%`** letter-stratified (`[9.80%, 10.20%]` unweighted) on uneven FSD50K counts.
  - Fixed 2-way exact tie: **exact `50.000000%`**.

---

## 1. Locked Settings (Selected Strictly on 873 Clean Synthetic Concepts — ZERO Real Audio Touched)

All selection used **Dasheng** features on the `873` cleaned non-ESC-50 AudioLDM2 concepts (`163` Job 1 + `710` Job 6).
- **Oracle scan:** `20` held-out synthetic concepts (`2` disjoint 10-way groups × all 10 rotations = `200` queries/layer) across `[embed_tokens, L0..L14]`. Readable layers defined as `Oracle cal >= 80%`:
  - `Qwen2.5-7B-Instruct`: `L0..L14` (`15` hidden layers, `81.4%–94.3%`; `embed_tokens` = `52.2%` cal).
  - `Llama-3.1-8B-Instruct`: `L0..L9` (`10` hidden layers, `84.2%–93.8%`; `embed_tokens` = `74.7%` cal; cliff `L10=77.1% -> L11=35.4%`).
- **Ridge λ selection:** Chosen strictly via 5-fold synthetic CPU CV on the same `200` held-out synthetic concepts (`20` disjoint 10-way groups, `4` groups/fold) from `{0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300}` (logged in `chosen_settings.json`).
- **GPU search:** Every readable hidden layer + `embed_tokens` × `{Procrustes, Ridge(λ*)}` × all `13` injection recipes (complete union of `stage4_qwen_best_point.py` and `run_job4_llm.py`), scored on all `200` held-out synthetic concepts × all `10` rotations (`2,000` queries/cell).

> **IMPORTANT:** The Step 2 scores below are **SELECTION SCORES** from synthetic cross-validation, **NEVER test results**.

| LLM | Slot | Locked Layer | Method | Synthetic-CV λ | Locked Recipe | Selection Score (200 synth × 10 rots, cal / raw) | Best Mid-Layer Procrustes (Selection Score) |
|---|---|---|---|---:|---|---|---|
| **Qwen2.5-7B-Instruct** | **Hidden (Primary)** | **`L6`** (`hook_l=6`) | **`ridge`** | **`0.3`** | **`radial_s2.0_norm`** | `50.72%` / `49.38%` *(selection only)* | `L11`, `radial_s1.5_norm`: `42.86%` / `37.15%` |
| **Qwen2.5-7B-Instruct** | **Input (`embed_tokens`)** | **`embed_tokens`** (`hook_l=-1`) | **`ridge`** | **`0.3`** | **`zeromean_s2.0`** | `38.58%` / `36.53%` *(selection only)* | `embed_tokens`, `dev_s1.5_norm`: `33.43%` / `32.33%` |
| **Llama-3.1-8B-Instruct** | **Hidden (Primary)** | **`L3`** (`hook_l=3`) | **`ridge`** | **`0.3`** | **`radial_s2.0_norm`** | `50.89%` / `46.00%` *(selection only)* | `L6`, `radial_s2.0_norm`: `44.46%` / `40.43%` |
| **Llama-3.1-8B-Instruct** | **Input (`embed_tokens`)** | **`embed_tokens`** (`hook_l=-1`) | **`ridge`** | **`0.3`** | **`radial_s5.0_norm`** | `40.32%` / `36.58%` *(selection only)* | `embed_tokens`, `zeromean_s2.0`: `34.03%` / `33.47%` |

*(Full per-layer Ridge λ table logged in `chosen_settings.json`.)*

---

## 2. Pre-Registered Primary Test & Secondary Analyses

1. **PRIMARY TEST (Confirmatory, Run ONCE):**
   - **Dataset:** **100 fresh FSD50K dev single-leaf classes** (`fsd50k_dev_groups_locked.json`: `10` disjoint 10-way groups, `3,586` clips, strictly disjoint from the `90` FSD50K eval classes used in `overnight_dec23`, `>= 20` single-leaf clips/class, capped deterministically at `40` clips/class).
   - **Contrast:** **Chosen hidden-layer setup (`mid_mode_b` cross-dataset centering using ESC-50 unlabeled mean, plus `mid_mode_c_zero_real` strict synthetic-only centering) vs. 5 independent name-shuffled maps**, calibrated 10-way accuracy (`n = 100` classes, 95% class-level bootstrap CI & paired Wilcoxon), **separately for Qwen2.5-7B and Llama-3.1-8B**.
   - **Everything else below is SECONDARY.**

2. **SECONDARY — Bug-Fix Rerun on ESC-50 (`n = 50`) & FSD50K Eval (`n = 90`) (Dasheng only, Both LLMs):**
   - Explicitly labeled **rerun after a bug fix, NOT a fresh test**.
   - Per-group concept filtering of the `873` clean concepts against each FSD50K group's 10 text class names (`fsd50k_eval_873_masks.json`: `673–764` kept; `fsd50k_dev_873_masks.json`: `666–766` kept; lexical/stem/synonym + Qwen Emb/L8 centered cosine `<= 0.3335`, zero real audio).
   - Required arms for both LLMs × all 3 datasets:
     - Mid-layer Mode (b) cross-dataset unlabeled centering & Mode (c) synthetic-only centering (only Mode (c) may be called *"zero real audio"*)
     - Input-layer (`embed_tokens`) Mode (b) & Mode (c)
     - CPU nearest-word cosine lookup with the **exact same fitted map, layer, and clips** (mid & input, Mode b & Mode c)
     - 5 independent name shuffles (locked mid-layer, Mode b)
     - No-audio null baseline
     - Map fitted on real labeled audio from the **other** classes of the same dataset (`40` on ESC-50, `80` on FSD50K eval, `90` on FSD50K dev; same locked method/layer/recipe, inner-CV λ on seen real classes only) + CPU lookup with that exact real-audio map
     - Text Oracle (mid & input)
     - Same-category / same-parent 2-way pairs (sliced & dedicated AB+BA pair-alone)

3. **SECONDARY — Hidden Layer vs. Input Layer (`both_layers_readable_classes.json`, Locked From Text Only BEFORE Any Real-Audio Scoring):**
   - Because `embed_tokens` averages subword embeddings and has lower multi-token Oracle accuracy (`52.2%` on synthetic concepts), we pre-register the hidden-vs-input comparison on:
     - **(i) All classes**
     - **(ii) Pre-locked both-layers-readable classes** whose true text-name vector is read correctly at **BOTH** the locked hidden layer and `embed_tokens` on **at least 8 of 10 rotations (`>= 0.80` cal)**:
       - Qwen2.5-7B: ESC-50 `48/50`, FSD50K eval `72/90`, FSD50K dev `80/100`.
       - Llama-3.1-8B: ESC-50 `48/50`, FSD50K eval `78/90`, FSD50K dev `87/100`.
     - **(iii) Single-token class names separately whenever `n >= 20`**:
       - Qwen2.5-7B: FSD50K eval `n = 29` *(reported)*, FSD50K dev `n = 27` *(reported)*, ESC-50 `n = 19` *(< 20, noted)*.
       - Llama-3.1-8B: FSD50K eval `n = 30` *(reported)*, FSD50K dev `n = 27` *(reported)*, ESC-50 `n = 19` *(< 20, noted)*.

4. **SECONDARY — LLM vs. CPU Lookup:**
   - Compared strictly using the **exact same fitted map, layer, and clips** (`mid - cpu_mid`, `input - cpu_input`, `real_mid - cpu_real_mid`). Always report the exact paired difference Δ and its **95% class-level bootstrap CI**; never call `p > 0.05` a "match".

5. **EXPLORATORY ONLY — Step 6 (`step6_explain_drop_2x2.py`):**
   - `2 × 2` on ESC-50 with Qwen2.5-7B on the exact same `873` clean concepts: `{Ridge, Procrustes} × {old buggy Job 6 settings (L9 + radial_s3.0_norm), fixed Step 2 settings}`. Explicitly labeled exploratory only.

6. **EXPLORATORY ONLY — Step 7 (`step7_meaning_fixed.py`):**
   - Rerun Job 7 semantic yes/no probes (`living`, `machine`, `indoors` — `"dangerous"` dropped since it had only 2 Yes classes) + free-form naming on ESC-50 with Qwen2.5-7B using the locked Step 2 settings and all `873` clean concepts.

---

## 3. Statistical & Artifact Standards

- Save per-clip CSVs for every arm and verify every reported number programmatically against the CSVs (`< 1e-4`).
- Unit of inference: **classes** (`n = 50 / 90 / 100`) for 10-way & binary probes; **pairs** (`n = 25 / 16 / 7`) for 2-way pairs.
- Always report **both raw and calibrated** scores, **95% bootstrap CIs**, **exact chance**, and **every arm including failures**.
- No audio, model weights, caches, or `.npz` files committed to git.
