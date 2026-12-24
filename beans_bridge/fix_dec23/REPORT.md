# Bug-Fix Rerun & Fresh Holdout Report (`beans_bridge/fix_dec23/`)

**Pre-registration commit (pushed BEFORE any real-audio test):** `b54ca8e`  
**CSV-vs-JSON programmatic verification:** **`291/291 PASSED`**, `max_abs_diff = 5.6e-7` ([verify_fix_dec23.py](verify_fix_dec23.py) → `verification_summary.json`).  
**Scope:** Dasheng only; `873` cleaned non-ESC-50 synthetic AudioLDM2 concepts (`163` Job 1 + `710` Job 6, filtered per FSD50K group against that group's 10 text class names with zero real audio); frozen `Qwen2.5-7B-Instruct` and `Llama-3.1-8B-Instruct`. **Zero settings were changed after the `b54ca8e` pre-registration push.**

---

## 1. Bug Fixed & Unit Test Verification

- **Bug in `overnight_dec23/job4_main_test/run_job4_llm.py`:** `synth_select_layer_and_scale` passed 10 items in class order `0..9` into `eval_10way_group`, which assigned clip `i` cyclic rotation `r = i % 10` (`letter j` holds canonical class `(j + r) % 10`), placing the true class at letter `A` on every clip. Real-audio callers also used global index `i % 10` rather than per-class balanced rotations.
- **Fix ([eval_core.py](eval_core.py)):**
  - All synthetic Oracle scans and synthetic selection score **every item under all 10 cyclic rotations (`r = 0..9`)** and average per class (`eval_10way_all_rotations`), with exact `1/k` tie-splitting.
  - All real-audio 10-way evaluations assign balanced rotations **within each class** (`eval_10way_group_balanced`), and 2-way scoring uses exact `0.5` credit on `0.0` ties identically in JSON and CSVs.
- **Unit Test ([test_rotation_invariance.py](test_rotation_invariance.py) → `unit_test_results.json`, PASSED before any GPU job):**
  - Old bug reproduced: fixed-`A` fake model scores `100.0%`, fixed `B..J` score `0.0%`.
  - Fixed `eval_10way_all_rotations`: **exact `10.000000%`** for each of the 10 fixed-letter models `A..J` (raw and calibrated, class-ordered and uneven).
  - Fixed `eval_10way_group_balanced`: **exact `10.000000%`** for each letter `A..J` on ESC-50 (`n_c=40`), and **exact `10.000000%`** letter-stratified (`[9.80%, 10.20%]` unweighted) on uneven FSD50K counts; exact `50.000000%` on 2-way ties.

---

## 2. Locked Synthetic-Only Selection (Step 2 — Selection Scores Only, NEVER Test Results)

Exhaustive search on `200` held-out synthetic concepts (`20` disjoint 10-way groups across 5 folds × **all 10 rotations** = `2,000` queries/cell) across every readable hidden layer + `embed_tokens` × `{Procrustes, Ridge(λ*)}` × all `13` recipes from `stage4_qwen_best_point.py` and `run_job4_llm.py`. Ridge λ was selected strictly via 5-fold synthetic CPU CV from `{0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300}` (all logged in `chosen_settings.json`).

| LLM | Slot | Locked Layer | Method | Synth-CV λ | Locked Recipe | **Selection Score** (cal / raw, 200 synth × 10 rots) | Best Mid Procrustes (**Selection Score**) |
|---|---|---|---|---:|---|---|---|
| **Qwen2.5-7B** | **Hidden** | **`L6`** | **`ridge`** | **`0.3`** | **`radial_s2.0_norm`** | `50.72%` / `49.38%` *(selection)* | `L11` / `radial_s1.5_norm`: `42.86%` / `37.15%` |
| **Qwen2.5-7B** | **Input** | **`embed_tokens`** | **`ridge`** | **`0.3`** | **`zeromean_s2.0`** | `38.58%` / `36.53%` *(selection)* | `embed_tokens` / `dev_s1.5_norm`: `33.43%` / `32.33%` |
| **Llama-3.1-8B** | **Hidden** | **`L3`** | **`ridge`** | **`0.3`** | **`radial_s2.0_norm`** | `50.89%` / `46.00%` *(selection)* | `L6` / `radial_s2.0_norm`: `44.46%` / `40.43%` |
| **Llama-3.1-8B** | **Input** | **`embed_tokens`** | **`ridge`** | **`0.3`** | **`radial_s5.0_norm`** | `40.32%` / `36.58%` *(selection)* | `embed_tokens` / `zeromean_s2.0`: `34.03%` / `33.47%` |

*(Fixed all-10-rotation synthetic Oracle readable layers `>= 80%` cal: Qwen `L0–L14` [`81.4%–94.3%`; `embed=52.2%`]; Llama `L0–L9` [`84.2%–93.8%`; `embed=74.7%`; cliff `L10=77.1% → L11=35.4%`].)*

---

## 3. PRIMARY CONFIRMATORY TEST (Run ONCE): Fresh FSD50K Dev Unused Leaf Classes (`n = 100` classes, `3,586` clips)

Disjoint from all `90` FSD50K eval classes in `overnight_dec23`; `10` fixed 10-way groups locked and pushed in `fsd50k_dev_groups_locked.json` (`b54ca8e`) before download or scoring. Per-group synthetic concept filter (`fsd50k_dev_873_masks.json`): `666–766` kept concepts (zero real audio). Chance = **`10.00%`**.

| Arm (10-way, `n = 100` classes) | Qwen2.5-7B Raw `[95% CI]` | Qwen2.5-7B Cal `[95% CI]` | Llama-3.1-8B Raw `[95% CI]` | Llama-3.1-8B Cal `[95% CI]` |
|---|---|---|---|---|
| **Mid-Layer Mode (b) cross-dataset** *(PRIMARY)* | `20.50%` `[16.5, 24.8]` | **`21.97%`** `[18.0, 26.3]` | `20.99%` `[16.4, 25.9]` | **`23.59%`** `[18.9, 28.5]` |
| **Mid-Layer Mode (c) strict zero-real-audio** | `20.00%` `[16.1, 24.1]` | **`21.28%`** `[17.3, 25.5]` | `23.02%` `[18.8, 27.4]` | **`24.84%`** `[20.3, 29.6]` |
| **Input (`embed_tokens`) Mode (b)** | `13.87%` `[10.2, 18.0]` | `14.73%` `[11.1, 18.8]` | `19.13%` `[15.5, 23.0]` | `20.81%` `[17.4, 24.5]` |
| **Input (`embed_tokens`) Mode (c) zero-real** | `14.58%` `[11.2, 18.4]` | `14.97%` `[11.6, 18.7]` | `19.08%` `[15.2, 23.2]` | `20.33%` `[16.7, 24.2]` |
| **CPU Lookup Mid Mode (b)** *(same map/layer/clips)* | `25.48%` `[20.7, 30.3]` | `25.48%` `[20.7, 30.3]` | `28.20%` `[23.4, 33.2]` | `28.20%` `[23.4, 33.2]` |
| **CPU Lookup Mid Mode (c) zero-real** | `24.33%` `[19.0, 29.9]` | `24.33%` `[19.0, 29.9]` | `24.41%` `[18.9, 30.2]` | `24.41%` `[18.9, 30.2]` |
| **CPU Lookup Input Mode (b)** | `17.36%` `[13.8, 21.1]` | `17.36%` `[13.8, 21.1]` | `21.09%` `[17.3, 25.1]` | `21.09%` `[17.3, 25.1]` |
| **CPU Lookup Input Mode (c) zero-real** | `16.20%` `[12.2, 20.4]` | `16.20%` `[12.2, 20.4]` | `18.44%` `[14.5, 22.7]` | `18.44%` `[14.5, 22.7]` |
| **Real-Audio Fitted Mid** *(90 other classes)* | `28.91%` `[24.7, 33.1]` | `30.54%` `[26.5, 34.6]` | `32.77%` `[28.3, 37.4]` | `35.51%` `[30.9, 40.4]` |
| **Real-Audio CPU Lookup Mid** | `32.07%` `[27.0, 37.3]` | `32.07%` `[27.0, 37.3]` | `35.51%` `[30.1, 41.0]` | `35.51%` `[30.1, 41.0]` |
| **Shuffled 5× Mid Mean (Mode b)** | `9.58%` `[7.6, 11.8]` | `9.62%` `[7.5, 11.8]` | `10.05%` `[7.4, 13.1]` | `9.88%` `[7.4, 12.7]` |
| **No-Audio Null** | `10.25%` `[7.0, 13.9]` | `10.00%` `[10.0, 10.0]` | `10.05%` `[7.2, 13.3]` | `10.00%` `[10.0, 10.0]` |
| **Text Oracle Mid / Input** | `98.35%` / `84.10%` | `99.19%` / `85.47%` | `97.60%` / `90.32%` | `98.50%` / `91.47%` |

**Primary Test Verdicts (Calibrated 10-way, `n = 100` classes):**
- **Qwen2.5-7B:** Mid Mode (b) − 5-Shuffle = **`+12.35 pp [+9.3, +15.5], p = 2.58e-11`**; Mid Mode (c, zero-real) − 5-Shuffle = **`+11.65 pp [+8.6, +14.8], p = 1.08e-10`**.
- **Llama-3.1-8B:** Mid Mode (b) − 5-Shuffle = **`+13.71 pp [+10.4, +17.2], p = 3.41e-13`**; Mid Mode (c, zero-real) − 5-Shuffle = **`+14.95 pp [+11.4, +18.7], p = 8.72e-12`**.
- **LLM vs CPU Lookup (exact same map, layer, clips):** Qwen Mid(b) − CPU = **`-3.51 pp [-9.3, +2.1]`** (`p=0.259`), Mode(c) = **`-3.05 pp [-9.9, +3.6]`**; Llama Mid(b) − CPU = **`-4.61 pp [-9.9, +0.7]`** (`p=0.061`), Mode(c) = **`+0.42 pp [-5.9, +6.8]`**.
- **Synthetic vs Real-Audio Fitted (90 other classes):** Synthetic trails real-labeled audio on both LLMs (`Qwen: -8.57 pp [-13.5, -3.6], p=0.0013`; `Llama: -11.92 pp [-17.6, -6.4], p=1.46e-4`).
- **2-Way Same-Parent Pairs (`n = 7`, chance = `50.0%`):** Qwen Mid(b) `61.95%` `[51.1, 74.2]` / Mid(c) `62.81%` `[53.6, 72.9]` vs Shuf5 `50.03%`; Llama Mid(b) `59.40%` `[50.9, 69.0]` / Mid(c) `62.91%` `[54.7, 72.3]` vs Shuf5 `53.47%` (Real-audio: Qwen `67.42%`, Llama `76.15%`).

---

## 4. SECONDARY — Rerun After Bug Fix (NOT a Fresh Test): ESC-50 (`n = 50`) & FSD50K Eval (`n = 90`)

### 4A. ESC-50 (`n = 50` classes, `2,000` clips, `25` pairs; all `873` clean concepts; chance = `10.0%` / `50.0%`)

| Arm (10-way, `n = 50` classes) | Qwen2.5-7B Raw `[95% CI]` | Qwen2.5-7B Cal `[95% CI]` | Llama-3.1-8B Raw `[95% CI]` | Llama-3.1-8B Cal `[95% CI]` |
|---|---|---|---|---|
| **Mid-Layer Mode (b) cross-dataset** | `26.40%` `[20.8, 32.3]` | **`27.35%`** `[21.6, 33.4]` | `29.28%` `[22.3, 36.5]` | **`30.63%`** `[23.3, 38.4]` |
| **Mid-Layer Mode (c) strict zero-real** | `25.77%` `[19.6, 32.3]` | **`26.90%`** `[20.8, 33.5]` | `30.99%` `[24.5, 37.7]` | **`32.03%`** `[25.4, 38.9]` |
| **Input (`embed_tokens`) Mode (b)** | `17.89%` `[12.6, 23.6]` | `17.65%` `[12.8, 23.1]` | `23.57%` `[18.1, 29.6]` | `24.93%` `[19.2, 30.9]` |
| **Input (`embed_tokens`) Mode (c) zero-real** | `18.92%` `[13.4, 25.0]` | `18.25%` `[12.9, 24.3]` | `22.75%` `[17.5, 28.6]` | `23.69%` `[18.6, 29.1]` |
| **CPU Lookup Mid Mode (b) / Mode (c)** | `22.45%` / `20.60%` | `22.45%` / `20.60%` | `28.10%` / `23.50%` | `28.10%` / `23.50%` |
| **CPU Lookup Input Mode (b) / Mode (c)** | `18.60%` / `19.15%` | `18.60%` / `19.15%` | `20.05%` / `21.25%` | `20.05%` / `21.25%` |
| **Real-Audio Fitted Mid** *(40 other classes)* | `22.29%` `[16.8, 28.2]` | `23.25%` `[17.9, 28.8]` | `24.14%` `[18.5, 30.1]` | `25.62%` `[20.1, 31.5]` |
| **Real-Audio CPU Lookup Mid** | `28.15%` `[19.9, 36.9]` | `28.15%` `[19.9, 36.9]` | `29.75%` `[21.9, 38.0]` | `29.75%` `[21.9, 38.0]` |
| **Shuffled 5× Mid Mean (Mode b)** | `9.41%` `[7.0, 12.1]` | `9.04%` `[6.7, 11.7]` | `8.84%` `[6.2, 11.9]` | `8.74%` `[6.5, 11.1]` |
| **No-Audio Null** | `10.00%` `[5.7, 14.8]` | `10.00%` `[10.0, 10.0]` | `10.00%` `[6.7, 13.8]` | `10.00%` `[10.0, 10.0]` |
| **Text Oracle Mid / Input** | `100.0%` / `95.00%` | `100.0%` / `95.40%` | `98.30%` / `97.20%` | `99.10%` / `97.30%` |
| **2-Way Pair-Alone Mid(b) / Mid(c) / Shuf5 (`n=25`)** | `64.7%` / `66.1%` / `48.6%` | `64.25%` / `64.75%` / `47.93%` | `67.4%` / `69.7%` / `47.6%` | `67.77%` / `69.25%` / `47.77%` |

- **Key Contrasts (ESC-50, cal):** Qwen Mid(b) − Shuf5 = **`+18.31 pp [+13.2, +23.5]` (`p=1.18e-7`)**, Mid(b) − CPU = `+4.90 pp [-2.5, +12.2]` (`p=0.306`), Mid(c) − CPU(c) = `+6.30 pp [-2.5, +14.7]`; Llama Mid(b) − Shuf5 = **`+21.89 pp [+15.8, +28.2]` (`p=9.64e-8`)**, Mid(c) − Shuf5 = **`+23.28 pp [+17.2, +29.5]` (`p=7.15e-11`)**, Mid(b) − CPU = `+2.53 pp [-6.3, +11.3]` (`p=0.866`), Mid(c) − CPU(c) = `+8.52 pp [-0.3, +17.0]`.

### 4B. FSD50K Eval (`n = 90` classes, `4,014` clips, `16` pairs; per-group filtered `673–764` concepts)

| Arm (10-way, `n = 90` classes) | Qwen2.5-7B Raw `[95% CI]` | Qwen2.5-7B Cal `[95% CI]` | Llama-3.1-8B Raw `[95% CI]` | Llama-3.1-8B Cal `[95% CI]` |
|---|---|---|---|---|
| **Mid-Layer Mode (b) cross-dataset** | `23.03%` `[18.3, 28.1]` | **`22.34%`** `[17.8, 27.1]` | `21.59%` `[16.9, 26.6]` | **`24.14%`** `[19.3, 29.3]` |
| **Mid-Layer Mode (c) strict zero-real** | `22.96%` `[18.6, 27.7]` | **`23.62%`** `[19.2, 28.5]` | `24.65%` `[20.0, 29.5]` | **`27.02%`** `[22.2, 32.1]` |
| **Input (`embed_tokens`) Mode (b)** | `16.25%` `[12.3, 20.7]` | `15.94%` `[12.3, 20.0]` | `18.75%` `[14.9, 22.8]` | `20.73%` `[17.2, 24.5]` |
| **Input (`embed_tokens`) Mode (c) zero-real** | `15.26%` `[11.5, 19.6]` | `14.81%` `[11.5, 18.5]` | `17.65%` `[14.2, 21.3]` | `20.54%` `[17.1, 24.1]` |
| **CPU Lookup Mid Mode (b) / Mode (c)** | `22.21%` / `20.13%` | `22.21%` / `20.13%` | `26.49%` / `22.70%` | `26.49%` / `22.70%` |
| **CPU Lookup Input Mode (b) / Mode (c)** | `17.18%` / `16.65%` | `17.18%` / `16.65%` | `21.12%` / `19.73%` | `21.12%` / `19.73%` |
| **Real-Audio Fitted Mid** *(80 other classes)* | `27.72%` `[23.2, 32.7]` | `27.10%` `[22.8, 31.6]` | `31.64%` `[26.6, 36.8]` | `34.20%` `[29.2, 39.4]` |
| **Real-Audio CPU Lookup Mid** | `30.02%` `[25.0, 35.5]` | `30.02%` `[25.0, 35.5]` | `33.92%` `[28.5, 39.8]` | `33.92%` `[28.5, 39.8]` |
| **Shuffled 5× Mid Mean (Mode b)** | `10.29%` `[8.0, 13.0]` | `10.39%` `[8.0, 13.1]` | `10.31%` `[7.6, 13.2]` | `10.03%` `[7.6, 12.7]` |
| **No-Audio Null** | `10.17%` `[7.2, 13.5]` | `10.00%` `[10.0, 10.0]` | `10.05%` `[6.6, 14.0]` | `10.00%` `[10.0, 10.0]` |
| **Text Oracle Mid / Input** | `96.51%` / `83.47%` | `96.66%` / `85.88%` | `95.70%` / `88.56%` | `96.73%` / `90.40%` |
| **2-Way Pair-Alone Mid(b) / Mid(c) / Shuf5 (`n=16`)** | `58.5%` / `57.8%` / `49.8%` | `60.26%` / `61.51%` / `50.32%` | `64.0%` / `60.4%` / `51.5%` | `61.24%` / `62.24%` / `49.81%` |

- **Key Contrasts (FSD50K eval, cal):** Qwen Mid(b) − Shuf5 = **`+11.95 pp [+8.4, +15.8]` (`p=1.82e-8`)**, Mid(b) − CPU = `+0.13 pp [-4.4, +4.8]` (`p=0.966`); Llama Mid(b) − Shuf5 = **`+14.12 pp [+10.0, +18.5]` (`p=1.76e-8`)**, Mid(c) − Shuf5 = **`+16.99 pp [+12.5, +21.9]` (`p=4.96e-10`)**, Mid(b) − CPU = `-2.35 pp [-7.1, +2.5]` (`p=0.273`), Mid(c) − CPU(c) = `+4.32 pp [-2.4, +10.7]`.

---

## 5. Hidden Layer vs. Input Layer (`both_layers_readable_classes.json`, Pre-Locked Text-Only)

| LLM | Dataset | Subset (Locked From Text Only) | `n` | Mid(b) Cal | Input(b) Cal | Δ Mode (b) `[95% CI]` (`p`) | Δ Mode (c, zero-real) `[95% CI]` (`p`) |
|---|---|---|---:|---:|---:|---|---|
| **Qwen2.5-7B** | **FSD50K dev** *(fresh)* | All classes | 100 | `21.97%` | `14.73%` | **`+7.24 pp [+4.0, +10.6]`** (`1.65e-7`) | **`+6.31 pp [+2.7, +9.9]`** (`2.90e-4`) |
| **Qwen2.5-7B** | **FSD50K dev** *(fresh)* | **Both readable ≥ 8/10 rots** | 80 | `19.46%` | `13.20%` | **`+6.26 pp [+2.4, +10.0]`** (`2.68e-5`) | **`+5.16 pp [+1.1, +9.3]`** (`0.0076`) |
| **Qwen2.5-7B** | **FSD50K dev** *(fresh)* | **Single-token names (≥ 20)** | 27 | `17.10%` | `15.65%` | `+1.45 pp [-6.2, +8.4]` (`0.355`) | `-1.22 pp [-9.7, +7.2]` (`0.910`) |
| **Qwen2.5-7B** | FSD50K eval *(rerun)* | **Both readable ≥ 8/10 rots** | 72 | `22.45%` | `16.66%` | **`+5.79 pp [+1.1, +10.5]`** (`0.0090`) | **`+8.38 pp [+3.5, +13.3]`** (`0.0016`) |
| **Qwen2.5-7B** | FSD50K eval *(rerun)* | **Single-token names (≥ 20)** | 29 | `24.21%` | `15.12%` | **`+9.09 pp [+2.0, +16.7]`** (`0.0288`) | `+9.16 pp [+1.3, +17.8]` (`0.155`) |
| **Qwen2.5-7B** | ESC-50 *(rerun)* | **Both readable ≥ 8/10 rots** | 48 | `27.86%` | `17.50%` | **`+10.36 pp [+4.3, +16.2]`** (`0.0024`) | **`+9.35 pp [+2.1, +16.5]`** (`0.0091`) |
| **Llama-3.1-8B** | **FSD50K dev** *(fresh)* | All classes | 100 | `23.59%` | `20.81%` | `+2.78 pp [-0.9, +6.6]` (`0.383`) | **`+4.50 pp [+0.1, +9.0]`** (`0.0357`) |
| **Llama-3.1-8B** | **FSD50K dev** *(fresh)* | **Both readable ≥ 8/10 rots** | 87 | `22.61%` | `20.69%` | `+1.92 pp [-2.0, +6.0]` (`0.698`) | `+3.17 pp [-1.7, +7.9]` (`0.159`) |
| **Llama-3.1-8B** | **FSD50K dev** *(fresh)* | **Single-token names (≥ 20)** | 27 | `25.01%` | `27.11%` | `-2.11 pp [-9.5, +5.5]` (`0.367`) | `-2.65 pp [-14.3, +8.0]` (`0.878`) |
| **Llama-3.1-8B** | FSD50K eval *(rerun)* | **Both readable ≥ 8/10 rots** | 78 | `24.37%` | `20.73%` | `+3.64 pp [-0.8, +8.2]` (`0.300`) | **`+8.01 pp [+2.7, +13.5]`** (`0.0030`) |
| **Llama-3.1-8B** | FSD50K eval *(rerun)* | **Single-token names (≥ 20)** | 30 | `23.84%` | `22.57%` | `+1.27 pp [-6.3, +9.4]` (`0.923`) | `+6.00 pp [-1.2, +13.5]` (`0.188`) |
| **Llama-3.1-8B** | ESC-50 *(rerun)* | **Both readable ≥ 8/10 rots** | 48 | `31.10%` | `24.57%` | `+6.53 pp [-0.5, +13.4]` (`0.0718`) | **`+8.85 pp [+1.4, +16.6]`** (`0.0359`) |

*(ESC-50 had `19 < 20` single-token names on both LLMs, so omitted from the ≥ 20 table per protocol.)*  
**Takeaway:** On Qwen2.5-7B, hidden-layer injection clearly beats `embed_tokens` even when restricted to classes both layers read cleanly (`+5.8` to `+10.4 pp`), though the gap disappears on single-token names on fresh FSD50K dev (`+1.45 pp [-6.2, +8.4]`). On Llama-3.1-8B, `embed_tokens` with `radial_s5.0_norm` is much stronger (`20.8%–24.9%`), so hidden-vs-input Mode (b) CIs cross zero on all subsets (and single-token dev slightly favors input, `-2.11 pp [-9.5, +5.5]`), while Mode (c) zero-real still favors hidden `L3` on ESC-50 and FSD50K eval.

---

## 6. EXPLORATORY ONLY — Explaining the ESC-50 Drop (`2 × 2` on Qwen2.5-7B, Same 873 Concepts)

Decomposes `{Ridge, Procrustes} × {old buggy Job 6 settings (L9 / radial_s3.0_norm), fixed Step 2 settings}` on ESC-50 (`n = 50` classes, `2,000` clips):

| Cell (EXPLORATORY ONLY) | Layer & Recipe | Mode (b) Raw `[95% CI]` | Mode (b) Cal `[95% CI]` | Mode (c) Cal | CPU Lookup (b) |
|---|---|---:|---:|---:|---:|
| `procrustes × old_buggy` | `L9 / radial_s3.0_norm` | `16.58%` `[11.4, 22.4]` | `20.04%` `[15.5, 25.0]` | `19.08%` | `29.95%` |
| `ridge × old_buggy` | `L9 / radial_s3.0_norm` | `16.00%` `[11.1, 21.5]` | `19.17%` `[14.9, 23.9]` | `23.03%` | `28.95%` |
| `procrustes × fixed_shared` | `L6 / radial_s2.0_norm` | `21.40%` `[15.5, 27.8]` | `23.13%` `[17.7, 29.0]` | `20.19%` | `24.05%` |
| `procrustes × fixed_best_proc` | `L11 / radial_s1.5_norm` | `17.22%` `[11.6, 23.4]` | `21.26%` `[16.1, 26.9]` | `20.06%` | `31.15%` |
| **`ridge × fixed`** | **`L6 / radial_s2.0_norm`** | **`26.40%`** `[20.8, 32.3]` | **`27.35%`** `[21.6, 33.4]` | **`26.90%`** | `22.45%` |

**Cause of the old drop (paired contrasts, Mode b cal, `n = 50`):**
1. **Interaction of the selection bug + Ridge vs. Procrustes:** Under the buggy `L9 / radial_s3.0_norm` settings, both Procrustes (`20.04%`) and Ridge (`19.17%`, `Δ = -0.86 pp [-5.1, +3.3]`) suffered badly (`raw` only `16.0%–16.6%`).
2. **Bug fix on Ridge:** `ridge_fixed - ridge_old_buggy` = **`+8.18 pp [+3.2, +13.1]` (`p = 0.0024`)** (`raw`: `+10.40 pp`).
3. **Method effect at fixed settings:** `ridge_fixed - proc_fixed_shared` = **`+4.22 pp [+0.5, +8.0]` (`p = 0.066`)**; `ridge_best - proc_best` = **`+6.09 pp [-0.2, +12.1]` (`p = 0.075`)**.
4. **Total recovery (`ridge_fixed - proc_old_buggy`):** **`+7.31 pp [+2.0, +12.5]` (`p = 0.0262`)** (and raw jumped `+9.82 pp`, `16.58% → 26.40%`). Note that Procrustes alone on fixed settings (`21.26%–23.13%`) only recovered `+1.2` to `+3.1 pp`, while CPU cosine lookup actually dropped from `L9/L11` (`30%–31%`) to `L6` (`22.5%–24.1%`) even as Qwen's injected accuracy rose sharply — proving `L6 + Ridge + radial_s2.0_norm` is much more readable to Qwen than `L9 + radial_s3.0_norm` despite lower raw cosine similarity.

---

## 7. Step 7 — Semantic Meaning Probes & Free-Form Naming (Qwen2.5-7B, Fixed `L6 / Ridge / s2.0`, 873 Concepts, `"dangerous"` Dropped)

ESC-50 (`n = 50` classes, `2,000` clips). Answer key = Qwen2.5-7B's own text-only Yes/No answer on the true class name.

| Question (Key Y/N, Maj) | Qwen(b) Raw `acc (bal)` | Qwen(b) Cal `acc [95% CI] (bal)` | Qwen(c) Cal `acc (bal)` | CPU-10 → txt `acc (bal)` | CPU-873 → txt `acc (bal)` | Shuf5 Cal `acc (bal)` | Null `acc (bal)` | Oracle Raw `acc` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`living`** (`20Y/30N`, `60%`) | `71.7% (65.4%)` | `53.7% [44.4, 63.5] (59.6%)` | `54.6% (60.7%)` | `65.9% (64.9%)` | `69.7% (68.2%)` | `45.1% (49.6%)` | `60.0% (50.0%)` | `98.0%` |
| **`machine`** (`14Y/36N`, `72%`) | `73.5% (52.9%)` | `61.0% [53.1, 68.8] (65.1%)` | `57.8% (65.0%)` | `73.7% (60.6%)` | `72.9% (56.0%)` | `39.4% (48.3%)` | `72.0% (50.0%)` | `96.0%` |
| **`indoors`** (`19Y/31N`, `62%`) | `63.6% (52.8%)` | `58.8% [51.0, 66.3] (55.8%)` | `56.8% (52.3%)` | `59.9% (60.1%)` | `59.3% (54.0%)` | `53.0% (52.8%)` | `62.0% (50.0%)` | `92.0%` |

- **Paired contrasts (cal accuracy vs 5-shuffle / vs open CPU-873 → text):**
  - `living`: vs Shuf5 = **`+8.58 pp [+3.2, +14.0]` (`p=0.0045`)**; vs CPU-873 → txt = **`-15.95 pp [-26.8, -4.5]` (`p=0.0072`)** (note raw Qwen `71.7%` / bal `65.4%` vs CPU-873 `69.7%` / bal `68.2%`; null-calibration over-shifts threshold toward Yes on imbalanced binary prompts).
  - `machine`: vs Shuf5 = **`+21.58 pp [+13.9, +29.1]` (`p=8.72e-6`)** (bal `65.1%` vs Shuf5 `48.3%`, and bal `+9.1 pp` above CPU-873's `56.0%`); acc vs CPU-873 = `-11.90 pp [-25.7, +2.0]` (`p=0.104`).
  - `indoors`: vs Shuf5 = `+5.79 pp [-2.3, +13.7]` (`p=0.156`); vs CPU-873 = `-0.45 pp [-6.1, +5.3]` (`p=0.811`) — **weak/inconclusive**.
- **Free-form open-ended naming (`2,000` clips, saved in `per_clip_step7_freeform.csv`):** Token overlap is **`3.45%` `[1.8, 5.5]`** Mode (b) and **`3.10%` `[1.6, 5.1]`** Mode (c) vs `0.90%` `[0.4, 1.6]` Shuf0 (`1,358` unique outputs). Open-ended generation remains **largely broken** (frequent format bleed / unrelated nouns like `"A: Hammer hitting a nail"` or `"A: Bird call"`).

---

## 8. Saved Per-Clip Audit Files (`beans_bridge/fix_dec23/`)

- `per_clip_{qwen25_7b,llama31_8b}_{esc50,fsd50k_eval,fsd50k_dev}_{10way,2way}.csv` (12 files)
- `per_clip_step6_2x2_esc50_qwen.csv`, `per_clip_step7_yesno.csv`, `per_clip_step7_freeform.csv`
- `step2_selection_{qwen25_7b,llama31_8b}.json`, `chosen_settings.json`, `both_layers_readable_classes.json`, `fsd50k_dev_groups_locked.json`, `unit_test_results.json`, `verification_summary.json`.
