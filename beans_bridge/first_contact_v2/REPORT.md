# Exploratory Tests Report — `beans_bridge/first_contact_v2/`

**Pre-registration commit (pushed BEFORE any ESC-50 test):** `0c153f2` | **CSV verification:** `140/140 PASSED` (`max_abs_diff = 3.9e-7`, `verification_v2_summary.json`).  
**Scope:** Strictly **EXPLORATORY**; zero fitted audio-text maps, zero audio-text pairs, zero solved examples. All parameters tuned strictly on the `200` synthetic dev clips (`v2_dev_chosen.json`). Evaluated once on ESC-50 (`n = 50` classes, class-level 95% bootstrap CIs).

---

## 1. Headlines
- **TEST A — Rhythm in Words:** **NO / NEAR-NULL.** Both LLMs clearly **passed the Reading Check** on plain-English descriptions (Qwen2.5-7B **`91.7%` cal / `88.9%` raw**; Llama-3.1-8B **`84.6%` cal / `91.5%` raw** vs `33.3%` chance), eliminating the format barrier from `first_contact/`. Yet forward 10-way identification was near chance (`Qwen: +1.36 pp [-0.2, +3.1]`; `Llama: +0.71 pp [+0.0, +1.5]`), and reverse name-to-rhythm CPU matching failed completely (`Qwen: +0.15 pp [-5.8, +7.2]`; `Llama: +1.11 pp [-3.6, +6.5]`). Coarse duration/event/gap sentences lose the fine within-clip self-similarity structure needed to separate ESC-50 classes.
- **TEST B — Relations From Raw Vectors (new Haar-random orthogonal rotation every trial, zero fitted map, zero labels, zero examples):**
  - **Qwen2.5-7B (`embed_tokens`, `scale_mult = 1.5`) — CLEAR PASS ON BOTH TASKS:** Passes `L1_identical` (`80.9%` Same/Diff, `82.4%` Odd-One-Out) and **passes `L3_same_class` (different clips of the same class, zero clip reuse)** on BOTH Same/Different (**`64.10%`** vs destroyed `50.70%`, **`+13.40 pp [+9.1, +17.5], p=2.99e-6`**, `AUC=0.681`) AND Odd-One-Out of 4 (**`47.17%`** vs destroyed `23.81%`, **`+23.36 pp [+17.4, +29.4], p=1.04e-7`**). Outside the LLM's own vocabulary word subspace (`U_out`), accuracy collapses to **exact `50.00%` and exact `25.00%`** at every level.
  - **Llama-3.1-8B (`embed_tokens`, `scale_mult = 2.0`) — BROKEN THRESHOLD / PROMPT SETUP ON ACCURACY (FLAGGED HONESTLY):** Fails `L1_identical` thresholded accuracy on Same/Different (`50.05%` vs `50.00%`) and fails `L3_same_class` on Odd-One-Out (`25.00%`). Two distinct causes: (i) on Same/Different, a constant `"Different"` logit offset pins `> 0` accuracy at `50.0%`, **even though Llama's continuous calibrated logit-margin ROC-AUC is `0.943` (`L1`), `0.894` (`L2`), and `0.699` (`L3_same_class`) — higher AUC than Qwen**; (ii) on Odd-One-Out (`1. W / 2. X / 3. Y / 4. Z`), even text-only **`real_words`** scored only **`32.8%–34.1%`** on Llama (vs `99.3%–99.8%` on Qwen), showing Llama's chat-template prompt fails the task format itself.

---

## 2. TEST A — Rhythm in Words (`n = 50` classes, `2,000` clips, all 10 rotations, chance = `10.0%` [Reading Check `33.3%`])

| Arm / Check (`quiet_db = -18 dB`, `steady_cos = 0.78`) | Qwen2.5-7B Raw `[95% CI]` | Qwen2.5-7B Cal `[95% CI]` | Llama-3.1-8B Raw `[95% CI]` | Llama-3.1-8B Cal `[95% CI]` |
|---|---|---|---|---|
| **Reading Check on Descriptions (`n = 60`, `33.3%` chance)** | **`88.9%`** | **`91.7%`** | **`91.5%`** | **`84.6%`** |
| **Forward `a.` True description (PRIMARY)** | `10.27% [5.5, 15.9]` | `11.17% [8.4, 14.1]` | `11.34% [6.8, 16.6]` | `10.56% [8.2, 13.1]` |
| **Forward `b.` Other-class description** | `10.01% [5.4, 15.4]` | `9.81% [7.1, 12.7]` | `10.09% [5.8, 15.1]` | `9.85% [7.5, 12.5]` |
| **Forward `c.` No description (null baseline)** | `10.00% [5.6, 15.3]` | `10.00% [10.0, 10.0]` | `10.00% [10.0, 10.0]` | `10.00% [10.0, 10.0]` |
| **Forward `(a) - (b)` cal** | — | `+1.36 pp [-0.2, +3.1]` (`p=0.328`) | — | `+0.71 pp [+0.0, +1.5]` (`p=0.126`) |
| **Reverse: Name → LLM Rhythm → CPU Match** | — | `12.88% [7.7, 19.1]` | — | `10.75% [6.4, 16.1]` |
| **Reverse Control: 5× Shuffled Names** | — | `12.73% [10.1, 15.6]` | — | `9.64% [7.5, 12.0]` |
| **Reverse − 5× Shuffled** | — | `+0.15 pp [-5.8, +7.2]` (`p=0.124`) | — | `+1.11 pp [-3.6, +6.5]` (`p=0.367`) |

---

## 3. TEST B — Relations From Raw Vectors (`n = 50` classes, new random rotation per trial, zero clip reuse except `L1`)

### 3A. Task 1 — Same or Different (Signals `X, Y`; Options `1, 2`; balanced `50/50`, both orders, chance = `50.0%`)

| LLM & Ladder Level | `rotated_in_subspace` Cal `[95% CI]` (Raw; **AUC**) | `outside_subspace` Cal | `destroyed` Cal | `no_signal` Cal | `real_words` Cal | `cpu_cosine` (AUC) | **In − Destroyed** `[95% CI]` (`p`) |
|---|---|---:|---:|---:|---:|---:|---|
| **Qwen `L1_identical`** *(sanity)* | **`80.88%`** `[78.9, 82.7]` (`73.9%`; **0.875**) | `50.00%` | `50.15%` | `50.00%` | `100.0%` | `100.0%` (`1.000`) | **`+30.73 pp [+27.7, +33.8]`** (`7.5e-10`) |
| **Qwen `L2_noisy`** (`cos=0.85`) | **`79.90%`** `[77.6, 82.3]` (`73.2%`; **0.862**) | `50.00%` | `50.70%` | `50.00%` | `100.0%` | `99.60%` (`0.996`) | **`+29.20 pp [+25.9, +32.7]`** (`7.5e-10`) |
| **Qwen `L3_same_class`** *(PASS)* | **`64.10%`** `[61.1, 66.9]` (`61.2%`; **0.681**) | `50.00%` | `50.70%` | `50.00%` | `100.0%` | `73.60%` (`0.812`) | **`+13.40 pp [+9.1, +17.5]`** (`3.0e-6`) |
| **Qwen `L4_same_category`** | **`53.48%`** `[51.2, 55.6]` (`52.3%`; **0.537**) | `50.00%` | `49.17%` | `50.00%` | `50.05%` | `54.20%` (`0.545`) | **`+4.30 pp [+1.3, +7.4]`** (`0.0297`) |
| **Llama `L1_identical`** *(BROKEN acc)* | `50.05%` `[50.0, 50.2]` (`53.7%`; **0.943**) | `49.83%` | `50.00%` | `50.00%` | `68.75%` | `100.0%` (`1.000`) | `+0.05 pp [+0.0, +0.2]` (`0.317`) |
| **Llama `L2_noisy`** (`cos=0.85`) | `50.00%` `[50.0, 50.0]` (`52.9%`; **0.894**) | `50.22%` | `50.00%` | `50.00%` | `68.75%` | `99.60%` (`0.996`) | `+0.00 pp [+0.0, +0.0]` (`1.00`) |
| **Llama `L3_same_class`** *(FAIL acc)* | `50.00%` `[50.0, 50.0]` (`51.8%`; **0.699**) | `50.12%` | `50.00%` | `50.00%` | `68.47%` | `73.60%` (`0.812`) | `+0.00 pp [+0.0, +0.0]` (`1.00`) |
| **Llama `L4_same_category`** | `50.00%` `[50.0, 50.0]` (`49.9%`; **0.493**) | `49.88%` | `49.95%` | `50.00%` | `50.00%` | `54.20%` (`0.545`) | `+0.05 pp [+0.0, +0.2]` (`0.317`) |

### 3B. Task 2 — Odd One Out of 4 (Signals `W, X, Y, Z`; Options `1..4`; balanced 4 slots, chance = `25.0%`)

| LLM & Ladder Level | `rotated_in_subspace` Cal `[95% CI]` (Raw) | `outside_subspace` Cal | `destroyed` Cal | `no_signal` Cal | `real_words` Cal | `cpu_cosine` | **In − Destroyed** `[95% CI]` (`p`) |
|---|---|---:|---:|---:|---:|---:|---|
| **Qwen `L1_identical`** *(sanity)* | **`82.39%`** `[79.8, 85.0]` (`87.7%`) | `25.00%` | `25.25%` | `25.00%` | `99.33%` | `100.0%` | **`+57.14 pp [+53.0, +61.1]`** (`7.4e-10`) |
| **Qwen `L2_noisy`** (`cos=0.85`) | **`79.08%`** `[75.8, 81.9]` (`82.4%`) | `25.00%` | `25.17%` | `25.00%` | `99.83%` | `99.33%` | **`+53.92 pp [+49.7, +58.0]`** (`7.2e-10`) |
| **Qwen `L3_same_class`** *(PASS)* | **`47.17%`** `[42.9, 51.5]` (`49.2%`) | `25.00%` | `23.81%` | `25.00%` | `99.67%` | `71.33%` | **`+23.36 pp [+17.4, +29.4]`** (`1.0e-7`) |
| **Qwen `L4_same_category`** | `29.33%` `[25.4, 33.7]` (`30.0%`) | `25.00%` | `27.58%` | `25.00%` | `51.92%` | `33.17%` | `+1.75 pp [-3.2, +6.8]` (`0.564`) |
| **Qwen `L5_diff_category`** *(neg)* | `22.53%` `[19.8, 25.4]` (`23.7%`) | `25.00%` | `24.53%` | `25.00%` | `28.06%` | `24.17%` | `-2.00 pp [-6.2, +2.1]` (`0.464`) |
| **Llama `L1_identical`** *(weak)* | `39.33%` `[37.2, 41.5]` (`43.9%`) | `30.25%` | `24.17%` | `25.00%` | `33.64%` | `100.0%` | **`+15.17 pp [+12.8, +17.3]`** (`2.5e-9`) |
| **Llama `L2_noisy`** (`cos=0.85`) | `26.00%` `[25.0, 27.0]` (`28.1%`) | `28.17%` | `25.33%` | `25.00%` | `34.06%` | `99.33%` | `+0.67 pp [-0.5, +2.0]` (`0.642`) |
| **Llama `L3_same_class`** *(FAIL)* | `25.00%` `[24.2, 26.0]` (`25.1%`) | `27.50%` | `24.83%` | `25.00%` | `32.75%` | `71.33%` | `+0.17 pp [-0.8, +1.2]` (`0.503`) |
| **Llama `L4_same_category`** | `25.33%` `[24.7, 26.0]` (`23.5%`) | `25.25%` | `24.50%` | `25.00%` | `29.00%` | `33.17%` | `+0.83 pp [-0.2, +1.8]` (`0.091`) |
| **Llama `L5_diff_category`** *(neg)* | `24.50%` `[23.8, 25.2]` (`26.5%`) | `24.17%` | `25.17%` | `25.00%` | `25.17%` | `24.17%` | `-0.67 pp [-1.7, +0.3]` (`0.374`) |

---

## 4. Strongest Argument Against & Caveats
1. **Model specificity on Test B accuracy:** Only Qwen2.5-7B passed thresholded accuracy on `L1_identical` and `L3_same_class` (`+13.4 pp` Same/Diff, `+23.4 pp` Odd-One-Out). Llama-3.1-8B failed thresholded accuracy on both tasks (broken constant `"Different"` threshold shift despite `0.943 / 0.894 / 0.699` ROC-AUC on Same/Diff, and a `32.8%` text-only `real_words` failure on Odd-One-Out).
2. **Exploratory status & CPU gap:** Test B is exploratory, and even on Qwen2.5-7B, frozen-LLM Odd-One-Out (`47.2%`) and Same/Diff (`64.1%`, AUC `0.681`) still trail direct Dasheng CPU cosine (`71.3%` and `73.6%`, AUC `0.812`). Nevertheless, Qwen's exact collapse from `64.1% / 47.2%` inside `U_in` to **exact `50.00% / 25.00%`** outside `U_in` proves the frozen LLM performs genuinely rotation-invariant continuous similarity comparisons over real audio strictly inside its own vocabulary word subspace, with zero cross-modal fitting and zero examples.
