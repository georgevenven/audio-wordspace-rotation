# Per-Split Nested Zero-Example Audio Alignment & Hierarchical Decomposition (10-Way → 5-Way → 2-Way)

## Executive Verdict

1. **Per-Split 100% Leakage-Free Nested Layer Selection Holds Up — and Slightly Improves Dasheng:**
   Selecting the seen-Oracle readable pool (`≥80%` cal MCQ), layer $L^*(s)$, Ridge $\lambda^*(s)$, and radial scaling recipe **independently inside each split's 40 seen classes** (zero cross-split averaging, zero unseen peeking):
   - **Dasheng (768-D, Primary):** Per-split nested **`nested_qwen_ridge`** reaches **32.15 ± 3.28% cal** (95% CI `[25.9, 38.5]%`, **26.25 ± 3.63% raw**) on 10-way unseen ESC-50 — **+21.93 ± 2.97 pts** over 5-shuffle controls (`10.22%`, $n=50$ paired Wilcoxon $p = 3.78 \times 10^{-8}$, perm $p = 0.0001$), **+8.75 ± 2.80 pts** over per-split tuned input `qwen_embed_ridge` (`23.40%`, $p = 0.0014$), and **+2.05 pts** above the global fixed-`L8` reference (`30.10%`). It recovers **92–96%** of CPU nested lookup (`34.90%` readable, $p = 0.74$; `33.40%` all-29, $p = 0.99$). Pure CPU-#1 readable layer + per-split Qwen recipe (`nested_qwen_cpuL1_ridge`) reaches **33.15 ± 3.28% cal / 27.80% raw**.
   - **SongMAE (1536-D, Replication):** Per-split nested **`nested_qwen_ridge`** reaches **25.75 ± 2.96% cal** (`[20.1, 31.6]%`, **22.75 ± 2.89% raw**) vs. **9.26%** 5-shuffle controls (**+16.49 pts**, Wilcoxon $p = 7.87 \times 10^{-7}$), recovering **91%** of CPU nested lookup (`28.35%` readable / `28.50%` all-29). *(Brutally honest nuance: when `embed_tokens` is also tuned strictly per split with radial scaling, SongMAE `qwen_embed_ridge` rises from `18.25%` to `23.10% cal / 25.40% raw`, narrowing SongMAE's hidden-vs-input gap to `+2.65 pts cal`, $p = 0.133$, whereas Dasheng's hidden-layer advantage remains decisive at `+8.75 pts`, $p = 0.0014$.)*

2. **Diagnostic Answer #1 — Does Zero-Example Alignment ONLY Separate Coarse Categories (5-Way), OR Does It ALSO Resolve Identity INSIDE the Same Category (2-Way > 50%)?**
   **BOTH — it genuinely resolves fine-grained identity inside the same ESC-50 category across BOTH encoders!**
   - **5-Way Coarse Category (chance = 20%, $n=50$ classes):**
     - **Dasheng:** `nested_qwen_ridge` = **46.25 ± 3.50%** from top-1 (`[39.5, 52.9]%`, `46.50%` by softmax category-sum) vs `20.66%` shuffled ($p = 5.95 \times 10^{-8}$); CPU nested readable = **55.20 ± 4.61%** (`55.65%` sum).
     - **SongMAE:** `nested_qwen_ridge` = **40.80 ± 3.31%** (`[34.5, 47.2]%`, `39.85%` sum) vs `18.91%` shuffled ($p = 2.54 \times 10^{-8}$); CPU nested readable = **43.40 ± 4.12%**.
   - **2-Way Within-Category (chance = 50%, 25 same-category unseen pairs, e.g. `rain vs water drops`, `sneezing vs laughing`, `mouse click vs vacuum cleaner`):**
     - **Dasheng Qwen 2-Way Pair-Alone (Headline):** **64.97 ± 3.05% null-calibrated** (95% CI `[59.3, 70.9]%`, $n=25$ Wilcoxon $p = 1.74 \times 10^{-4}$ vs 50%, $p = 2.21 \times 10^{-5}$ vs 5-shuffle `50.22%`; $n=50$ class SE `±4.49%`, $p = 0.0021$) and **61.87 ± 2.65% raw order-balanced** (`[56.9, 67.0]%`, $p = 5.45 \times 10^{-4}$ vs 50%; single orders `AB = 59.5%`, `BA = 61.4%`). Crucially, input `qwen_embed_ridge` drops to **54.35 ± 3.24% cal** ($p = 0.30$ vs 50%, indistinguishable from chance!) — so **hidden-layer injection beats input injection by +10.62 ± 2.55 pts ($p = 9.19 \times 10^{-4}$) on within-category 2-way discrimination!**
     - **Dasheng 2-Way Sliced from 10-Way:** **61.37 ± 2.74% cal** (`[56.2, 66.7]%`, $p = 9.79 \times 10^{-4}$ vs 50%; **61.53% raw**); CPU nested readable = **59.75 ± 3.48%** ($p = 0.0145$ vs 50%).
     - **SongMAE Qwen 2-Way Pair-Alone:** **60.68 ± 3.17% raw order-balanced** (`[54.7, 66.8]%`, $p = 0.0047$ vs 50%, `AB = 60.5%`, `BA = 62.2%`) and **58.60 ± 2.82% null-calibrated** (`[53.3, 64.0]%`, $p = 0.0093$ vs 50%, $p = 0.0105$ vs 5-shuffle `50.08%`).
     - **SongMAE 2-Way Sliced from 10-Way:** **60.38 ± 2.96% cal** ($p = 0.0028$ vs 50%); CPU nested readable = **61.40 ± 3.55%** ($p = 0.0080$ vs 50%).
     - **2-Way Oracle Ceiling:** **100.00% cal / 98.00% raw-balanced** at nested hidden layers (`98.00%` at `embed_tokens`); **Null / Zero-Audio = exact 50.00%**.

3. **Diagnostic Answer #2 — Does Running Qwen on Each 2-Way Pair ALONE Improve Over Slicing from 10-Way?**
   - **Dasheng:** Modest upward trend under null-calibration (**+3.60 ± 2.21 pts**, `64.97%` vs `61.37%`, $n=25$ paired Wilcoxon $p = 0.112$, not statistically significant at $n=25$), and essentially tied raw (`61.87%` vs `61.53%`, `+0.35 pts`, $p = 0.80$). Notably, Dasheng Qwen 2-way pair-alone (`64.97%`) even trends **+5.22 ± 4.06 pts** above CPU lookup (`59.75%`, $p = 0.153$, not significant).
   - **SongMAE:** No improvement over 10-way slicing (**-1.77 ± 2.19 pts cal**, `58.60%` vs `60.38%`, $p = 0.43$; **+1.30 ± 2.40 pts raw**, `60.68%` vs `59.38%`, $p = 0.62$).
   - **Null-bias caveat:** On 2-way prompts with no audio, Qwen exhibits strong lexical priors on specific pairs (e.g. `door wood knock vs washing machine`: `+3.31` logits, `crickets vs toilet flush`: `-2.69`, `crying baby vs footsteps`: `-1.69`). Subtracting this zero-leakage null bias helps Dasheng (`+3.10 pts`: `mouse click vs vacuum cleaner` jumps `66.2% → 100.0%`, `crickets vs toilet flush` `52.5% → 76.9%`), but slightly over-corrects SongMAE (`-2.08 pts`: `crying baby vs footsteps` drops `82.5% → 51.2%`), confirming the value of reporting both `raw_order_balanced` and `null_calibrated`.

![Hierarchical Decomposition Figure](fig_hierarchical_decomp.png)

---

## 1. Per-Split Nested Selection Table (100% Leakage-Free Per Split)

**Per-Split Seen-Oracle Verification:** Evaluating 10 stratified *seen* classes per split independently across all 29 layers confirms the **exact same readable pool `embed_tokens..L14` (`16` layers, Oracle cal ≥ 80%) on all 5 splits** (Split 0: `L14=97% → L15=33%`; Splits 1–4: `L14=88% → L15=28%`). Transparently, unrestricted all-29 CPU CV selects `L25` on Splits 1 & 3 (Dasheng) and Splits 2 & 3 (SongMAE), which lies past Qwen's seen-verified `L15` causal read-out cliff (`Oracle = 10%` at `L25`). Restricting Qwen's nested search to each split's own seen-Oracle readable pool avoids that cliff with zero unseen leakage.

### 1A. Dasheng Per-Split Nested Choices

| Split | CPU All-29 `(L*, λ*)` | CPU Readable `(L*, λ*)` | Qwen Nested Ridge `(L*, λ*, recipe)` [Inner Cal] | Qwen Nested Procrustes `(L*, recipe)` | Qwen Embed Ridge `(λ*, recipe)` |
|---:|---|---|---|---|---|
| **0** | `L8` (`1.0`) | `L8` (`1.0`) | **`L8`**, `λ=1.0`, `dev_match_norm` [`34.2%`] | `L8`, `radial_s3.0` | `λ=0.1`, `raw` |
| **1** | `L25` (`1.0`) *(cliff)* | `L10` (`0.3`) | **`L12`**, `λ=0.3`, `dev_s1.5_norm` [`27.0%`] | `L1`, `radial_s2.0_norm` | `λ=1.0`, `radial_s3.0_norm` |
| **2** | `L1` (`0.3`) | `L1` (`0.3`) | **`L2`**, `λ=1.0`, `radial_s1.5` [`33.5%`] | `L2`, `dev_s1.5_norm` | `λ=1.0`, `radial_s2.0_norm` |
| **3** | `L25` (`0.1`) *(cliff)* | `L10` (`1.0`) | **`L12`**, `λ=0.3`, `radial_s2.0_norm` [`36.8%`] | `L11`, `dev_s1.5_norm` | `λ=0.3`, `radial_s2.0_norm` |
| **4** | `L7` (`0.3`) | `L7` (`0.3`) | **`L8`**, `λ=1.0`, `dev_s1.5_norm` [`31.2%`] | `L10`, `dev_match_norm` | `λ=1.0`, `radial_s5.0_norm` |

### 1B. SongMAE Per-Split Nested Choices

| Split | CPU All-29 `(L*, λ*)` | CPU Readable `(L*, λ*)` | Qwen Nested Ridge `(L*, λ*, recipe)` [Inner Cal] | Qwen Nested Procrustes `(L*, recipe)` | Qwen Embed Ridge `(λ*, recipe)` |
|---:|---|---|---|---|---|
| **0** | `L8` (`1.0`) | `L8` (`1.0`) | **`L11`**, `λ=1.0`, `dev_match_norm` [`31.0%`] | `L8`, `radial_s3.0` | `λ=1.0`, `zeromean_s2.0` |
| **1** | `L10` (`3.0`) | `L10` (`3.0`) | **`L10`**, `λ=3.0`, `dev_match_norm` [`22.2%`] | `L1`, `dev_s1.5_norm` | `λ=1.0`, `radial_s5.0_norm` |
| **2** | `L25` (`0.1`) *(cliff)* | `L2` (`0.3`) | **`L10`**, `λ=0.1`, `radial_s1.5` [`31.0%`] | `L6`, `dev_s1.5_norm` | `λ=1.0`, `radial_s2.0_norm` |
| **3** | `L25` (`0.1`) *(cliff)* | `L12` (`0.1`) | **`L8`**, `λ=0.3`, `dev_s1.5_norm` [`31.2%`] | `L10`, `radial_s1.5` | `λ=1.0`, `radial_s3.0_norm` |
| **4** | `L8` (`1.0`) | `L8` (`1.0`) | **`L8`**, `λ=1.0`, `radial_s3.0` [`27.7%`] | `L10`, `radial_s3.0` | `λ=1.0`, `radial_s3.0_norm` |

---

## 2. Main Hierarchical Decomposition Tables (10-Way, 5-Way Category, 2-Way Sliced, 2-Way Pair-Alone)

### 2A. Dasheng (768-D, Primary)

| Condition | 10-Way Top-1 ($n=50$) [95% CI] | 5-Way Cat Pred / Sum ($n=50$) | 2-Way Sliced ($n=25$) [95% CI] | 2-Way Pair-Alone Raw-Bal ($n=25$) | 2-Way Pair-Alone Cal-Bal ($n=25$) [95% CI] | $n=50$ SE (2w-Cal) | $p$ vs Shuf / 50% (2w-Cal, $n=25$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CPU `nested_cpu_all29_ridge`** | 33.40±4.31% `[25.1, 42.0]` | 52.60% / 52.85% | 60.15±3.55% `[53.4, 67.2]` | *(identical)* | *(identical)* | ±4.72% | `—` / `0.0162` |
| **CPU `nested_cpu_readable_ridge`** | **34.90±4.71%** `[25.9, 44.2]` | **55.20% / 55.65%** | 59.75±3.48% `[53.2, 66.6]` | *(identical)* | *(identical)* | ±4.84% | `0.0203` / `0.0145` |
| CPU `cpu_embed_ridge` | 29.55±4.04% `[21.9, 37.8]` | 47.35% / 49.50% | 58.35±3.20% `[52.0, 64.5]` | *(identical)* | *(identical)* | ±4.41% | `—` / `0.0184` |
| CPU `nested_cpu_readable_proc` | 26.35±3.95% `[19.0, 34.2]` | 42.10% / 40.65% | 61.45±3.67% `[54.6, 68.5]` | *(identical)* | *(identical)* | ±4.49% | — |
| *Ref: CPU global `L8` Ridge* | 37.15±4.78% `[28.0, 46.8]` | 58.00% / 57.95% | 61.00±3.35% `[54.7, 67.6]` | *(identical)* | *(identical)* | ±4.86% | — |
| **Qwen `nested_qwen_ridge` (Cal)** | **32.15±3.28%** `[25.9, 38.5]` | **46.25% / 46.50%** | **61.37±2.74%** `[56.2, 66.7]` | **61.87±2.65%** (`AB 59.5 / BA 61.4`) | **64.97±3.05%** `[59.3, 70.9]` | ±4.49% | **`2.21e-5` / `1.74e-4`** |
| Qwen `nested_qwen_ridge` (Raw) | 26.25±3.63% `[19.4, 33.4]` | 37.90% / 38.70% | 61.53±2.11% `[57.5, 65.8]` | *(see above)* | — | — | `3.29e-4` / `5.45e-4` *(raw-bal)* |
| Qwen `nested_qwen_cpuL1_ridge` | **33.15±3.28%** `[26.8, 39.5]` | 48.20% / 49.80% | 61.38±2.64% `[56.5, 66.7]` | 60.43±2.33% | 62.58±2.89% `[57.1, 68.2]` | ±4.39% | — |
| *Ref: Qwen global `L8` Ridge* | 30.10±3.55% `[23.4, 37.1]` | 43.00% / 43.50% | 62.18±2.67% `[57.2, 67.4]` | 61.90±2.62% | 64.32±3.09% `[58.5, 70.2]` | ±4.64% | — |
| Qwen `nested_qwen_procrustes` | 20.15±2.19% `[16.1, 24.4]` | 34.90% / 35.70% | 56.35±2.20% `[52.3, 60.7]` | 55.25±2.95% | 56.15±2.84% `[50.9, 61.8]` | ±4.57% | `—` / `0.0420` |
| Qwen `qwen_embed_ridge` (Cal) | 23.40±2.99% `[17.9, 29.4]` | 37.70% / 38.15% | 57.57±2.74% `[52.5, 62.9]` | 52.35±2.72% | 54.35±3.24% `[48.2, 60.8]` | ±3.97% | `0.149` / `0.304` *(ns)* |
| Qwen `qwen_embed_procrustes` | 16.75±2.53% `[12.2, 21.9]` | 29.20% / 29.15% | 55.60±1.61% `[52.6, 58.8]` | 54.27±1.76% | 56.10±2.25% `[51.9, 60.5]` | ±4.13% | — |
| Qwen Shuffled `nested` (5×) | 10.22±1.06% `[8.3, 12.3]` | 20.66% / 20.87% | 50.94±0.89% `[49.2, 52.6]` | 49.80±1.10% | 50.22±0.98% `[48.2, 52.0]` | ±4.21% | — |
| Qwen Shuffled `embed` (5×) | 9.93±1.53% `[7.1, 13.0]` | 19.20% / 19.28% | 50.43±0.89% `[48.8, 52.2]` | 49.68±1.04% | 49.97±1.12% `[47.9, 52.2]` | ±3.43% | — |
| Qwen Null / Zero-Audio | 10.00% | 20.00% | 50.00% | 50.00% | 50.00% | — | — |
| Qwen Oracle (`nested L*`) | 98.80% cal (`96.0%` raw) | 99.40% | 99.30% | 98.00% | **100.00%** | — | — |

### 2B. SongMAE (1536-D, Replication)

| Condition | 10-Way Top-1 ($n=50$) [95% CI] | 5-Way Cat Pred / Sum ($n=50$) | 2-Way Sliced ($n=25$) [95% CI] | 2-Way Pair-Alone Raw-Bal ($n=25$) | 2-Way Pair-Alone Cal-Bal ($n=25$) [95% CI] | $n=50$ SE (2w-Cal) | $p$ vs Shuf / 50% (2w-Cal, $n=25$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CPU `nested_cpu_all29_ridge`** | **28.50±4.24%** `[20.6, 37.0]` | **44.05% / 44.00%** | 61.20±3.39% `[54.9, 67.7]` | *(identical)* | *(identical)* | ±4.59% | `—` / `0.0078` |
| **CPU `nested_cpu_readable_ridge`** | 28.35±4.18% `[20.7, 36.6]` | 43.40% / 43.95% | **61.40±3.55%** `[54.7, 68.1]` | *(identical)* | *(identical)* | ±4.62% | `0.0046` / `0.0080` |
| CPU `cpu_embed_ridge` | 24.55±4.12% `[17.0, 32.9]` | 40.30% / 42.55% | 57.15±3.26% `[50.8, 63.4]` | *(identical)* | *(identical)* | ±4.65% | `—` / `0.0394` |
| *Ref: CPU global `L10` Ridge* | 30.45±4.14% `[22.7, 38.8]` | 47.15% / 46.75% | 61.45±3.56% `[54.8, 68.3]` | *(identical)* | *(identical)* | ±4.78% | — |
| **Qwen `nested_qwen_ridge` (Cal)** | **25.75±2.96%** `[20.1, 31.6]` | **40.80% / 39.85%** | **60.38±2.96%** `[54.7, 66.0]` | **60.68±3.17%** (`AB 60.5 / BA 62.2`) | **58.60±2.82%** `[53.3, 64.0]` | ±4.93% | **`0.0105` / `0.0093`** |
| Qwen `nested_qwen_ridge` (Raw) | 22.75±2.89% | 36.20% / 36.80% | 59.38% | *(see above)* | — | — | `0.0451` / `0.0047` *(raw-bal)* |
| Qwen `nested_qwen_cpuL1_ridge` | **26.75±3.06%** `[20.9, 32.7]` | 41.85% / 41.35% | 59.80±2.76% `[54.7, 65.1]` | 60.20±2.81% | 59.10±2.81% `[53.8, 64.6]` | ±4.97% | — |
| *Ref: Qwen global `L10` Ridge* | 26.40±2.87% `[20.9, 31.9]` | 41.80% / 42.10% | 59.68±2.70% `[54.7, 65.0]` | 58.17±2.85% | 57.95±3.00% `[52.3, 63.8]` | ±5.00% | — |
| Qwen `nested_qwen_procrustes` | 20.95±2.44% `[16.4, 25.8]` | 34.55% / 35.40% | 56.70±2.23% `[52.5, 61.0]` | 56.48±2.36% | 58.42±2.69% `[53.4, 63.6]` | ±5.00% | `—` / `0.0054` |
| Qwen `qwen_embed_ridge` (Cal) | 23.10±2.93% `[17.6, 28.9]` | 35.55% / 35.55% | 60.08±2.51% `[55.3, 65.0]` | 56.32±2.69% | 59.00±2.73% `[53.9, 64.3]` | ±4.05% | `0.0023` / `0.0058` |
| Qwen `qwen_embed_procrustes` | 20.35±2.81% `[15.2, 26.0]` | 32.10% / 32.45% | 58.30±2.24% `[54.1, 62.6]` | 57.57±2.39% | 58.67±2.83% `[53.4, 64.1]` | ±3.92% | — |
| Qwen Shuffled `nested` (5×) | 9.26±0.97% `[7.5, 11.2]` | 18.91% / 18.82% | 49.72±0.87% `[48.0, 51.3]` | 50.40±1.53% | 50.08±0.88% `[48.4, 51.7]` | ±4.79% | — |
| Qwen Shuffled `embed` (5×) | 9.67±1.15% `[7.5, 12.0]` | 19.40% / 19.19% | 49.86±0.76% `[48.4, 51.3]` | 49.24±1.23% | 49.55±1.42% `[46.8, 52.3]` | ±3.53% | — |
| Qwen Oracle (`nested L*`) | 99.40% cal (`97.8%` raw) | 99.40% | 100.00% | 98.00% | **100.00%** | — | — |

*(Note: For CPU cosine lookup, 2-way scores between `true_class` and `twin_class` are mathematically identical whether evaluated in a 10-way or 2-way candidate pool because each class's cosine similarity is independent of other candidates.)*

---

## 3. Complete 25-Pair Within-Category Breakdown (80 Clips / Pair = 2,000 Clips)

Every unseen pair shares the exact same ESC-50 coarse category and split. Columns show: `DaCPU` / `SmCPU` = CPU nested readable 2-way; `Da10s` / `Sm10s` = Qwen nested 10-way sliced (cal); `Da2wR` / `Sm2wR` = Qwen nested 2-way pair-alone raw order-balanced; `Da2wC` / `Sm2wC` = Qwen nested 2-way pair-alone null-calibrated; `NullBias` = order-balanced null log-odds (`c1 − c2`) with no audio.

| ID | Sp | Category | Pair (`c1 vs c2`) | DaCPU | Da10s | Da2wR | **Da2wC** | SmCPU | Sm10s | **Sm2wR** | Sm2wC | NullBias |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | Animals | `dog vs cat` | 33.8% | 45.0% | 46.2% | 50.0% | 37.5% | 37.5% | 36.2% | 30.0% | `+0.06` |
| 1 | 0 | Natural/Water | `rain vs water drops` | 60.0% | 67.5% | 70.0% | **74.4%** | 61.3% | 61.9% | 56.2% | 71.9% | `-0.75` |
| 2 | 0 | Human non-speech | `crying baby vs footsteps` | 72.5% | 48.8% | 53.1% | 50.0% | 86.2% | 63.1% | **82.5%** | 51.2% | `-1.69` |
| 3 | 0 | Interior/Domestic | `door wood knock vs washing machine` | 96.2% | 75.0% | **86.2%** | 60.0% | 93.8% | 73.1% | 68.1% | 54.4% | `+3.31` |
| 4 | 0 | Exterior/Urban | `helicopter vs train` | 46.2% | 51.9% | 54.4% | 54.4% | 40.0% | 30.0% | 36.2% | 36.2% | `+0.00` |
| 5 | 1 | Animals | `rooster vs hen` | 47.5% | 63.7% | 63.7% | 49.4% | 48.8% | 62.5% | 56.2% | 45.0% | `+0.62` |
| 6 | 1 | Natural/Water | `sea waves vs wind` | 52.5% | 78.1% | 70.6% | **83.1%** | 48.8% | 48.1% | 46.9% | 48.1% | `+0.25` |
| 7 | 1 | Human non-speech | `sneezing vs laughing` | 52.5% | 65.6% | 81.9% | **83.1%** | 62.5% | 65.6% | 52.5% | 52.5% | `+0.62` |
| 8 | 1 | Interior/Domestic | `mouse click vs vacuum cleaner` | 100.0% | 88.1% | 66.2% | **100.0%** | 96.2% | 88.1% | **95.0%** | 86.2% | `+1.44` |
| 9 | 1 | Exterior/Urban | `chainsaw vs church bells` | 66.2% | 62.5% | 60.6% | 59.4% | 78.8% | 55.6% | 68.8% | 63.7% | `-0.38` |
| 10 | 2 | Animals | `pig vs insects` | 62.5% | 64.4% | 68.8% | **68.8%** | 62.5% | 57.5% | 47.5% | 48.8% | `+0.12` |
| 11 | 2 | Natural/Water | `crackling fire vs pouring water` | 50.0% | 46.9% | 50.0% | 50.0% | 62.5% | 48.8% | 50.0% | 50.0% | `-0.25` |
| 12 | 2 | Human non-speech | `clapping vs brushing teeth` | 48.8% | 65.6% | 71.2% | 61.9% | 30.0% | 67.5% | **85.6%** | 78.1% | `+1.12` |
| 13 | 2 | Interior/Domestic | `keyboard typing vs clock alarm` | 78.8% | 57.5% | 40.6% | 40.6% | 72.5% | 71.9% | 50.6% | 50.0% | `-0.06` |
| 14 | 2 | Exterior/Urban | `siren vs airplane` | 62.5% | 60.0% | 52.5% | 54.4% | 76.2% | 60.6% | **76.9%** | 76.9% | `-0.12` |
| 15 | 3 | Animals | `cow vs sheep` | 52.5% | 33.8% | 50.6% | 63.1% | 46.2% | 56.2% | 54.4% | 60.6% | `+0.31` |
| 16 | 3 | Natural/Water | `crickets vs toilet flush` | 78.8% | 79.4% | 52.5% | **76.9%** | 71.2% | 71.9% | 60.0% | 71.2% | `-2.69` |
| 17 | 3 | Human non-speech | `breathing vs snoring` | 55.0% | 47.5% | 43.1% | 51.2% | 36.2% | 53.8% | 62.5% | 48.8% | `+1.69` |
| 18 | 3 | Interior/Domestic | `door wood creaks vs clock tick` | 62.5% | 64.4% | 52.5% | **69.4%** | 60.0% | 65.0% | 51.2% | 57.5% | `-0.31` |
| 19 | 3 | Exterior/Urban | `car horn vs fireworks` | 76.2% | 55.0% | 65.6% | 65.6% | 73.8% | 43.1% | 40.6% | 56.9% | `-0.44` |
| 20 | 4 | Animals | `frog vs crow` | 37.5% | 43.8% | 58.1% | 56.9% | 48.8% | 44.4% | 67.5% | 60.6% | `-0.38` |
| 21 | 4 | Natural/Water | `chirping birds vs thunderstorm` | 61.3% | 90.0% | 78.8% | **90.6%** | 73.8% | 92.5% | 67.5% | 77.5% | `-0.56` |
| 22 | 4 | Human non-speech | `coughing vs drinking sipping` | 65.0% | 60.6% | 75.6% | **79.4%** | 55.0% | 66.2% | 71.9% | 64.4% | `+0.50` |
| 23 | 4 | Interior/Domestic | `can opening vs glass breaking` | 46.2% | 55.6% | 48.8% | 50.0% | 46.2% | 46.2% | 47.5% | 47.5% | `-1.19` |
| 24 | 4 | Exterior/Urban | `engine vs hand saw` | 28.7% | 63.7% | **85.0%** | **81.9%** | 66.2% | 78.1% | **84.4%** | 76.9% | `+0.38` |
| — | — | **Mean (n=25)** | **All 25 Unseen Pairs** | **59.75%** | **61.37%** | **61.87%** | **64.97%** | **61.40%** | **60.38%** | **60.68%** | **58.60%** | — |

**Qualitative Pattern Across Pairs:** Fine-grained pairs with clear acoustic & semantic contrast inside a category (`mouse click vs vacuum cleaner` **100.0%**, `chirping birds vs thunderstorm` **90.6%**, `sea waves vs wind` **83.1%**, `sneezing vs laughing` **83.1%**, `engine vs hand saw` **81.9%**, `coughing vs drinking sipping` **79.4%**, `crickets vs toilet flush` **76.9%**, `rain vs water drops` **74.4%**) are strongly resolved with zero audio examples, whereas closely co-occurring semantic twins (`dog vs cat` `50.0%`, `crackling fire vs pouring water` `50.0%`, `breathing vs snoring` `51.2%`, `can opening vs glass breaking` `50.0%`) sit near chance — an honest, physically coherent failure mode of linear audio→text alignment.

---

## 4. Saved Outputs & Artifacts

- [`nested_and_decomp_results.json`](file:///home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b/beans_bridge/zero_example_align/nested_and_decomp_results.json) (0.82 MB) — Complete per-split nested results, all 5-split seen-Oracle pools, 10-way/5-way/2-way sliced/2-way pair-alone metrics, all 25 pairs, $n=50$ & $n=25$ CIs, and paired Wilcoxon & permutation $p$-values.
- [`predictions_10way_per_clip.csv`](file:///home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b/beans_bridge/zero_example_align/predictions_10way_per_clip.csv) (3.91 MB, 22,000 rows = 2,000 clips × 11 conditions) — Every clip's 10-way, 5-way (`from_pred` & `from_catsum`), and 2-way-sliced predictions plus full 4-decimal 10-way score vectors.
- [`predictions_2way_pair_alone_per_clip.csv`](file:///home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b/beans_bridge/zero_example_align/predictions_2way_pair_alone_per_clip.csv) (3.33 MB, 26,000 rows = 2,000 clips × 13 conditions) — Every clip's dedicated 2-way pair-alone `AB`, `BA`, `raw_bal`, `null_bias`, and `cal_bal` scores and predictions.
- [`fig_hierarchical_decomp.png`](file:///home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b/beans_bridge/zero_example_align/fig_hierarchical_decomp.png) — 2×4 hierarchical decomposition figure (10-way, 5-way, 2-way sliced, 2-way pair-alone) for Dasheng & SongMAE with exact $n=50$/$n=25$ 95% bootstrap CIs.
- Scripts: `step1_cpu_nested_and_decomp.py`, `step2_qwen_nested_10way_and_2way.py`, `step3_aggregate_stats_csv_figs.py` (plus cached `.npz` score matrices in `beans_bridge/zero_example_align/`).
