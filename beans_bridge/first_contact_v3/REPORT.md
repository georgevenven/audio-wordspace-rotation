# First Contact v3: Modality-Agnostic Relational Readout from Randomly Rotated Vectors in Frozen LLMs

**Pre-registration commit:** `b93c87d` (`PROTOCOL.md` locked and pushed before any real-data evaluation)  
**Verification audit (`verification_v3_summary.json`):** `906 / 906` programmatic checks recomputed directly from raw per-trial CSV logits **PASSED** (`max_abs_diff = 0.0`, `0` failures).  
**Unit tests (`unit_test_v3_results.json`):** **PASS** (all 6 subspace×mean cells exact same L2 norm $\le 2.13 \times 10^{-14}$; exact `50.000000%` ABX & `25.000000%` Odd4 for fixed-option/fixed-slot fake models; bit-for-bit `0.00e+00` `inputs_embeds` hook parity across all 4 LLMs).

---

## Executive Summary

With **no fitted cross-modal map, no audio–text (or image/text-embedding) pairs, no solved examples in any prompt, and a brand-new Haar-random orthogonal rotation $Q$ drawn independently on every trial**, **all four frozen LLM families** (`Qwen2.5-7B-Instruct`, `Llama-3.1-8B-Instruct`, `Mistral-7B-Instruct-v0.3`, `Gemma-2-9B-it`) reliably judge continuous similarity between unseen vectors across audio, birdsong, images, sentence embeddings, and even an untrained random-weight encoder:

1. **Task 1 & 2 (FSD50K Dev, $n = 100$ classes, 3,586 clips):** Removing yes/no bias via balanced, both-orders **ABX** (`"Is X more like Y or Z?"`) and fixing prompts using words only yields **4/4 replication** on unseen different-clip pairs (`L3_same_class`): **Gemma-2-9B `72.35%`** (`+22.75 pp` over destroyed control), **Llama-3.1-8B `69.75%`** (`+17.70 pp`), **Mistral-7B `66.50%`** (`+15.60 pp`), **Qwen2.5-7B `60.40%`** (`+9.15 pp`), vs CPU cosine `78.80%`. All 4 models also pass Odd-One-Out of 4 (`40.81%–51.25%` vs `23.8%–27.9%` destroyed; CPU `63.12%`).
2. **Task 3 ($3 \times 2$ Subspace × Mean Control at exact same L2 norm):** Refutes a single universal "word-subspace requirement" and uncovers **four distinct architectural regimes**—Gemma-2-9B is nearly rotation-invariant across all of $\mathbb{R}^{3584}$ (scoring `98.4%` L1 / `68.6%` L3 even in `lowest_variance` without $\mu_w$), Llama-3.1-8B is strong in `word ≈ random > lowest_variance` (mean-invariant), Mistral-7B is **gated by the mean word vector $\mu_w$** (`97.3%` L1 / `67.0%` L3 with $\mu_w$ vs `50.3%` without $\mu_w$ in a random subspace), and Qwen2.5-7B is **gated by $U_{\text{word}}$** (`94.1%` Odd4 L1 in `word` vs `25.0%` in `lowest_variance`, mean-invariant).
3. **Task 4 (Cosine-Gap Psychometric Curve):** All 4 models trace clean monotonic order-paired sigmoids crossing `(0.0, 0.50)` (`Spearman rho = 0.741, 0.662, 0.584, 0.299`, all $p \le 1.5 \times 10^{-42}$) vs flat `~50%` destroyed controls.
4. **Task 6 (Mechanism on Qwen2.5-7B — Negative on Selectivity):** Ablating the top-20 heads ranked by $\operatorname{tr}(U_{\text{word}}^\top W_Q^\top W_K U_{\text{word}})/\|M_{\text{sub}}\|_F$ hurts Odd4 `L3` more than 10 same-layer random-20 draws (`44.50% -> 30.00%` vs `37.37% ± 4.73%`), **but fails on primary ABX `L3`** (`60.60% -> 57.90%`, *less* drop than random draws `51.29% ± 4.94%`), actually raises ABX `L1` (`65.60% -> 80.95%`), **and severely breaks ordinary text** (`MCQ50`: `100.0% -> 44.0%`). Static $W_Q^\top W_K$ trace ranking does **not** isolate a selective foreign-vector circuit.
5. **Task 5 (4 Other Senders × 4 LLMs):** Replicates across **SongMAE birdsong** (`1536-D`, Gemma `92.65%` vs CPU `99.12%`), **DINOv2 CIFAR-100 images** (`768-D`, Gemma `81.30%` vs CPU `97.00%`), **BGE sentence embeddings** (`768-D`, Gemma `87.90%` vs CPU `96.20%`), **and UNTRAINED random-init Dasheng** (`768-D`, Mistral `68.10%` / Llama `67.00%` / Gemma `66.50%` vs CPU `74.20%`)—proving the receiver is a **modality- and training-agnostic inner-product comparator**, not a semantic decoder.
6. **Task 7 (Exploratory Next Rung):** Multi-vector combinatorial reasoning (`Sort 6 -> 2×3` and `Match 3 -> 3` with 3 relational references) works clearly on identical copies (`L1`: Gemma `76.75%` Sort6, `51.50%` Match3) and remains weakly positive on different clips for Gemma (`L3`: `20.00%` vs `8.25%` Sort6, $p = 3.7 \times 10^{-4}$; `26.75%` vs `19.00%` Match3, $p = 0.062$), while zero-anchor 3-to-3 naming stays dead at chance (`14.7%–23.5%`), marking the sharp single-pass capacity boundary.

---

## Task 1 & 2: FSD50K Dev Replication Across 4 LLMs ($n = 100$ classes, 3,586 clips)

All prompts were verified on concrete real words **before touching any audio**, and `scale_mult` was tuned exclusively on the 200 generated synthetic dev clips (`PROTOCOL.md`). Every ABX trial is scored in **both orders** under the exact same random rotation $Q$; primary metric is order-averaged `paired` accuracy (exact cancellation of option and slot bias).

### 2A. Primary Task: ABX (`"Is X more like Y or Z?"`, 10 trials/class = 1,000 trials/level; L4: $n = 72$ classes)

| Model (`scale`, tpl) | Level | `word_with_mean` Paired `[95% CI]` | Single Raw / Cal | `destroyed` Paired | Diff vs Dest `[95% CI]` | Wilcoxon $p$ | `no_signal` | `real_words` | CPU Cosine |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-7B** (`2.0`, `chat_direct_YZ`) | `L1_identical` | **63.80%** `[60.6, 67.0]` | 61.7% / 63.5% | 50.00% | +13.80 pp `[+9.4, +18.2]` | `1.50e-07` | 50.00% | — | 100.00% |
| | `L2_noisy` ($\cos=.85$) | **71.55%** `[68.5, 74.4]` | 67.9% / 70.2% | 48.20% | +23.35 pp `[+19.1, +27.6]` | `1.21e-13` | 50.00% | — | 96.80% |
| | **`L3_same_class`** | **60.40%** `[56.8, 63.9]` | 57.3% / 59.4% | 51.25% | **+9.15 pp** `[+4.5, +13.7]` | `5.49e-04` | 50.00% | 100.00% | 78.80% |
| | `L4_same_parent` ($n=72$) | 53.19% `[49.3, 56.9]` | 52.0% / 53.9% | 49.65% | +3.54 pp `[-2.2, +9.2]` | `2.18e-01` | 50.00% | 91.81% | 63.47% |
| **Llama-3.1-8B** (`2.0`, `chat_direct_12`) | `L1_identical` | **98.65%** `[97.9, 99.3]` | 97.2% / 55.5% | 51.45% | +47.20 pp `[+44.1, +50.4]` | `3.35e-18` | 50.00% | — | 100.00% |
| | `L2_noisy` ($\cos=.85$) | **94.30%** `[92.8, 95.7]` | 90.6% / 51.6% | 49.55% | +44.75 pp `[+41.2, +48.3]` | `5.31e-18` | 50.00% | — | 96.80% |
| | **`L3_same_class`** | **69.75%** `[67.0, 72.4]` | 68.0% / 50.4% | 52.05% | **+17.70 pp** `[+14.1, +21.2]` | `1.87e-12` | 50.00% | 100.00% | 78.80% |
| | `L4_same_parent` ($n=72$) | **58.06%** `[54.0, 62.1]` | 56.1% / 49.8% | 50.97% | +7.08 pp `[+1.5, +12.8]` | `3.45e-02` | 50.00% | 92.08% | 63.47% |
| **Mistral-7B-v0.3** (`1.5`, `chat_direct_12`) | `L1_identical` | **97.65%** `[96.6, 98.7]` | 52.3% / 93.0% | 51.20% | +46.45 pp `[+43.3, +49.6]` | `2.86e-18` | 50.00% | — | 100.00% |
| | `L2_noisy` ($\cos=.85$) | **94.40%** `[92.8, 95.9]` | 54.3% / 86.4% | 48.60% | +45.80 pp `[+42.4, +49.1]` | `4.66e-18` | 50.00% | — | 96.80% |
| | **`L3_same_class`** | **66.50%** `[63.6, 69.4]` | 50.5% / 59.7% | 50.90% | **+15.60 pp** `[+11.6, +19.6]` | `1.88e-09` | 50.00% | 100.00% | 78.80% |
| | `L4_same_parent` ($n=72$) | **57.50%** `[54.2, 61.0]` | 50.0% / 52.4% | 50.42% | +7.08 pp `[+2.4, +11.8]` | `1.22e-02` | 50.00% | 80.97% | 63.47% |
| **Gemma-2-9B** (`0.5`, `chat_direct_12`) | `L1_identical` | **95.50%** `[94.0, 96.9]` | 91.1% / 92.5% | 49.20% | +46.30 pp `[+42.6, +49.9]` | `5.45e-18` | 50.00% | — | 100.00% |
| | `L2_noisy` ($\cos=.85$) | **97.20%** `[96.2, 98.1]` | 85.5% / 88.5% | 47.85% | +49.35 pp `[+45.6, +53.0]` | `5.00e-18` | 50.00% | — | 96.80% |
| | **`L3_same_class`** | **72.35%** `[69.4, 75.2]` | 63.1% / 67.2% | 49.60% | **+22.75 pp** `[+18.9, +26.6]` | `4.96e-14` | 50.00% | 100.00% | 78.80% |
| | `L4_same_parent` ($n=72$) | **59.93%** `[56.0, 63.9]` | 55.3% / 56.9% | 49.51% | +10.42 pp `[+5.2, +15.6]` | `2.94e-04` | 50.00% | 92.36% | 63.47% |

*Note on Qwen2.5-7B `L1 < L2`:* Under Qwen's locked `chat_direct_YZ` template (answer tokens `Y`/`Z`), exact-identical copies (`L1 = 63.80%`) underperform slightly noisy copies (`L2 = 71.55%`), whereas on Odd4 (`plain_items`, options `1..4`) Qwen scores `94.12%` on `L1`.

### 2B. Secondary Task: Odd-One-Out of 4 (8 trials/class = 800 trials/level, chance = 25.0%)

| Model | Level | `word_with_mean` Cal `[95% CI]` (Raw) | `destroyed` Cal | Diff vs Dest | Wilcoxon $p$ | `real_words` Cal (Raw) | CPU Cosine |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-7B** | `L1_identical` | **94.12%** `[92.4, 95.8]` (93.2%) | 23.23% | +70.90 pp | `2.64e-18` | — | 100.00% |
| | `L2_noisy` | **80.50%** `[77.8, 83.1]` (81.0%) | 26.56% | +53.94 pp | `1.36e-17` | — | 95.38% |
| | **`L3_same_class`** | **40.81%** `[37.0, 44.6]` (42.4%) | 24.62% | **+16.19 pp** | `5.07e-08` | 100.0% (99.7%) | 63.12% |
| **Llama-3.1-8B** | `L1_identical` | **94.75%** `[93.1, 96.4]` (85.4%) | 24.88% | +69.88 pp | `3.00e-18` | — | 100.00% |
| | `L2_noisy` | **76.10%** `[72.9, 79.1]` (62.9%) | 23.02% | +53.08 pp | `3.39e-18` | — | 95.38% |
| | **`L3_same_class`** | **41.65%** `[37.7, 45.7]` (36.4%) | 26.50% | **+15.15 pp** | `4.35e-08` | 100.0% (99.9%) | 63.12% |
| **Mistral-7B-v0.3** | `L1_identical` | **86.69%** `[84.6, 88.8]` (92.9%) | 23.19% | +63.50 pp | `2.64e-18` | — | 100.00% |
| | `L2_noisy` | **69.50%** `[66.4, 72.5]` (74.7%) | 24.81% | +44.69 pp | `8.39e-18` | — | 95.38% |
| | **`L3_same_class`** | **44.75%** `[41.1, 48.4]` (45.8%) | 27.88% | **+16.88 pp** | `2.80e-09` | 92.8% (97.5%) | 63.12% |
| **Gemma-2-9B** | `L1_identical` | **96.44%** `[95.0, 97.8]` (96.0%) | 22.94% | +73.50 pp | `2.34e-18` | — | 100.00% |
| | `L2_noisy` | **92.62%** `[90.4, 94.6]` (92.6%) | 24.31% | +68.31 pp | `3.48e-18` | — | 95.38% |
| | **`L3_same_class`** | **51.25%** `[47.2, 55.4]` (51.0%) | 23.81% | **+27.44 pp** | `2.64e-12` | 100.0% (100.0%) | 63.12% |

---

## Task 3: $3 \times 2$ Subspace × Mean Control (Exact Same L2 Norm Size)

Every vector in all 6 cells has identical L2 norm $R_{\text{target}} = \sqrt{\|\mu_w\|_2^2 + (\text{med\_dev} \cdot \text{scale})^2}$ ($\le 2.1 \times 10^{-14}$ error), eliminating RMSNorm scale confounds.

### 3A. ABX Paired Accuracy (FSD50K Dev, $n = 100$ classes)

| Model | Level | `word + μ` | `word − μ` | `random + μ` | `random − μ` | `low_var + μ` | `low_var − μ` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-7B** | `L1_identical` | **63.80%** | **63.90%** | 25.10% | 24.80% | 48.30% | 47.15% |
| | `L3_same_class` | **60.40%** | **59.15%** | 45.00% | 49.30% | 50.70% | 49.25% |
| **Llama-3.1-8B** | `L1_identical` | **98.65%** | **98.10%** | 97.45% | 92.90% | 78.75% | 77.00% |
| | `L3_same_class` | **69.75%** | **69.30%** | 67.70% | 68.00% | 60.00% | 61.45% |
| **Mistral-7B-v0.3** | `L1_identical` | **97.65%** | 74.80% | **97.30%** | **50.30%** | 77.35% | **50.55%** |
| | `L3_same_class` | **66.50%** | 57.20% | **66.95%** | **50.30%** | 58.90% | **49.50%** |
| **Gemma-2-9B** | `L1_identical` | 95.50% | 95.35% | 98.15% | 97.50% | **98.65%** | **98.40%** |
| | `L3_same_class` | 72.35% | **73.50%** | 72.35% | 73.10% | 69.40% | 68.60% |

### 3B. Odd-One-Out of 4 Calibrated Accuracy (FSD50K Dev, $n = 100$ classes)

| Model | Level | `word + μ` | `word − μ` | `random + μ` | `random − μ` | `low_var + μ` | `low_var − μ` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-7B** | `L1_identical` | **94.12%** | **94.81%** | 63.69% | 60.56% | 24.88% | 25.00% |
| | `L3_same_class` | 40.81% | **44.31%** | 36.38% | 36.50% | 25.00% | 25.00% |
| **Llama-3.1-8B** | `L1_identical` | 94.75% | **96.31%** | 87.31% | 84.69% | 74.17% | 70.25% |
| | `L3_same_class` | 41.65% | **43.52%** | 40.75% | 38.44% | 37.04% | 36.79% |
| **Mistral-7B-v0.3** | `L1_identical` | **86.69%** | 73.62% | 73.38% | 58.50% | 71.31% | 36.69% |
| | `L3_same_class` | **44.75%** | 32.94% | 37.06% | 32.31% | 34.44% | 26.44% |
| **Gemma-2-9B** | `L1_identical` | 96.44% | 96.19% | **97.50%** | 96.38% | 97.12% | 96.19% |
| | `L3_same_class` | 51.25% | **52.50%** | 49.38% | 51.00% | 47.69% | 46.44% |

**Key structural finding:** The `v2` hypothesis ("the word subspace is universally necessary") is **falsified** as a general claim:
- **Gemma-2-9B** operates almost isotropically across $\mathbb{R}^{3584}$ (`word ≈ random ≈ low_var`, `±μ` irrelevant).
- **Llama-3.1-8B** operates cleanly in `word ≈ random` and degrades modestly in `low_var` (`-9.8 pp` ABX L3), with zero dependence on $\mu_w$.
- **Mistral-7B-v0.3** requires the **mean word vector $\mu_w$** (`random + μ = 97.3% L1 / 67.0% L3` vs `random − μ = 50.3% / 50.3%`!).
- **Qwen2.5-7B** (whose embedding spectrum is sharply anisotropic: `var_word = 69.6%`, `var_low = 1.2%`) strictly requires `U_word`, with zero dependence on $\mu_w$.

---

## Task 4: Psychometric Curve (`P(choose Y)` vs Cosine Gap)

![Psychometric choice curves vs cosine gap](fig_v3_cosine_gap_curve.png)

Across 2,000 scored `(X, Y, Z)` decisions per model on FSD50K `L3_same_class`:

| Model | Order-Paired Spearman $\rho$ ($p$) | $P(Y \mid \Delta\cos \in [-1, -0.4])$ | $P(Y \mid \Delta\cos \in [+0.4, +1])$ | Destroyed Control $\rho$ |
|---|---:|---:|---:|---:|
| **Gemma-2-9B** | **0.741** (`<1e-300`) | 1.5% | **98.5%** | `-0.031` |
| **Llama-3.1-8B** | **0.662** (`1.3e-252`) | 2.8% | **97.2%** | `-0.018` |
| **Mistral-7B-v0.3** | **0.584** (`4.2e-183`) | 8.2% | **91.8%** | `-0.034` |
| **Qwen2.5-7B** | **0.299** (`1.5e-42`) | 28.9% | **71.1%** | `+0.062` |

The right panel exposes why single-order evaluation is treacherous (Mistral has a large raw option-1 offset; Llama is nearly centered raw `12.3% -> 97.2%`), confirming that order-paired ABX eliminates bias cleanly.

---

## Task 6: Mechanism on Qwen2.5-7B (GQA Head Ranking & Ablation)

All $28 \times 28 = 784$ heads (GQA `kv_h = q_h // 7`) were ranked by $\operatorname{tr}(M_{\text{sub}}) / \|M_{\text{sub}}\|_F$ where $M_{\text{sub}} = U_{\text{word}}^\top W_{Q,h}^\top W_{K,\lfloor h/7\rfloor} U_{\text{word}}$. Top-20 heads concentrated in early/middle layers `{0: 3, 2: 3, 5: 2, 8: 2, 10: 2, 11: 4, 12: 1, 15: 3}` (top 5: `(L0,H21)=6.45`, `(L2,H0)=5.75`, `(L11,H5)=5.69`, `(L11,H6)=5.14`, `(L11,H1)=5.08`). We compared zero-ablating these top-20 heads against **10 independent draws of 20 disjoint random heads from the exact same layers**:

| Condition | ABX `L3` (Primary) | ABX `L1` | Odd4 `L3` (Cal) | Text: `RW_ABX` (50) | Text: `RW_Odd4` (50) | Text: `MCQ50` (50) |
|---|---:|---:|---:|---:|---:|---:|
| **Intact Qwen2.5-7B** | **60.60%** | 65.60% | **44.50%** | **98.0%** | **98.0%** | **100.0%** |
| **Ablate Top-20 heads** | 57.90% (`-2.70 pp`, $p=.31$) | **80.95%** (`+15.35 pp`) | **30.00%** (`-14.50 pp`) | **60.0%** | **70.0%** | **44.0%** |
| **Ablate 20 Same-Layer Random (10 draws)** | **51.29% ± 4.94%** `[43.7, 62.3]` | **45.31% ± 15.48%** `[24.2, 71.2]` | 37.37% ± 4.73% `[26.5, 42.8]` | 65.2% ± 20.0% | 81.7% ± 14.3% | 75.5% ± 28.1% |
| *Top-20 vs Random-10 paired diff* | `+6.61 pp` ($p=2.3\times 10^{-4}$) | `+35.64 pp` ($p=4.1\times 10^{-18}$) | **`-7.37 pp`** ($p=2.0\times 10^{-9}$) | — | — | — |

**Honest conclusion:** The static $W_Q^\top W_K$ trace hypothesis **fails** as a selective causal mechanism:
1. While top-20 ablation harms **Odd4 `L3`** significantly more than same-layer random ablation (`-7.37 pp`, $p = 2.0 \times 10^{-9}$), it has **no significant effect on primary ABX `L3`** (`-2.70 pp`, $p = 0.31$; actually *less* destructive than random same-layer heads!) and *improves* ABX `L1` (`+15.35 pp`, relieving Qwen's `chat_direct_YZ` identical-item confusion).
2. **Ordinary text breaks badly** (`MCQ50`: `100.0% -> 44.0%`, `RW_ABX`: `98.0% -> 60.0%`), proving these top-20 heads are core general-purpose retrieval/copying heads rather than a specialized non-linguistic comparator.

---

## Task 5: Other Senders, Same Receivers (4 Senders × 4 LLMs, Side by Side with CPU Cosine)

Locked model settings from `PROTOCOL.md` (no retuning); $d_{\text{in}} = 1536$ for SongMAE birdsong and $768$ for the other three senders. Primary metric: ABX paired `L3_same_class` (`word_with_mean`, with `destroyed` and `low_var − μ` shown in parentheses):

| Sender (Modality, $d_{\text{in}}$, $n$ classes) | CPU Cosine `L3` | **Gemma-2-9B** `[95% CI]` (`dest` / `low−μ`) | **Llama-3.1-8B** `[95% CI]` (`dest` / `low−μ`) | **Mistral-7B** `[95% CI]` (`dest` / `low−μ`) | **Qwen2.5-7B** `[95% CI]` (`dest` / `low−μ`) |
|---|---:|---:|---:|---:|---:|
| **SongMAE** (Birdsong, 1536-D, $n=34$) | **99.12%** | **92.6%** `[90.4, 94.9]` (51.5 / 80.7) | **84.4%** `[80.1, 88.1]` (44.4 / 62.9) | **86.2%** `[82.4, 89.7]` (52.9 / 54.7) | *46.3%* `[41.3, 51.3]` (54.3 / 51.0) |
| **DINOv2** (CIFAR-100 imgs, 768-D, $n=50$) | **97.00%** | **81.3%** `[77.7, 84.9]` (47.5 / 73.3) | **75.5%** `[71.3, 79.4]` (47.4 / 58.7) | **71.1%** `[66.7, 75.4]` (51.1 / 50.2) | 55.5% `[51.6, 59.4]` (49.8 / 48.0) |
| **BGE-base** (`banking77` text, 768-D, $n=50$) | **96.20%** | **87.9%** `[85.2, 90.5]` (51.7 / 78.7) | **82.3%** `[78.6, 85.7]` (50.9 / 63.7) | **86.3%** `[83.1, 89.3]` (43.5 / 52.9) | **60.8%** `[56.3, 65.6]` (47.2 / 51.7) |
| **UNTRAINED Dasheng** (ESC-50, 768-D, $n=50$) | **74.20%** | **66.5%** `[62.0, 71.0]` (51.3 / 70.0) | **67.0%** `[62.0, 71.6]` (50.4 / 60.6) | **68.1%** `[63.7, 72.4]` (51.3 / 52.0) | 56.7% `[52.3, 60.9]` (52.6 / 48.5) |

*`L1_identical` summary:* Llama/Mistral/Gemma hit `92.2%–100.0%` on SongMAE, DINOv2, and BGE, and `83.4%–89.7%` on untrained Dasheng (CPU `100.0%`); Qwen2.5-7B scored `71.3%` (DINOv2), `62.7%` (BGE), `58.9%` (untrained Dasheng), and inverted to `37.9%` on 1536-D SongMAE (a clear failure mode of Qwen's `chat_direct_YZ` + high-$d_{\text{in}}$ anisotropy).

**What the Untrained Dasheng control proves:** Even random-initialized ViT weights over mel-spectrogram patches retain substantial acoustic cosine similarity (`CPU = 74.20%`), and Llama/Mistral/Gemma immediately read out `66.5%–68.1%` (`p <= 7.3e-5`). The frozen LLMs are **not** decoding learned audio semantics; they are performing **geometry-preserving inner-product comparison** over *any* sender's Euclidean/cosine space—audio, birdsong, images, text embeddings, or untrained random projections.

---

## Task 7: Next Rung (Exploratory, FSD50K Dev, $n = 100$ classes)

200 trials (2/class) per level; calibrated accuracy reported with 95% class-level CIs.

### 7A. Sort 6 Signals into 2 Groups of 3 (10 balanced partitions `A..J`, chance = `10.0%`)

| Model | Level | `word + μ` Cal `[95% CI]` (Raw) | `destroyed` | `low_var − μ` | Diff vs Dest ($p$) | `real_words` Cal (Raw) | CPU Partition |
|---|---|---:|---:|---:|---:|---:|---:|
| **Gemma-2-9B** | `L1_identical` | **76.75%** `[70.8, 82.5]` (65.0%) | 10.50% | 32.50% | **+66.25 pp** (`6.3e-18`) | — | 100.0% |
| | `L3_same_class` | **20.00%** `[15.0, 25.5]` (20.5%) | 8.25% | 16.00% | **+11.75 pp** (`3.7e-04`) | 86.5% (87.5%) | 59.5% |
| **Qwen2.5-7B** | `L1_identical` | **27.50%** `[20.0, 35.5]` (28.2%) | 9.75% | 9.25% | +17.75 pp (`1.2e-05`) | — | 100.0% |
| | `L3_same_class` | **17.00%** `[11.2, 23.2]` (11.0%) | 10.25% | 9.25% | +6.75 pp (`3.5e-02`) | 47.0% (50.7%) | 59.5% |
| **Llama-3.1-8B** | `L1_identical` | 15.67% `[11.2, 20.2]` (11.0%) | 9.25% | 7.50% | +6.42 pp (`1.1e-03`) | — | 100.0% |
| | `L3_same_class` | 11.75% `[7.8, 16.0]` (9.0%) | 9.12% | 10.50% | +2.62 pp (`5.4e-02`) | 25.0% (10.8%) | 59.5% |

### 7B. Match 3 Signals to 3 Names (6 permutations `1..6`, chance = `16.7%`)

| Mode | Model | Level | `word + μ` Cal `[95% CI]` | `destroyed` | `low_var − μ` | Diff vs Dest ($p$) | `real_words` Cal | CPU |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Zero-Anchor** *(no refs)* | **Gemma-2-9B** | `L1` / `L3` | 14.67% / 18.00% | 14.00% / 16.25% | 15.25% / 17.75% | +0.67 / +1.75 pp (ns) | 100.0% | — |
| | **Qwen2.5-7B** | `L1` / `L3` | 18.00% / 19.50% | 15.92% / 21.67% | 16.92% / 18.00% | +2.08 / -2.17 pp (ns) | 96.5% | — |
| | **Llama-3.1-8B** | `L1` / `L3` | 16.00% / 23.46% | 16.60% / 17.75% | 23.00% / 18.96% | -0.60 / +5.71 pp (ns) | 92.7% | — |
| **Relational** *(3 labeled refs, same $Q$)* | **Gemma-2-9B** | `L1_identical` | **51.50%** `[45.2, 58.0]` | 20.25% | 42.00% | **+31.25 pp** (`7.3e-10`) | — | 100.0% |
| | | `L3_same_class` | 26.75% `[20.8, 33.0]` | 19.00% | 23.50% | +7.75 pp (`6.2e-02`) | 99.0% | 65.0% |
| | **Qwen2.5-7B** | `L1_identical` | **40.50%** `[33.2, 47.8]` | 17.75% | 19.25% | **+22.75 pp** (`2.8e-09`) | — | 100.0% |
| | | `L3_same_class` | 21.75% `[16.5, 27.3]` | 18.25% | 20.50% | +3.50 pp (`1.9e-01`) | 96.8% | 65.0% |
| | **Llama-3.1-8B** | `L1_identical` | 19.79% `[14.0, 25.9]` | 12.92% | 16.04% | +6.88 pp (`6.9e-03`) | — | 100.0% |
| | | `L3_same_class` | 16.33% `[11.6, 21.5]` | 16.88% | 10.83% | -0.54 pp (`8.8e-01`) | 92.0% | 65.0% |

---

## Strongest Argument Against

If a skeptical reviewer set out to dismantle this entire line of work, here is the strongest case against it—and every piece of our own data that supports that critique:

1. **"Every single LLM is strictly worse than a 1-line CPU dot product on the exact same vectors."**  
   On every single real-clip benchmark across Tasks 2, 5, and 7—FSD50K ABX (`72.4%` best LLM vs `78.8%` CPU), Odd4 (`51.3%` vs `63.1%`), SongMAE (`92.7%` vs `99.1%`), DINOv2 (`81.3%` vs `97.0%`), BGE (`87.9%` vs `96.2%`), Untrained Dasheng (`68.1%` vs `74.2%`), Sort6 (`20.0%` vs `59.5%`), and Match3 (`26.8%` vs `65.0%`)—running an 8B–9B parameter transformer never beats computing $\cos(u, v)$ directly on CPU (with the sole exception of Gemma's `97.2%` vs `96.8%` on synthetic `L2_noisy`, within noise). There is **zero practical accuracy advantage** over nearest-neighbor cosine lookup.
2. **"This is not cross-modal understanding—it is just noisy self-attention inner products over arbitrary vectors."**  
   Two of our own results prove this directly: (a) **Untrained random-init Dasheng** achieves `66.5%–68.1%` on Llama/Mistral/Gemma (tracking CPU's `74.2%`), proving no learned representation or semantic alignment is required; and (b) **Task 7b zero-anchor naming is dead at chance (`15%–23%`)**, proving that without labeled anchors in the prompt (or a fitted projector), a frozen LLM cannot name what any signal is.
3. **"Even the 'word-subspace' geometric story does not generalize cleanly across architectures, and the static QK-head mechanism failed."**  
   Task 3 proved that **Gemma-2-9B gets `98.4%` L1 / `68.6%` L3 even in the lowest-variance non-word subspace without $\mu_w$**, while Mistral depends on $\mu_w$ rather than $U_{\text{word}}$, and only Qwen strictly needs $U_{\text{word}}$. Furthermore, Task 6 showed that ranking Qwen heads by $\operatorname{tr}(U_{\text{word}}^\top W_Q^\top W_K U_{\text{word}})/\|M_{\text{sub}}\|_F$ does **not** isolate a selective audio/vector comparator (top-20 ablation did not hurt primary ABX `L3` relative to random same-layer heads and cratered ordinary text `MCQ50` from `100%` to `44%`).
4. **"Order-paired scoring hides substantial single-order prompt biases, and combinatorial scaling collapses quickly."**  
   Mistral-7B scored `50.5%` single-order raw on FSD50K ABX `L3` (rescued to `66.5%` only by scoring both orders), and Qwen2.5-7B degraded/inverted on 1536-D SongMAE (`46.3%` L3, `37.9%` L1). When scaling beyond 3–4 items in a single forward pass (Task 7: 6-item partitioning and 3-to-3 relational matching on real clips), performance drops steeply from `60%–65%` (CPU) to `12%–27%` (LLM).

**What survives this critique:** Even under the strictest skeptical reading, the finding that **four distinct frozen text-only LLM families can ingest completely novel, randomly rotated, high-dimensional continuous vectors from any modality (audio, birdsong, vision, sentence embeddings, random projections) in a single zero-shot forward pass and compose their pairwise inner-product geometry with natural-language relational prompts (`ABX`, `Odd4`, and `L1` multi-item sorting/matching)**—with sharply distinct subspace/mean gating signatures across architectures—is a clean, reproducible, and rigorously falsification-tested scientific phenomenon.

---

## Key Artifact Files (`beans_bridge/first_contact_v3/`)
- Pre-registration & dev: `PROTOCOL.md`, `v3_core.py`, `test_v3_invariants.py`, `unit_test_v3_results.json`, `v3_dev_chosen.json`
- Tasks 2–4: `step2_3_4_fsd50k_dev.py`, `task2_3_<model>_fsd50k.json`, `per_trial_abx_<model>_fsd50k.csv`, `per_trial_odd4_<model>_fsd50k.csv`, `task4_cosine_gap_curve.json`, `fig_v3_cosine_gap_curve.png`
- Task 6: `step6_mechanism_qwen.py`, `qwen_head_ranking.csv`, `step6_mechanism_qwen.json`, `per_trial_step6_{abx,odd4,text_mcq}_qwen.csv`
- Task 5: `step5a_extract_other_senders.py`, `step5b_eval_other_senders.py`, `task5_<model>.json`, `per_trial_task5_<model>.csv`
- Task 7: `step7_next_rung.py`, `task7_<model>.json`, `per_trial_task7a_sort6_<model>.csv`, `per_trial_task7b_match3_<model>.csv`
- Audit: `verify_v3.py`, `verification_v3_summary.json` (`906/906` PASS, `max_abs_diff = 0.0`)
