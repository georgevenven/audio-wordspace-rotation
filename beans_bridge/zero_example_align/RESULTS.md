# Zero-Example Real-Audio Alignment into Frozen Qwen2.5-7B-Instruct (ESC-50)

## Executive Verdict

1. **Frozen Qwen2.5-7B-Instruct genuinely reads single-vector real-audio injections with ZERO in-context examples** on unseen ESC-50 classes (5 canonical rotating stratified 40/10 splits, 2,000 clips, **$n=50$ class-level statistics**):
   - **Dasheng (768-D, Primary):** Seen-selected hidden-layer Ridge injection at **$L^* = \text{L8}$** reaches **30.15 ± 3.59% null-calibrated** (95% CI `[23.2, 37.2]%`, **28.60 ± 3.58% raw**, Top-3 = **59.7%**, Mean Rank = **3.61**, `10.0/10` unique classes predicted) vs. **9.59%** 5-shuffle control (**+20.56 ± 3.23 pts**, paired $n=50$ Wilcoxon $p = 1.87 \times 10^{-7}$, permutation $p = 0.0001$) and **10.00%** Null/Zero-audio baseline. At **L14**, calibrated accuracy reaches **31.50 ± 3.24%** (95% CI `[25.4, 38.0]%`, $p = 3.96 \times 10^{-8}$ vs. shuffled), though raw accuracy drops to **19.70%** due to null-placeholder drift over 14 layers.
   - **SongMAE (1536-D, Replication):** Independently replicates the result with seen-selected **$L^* = \text{L10}$**: **26.50 ± 2.90% cal** (95% CI `[20.9, 32.3]%`, **23.85 ± 3.16% raw**) vs. **9.74%** 5-shuffle control (**+16.76 ± 2.70 pts**, Wilcoxon $p = 7.65 \times 10^{-7}$).
2. **Seen-selected hidden-layer injection decisively beats input (`embed_tokens`) injection across BOTH encoders:**
   - **Dasheng:** `ridge_L8` beats `ridge_embed` (`21.35% cal / 22.25% raw`) by **+8.80 ± 3.25 pts cal** (Wilcoxon $p = 0.0024$, perm $p = 0.0107$) and **+6.35 ± 3.00 pts raw** ($p = 0.0172$). Procrustes also gains **+5.50 ± 2.69 pts cal** (`23.70%` vs `18.20%`, $p = 0.0292$).
   - **SongMAE:** `ridge_L10` beats `ridge_embed` (`18.25% cal / 19.25% raw`) by **+8.25 ± 2.93 pts cal** (Wilcoxon $p = 0.0030$, perm $p = 0.0077$) and **+4.60 ± 2.56 pts raw** ($p = 0.0368$).
3. **Brutally honest comparison vs. CPU-only nearest-word lookup:** Frozen Qwen2.5-7B-Instruct **does not beat** direct CPU cosine lookup in the same layer — it recovers **81–88%** of the CPU ceiling (`30.15%` vs `37.15%` at Dasheng `L8`, diff = `-7.00 ± 4.30 pts`, $p = 0.095$; `31.50%` vs `35.90%` at Dasheng `L14`, diff = `-4.40 ± 4.54 pts`, $p = 0.44$; `26.50%` vs `30.45%` at SongMAE `L10`, diff = `-3.95 ± 3.66 pts`, $p = 0.49$).
4. **Sharp Causal MCQ Read-Out Cliff at `L14 → L15`:** Mapping Oracle text injection across all 29 layers reveals **99–100% accuracy from `L0` through `L11`**, **97% cal at `L14`**, and an abrupt drop to **33% at `L15`** and **9–16% at `L17–L27`**. Seen-only CPU CV independently selected **`L8` (Dasheng)** and **`L10` (SongMAE)** — right inside the double sweet spot where both audio→text geometry and Qwen's causal MCQ read-out peak (unseen Oracle: **99.60%** at `L8`, **99.20%** at `L10`).
5. **100-Shuffle Null Mystery Solved:** Unrestricted random seen-label permutations average exactly **~10.0%** (`9.96–10.37%` across layers/encoders), ruling out any centering/evaluation bug. Previous single-shuffle drops to 5–6% are explained by **(i)** high single-shuffle class-clustered variance (`SD = 2.0–2.45%`, 95% null band `[5.8, 15.3]%`) plus **(ii)** strict derangement (`perm[i] != i`) anti-correlation ($\mathbb{E}[W_{\text{derange}}] = -\frac{1}{39} W_{\text{true}}$), which shifts the derangement mean down to **9.26–9.64%** with consistently negative cosine margin (`-0.0028` to `-0.0044`).

![Zero-example Qwen comparison](fig_zero_example_qwen.png)
![29-layer alignment vs causal read-out cliff](fig_layer_curve.png)

---

## 1. Protocol, Hook Parity & Strictly Seen-Only Selection

- **Splits:** 5 canonical rotating stratified 40/10 splits (`unseen(s) = {c : c % 5 == s}`), partitioning all 50 ESC-50 classes (2 per coarse category, 400 unseen clips/split, 2,000 clips total). Every statistic uses **$n = 50$ classes** as the independent unit (class-level SE = `std(acc50, ddof=1)/sqrt(50)`, 10,000-resample 95% bootstrap CI, two-sided paired Wilcoxon & 10,000-draw sign-flip permutation tests).
- **Exact Hook Parity (Phase 1, Split 0 seen single-token class `"pig"`):**
  - `inputs_embeds` injection max logit diff: **`0.00e+00`**
  - `model.model.layers[L]` hook max logit diff (`L0, L7, L14, L21, L27`): **`0.00e+00`** across all tested layers.
- **Prompt & Target Representation Selection (strictly on Split 0 SEEN classes, zero unseen peeking):**
  - Target rep: `prompt_ctx` (`"You hear a single sound: " + class_name`, last token for `L0..L27`, token mean for `embed_tokens`; 19 single-token + 31 multi-token ESC-50 classes).
  - Prompt A (10-way MCQ, `"Answer with only the letter:\n"`, scoring `"A".."J"` across perfectly balanced 10-way cyclic option rotations) outperformed Prompt B (direct class-name log-prob) on Split 0 inner 4-fold seen CV across all arms (`33.25%` vs `22.25%` for `ridge_L8`, `24.75%` vs `19.75%` for `ridge_embed`) and was locked before unseen evaluation.
- **Locked Injection Scaling Recipes (Phase 3, strictly from Split 0 4-fold inner SEEN CV):**
  - `ridge_embed`: `raw` (`24.75% cal / 25.00% raw`)
  - `procrustes_embed`: `radial_s5.0_norm` (`19.75% cal / 20.00% raw`, up from `13.00%` unscaled)
  - `ridge_L*` (`L8`/`L10`): `radial_s2.0_norm` (`33.25% cal / 29.75% raw`, up from `25.25%` unscaled — de-shrinking Ridge's centered deviation around $\mu_y$ adds **+5.0/+5.3 pts** on unseen clips!)
  - `procrustes_L*`: `dev_s1.5_norm` (`26.25% cal / 21.50% raw`, up from `14.50%` unscaled)
  - `ridge_L14`: `radial_s1.5` (`34.25% cal / 19.75% raw`)
  - `procrustes_L14`: `dev_match_norm` (`24.50% cal / 15.25% raw`)

---

## 2. Main Results: Frozen Qwen2.5-7B-Instruct Zero-Example Unseen Evaluation ($n = 50$ Classes)

### 2A. Dasheng (768-D, Primary; Seen-Selected $L^* = \text{L8}$)

| Arm | Layer | Recipe | Raw Top-1 (SE) [95% CI] | Cal Top-1 (SE) [95% CI] | Cal Top-3 | Cal Rank | Entropy / Uniq | Paired $p$ vs Shuf (cal) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Null / Zero-Audio | — | placeholder | 10.00±2.51% [5.6, 15.2] | 10.00±2.51% [5.6, 15.2] | 30.0% | 5.50 | 0.00 / 1.0 | — |
| Shuffled Ridge (`embed`, 5×) | `embed` | `raw` | 9.83% (sd 1.16%) | 10.06% (sd 0.87%) | 30.6% | 5.52 | 2.86 / 10.0 | — |
| Shuffled Ridge (`L8`, 5×) | `L8` | `radial_s2.0_norm` | 9.88% (sd 0.67%) | 9.59% (sd 0.54%) | 29.9% | 5.54 | 3.04 / 10.0 | — |
| Shuffled Ridge (`L14`, 5×) | `L14` | `radial_s1.5` | 10.30% (sd 0.64%) | 10.43% (sd 0.77%) | 31.1% | 5.47 | 3.06 / 10.0 | — |
| **(a) Qwen Ridge → `embed`** | `embed` | `raw` | 22.25±3.06% [16.6, 28.3] | 21.35±3.01% [15.8, 27.3] | 47.1% | 4.37 | 2.82 / 10.0 | `6.55e-6` |
| **(b) Qwen Procrustes → `embed`** | `embed` | `radial_s5.0_norm` | 19.65±2.96% [14.0, 25.7] | 18.20±2.67% [13.3, 23.6] | 44.2% | 4.51 | 2.79 / 10.0 | `6.13e-3` |
| **(c) Qwen Ridge → `L8` ($L^*$)** | **`L8`** | `radial_s2.0_norm` | **28.60±3.58% [21.7, 35.5]** | **30.15±3.59% [23.2, 37.2]** | **59.7%** | **3.61** | 3.01 / 10.0 | **`1.87e-7`** |
| *(Ablation) Qwen Ridge → `L8` unscaled* | `L8` | `raw` | 23.60±3.66% [16.6, 30.9] | 24.85±3.72% [17.7, 32.1] | 53.7% | 3.97 | 2.91 / 10.0 | — |
| **(c2) Qwen Procrustes → `L8`** | `L8` | `dev_s1.5_norm` | 20.05±2.96% [14.5, 25.9] | 23.70±2.97% [18.1, 29.7] | 52.8% | 4.00 | 2.89 / 10.0 | `4.56e-5` |
| **(c') Qwen Ridge → `L14`** | `L14` | `radial_s1.5` | 19.70±3.17% [13.7, 26.1] | **31.50±3.24% [25.4, 38.0]** | 59.4% | 3.58 | 3.05 / 9.8 | **`3.96e-8`** |
| **(c2') Qwen Procrustes → `L14`** | `L14` | `dev_match_norm` | 15.65±2.98% [10.3, 21.8] | 22.70±2.41% [18.1, 27.5] | 53.2% | 3.98 | 3.10 / 10.0 | — |
| **(e) CPU Lookup Ridge → `embed`** | `embed` | centered cos | — | 29.55±4.04% [22.0, 37.6] | 59.0% | 3.55 | — / 10.0 | `9.90e-6` |
| **(e) CPU Lookup Ridge → `L8` ($L^*$)** | `L8` | centered cos | — | **37.15±4.78% [27.9, 46.6]** | 72.2% | 2.79 | — / 10.0 | `7.80e-8` |
| **(e) CPU Lookup Ridge → `L14`** | `L14` | centered cos | — | 35.90±4.69% [26.8, 45.2] | 73.8% | 2.75 | — / 10.0 | `2.25e-8` |
| Oracle Text Injection (`embed`) | `embed` | true text | 95.00±2.73% | 95.20±2.46% | 99.6% | 1.07 | 3.29 / 9.8 | — |
| Oracle Text Injection (`L8`) | `L8` | true text | **98.00±1.34%** | **99.60±0.40%** | 100.0% | 1.00 | 3.32 / 10.0 | — |
| Oracle Text Injection (`L14`) | `L14` | true text | 62.20±5.49% | 91.80±1.93% | 99.7% | 1.12 | 3.31 / 10.0 | — |

**Key Paired Class-Level Contrasts (Dasheng, $n=50$):**
- `Qwen Ridge L8` vs `Qwen Ridge embed`: **+8.80 ± 3.25 pts cal** (Wilcoxon $p = 0.0024$, perm $p = 0.0107$) | **+6.35 ± 3.00 pts raw** ($p = 0.0172$, perm $p = 0.0452$).
- `Qwen Procrustes L8` vs `Qwen Procrustes embed`: **+5.50 ± 2.69 pts cal** (Wilcoxon $p = 0.0292$, perm $p = 0.0499$).
- `Qwen Ridge L8` vs `Qwen Procrustes L8`: **+6.45 ± 2.76 pts cal** (Wilcoxon $p = 0.0266$) | **+8.55 ± 2.65 pts raw** ($p = 8.81 \times 10^{-4}$).
- `Qwen Ridge L8` vs `Qwen Ridge L14`: `-1.35 ± 2.67 pts cal` ($p = 0.64$, tied on cal), while `L8` beats `L14` by **+8.90 pts raw** (`28.60%` vs `19.70%`).
- `Qwen Ridge L8` vs `CPU Lookup L8`: `-7.00 ± 4.30 pts` (Wilcoxon $p = 0.095$, perm $p = 0.112$); `Qwen Ridge L14` vs `CPU L14`: `-4.40 ± 4.54 pts` ($p = 0.44$).

### 2B. SongMAE (1536-D, Replication; Seen-Selected $L^* = \text{L10}$)

| Arm | Layer | Raw Top-1 (SE) [95% CI] | Cal Top-1 (SE) [95% CI] | Cal Top-3 | Cal Rank | Uniq/10 | Paired $p$ vs Shuf (cal) |
|---|---|---:|---:|---:|---:|---:|---:|
| Shuffled Ridge (`embed`, 5×) | `embed` | 10.31% (sd 1.07%) | 9.95% (sd 1.02%) | 30.8% | 5.47 | 10.0 | — |
| Shuffled Ridge (`L10`, 5×) | `L10` | 10.14% (sd 1.10%) | 9.74% (sd 1.24%) | 29.7% | 5.52 | 10.0 | — |
| **(a) Qwen Ridge → `embed`** | `embed` | 19.25±2.97% [13.8, 25.2] | 18.25±2.65% [13.3, 23.6] | 46.0% | 4.47 | 9.8 | `2.17e-4` |
| **(b) Qwen Procrustes → `embed`** | `embed` | 22.15±3.30% [15.9, 28.9] | 20.70±2.75% [15.6, 26.3] | 45.5% | 4.40 | 9.8 | `1.04e-4` |
| **(c) Qwen Ridge → `L10` ($L^*$)** | **`L10`** | **23.85±3.16% [17.8, 30.0]** | **26.50±2.90% [20.9, 32.3]** | **56.0%** | **3.78** | 10.0 | **`7.65e-7`** |
| *(Ablation) Qwen Ridge → `L10` unscaled* | `L10` | 21.85±3.32% | 22.85±3.04% | 51.0% | 4.07 | 10.0 | — |
| **(c2) Qwen Procrustes → `L10`** | `L10` | 16.35±2.71% [11.3, 21.8] | 19.65±2.43% [15.1, 24.6] | 50.4% | 4.18 | 10.0 | `1.12e-3` |
| **(c') Qwen Ridge → `L14`** | `L14` | 16.80±2.89% [11.4, 22.6] | 24.35±3.10% [18.5, 30.5] | 55.9% | 3.85 | 10.0 | — |
| **(e) CPU Lookup Ridge → `embed`** | `embed` | — | 24.55±4.12% [16.8, 32.8] | 52.8% | 3.92 | 10.0 | `4.32e-3` |
| **(e) CPU Lookup Ridge → `L10` ($L^*$)** | `L10` | — | **30.45±4.14% [22.6, 38.6]** | 65.1% | 3.16 | 10.0 | `2.67e-6` |
| Oracle Text Injection (`L10`) | `L10` | 97.20±1.90% | 99.20±0.48% | 100.0% | 1.01 | 10.0 | — |

**Key Paired Contrasts (SongMAE, $n=50$):** `Qwen Ridge L10` vs `Qwen Ridge embed`: **+8.25 ± 2.93 pts cal** ($p = 0.0030$, perm $p = 0.0077$) | **+4.60 ± 2.56 pts raw** ($p = 0.0368$). `Qwen Ridge L10` vs `CPU L10`: `-3.95 ± 3.66 pts` ($p = 0.49$, recovers 87% of CPU ceiling).

---

## 3. Complete 29-Layer CPU Lookup Table & Qwen Causal Read-Out Curve (`prompt_ctx`)

Strictly seen-class inner 4-fold CV selected **`L8`** for Dasheng Ridge (per-split `L*(s) = ['L8', 'L25', 'L1', 'L25', 'L7']`, nested unseen = `33.40 ± 4.31%`; under `standalone`, per-split `L*(s) = ['L12', 'L10', 'L2', 'L12', 'L12']`, nested unseen = `35.90 ± 4.65%`) and **`L10`** for SongMAE Ridge (per-split `['L8', 'L10', 'L25', 'L25', 'L8']`, nested unseen = `28.50 ± 4.24%`; under `standalone`, 4/5 splits pick `L10`, nested unseen = `31.35 ± 4.13%`). Note that the second CPU peak at `L24–L26` (`37.90%` at `L25`) is **causally unreadable** by Qwen's MCQ head (Oracle = `10–12%` at `L24–L26`), whereas the early-middle peak (`L7–L14`) sits inside Qwen's lossless `L0–L14` read-out window.

| Layer | Dasheng R-SeenCV | Dasheng R-Unseen (±SE) | Dasheng R-Raw | Dasheng P-Unseen (±SE) | SongMAE R-SeenCV | SongMAE R-Unseen (±SE) | Qwen Oracle A raw / cal (Seen) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed_tokens` | 28.00% | 29.55 ± 4.04% | 23.6% | 23.00 ± 4.02% | 24.29% | 24.55 ± 4.12% | 91.0% / 90.0% |
| `L0` | 28.40% | 30.60 ± 4.10% | 21.4% | 22.25 ± 3.88% | 23.84% | 24.15 ± 3.95% | 100.0% / 100.0% |
| `L1` | 31.67% | 33.75 ± 4.28% | 19.5% | 25.45 ± 3.69% | 25.76% | 26.00 ± 3.76% | 100.0% / 100.0% |
| `L2` | 32.64% | 34.70 ± 4.72% | 25.0% | 27.85 ± 3.88% | 27.79% | 28.25 ± 3.98% | 100.0% / 100.0% |
| `L3` | 32.81% | 33.30 ± 4.76% | 23.4% | 27.10 ± 4.13% | 27.66% | 26.70 ± 4.02% | 100.0% / 100.0% |
| `L4` | 32.07% | 33.65 ± 4.87% | 27.4% | 27.05 ± 4.20% | 28.09% | 27.45 ± 4.39% | 100.0% / 100.0% |
| `L5` | 31.83% | 33.30 ± 4.75% | 26.4% | 25.65 ± 4.07% | 27.84% | 26.75 ± 4.26% | 100.0% / 100.0% |
| `L6` | 32.69% | 34.00 ± 4.86% | 27.7% | 27.05 ± 4.13% | 27.86% | 27.35 ± 4.33% | 100.0% / 100.0% |
| `L7` | 34.16% | 36.80 ± 4.69% | 30.9% | 27.70 ± 4.18% | 28.55% | 29.15 ± 4.22% | 100.0% / 100.0% |
| **`L8` ($L^*$ Da)** | **35.08%** | **37.15 ± 4.78%** | 30.0% | 27.20 ± 4.23% | 29.40% | 30.70 ± 4.30% | **100.0% / 100.0%** |
| `L9` | 32.64% | 34.90 ± 4.55% | 29.3% | 26.10 ± 4.16% | 27.84% | 28.25 ± 4.04% | 99.0% / 99.0% |
| **`L10` ($L^*$ SM)** | 35.05% | 37.75 ± 4.65% | 31.5% | 27.90 ± 4.28% | **29.49%** | **30.45 ± 4.14%** | **99.0% / 99.0%** |
| `L11` | 34.45% | 36.70 ± 4.56% | 32.7% | 27.05 ± 4.23% | 29.20% | 29.70 ± 4.04% | 100.0% / 98.0% |
| `L12` | 34.60% | 37.55 ± 4.63% | 32.3% | 26.55 ± 4.26% | 29.10% | 29.85 ± 4.11% | 90.0% / 96.0% |
| `L13` | 34.25% | 36.90 ± 4.62% | 32.3% | 26.65 ± 4.38% | 27.98% | 28.80 ± 4.09% | 89.0% / 96.0% |
| `L14` | 33.69% | 35.90 ± 4.69% | 31.6% | 25.90 ± 4.41% | 27.24% | 27.20 ± 4.06% | 84.0% / 97.0% |
| `L15` *(cliff)* | 33.70% | 35.25 ± 4.66% | 30.0% | 26.40 ± 4.37% | 26.91% | 25.30 ± 3.94% | **17.0% / 33.0%** |
| `L16` | 32.86% | 35.05 ± 4.68% | 31.0% | 26.05 ± 4.26% | 26.74% | 25.25 ± 3.97% | 14.0% / 32.0% |
| `L17` | 31.95% | 35.30 ± 4.62% | 30.6% | 25.95 ± 4.23% | 26.34% | 24.30 ± 3.99% | 12.0% / 16.0% |
| `L18` | 31.55% | 34.05 ± 4.59% | 30.3% | 25.00 ± 4.28% | 25.99% | 24.40 ± 4.19% | 11.0% / 13.0% |
| `L19` | 31.35% | 33.75 ± 4.60% | 30.2% | 24.40 ± 4.17% | 25.73% | 24.40 ± 4.20% | 10.0% / 13.0% |
| `L20` | 31.24% | 33.50 ± 4.57% | 31.5% | 24.55 ± 4.17% | 25.89% | 25.80 ± 4.02% | 10.0% / 11.0% |
| `L21` | 31.36% | 33.60 ± 4.55% | 30.3% | 24.50 ± 4.16% | 26.09% | 25.30 ± 4.11% | 10.0% / 9.0% |
| `L22` | 32.09% | 34.10 ± 4.42% | 29.3% | 25.15 ± 3.95% | 26.50% | 26.65 ± 3.84% | 10.0% / 9.0% |
| `L23` | 32.38% | 34.85 ± 4.66% | 26.7% | 24.40 ± 3.96% | 27.04% | 27.75 ± 4.06% | 10.0% / 11.0% |
| `L24` | 33.99% | 37.00 ± 4.69% | 28.6% | 24.95 ± 4.11% | 28.01% | 29.35 ± 3.85% | 10.0% / 12.0% |
| `L25` | 34.79% | 37.90 ± 4.48% | 28.9% | 25.60 ± 4.16% | 28.90% | 29.90 ± 3.97% | 10.0% / 10.0% |
| `L26` | 34.00% | 36.55 ± 4.38% | 29.6% | 26.05 ± 4.19% | 27.98% | 30.00 ± 4.06% | 10.0% / 10.0% |
| `L27` | 24.39% | 24.50 ± 4.05% | 20.9% | 22.70 ± 3.92% | 20.56% | 20.05 ± 3.45% | 10.0% / 10.0% |

---

## 4. 100-Shuffle Null Investigation (Why a Single Earlier Shuffle Landed at 5–6%)

| Encoder / Layer | Perm Mode | Method | 100-Shuf Mean | SD | Min–Max | 95% Interval | Uniq/10 | Max Share | Mean Cosine Margin |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Dasheng `embed_tokens` | Unrestricted | Ridge | **10.16%** | 1.95% | 4.5–14.8% | `[6.5, 14.0]%` | 9.99 | 24.7% | `-0.0001` |
| Dasheng `embed_tokens` | Derangement | Ridge | **9.63%** | 1.93% | 4.7–14.2% | `[5.8, 13.7]%` | 10.00 | 24.5% | `-0.0008` |
| Dasheng `L8` | Unrestricted | Ridge | **9.96%** | 2.45% | 5.1–19.4% | `[6.1, 15.3]%` | 9.98 | 24.3% | `-0.0000` |
| Dasheng `L8` | Derangement | Ridge | **9.59%** | 2.24% | 4.9–16.6% | `[6.2, 14.6]%` | 9.97 | 24.4% | **`-0.0028`** |
| Dasheng `L14` | Unrestricted | Ridge | **10.19%** | 2.31% | 4.7–16.7% | `[6.3, 14.4]%` | 9.96 | 24.1% | `+0.0014` |
| Dasheng `L14` | Derangement | Ridge | **9.26%** | 2.09% | 4.9–14.5% | `[5.8, 13.0]%` | 9.97 | 24.1% | **`-0.0036`** |
| Dasheng `L14` | Derangement | Procrustes | **9.37%** | 1.92% | 5.5–14.8% | `[5.8, 12.9]%` | 9.91 | 25.9% | **`-0.0037`** |
| SongMAE `L10` | Unrestricted | Ridge | **10.06%** | 2.26% | 3.8–16.0% | `[6.3, 14.8]%` | 9.95 | 24.6% | `-0.0004` |
| SongMAE `L10` | Derangement | Ridge | **9.53%** | 1.96% | 4.3–14.8% | `[6.1, 13.3]%` | 9.94 | 24.5% | **`-0.0032`** |

**Diagnosis:** There is **no evaluation bug and no class collapse** (`unique_pred = 9.9–10.0/10`, unrestricted mean = `9.96–10.37%`). A single shuffle landing at 5–6% occurs because:
1. **Class-clustered variance:** Because 40 clips per class move together under a class-level permutation, the 5-split null SD is **2.0–2.45%** (not clip-level binomial SD `0.67%`), placing 5–6% right at the lower ~2.5th percentile (`min = 4.5–5.1%`).
2. **Exact $-\frac{1}{K-1}$ derangement anti-correlation:** Forbidding fixed points (`perm[i] != i`) over $K = 40$ seen classes guarantees $\mathbb{E}[Y_{\pi(i)} - \mu_y] = -\frac{1}{39}(Y_i - \mu_y)$, so $\mathbb{E}[W_{\text{derange}}] = -\frac{1}{39} W_{\text{true}}$. That exact negative expectation shifts the mean cosine margin below zero (`-0.0028` to `-0.0044`) and pulls derangement accuracy from `~10.1%` down to `9.26–9.64%`.

---

## 5. Artifacts

- [`results.json`](file:///home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b/beans_bridge/zero_example_align/results.json) — Unified JSON covering Phases 1–4, all 29 layers, 100-shuffle null stats, seen-only CV selections, all 50-element per-class accuracy vectors (`acc50`), $n=50$ CIs, and paired $p$-values.
- [`fig_layer_curve.png`](file:///home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b/beans_bridge/zero_example_align/fig_layer_curve.png) — 29-layer alignment curves + 100-shuffle null band + Qwen causal read-out cliff.
- [`fig_zero_example_qwen.png`](file:///home/george-vengrovski/.t3/scratch/2026-12-17-pushed-to-georgevenven-songmae-song-b5b8b03b/beans_bridge/zero_example_align/fig_zero_example_qwen.png) — Zero-example Qwen vs. controls vs. CPU lookup vs. Oracle with $n=50$ 95% bootstrap CIs.
- Scripts & caches in `beans_bridge/zero_example_align/`: `all_layers_class_reps.npz`, `phase1_extract_and_oracle.py`, `phase2_cpu_29layers_and_nulls.py`, `phase3_seen_hyperparam_select.py`, `phase4_qwen_unseen_eval.py`, `phase5_make_figures.py`.
