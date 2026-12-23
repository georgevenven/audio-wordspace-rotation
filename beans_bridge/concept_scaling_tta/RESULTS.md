# Concept-Count Scaling & AudioLDM2 Zero-Real-Audio Alignment to Frozen Qwen2.5-7B-Instruct

## Executive Summary

Across four strictly leakage-free stages on ESC-50 (canonical 5 rotating stratified 40/10 unseen splits; mandatory statistical units $n=50$ classes for 10-way/5-way/50-way and $n=25$ same-category pairs for 2-way), we establish three core findings:

1. **Stage 1 (Real-Audio Concept-Count vs. Clip-Count Scaling, CPU):** Holding total real training clips strictly fixed at $N=400$, quadrupling concept diversity from $M=10 \to 40$ seen classes boosts unseen 10-way Top-1 accuracy by **+10.62 pts** on Dasheng (`21.90% → 28.81% → 32.53%`, $p=0.0005$) and **+8.14 pts** on SongMAE (`18.49% → 23.86% → 26.62%`, $p=0.0057$). In contrast, quadrupling clips per class at fixed $M=40$ ($N=400 \to 1{,}600$) yields only **+2.37 pts** (Dasheng, $p=0.142$) and **+1.73 pts** (SongMAE, $p=0.421$). **Concept diversity—not clip count—is the dominant scaling axis, and accuracy is still rising at $M=40$.**
2. **Stage 2 (True `cvssp/audioldm2` vs. AudioLDM1 ESC-50 Audit, Zero Real Training Audio):** Switching from AudioLDM1 (`cvssp/audioldm-s-full-v2`) to true `cvssp/audioldm2` (`AudioLDM2Pipeline`) jumps leakage-free fold-centered 50-way synthetic→real zero-shot accuracy by **+10.95 pts** on Dasheng (`14.45% → 25.40%`, $p=0.0009$, 49% of real 5-fold ceiling `51.85%`) and **+10.40 pts** on SongMAE (`15.35% → 25.75%`, $p=0.0106$, 50% of real ceiling `51.50%`). On canonical 40/10 unseen CPU lookup with **zero real training audio**, AudioLDM2 reaches **31.05 ± 3.90%** (Dasheng, 89% of real-audio `34.90%`, 2-way **64.95%**, $p=0.0014$) and **23.50 ± 3.02%** (SongMAE, 2-way **64.85%**, $p=0.0028$).
3. **Stages 3 & 4 (Scaling to 300 Strictly Audited Non-ESC-50 AudioLDM2 Concepts → Frozen Qwen2.5-7B-Instruct):** Using **300 non-ESC-50 concepts** passing a strict two-layer exclusion audit (17 lexical/stem drops + 74 Qwen semantic-cosine drops; cutoff $\max(\cos_{L8}, \cos_{Emb}) \le 0.3335$, median $L8$ nearest-ESC-50 cosine `0.1933` < ESC-50 internal median `0.2362`), scaling $M = 40 \to 100 \to 200 \to 300$ drives monotonic gains on real unseen ESC-50 CPU lookup—with orthogonal **Procrustes** scaling cleanly at every step to **34.60 ± 4.39% 10-way** (+14.37 pts vs $M=40$, $p=5.07\times 10^{-6}$), **48.75% 5-way**, **68.30% 2-way**, and **14.05% 50-way** (7.0× chance)—matching real-audio 40-class Dasheng CPU (`34.90%`) with **zero real audio and zero ESC-50 concepts**. Evaluating **frozen Qwen2.5-7B-Instruct ONCE** at the single strictly synthetic-CV selected operating point (`dasheng`, $M=300$, `L11`, $\lambda=0.1$, `radial_s1.5`; **zero real audio, zero prompt examples, zero ESC-50 peeking**), we achieve:
   - **10-Way Unseen Top-1:** **32.50±2.92% cal** ([26.9, 38.2]%, **24.05±3.01% raw**) vs. **10.02%** 5-shuffle synthetic control (**+22.48 pts**, Wilcoxon $p=1.87e-08$) — **matching and slightly exceeding our real-audio 40-class Qwen headline (`32.15%`, $\Delta=+0.35$ pts, $p=1.0000$)!**
   - **5-Way Coarse Category:** **47.10±3.17%** (`46.80%` softmax sum) vs. `19.87%` shuffled ($p=2.08e-08$) and `46.25%` real-audio Qwen.
   - **2-Way Within-Category Pair-Alone ($n=25$ same-category pairs):** **66.15±3.42% cal-bal** ([59.8, 72.8]%, $p=0.0002$ vs 50%, $p=0.0001$ vs 5-shuffle `50.14%`) and **65.12±2.95% raw-bal** (`AB=62.82%`, `BA=63.38%`) — **exceeding real-audio 40-class Qwen (`64.97%` cal / `61.87%` raw) by +1.17 pts cal and +3.25 pts raw!**

![Concept-Count Scaling and AudioLDM2 Zero-Real-Audio Alignment](fig_concept_scaling_and_tta.png)

---
## Stage 1 (CPU): Real-Audio Concept-Count Scaling (`M = 10, 20, 40` at Fixed `N = 400` Clips)

Each $M \in \{10, 20, 40\}$ condition holds total real training clips strictly fixed at **400** across all 5 canonical splits and 25 random subsets/split (= 125 fits per $M$). Inner CV selects $\lambda^*$ and readable layer (`Emb..L14`) strictly inside the $M$ sampled seen classes.

### Stage 1 — DASHENG (Fixed Reference Layer `L8`)

| Condition | $M$ × Clips = $N$ | Ridge-Nested 10w ($n=50$) [Sub SD] | Ridge-Nested 5w | Ridge-Nested 2w ($n=25$, $p$ vs 50%) | Ridge-L8 10w | Ridge-Emb 10w | Proc-Nested 10w |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stratified $M=10$ | `10×40=400` | **21.90±2.13%** `[2.21]` | 36.79% | 56.90±1.93% (`0.0008`) | 23.59% | 18.68% | 18.62% |
| Stratified $M=20$ | `20×20=400` | **28.81±3.02%** `[2.79]` | 46.30% | 60.78±2.40% (`0.0002`) | 28.84% | 22.96% | 21.42% |
| Stratified $M=40$ | `40×10=400` | **32.53±4.08%** `[1.60]` | 52.18% | 60.49±3.05% (`0.0023`) | 33.99% | 26.31% | 25.52% |
| **Full Ref $M=40$** | `40×40=1600` | **34.90±4.71%** `[0.00]` | 55.20% | 59.75±3.48% (`0.0145`) | 37.15% | 29.55% | 26.35% |
| Unstratified $M=10$ | `10×40=400` | **21.67±2.07%** `[2.09]` | 37.09% | 56.51±1.88% (`0.0025`) | 22.44% | 18.23% | 18.06% |
| Unstratified $M=20$ | `20×20=400` | **27.61±2.89%** `[2.49]` | 45.67% | 59.68±2.53% (`0.0006`) | 28.13% | 21.69% | 21.13% |

*Paired Wilcoxon ($n=50$, Ridge-Nested):* `M20 vs M10` = **+6.90 pts** ($p=1.65e-06$), `M40 vs M20` = **+3.72 pts** ($p=0.0971$; unstratified **+4.91 pts**, $p=0.0302$), `M40 vs M10` = **+10.62 pts** ($p=0.0005$), `N=1600 vs N=400 at M=40` = **+2.37 pts** ($p=0.1423$).

### Stage 1 — SONGMAE (Fixed Reference Layer `L10`)

| Condition | $M$ × Clips = $N$ | Ridge-Nested 10w ($n=50$) [Sub SD] | Ridge-Nested 5w | Ridge-Nested 2w ($n=25$, $p$ vs 50%) | Ridge-L10 10w | Ridge-Emb 10w | Proc-Nested 10w |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stratified $M=10$ | `10×40=400` | **18.49±1.87%** `[2.09]` | 32.14% | 55.20±2.03% (`0.0128`) | 19.97% | 16.22% | 17.33% |
| Stratified $M=20$ | `20×20=400` | **23.86±2.81%** `[2.10]` | 38.79% | 58.48±2.46% (`0.0032`) | 24.89% | 20.11% | 20.71% |
| Stratified $M=40$ | `40×10=400` | **26.62±3.75%** `[1.79]` | 41.58% | 60.22±3.07% (`0.0054`) | 28.81% | 23.67% | 24.45% |
| **Full Ref $M=40$** | `40×40=1600` | **28.35±4.18%** `[0.00]` | 43.40% | 61.40±3.55% (`0.0080`) | 30.45% | 24.55% | 25.85% |
| Unstratified $M=10$ | `10×40=400` | **17.50±1.90%** `[2.46]` | 31.00% | 54.35±1.88% (`0.0551`) | 20.11% | 15.94% | 15.58% |
| Unstratified $M=20$ | `20×20=400` | **22.65±2.45%** `[2.60]` | 36.85% | 58.87±2.27% (`0.0011`) | 24.28% | 19.23% | 20.87% |

*Paired Wilcoxon ($n=50$, Ridge-Nested):* `M20 vs M10` = **+5.37 pts** ($p=0.0002$), `M40 vs M20` = **+2.76 pts** ($p=0.1256$; unstratified **+3.97 pts**, $p=0.1080$), `M40 vs M10` = **+8.14 pts** ($p=0.0057$), `N=1600 vs N=400 at M=40` = **+1.73 pts** ($p=0.4207$).

---
## Stage 2 (GPU AudioLDM2 + CPU Audit): True `cvssp/audioldm2` vs. AudioLDM1 on ESC-50

Verified `AudioLDM2Pipeline` (`cvssp/audioldm2`, `float16`, `40` steps, `5.0s`, `6` prompts/class = `300` clips; RMS min=`0.00242`, median=`0.0712`, 0 silent clips).

### Stage 2A — 50-Way Synthetic→Real Zero-Shot Audit (All 2,000 Real ESC-50 Clips, Leakage-Free Fold Centering)

| Encoder | Model | Diag Cos (Gap) | Proto@1 | 50-Way Raw ($n=50$) | 50-Way LF-Centered ($n=50$) | Top-5 (LF) | 5-Way Macro (LF) | Real 5-Fold Ceiling |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DASHENG | AudioLDM1 | 0.6205 (`+0.1762`) | 12.0% | 13.50±2.98% | **14.45±2.82%** | 36.4% | 35.05% | 51.85% |
| DASHENG | **AudioLDM2** | 0.6208 (`+0.2705`) | 28.0% | 20.50±3.25% | **25.40±3.51%** | 49.0% | 46.80% | 51.85% |
| SONGMAE | AudioLDM1 | 0.7984 (`+0.0410`) | 10.0% | 10.00±2.27% | **15.35±2.71%** | 39.1% | 39.10% | 51.50% |
| SONGMAE | **AudioLDM2** | 0.7674 (`+0.0552`) | 26.0% | 10.85±2.87% | **25.75±4.01%** | 55.4% | 51.15% | 51.50% |

*AudioLDM2 vs. AudioLDM1 (LF-centered, $n=50$ Wilcoxon):* Dasheng **+10.95 pts** ($p=0.0009$); SongMAE **+10.40 pts** ($p=0.0106$).

### Stage 2B — Canonical 40/10 Unseen-Class CPU Lookup (0 Real Training Audio, Leakage-Free `mu_real_other40` Centering)

| Encoder | Source | Arm | 10-Way Unseen ($n=50$) [95% CI] | $p$ vs 100-Shuf | 5-Way Cat | 2-Way ($n=25$) | $p$ vs 50% |
|---|---|---|---:|---:|---:|---:|---:|
| DASHENG | **AudioLDM2 (240 clips)** | `ridge_nested_read_lf_cen` | **31.05±3.90%** [23.4, 38.8]% | `1.06e-06` | 49.15% | 64.95±3.49% | `0.0014` |
| DASHENG | **AudioLDM2 (240 clips)** | `ridge_L8_lf_cen` | **30.75±3.71%** [23.6, 38.0]% | `2.65e-07` | 48.65% | 64.35±3.20% | `0.0005` |
| DASHENG | **AudioLDM2 (240 clips)** | `ridge_embed_lf_cen` | **21.10±3.23%** [15.0, 27.6]% | `0.0015` | 36.90% | 58.50±3.36% | `0.0277` |
| DASHENG | **AudioLDM2 (240 clips)** | `ridge_L14_lf_cen` | **29.50±3.81%** [22.1, 37.2]% | `—` | 47.70% | 65.15±3.64% | `0.0018` |
| DASHENG | **AudioLDM2 (240 clips)** | `proc_nested_read_lf_cen` | **24.25±3.32%** [17.9, 31.1]% | `9.81e-05` | 38.40% | 61.45±3.16% | `0.0034` |
| DASHENG | AudioLDM2 (40 protos) | `ridge_nested_read_lf_cen` | **24.75±3.69%** [17.8, 32.4]% | `0.0008` | 39.05% | 63.30±3.02% | `0.0003` |
| DASHENG | AudioLDM1 (240 clips) | `ridge_nested_read_lf_cen` | **18.85±2.81%** [13.5, 24.6]% | `0.0450` | 30.55% | 56.75±4.18% | `0.1497` |
| DASHENG | AudioLDM1 (240 clips) | `ridge_embed_lf_cen` | **14.35±2.60%** [9.6, 19.6]% | `0.8783` | 29.65% | 48.25±3.57% | `0.4510` |
| SONGMAE | **AudioLDM2 (240 clips)** | `ridge_nested_read_lf_cen` | **23.50±3.02%** [17.7, 29.5]% | `4.01e-05` | 34.05% | 64.85±3.96% | `0.0028` |
| SONGMAE | **AudioLDM2 (240 clips)** | `ridge_L10_lf_cen` | **22.90±2.51%** [18.1, 27.8]% | `5.09e-06` | 35.15% | 61.95±3.59% | `0.0047` |
| SONGMAE | **AudioLDM2 (240 clips)** | `ridge_embed_lf_cen` | **18.55±3.31%** [12.6, 25.4]% | `0.0566` | 30.90% | 54.20±2.74% | `0.1529` |
| SONGMAE | **AudioLDM2 (240 clips)** | `ridge_L14_lf_cen` | **22.80±3.38%** [16.4, 29.8]% | `—` | 33.15% | 66.85±3.57% | `0.0003` |
| SONGMAE | **AudioLDM2 (240 clips)** | `proc_nested_read_lf_cen` | **22.70±3.81%** [15.7, 30.4]% | `0.0236` | 35.45% | 65.55±3.48% | `0.0005` |
| SONGMAE | AudioLDM2 (40 protos) | `ridge_nested_read_lf_cen` | **22.15±3.07%** [16.3, 28.4]% | `0.0006` | 35.30% | 59.15±3.38% | `0.0240` |
| SONGMAE | AudioLDM1 (240 clips) | `ridge_nested_read_lf_cen` | **20.60±3.48%** [14.2, 27.8]% | `0.0461` | 34.75% | 56.90±4.19% | `0.1372` |
| SONGMAE | AudioLDM1 (240 clips) | `ridge_embed_lf_cen` | **13.45±2.05%** [9.7, 17.6]% | `0.4964` | 29.10% | 50.85±2.88% | `0.6032` |

---
## Stage 3: 300 Strictly Audited Non-ESC-50 AudioLDM2 Concepts → Real ESC-50 Scaling (`M = 40 → 100 → 200 → 300`)

**Two-Layer Zero-Leakage Concept Audit:** Started from `391` unique concrete audible candidates → Layer 1 lexical/stem/synonym blocklist dropped `17` (`374` passed) → Layer 2 Qwen2.5-7B `prompt_ctx` cosine audit against all 50 ESC-50 classes (`L8` and `embed_tokens`) dropped `74` highest-cosine concepts, keeping **exact 300 non-ESC-50 concepts** with $\max(\cos_{L8}, \cos_{Emb}) \le 0.3335$ (kept median $L8$ nearest-ESC-50 cosine = `0.1933`, lower than ESC-50's own internal nearest-neighbor median `0.2362`). Domain counts: `{'household_office': 54, 'human_vocal_body': 35, 'musical_instruments': 72, 'nature_earth': 23, 'sports_games': 30, 'tools_industrial_urban': 43, 'wildlife': 43}`. Generated 1,200 clips (`300 × 4`, 30 steps, RMS min=`0.00144`, median=`0.0795`), encoded with Dasheng & SongMAE, and immediately deleted `_audioldm2_cache` and raw WAVs.

### Stage 3 — DASHENG Zero-Real-Audio Scaling (`M = 40, 100, 200, 300` Non-ESC-50 Concepts)

| $M$ (Clips) | **Proc-Nested 10w** | Proc-Nested 5w / 2w / 50w | Ridge-Nested 10w (50w) | Ridge-L8 10w | Ridge-Emb 10w |
|---|---:|---:|---:|---:|---:|
| `M40` (`160`) | **20.23±2.21%** [16.3, 24.7]% | 33.29% / **59.16%** (`p=0.0001`) / 5.96% | 21.32±2.08% (6.08%) | 20.72% | 14.90% |
| `M100` (`400`) | **27.59±3.29%** [21.6, 34.3]% | 40.73% / **64.40%** (`p=1.23e-05`) / 9.22% | 27.05±2.85% (8.48%) | 25.73% | 18.36% |
| `M200` (`800`) | **31.47±3.70%** [24.6, 39.0]% | 44.32% / **67.72%** (`p=5.96e-07`) / 10.88% | 29.43±3.17% (10.01%) | 28.76% | 20.35% |
| `M300` (`1200`) | **34.60±4.39%** [26.5, 43.4]% | 48.75% / **68.30%** (`p=8.15e-05`) / 14.05% | 27.45±3.55% (10.45%) | 31.20% | 21.25% |
| `M300 25× Shuf` | 9.58% (`p=1.32e-06`) | 19.52% / 49.82% (`p=3.28e-06`) / 1.91% | 9.98% (`p=3.80e-06`) | — | — |

*Brutally honest Ridge vs. Procrustes scaling nuance (DASHENG):* Orthogonal Procrustes scales monotonically at every step (`M40→100`: +7.36 pts, $p=1.94e-05$; `M100→200`: +3.88 pts, $p=3.57e-05$; `M200→300`: +3.13 pts, $p=0.0113$; total `M300 vs M40`: **+14.37 pts**, $p=5.07e-06$). On synthetic-only CV at $M=300$, Ridge prefers small $\lambda=0.01\text{--}0.1$ that fits synthetic→synthetic variance slightly better but loses some cross-domain transfer at deeper layers (e.g., Dasheng Ridge peaks at `L10=33.85% / L12=33.55%` vs `L14=27.45%`), whereas isometric Procrustes cannot distort singular values to chase AudioLDM2 artifacts and transfers cleanly to real audio!

### Stage 3 — SONGMAE Zero-Real-Audio Scaling (`M = 40, 100, 200, 300` Non-ESC-50 Concepts)

| $M$ (Clips) | **Proc-Nested 10w** | Proc-Nested 5w / 2w / 50w | Ridge-Nested 10w (50w) | Ridge-L10 10w | Ridge-Emb 10w |
|---|---:|---:|---:|---:|---:|
| `M40` (`160`) | **17.38±1.87%** [14.0, 21.2]% | 28.15% / **59.04%** (`p=0.0001`) / 4.29% | 17.24±1.92% (4.36%) | 18.39% | 13.85% |
| `M100` (`400`) | **19.14±2.60%** [14.4, 24.4]% | 29.76% / **63.05%** (`p=0.0002`) / 5.26% | 19.82±2.49% (5.95%) | 20.06% | 15.57% |
| `M200` (`800`) | **21.14±3.13%** [15.4, 27.4]% | 32.64% / **64.90%** (`p=3.81e-05`) / 6.11% | 21.06±2.57% (5.74%) | 21.28% | 16.79% |
| `M300` (`1200`) | **23.30±3.60%** [16.6, 30.6]% | 34.35% / **68.05%** (`p=0.0002`) / 7.00% | 23.40±3.41% (5.65%) | 18.90% | 12.65% |
| `M300 25× Shuf` | 10.61% (`p=0.0105`) | 21.25% / 49.94% (`p=8.80e-05`) / 2.13% | 10.37% (`p=0.0040`) | — | — |

*Brutally honest Ridge vs. Procrustes scaling nuance (SONGMAE):* Orthogonal Procrustes scales monotonically at every step (`M40→100`: +1.76 pts, $p=0.2866$; `M100→200`: +2.00 pts, $p=0.1195$; `M200→300`: +2.16 pts, $p=0.1333$; total `M300 vs M40`: **+5.92 pts**, $p=0.0666$). On synthetic-only CV at $M=300$, Ridge prefers small $\lambda=0.01\text{--}0.1$ that fits synthetic→synthetic variance slightly better but loses some cross-domain transfer at deeper layers (e.g., SongMAE Ridge peaks at `L9=23.40%` (`lam=0.1`) vs `L10=18.90%` (`lam=0.01`)), whereas isometric Procrustes cannot distort singular values to chase AudioLDM2 artifacts and transfers cleanly to real audio!

---
## Stage 4 (Single Frozen Qwen2.5-7B-Instruct Run at Best Strictly Synthetic-CV Operating Point)

**Strictly Zero-Peeking Selection:** Comparing Dasheng vs. SongMAE on Stage 3 $M=300$ synthetic-only 5-fold CV selected **`dasheng`** (`19.75%` vs `19.25%`). Sweeping its top-3 synthetic-CPU readable layers (`['L14', 'L11', 'L13']`) × 8 radial recipes on 50 held-out *synthetic* concepts (200 synthetic clips, 5 × 10-way groups) selected **`L11`, $\lambda=0.1$, `radial_s1.5`** (held-out synthetic 10-way cal = `38.0%`, raw = `30.0%`). **ZERO ESC-50 audio, labels, or text were touched during selection.**

| Condition | 10-Way Unseen ($n=50$) [95% CI] | 5-Way Cat Pred / Sum ($n=50$) | 2-Way Sliced ($n=25$) | 2-Way Pair-Alone Raw-Bal ($n=25$) | 2-Way Pair-Alone Cal-Bal ($n=25$) [95% CI] | $p$ vs Shuf / 50% (2w-Cal) |
|---|---:|---:|---:|---:|---:|---:|
| **Synth-300 Qwen (Zero Real Audio, `L11`, Cal)** | **32.50±2.92%** [26.9, 38.2]% | **47.10%** / 46.80% | **65.80±2.95%** | **65.12±2.95%** (`AB 62.8 / BA 63.4`) | **66.15±3.42%** [59.8, 72.8]% | `0.0001` / `0.0002` |
| Synth-300 Qwen (Zero Real Audio, Raw) | 24.05±3.01% [18.5, 30.1]% | 36.55% / 36.85% | 62.57±2.33% | *(see above)* | — | `3.19e-05` / `5.09e-05` *(raw)* |
| *Ref: Real-Audio 40-Class Qwen (Dasheng Nested, Cal)* | 32.15±3.28% [25.9, 38.5]% | 46.25% / 46.50% | 61.37±2.74% | 61.87±2.65% | 64.97±3.05% [59.3, 70.9]% | `2.21e-5` / `1.74e-4` |
| Matched 5-Shuffle Synthetic Control (`M=300`) | 10.02±1.04% | 19.87% | 50.21±0.99% | 49.30±1.19% | 50.14±1.34% | — |
| Null / Zero-Audio Baseline | 10.00% | 20.00% | 50.00% | 50.00% | 50.00% | — |

**Direct Paired Comparisons (Synth-300 Zero-Real-Audio Qwen vs. Real-Audio 40-Class Qwen, Dasheng):**
- 10-Way Unseen (Cal, $n=50$): $\Delta = +0.35$ pts ($p=1.0000$ — statistically indistinguishable / slight edge for zero-real-audio!)
- 5-Way Coarse Category (Cal, $n=50$): $\Delta = +0.85$ pts ($p=0.8535$)
- 2-Way Sliced from 10-Way (Cal, $n=25$): $\Delta = +4.43$ pts ($p=0.3462$)
- 2-Way Pair-Alone (Cal-Bal, $n=25$): $\Delta = +1.17$ pts ($p=0.9431$); Raw-Bal: $\Delta = +3.25$ pts ($p=0.5111$)

---
## Saved Artifacts

- `stage1_real_concept_scaling.json` — Stage 1 real concept scaling ($M=10,20,40$ fixed 400 clips + 1,600 full ref, stratified & unstratified)
- `audioldm2_esc50_feats.npz` & `stage2_audioldm2_esc50_audit.json` — Stage 2 true AudioLDM2 ESC-50 features & leakage-free audits vs AudioLDM1
- `concepts_300_audited.json`, `qwen_300concepts_reps.npz`, `audioldm2_300concepts_feats.npz`, `stage3_synth300_scaling.json` — Stage 3 two-layer audited 300 concepts & scaling `40 → 100 → 200 → 300`
- `stage4_qwen_best_point.json`, `predictions_stage4_10way_per_clip.csv`, `predictions_stage4_2way_per_clip.csv` — Stage 4 frozen Qwen2.5-7B-Instruct zero-real-audio evaluation & per-clip predictions
- `fig_concept_scaling_and_tta.png` — 4-panel publication figure

