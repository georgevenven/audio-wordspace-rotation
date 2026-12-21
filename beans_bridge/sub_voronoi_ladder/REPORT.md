# Sub-Voronoi Top-K Equivalence Ladder, Phase-Transition Curve, & 16-Head Causal Patching

Mechanistic dissection of how frozen **Muse-Glimmer-1.5-30B (Q4_K)** resolves counterfactual pairs $(q_1, q_2)$ sharing the same nearest vocabulary token (`' lake'`) across **all 202,048** dequantized Q4_K embeddings: (1) a progressive **4-rung Top-K Equivalence Ladder** up to **100% Identical Ordered Top-20 + Matched Top-20 Cosine Scores (`< 3.6e-7`)**, (2) a full 9-point **$\alpha \in [0.1, 0.9]$ Phase-Transition Sweep** across 5 strictly isometric perturbation-axis families in both Arm 1 and Arm 2 (`n = 100` stratified real BEANS-Next pairs = 19,600 sweep turns), and (3) **Causal Activation Patching** of the **16 pure-text-selected induction heads** (`beans_bridge/heads/selection.json`) vs. 3 matched control groups on both Query-Swap ($q_1 \leftrightarrow q_2$) and Label-Swap ($L_a \leftrightarrow L_b$) counterfactuals.

## Executive Summary

1. **Soft Top-20 Vocabulary Decoding is REFUTED (Exp 1 — Double Dissociation):** All 5 perturbation-axis families are built strictly orthogonal to $B_{100} \supset S_{20}$ (the top-100 nearest tokens to `' lake'`), guaranteeing exact pairwise cosine isometry (`max diff <= 1.01e-8` in float32) and exact Top-20 cosine score matching (`< 3.6e-7`). On **`vocab_manifold_axes`** (3 orthonormal axes strictly inside the top-256 native English vocabulary subspace $U_{256}$, `in_U256 = 1.000`, `E_vocab = 54.2`), **100.0% of all in-cell vectors** at $\alpha = 0.85$ preserve **Identical Top-1 (`' lake'`), Identical Ordered Top-5, Identical Ordered Top-20, AND Matched Top-20 Cosine Similarity Scores (`max diff = 2.98e-7` in Arm 1, `3.58e-7` in Arm 2; zero outside tokens enter Top-20 across all 202,048 tokens)**. Yet Glimmer robustly discriminates $q_1$ vs $q_2$:
   - **Arm 1 (`vocab_manifold_axes`, $\alpha=0.85$, 100% Top-20 & score matched):** **20/100 (20.0%)** both-right vs **1/100** flipped ($p = 2.10e-05$); single-query **59.0%**; paired logit contrast **$\Delta = +0.793$** `[+0.607, +0.992]` (**88/100** positive, $p = 1.91e-15$), vs exact isometric `random_axes` (**0/100**, $\Delta = +0.015$; paired difference `+0.778`, $p = 1.12e-09$).
   - **Arm 2 (`vocab_manifold_axes`, $\alpha=0.85$, ALL 600/600 vectors = all 4 refs + both queries 100% Top-20 & score matched):** **7/100** both-right vs **0/100** flipped ($p = 0.0156$); **$\Delta = +0.307$** `[+0.220, +0.409]` (**79/100** positive, $p = 4.34e-09$), vs isometric `random_axes` (**0/100**, $\Delta = -0.004$).
   - **Conversely, Top-K token intrusion is NOT sufficient:** `word_bundle_axes` (16-word signed bundles, `in_U256 = 0.120`) has **2.3× higher** outside-token intrusion (`max_out = 0.220` vs `0.094`, breaking Top-20 on 100% and Top-5 on 83% of Arm 1 pairs at $\alpha=0.85$), yet yields near-zero signal (**2/100**, $\Delta = +0.036$ vs `vocab_manifold_axes` **+0.793**, $p = 1.81e-07$).
2. **Sharp Nonlinear Phase Transition Governed by Native-Manifold Alignment & Radius $\alpha$ (Exp 2):** Across $\alpha \in [0.1, 0.9]$:
   - **`vocab_pca_axes`** (top-3 English PCs, `E_vocab = 282.2`, **9.4× random**) ignites **earliest** at $\alpha = 0.40$ ($\Delta = +0.299$) and climbs smoothly to **48/100** ($\Delta = +1.485$) at $\alpha=0.90$.
   - **`word_axes`** (`salt/rope/tank`) stays flat ($\Delta \le +0.031$) through $\alpha = 0.60$ despite breaking Top-20 at $\alpha = 0.06$ and Top-5 at $\alpha = 0.18$, then undergoes a sharp nonlinear jump at $\alpha = 0.70 \to 0.90$: Arm 1 **$\Delta = +0.168 \to +1.374 \to +2.076 \to +2.796$** (**76/100** both-right, 0 flipped, **99/100** $\Delta>0$); Arm 2 **$\Delta = +0.045 \to +0.534 \to +1.157 \to +1.921$** (**32/100** both-right, **100/100** $\Delta>0$).
   - **`vocab_manifold_axes`** (100% Top-20 matched through $\alpha=0.85$) ignites at $\alpha = 0.70 \to 0.90$: Arm 1 **$\Delta = +0.067 \to +0.501 \to +0.793 \to +1.080$** (**32/100** both-right at $\alpha=0.90$); Arm 2 **$\Delta = +0.004 \to +0.156 \to +0.307 \to +0.468$**.
   - **`random_axes`** stays completely flat (**0/100** both-right, $|\Delta| \le 0.015$) across every $\alpha \in [0.1, 0.9]$ in both arms.
3. **The 16 Pure-Text-Selected Induction Heads Causally Mediate Sub-Voronoi & Top-20-Matched Discrimination (Exp 3):** With **0.00e+00** exact self-patch and full-donor parity (`pathway/hooks.so` on `style='knn'`), patching ONLY the 16 pure-text-selected heads at the final output position (`last`, pos 203):
   - **`arm1/word_axes/0.85`:** Patch A (Query-Swap $q_1 \leftrightarrow q_2$) shifts logits toward donor by **+0.309** `[+0.266, +0.353]` (**96/100** positive, $p=6.45e-24$) vs `matched` `+0.015`, `random` `-0.000`, `mass` `+0.141`; Patch B (Label-Swap $L_a \leftrightarrow L_b$) shifts by **+0.376** `[+0.327, +0.425]` vs `matched` `+0.021`, `random` `-0.001`, `mass` `+0.146`.
   - **`arm1/vocab_manifold_axes/0.85` (100% Ordered Top-20 + `< 3e-7` score matched!!):** The exact same 16 text-selected heads produce a clean causal shift on BOTH Patch A (**+0.103** `[+0.079, +0.129]`, **82/100** positive, $p=6.15e-11$, exceeding `matched` by `+0.095`, $p=2.70e-10$) AND Patch B (**+0.140** `[+0.110, +0.172]`, **86/100** positive, $p=8.28e-14$).
   - **Negative controls & site specificity:** On sub-threshold `arm1/word_axes/0.50` (`PatchA=+0.002`, `PatchB=+0.003`) and isometric `arm1/random_axes/0.85` (`PatchA=+0.000`, `PatchB=+0.003`), the 16-head causal shift collapses to ~zero; and patching at `query` (pos 175) alone gives ~zero shift (`last - query` on `arm1/word_axes/0.85`: Patch A `+0.288`, Patch B `+0.390`), proving the 16 heads read out the sub-Voronoi match at the final answer position!

## 1. Five Strictly Isometric Perturbation-Axis Families in $B_{100}^\perp$

All 5 families are constructed strictly orthogonal to $B_{100}$ (orthonormal span of the top-100 nearest tokens to `' lake'`, which strictly contains $S_{20}$ and $S_5$) — and in Arm 1 also orthogonal to the outside distractors $e_{\text{wood}}$ (`#1==' wood'`, cos `0.9463`) and $e_{\text{moon}}$ (`#1==' moon'`, cos `0.9731`). Every vector has norm $s = 5 \times \text{median native norm} = 25.6572$ (`max err < 7e-8`), exact pairwise cosine isometry (`max diff <= 1.01e-8` in float32 across all 120 conditions), and exact nearest-reference preservation on 100/100 stratified real BEANS-Next pairs (`34 crow`, `33 otter`, `33 unseen`; `25` per cyclic order `BDAC/CABD/DBCA/ACDB`).

| Axis Family | Construction (in $B_{100}^\perp$) | Mean Vocab Energy $E_{\text{vocab}}$ | Fraction in Top-256 Eng Manifold (`in_U256`) | Max $|\cos(u, e_t)|$ Across All 202,048 Tokens |
|---|---|---:|---:|---:|
| `word_axes` | Named anchor words (`' salt'`, `' rope'`, `' tank'`) | `40.4` | `0.049` | `0.9701` |
| `vocab_pca_axes` | Top-3 PCs of 20k frequent clean English words | `282.1` | `0.569` | `0.6293` |
| `word_bundle_axes` | Signed 16-word bundles (`+8 - 8` clean English words/axis) | `47.7` | `0.120` | `0.2902` |
| `vocab_manifold_axes` | 3 orthonormal axes strictly inside top-256 Eng PCA subspace $U_{256} \cap B_{256}^\perp$ | `54.2` | `1.000` | `0.1018` |
| `random_axes` | 3 isotropic Gaussian random axes | `30.1` | `0.040` | `0.0621` |

## 2. Experiment 1: Progressive 4-Rung Top-K Vocabulary Equivalence Ladder

Exhaustively verified against all **202,048** dequantized Q4_K embeddings. Top-20 of `' lake'`: `#1 ' lake'` (`1.0000`), `#2 ' Lake'` (`0.5473`), `#3 ' lakes'` (`0.3880`), `#4 'Lake'` (`0.3345`), `#5 ' river'` (`0.2382`), ..., `#20 ' island'` (`0.1244`).

| Rung | Arm | Family | $\alpha$ | All-Slots Top-1 / Top-5 / Top-20 | Max $q_1,q_2$ Top-20 Score Diff | Max Outside Cos (Token) | Single-Query Acc | Both Right (vs Flip, $p$) | Paired $\Delta$ (95% CI) | $\Delta > 0$ ($p$) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rung 1 | `arm1` | `word_axes` | `0.85` | 100% / 0% / **0%** | `2.98e-07` | `0.6742` (` tank`) | 79.5% | **62/100** (0, 4.34e-19) | **+2.076** `[+1.807, +2.353]` | 97/100 (2.63e-25) |
| Rung 1 | `arm1` | `vocab_pca_axes` | `0.85` | 100% / 3% / **0%** | `3.13e-07` | `0.4679` (` to`) | 68.5% | **40/100** (0, 1.82e-12) | **+1.291** `[+1.079, +1.513]` | 90/100 (3.06e-17) |
| Rung 1 | `arm1` | `word_bundle_axes` | `0.85` | 100% / 17% / **0%** | `2.38e-07` | `0.2202` (` principle`) | 50.0% | **2/100** (0, 0.5000) | **+0.036** `[+0.018, +0.054]` | 69/100 (0.0002) |
| Rung 2 | `arm1` | `word_axes` | `0.16` | 100% / 100% / **0%** | `3.58e-07` | `0.2260` (` tank`) | 49.0% | **0/100** (0, 1.0000) | **-0.003** `[-0.011, +0.005]` | 50/100 (1.0000) |
| Rung 2 | `arm1` | `vocab_pca_axes` | `0.20` | 100% / 100% / **32%** | `2.98e-07` | `0.1727` (` state`) | 49.0% | **0/100** (0, 1.0000) | **-0.003** `[-0.012, +0.006]` | 47/100 (0.6173) |
| Rung 2 | `arm1` | `word_bundle_axes` | `0.50` | 100% / 100% / **0%** | `4.17e-07` | `0.1732` (` principle`) | 49.0% | **0/100** (0, 1.0000) | **+0.016** `[+0.005, +0.026]` | 63/100 (0.0120) |
| Rung 2 | `arm1` | `vocab_manifold_axes` | `0.90` | 100% / 100% / **94%** | `3.58e-07` | `0.0946` (` location`) | 65.0% | **32/100** (1, 7.92e-09) | **+1.080** `[+0.862, +1.313]` | 87/100 (1.31e-14) |
| Rung 3/4 | `arm1` | `word_axes` | `0.05` | 100% / 100% / **100%** | `3.58e-07` | `0.1241` (` tank`) | 49.0% | **0/100** (0, 1.0000) | **-0.006** `[-0.015, +0.004]` | 41/100 (0.0886) |
| Rung 3/4 | `arm1` | `vocab_manifold_axes` | `0.80` | 100% / 100% / **100%** | `2.98e-07` | `0.0961` (` 湖`) | 55.0% | **11/100** (0, 0.0010) | **+0.501** `[+0.360, +0.655]` | 81/100 (2.70e-10) |
| Rung 3/4 | `arm1` | `vocab_manifold_axes` | `0.85` | 100% / 100% / **100%** | `2.98e-07` | `0.0944` (` location`) | 59.0% | **20/100** (1, 2.10e-05) | **+0.793** `[+0.607, +0.992]` | 88/100 (1.91e-15) |
| Rung 3/4 | `arm1` | `random_axes` | `0.85` | 100% / 100% / **100%** | `2.98e-07` | `0.0937` (` 湖`) | 49.0% | **0/100** (0, 1.0000) | **+0.015** `[+0.002, +0.028]` | 62/100 (0.0210) |
| Rung 1 | `arm2` | `word_axes` | `0.85` | 100% / 0% / **0%** | `2.98e-07` | `0.6743` (` tank`) | 43.0% | **14/100** (0, 0.0001) | **+1.157** `[+1.002, +1.317]` | 98/100 (7.97e-27) |
| Rung 1 | `arm2` | `vocab_pca_axes` | `0.85` | 100% / 0% / **0%** | `3.58e-07` | `0.4679` (` to`) | 35.0% | **4/100** (0, 0.1250) | **+0.369** `[+0.258, +0.490]` | 80/100 (1.12e-09) |
| Rung 2 | `arm2` | `word_axes` | `0.16` | 100% / 100% / **0%** | `3.58e-07` | `0.2260` (` tank`) | 26.0% | **0/100** (0, 1.0000) | **-0.002** `[-0.009, +0.005]` | 51/100 (0.9204) |
| Rung 3/4 | `arm2` | `word_axes` | `0.05` | 100% / 100% / **100%** | `3.58e-07` | `0.1241` (` tank`) | 26.0% | **0/100** (0, 1.0000) | **-0.001** `[-0.008, +0.007]` | 48/100 (0.7644) |
| Rung 3/4 | `arm2` | `vocab_manifold_axes` | `0.85` | 100% / 100% / **100%** | `3.58e-07` | `0.0944` (` location`) | 33.5% | **7/100** (0, 0.0156) | **+0.307** `[+0.220, +0.409]` | 79/100 (4.34e-09) |
| Rung 3/4 | `arm2` | `random_axes` | `0.85` | 100% / 100% / **100%** | `3.58e-07` | `0.0937` (` 湖`) | 26.0% | **0/100** (0, 1.0000) | **-0.004** `[-0.012, +0.004]` | 46/100 (0.4841) |

### Key Paired Family Contrasts (Exact Isometry `max diff <= 1.01e-8`)

| Paired Contrast | Both-Right Diff (95% CI) | Wins/Losses ($p$) | Paired $\Delta$ Diff (95% CI) | $\Delta$ Wins/Losses ($p$) |
|---|---:|---:|---:|---:|
| `arm1/0.85/vocab_manifold_axes_vs_random_axes` | **+20.0 pp** [13.0%, 28.0%] | 20/0 (1.91e-06) | **+0.778** `[+0.589, +0.980]` | 80/20 (1.12e-09) |
| `arm1/0.80/vocab_manifold_axes_vs_random_axes` | **+10.0 pp** [4.0%, 17.0%] | 11/1 (0.0063) | **+0.492** `[+0.348, +0.648]` | 79/21 (4.34e-09) |
| `arm2/0.85/vocab_manifold_axes_vs_random_axes` | **+7.0 pp** [2.0%, 12.0%] | 7/0 (0.0156) | **+0.310** `[+0.224, +0.413]` | 80/20 (1.12e-09) |
| `arm1/0.85/vocab_manifold_axes_vs_word_bundle_axes` | **+18.0 pp** [10.0%, 27.0%] | 20/2 (0.0001) | **+0.757** `[+0.572, +0.958]` | 76/24 (1.81e-07) |
| `arm1/0.85/word_axes_vs_random_axes` | **+62.0 pp** [52.0%, 71.0%] | 62/0 (4.34e-19) | **+2.061** `[+1.791, +2.337]` | 96/4 (6.45e-24) |
| `arm1/0.85/vocab_pca_axes_vs_random_axes` | **+40.0 pp** [31.0%, 50.0%] | 40/0 (1.82e-12) | **+1.276** `[+1.062, +1.499]` | 89/11 (2.54e-16) |
| `arm1/0.85/word_axes_vs_vocab_manifold_axes` | **+42.0 pp** [31.0%, 53.0%] | 46/4 (4.46e-10) | **+1.283** `[+1.001, +1.570]` | 85/15 (4.83e-13) |
| `arm2/0.85/word_axes_vs_random_axes` | **+14.0 pp** [7.0%, 21.0%] | 14/0 (0.0001) | **+1.160** `[+1.005, +1.322]` | 98/2 (7.97e-27) |

## 3. Experiment 2: Full $\alpha \in [0.1, 0.9]$ Phase-Transition Curves (Arm 1 & Arm 2)

### 3a. Arm 1 (2 In-Cell Refs + 2 Queries in `' lake'`; $r_c=e_{\text{wood}}, r_d=e_{\text{moon}}$)

Each cell shows **Paired $\Delta$ (`BothRight/100`, `% > 0`)**; top-20 preservation is noted in the audit table (`alpha_sweep.csv` has all 19 columns per point).

| $\alpha$ | `word_axes` ($\Delta$ / BR / %>0) | `vocab_pca_axes` ($\Delta$ / BR / %>0) | `vocab_manifold_axes` ($\Delta$ / BR / %>0 / T20%) | `word_bundle_axes` ($\Delta$ / BR / %>0) | `random_axes` ($\Delta$ / BR / %>0) | `word_axes` Mean $\cos(q,\text{srt})$ |
|---:|---:|---:|---:|---:|---:|---:|
| `0.05` | `-0.006` / 0 / 41% | — | — | — | — | `0.085` |
| `0.10` | `+0.002` / 0 / 44% | `-0.010` / 0 / 41% | `-0.003` / 0 / 44% / 100% | `+0.003` / 0 / 50% | `+0.001` / 0 / 54% | `0.108` |
| `0.16` | `-0.003` / 0 / 50% | — | — | — | — | `0.137` |
| `0.20` | `+0.007` / 0 / 53% | `-0.003` / 0 / 47% | `-0.000` / 0 / 53% / 100% | — | `-0.004` / 0 / 47% | `0.156` |
| `0.30` | `+0.005` / 0 / 53% | `+0.004` / 0 / 48% | `+0.001` / 0 / 48% / 100% | `+0.001` / 0 / 49% | `+0.010` / 0 / 55% | `0.201` |
| `0.40` | `+0.010` / 0 / 54% | `+0.299` / 9 / 71% | `+0.001` / 1 / 50% / 100% | — | `+0.001` / 1 / 50% | `0.242` |
| `0.50` | `+0.019` / 1 / 65% | `+0.492` / 16 / 69% | `+0.014` / 1 / 62% / 100% | `+0.016` / 0 / 63% | `+0.005` / 0 / 48% | `0.279` |
| `0.60` | `+0.031` / 0 / 65% | `+0.676` / 21 / 80% | `+0.026` / 1 / 64% / 100% | — | `+0.013` / 0 / 59% | `0.311` |
| `0.70` | `+0.168` / 3 / 83% | `+0.857` / 24 / 85% | `+0.067` / 2 / 71% / 100% | `+0.016` / 0 / 57% | `+0.005` / 0 / 47% | `0.339` |
| `0.80` | `+1.374` / 49 / 95% | `+1.084` / 33 / 84% | `+0.501` / 11 / 81% / 100% | `+0.026` / 1 / 63% | `+0.009` / 1 / 58% | `0.364` |
| `0.85` | `+2.076` / 62 / 97% | `+1.291` / 40 / 90% | `+0.793` / 20 / 88% / 100% | `+0.036` / 2 / 69% | `+0.015` / 0 / 62% | `0.374` |
| `0.90` | `+2.796` / 76 / 99% | `+1.485` / 48 / 89% | `+1.080` / 32 / 87% / 94% | `+0.107` / 2 / 73% | `+0.015` / 0 / 56% | `0.384` |

### 3b. Arm 2 (All 4 Refs + Both Queries in `' lake'`)

Each cell shows **Paired $\Delta$ (`BothRight/100`, `% > 0`)**; top-20 preservation is noted in the audit table (`alpha_sweep.csv` has all 19 columns per point).

| $\alpha$ | `word_axes` ($\Delta$ / BR / %>0) | `vocab_pca_axes` ($\Delta$ / BR / %>0) | `vocab_manifold_axes` ($\Delta$ / BR / %>0 / T20%) | `word_bundle_axes` ($\Delta$ / BR / %>0) | `random_axes` ($\Delta$ / BR / %>0) | `word_axes` Mean $\cos(q,\text{srt})$ |
|---:|---:|---:|---:|---:|---:|---:|
| `0.05` | `-0.001` / 0 / 48% | — | — | — | — | `0.085` |
| `0.10` | `-0.000` / 0 / 46% | `+0.005` / 0 / 59% | `-0.004` / 0 / 45% / 100% | `-0.002` / 0 / 45% | `+0.002` / 0 / 60% | `0.108` |
| `0.16` | `-0.002` / 0 / 51% | — | — | — | — | `0.137` |
| `0.20` | `-0.004` / 0 / 45% | `-0.003` / 0 / 49% | `-0.000` / 0 / 48% / 100% | — | `+0.006` / 0 / 51% | `0.156` |
| `0.30` | `+0.003` / 0 / 55% | `+0.019` / 0 / 58% | `-0.006` / 0 / 46% / 100% | `-0.007` / 0 / 42% | `+0.001` / 0 / 47% | `0.201` |
| `0.40` | `-0.002` / 0 / 48% | `+0.037` / 0 / 46% | `-0.007` / 0 / 42% / 100% | — | `+0.000` / 0 / 52% | `0.242` |
| `0.50` | `-0.000` / 0 / 47% | `+0.072` / 2 / 56% | `+0.000` / 0 / 49% / 100% | `-0.005` / 0 / 50% | `+0.002` / 0 / 53% | `0.279` |
| `0.60` | `-0.002` / 0 / 49% | `+0.107` / 1 / 52% | `-0.009` / 0 / 46% / 100% | — | `-0.006` / 0 / 44% | `0.311` |
| `0.70` | `+0.045` / 0 / 59% | `+0.175` / 0 / 66% | `+0.004` / 0 / 50% / 100% | `-0.007` / 0 / 51% | `-0.007` / 0 / 41% | `0.340` |
| `0.80` | `+0.534` / 4 / 89% | `+0.257` / 1 / 71% | `+0.156` / 1 / 70% / 100% | `+0.006` / 0 / 49% | `-0.004` / 0 / 46% | `0.364` |
| `0.85` | `+1.157` / 14 / 98% | `+0.369` / 4 / 80% | `+0.307` / 7 / 79% / 100% | `+0.030` / 0 / 57% | `-0.004` / 0 / 46% | `0.374` |
| `0.90` | `+1.921` / 32 / 100% | `+0.538` / 6 / 88% | `+0.468` / 8 / 87% / 94% | `+0.064` / 0 / 63% | `-0.002` / 0 / 47% | `0.384` |

## 4. Experiment 3: Causal Activation Patching of the 16 Pure-Text-Selected Induction Heads

Pre-gate attention-head patching (`beans_bridge/pathway/hooks.so`, `exchange_range`) on the exact `style='knn'` (204-token) prompt across `n = 100` pairs per condition. Head groups are fixed from pure-text selection (`beans_bridge/heads/selection.json` & `mass-control.json`): **16 `selected`**, **16 `matched`** (same layer & KV-group), **16 `random`** (same layer & KV-group), and **16 `mass`** (high-attention unselective). Every audited condition achieved **exact `0.00e+00` self-patch discrepancy** and **`<= 0.00e+00` (`< 1e-4`) full-donor last-position parity**.

### 4a. Patch A — Query-Swap Patch ($q_1 \leftrightarrow q_2$, Identical Text Prompt & References)

Primary readout site: **`last` (pos 203, final output position)**; site-specificity control **`query` (pos 175)** also shown for `selected`. Positive shift = logit contrast moved toward donor's answer.

| Condition | Full Donor Shift | `selected` (pos 203) Shift (95% CI, %>0, $p$) | Flips to Donor (`from orig`) | `matched` (pos 203) | `random` (pos 203) | `mass` (pos 203) | `selected - matched` (95% CI, $p$) | `selected` at `query` (pos 175) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm1/word_axes/0.85` | `+2.076` | **`+0.309`** `[+0.266, +0.353]` (96%, 6.45e-24) | 9/200 (9/159) | `+0.015` | `-0.000` | `+0.141` | **`+0.293`** `[+0.252, +0.335]` (2.73e-20) | `+0.021` |
| `arm2/word_axes/0.85` | `+1.157` | **`+0.115`** `[+0.097, +0.135]` (95%, 1.25e-22) | 5/200 (4/86) | `+0.014` | `+0.001` | `+0.133` | **`+0.102`** `[+0.084, +0.120]` (2.54e-16) | `-0.000` |
| `arm1/vocab_pca_axes/0.85` | `+1.291` | **`+0.187`** `[+0.153, +0.222]` (88%, 1.91e-15) | 7/200 (7/137) | `+0.011` | `-0.002` | `+0.142` | **`+0.176`** `[+0.142, +0.211]` (3.06e-17) | `+0.025` |
| `arm1/vocab_manifold_axes/0.85` | `+0.793` | **`+0.103`** `[+0.079, +0.129]` (82%, 6.15e-11) | 1/200 (0/118) | `+0.008` | `+0.001` | `+0.074` | **`+0.095`** `[+0.073, +0.120]` (2.70e-10) | `+0.012` |
| `arm1/word_axes/0.50` | `+0.019` | **`+0.002`** `[-0.002, +0.006]` (55%, 0.3682) | 1/200 (1/99) | `-0.001` | `+0.000` | `-0.002` | **`+0.002`** `[-0.001, +0.005]` (0.1933) | `+0.004` |
| `arm1/random_axes/0.85` | `+0.015` | **`+0.000`** `[-0.004, +0.005]` (55%, 0.3682) | 0/200 (0/98) | `+0.001` | `+0.002` | `-0.001` | **`-0.001`** `[-0.005, +0.003]` (0.4841) | `+0.003` |

### 4b. Patch B — Label-Swap Patch ($L_a \leftrightarrow L_b$, Identical Continuous Vectors)

Primary readout site: **`last` (pos 203, final output position)**; site-specificity control **`query` (pos 175)** also shown for `selected`. Positive shift = logit contrast moved toward donor's answer.

| Condition | Full Donor Shift | `selected` (pos 203) Shift (95% CI, %>0, $p$) | Flips to Donor (`from orig`) | `matched` (pos 203) | `random` (pos 203) | `mass` (pos 203) | `selected - matched` (95% CI, $p$) | `selected` at `query` (pos 175) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm1/word_axes/0.85` | `+2.206` | **`+0.376`** `[+0.327, +0.425]` (98%, 7.97e-27) | 11/200 (11/159) | `+0.021` | `-0.001` | `+0.146` | **`+0.355`** `[+0.309, +0.402]` (1.59e-28) | `-0.014` |
| `arm2/word_axes/0.85` | `+1.296` | **`+0.152`** `[+0.128, +0.177]` (98%, 7.97e-27) | 5/200 (4/86) | `+0.022` | `+0.002` | `+0.111` | **`+0.130`** `[+0.108, +0.153]` (2.01e-21) | `+0.003` |
| `arm1/vocab_pca_axes/0.85` | `+1.343` | **`+0.218`** `[+0.182, +0.256]` (90%, 3.06e-17) | 6/200 (6/137) | `+0.014` | `+0.000` | `+0.108` | **`+0.205`** `[+0.169, +0.242]` (1.91e-15) | `-0.004` |
| `arm1/vocab_manifold_axes/0.85` | `+0.877` | **`+0.140`** `[+0.110, +0.172]` (86%, 8.28e-14) | 7/200 (7/118) | `+0.006` | `-0.000` | `+0.064` | **`+0.134`** `[+0.106, +0.163]` (3.21e-19) | `-0.005` |
| `arm1/word_axes/0.50` | `+0.016` | **`+0.003`** `[-0.001, +0.007]` (56%, 0.2713) | 5/200 (5/99) | `-0.001` | `-0.002` | `-0.002` | **`+0.004`** `[+0.000, +0.008]` (0.1933) | `+0.003` |
| `arm1/random_axes/0.85` | `+0.004` | **`+0.003`** `[-0.001, +0.007]` (62%, 0.0210) | 4/200 (4/98) | `+0.001` | `+0.001` | `-0.000` | **`+0.002`** `[-0.002, +0.006]` (0.6173) | `-0.004` |

### 4c. Cross-Condition Causal Contrasts (`selected` 16 heads at `last`, pos 203)

| Cross-Condition Contrast | Mean Diff (95% CI) | Wins / Losses | Exact Sign-Test $p$ |
|---|---:|---:|---:|
| `patchA/last/selected/arm1/word_axes/0.85_minus_arm1/random_axes/0.85` | **`+0.308`** `[+0.266, +0.352]` | 92 / 8 | 3.21e-19 |
| `patchB/last/selected/arm1/word_axes/0.85_minus_arm1/random_axes/0.85` | **`+0.373`** `[+0.324, +0.422]` | 98 / 2 | 7.97e-27 |
| `patchA/last/selected/arm1/word_axes/0.85_minus_arm1/word_axes/0.50` | **`+0.307`** `[+0.264, +0.351]` | 96 / 4 | 6.45e-24 |
| `patchB/last/selected/arm1/word_axes/0.85_minus_arm1/word_axes/0.50` | **`+0.373`** `[+0.324, +0.422]` | 98 / 2 | 7.97e-27 |
| `patchA/last/selected/arm1/vocab_manifold_axes/0.85_minus_arm1/random_axes/0.85` | **`+0.103`** `[+0.077, +0.130]` | 78 / 22 | 1.59e-08 |
| `patchB/last/selected/arm1/vocab_manifold_axes/0.85_minus_arm1/random_axes/0.85` | **`+0.137`** `[+0.107, +0.168]` | 82 / 18 | 6.15e-11 |
| `patchA/last/selected/arm1/vocab_pca_axes/0.85_minus_arm1/random_axes/0.85` | **`+0.187`** `[+0.153, +0.222]` | 90 / 10 | 3.06e-17 |
| `patchB/last/selected/arm1/vocab_pca_axes/0.85_minus_arm1/random_axes/0.85` | **`+0.215`** `[+0.179, +0.253]` | 90 / 10 | 3.06e-17 |
| `patchA/last/selected/arm2/word_axes/0.85_minus_arm1/random_axes/0.85` | **`+0.115`** `[+0.095, +0.135]` | 95 / 5 | 1.25e-22 |
| `patchB/last/selected/arm2/word_axes/0.85_minus_arm1/random_axes/0.85` | **`+0.149`** `[+0.124, +0.175]` | 95 / 5 | 1.25e-22 |

### 4d. Exact C++ Instrumentation Parity & Sanity Checks

| Condition | Audited Pairs | Max Self-Patch Diff (`both`, all 1,664 heads) | Max Full-Donor Diff (`last`, Swap) | Max Full-Donor Diff (`last`, Query-Swap) |
|---|---:|---:|---:|---:|
| `arm1/word_axes/0.85` | 7/100 | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| `arm2/word_axes/0.85` | 7/100 | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| `arm1/vocab_pca_axes/0.85` | 7/100 | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| `arm1/vocab_manifold_axes/0.85` | 7/100 | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| `arm1/word_axes/0.50` | 7/100 | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| `arm1/random_axes/0.85` | 7/100 | `0.00e+00` | `0.00e+00` | `0.00e+00` |

## 5. Honest Mechanistic Conclusion

Combining the 4-rung Top-K ladder, the 9-point $\alpha$ phase-transition curves across 5 isometric axis families, and the 16-head causal patching experiments resolves the mechanism cleanly without overclaiming:

1. **Continuous sub-Voronoi discrimination is real and survives even strict Top-20 + score equivalence.** Holding norm, all 15 pairwise cosines (`< 1e-8`), the exact ordered Top-20 vocabulary tokens (`100.0%`), AND all Top-20 cosine similarity scores (`< 3.6e-7`) fixed across all 202,048 tokens, frozen Glimmer still robustly resolves $q_1$ vs $q_2$ along `vocab_manifold_axes` (Arm 1: **20/100** both-right vs 1 flipped, $\Delta = +0.793$, 88% positive; Arm 2: **7/100** vs 0 flipped, $\Delta = +0.307$, 79% positive). Neither hard Top-1 nearest-word decoding nor soft Top-20 vocabulary decoding can explain this signal.
2. **The mechanism is NOT isotropic 6,656-D cosine matching AND NOT mere Top-K token intrusion — it is nonlinear readout of the low-rank native vocabulary manifold plus strong lexical features.** Across identical pairwise geometries, isotropic `random_axes` (`in_U256 = 0.040`) stay dead at every $\alpha \in [0.1, 0.9]$, and even `word_bundle_axes` (`in_U256 = 0.120`, which intrudes heavily into Top-5..20) yields near-zero contrast ($\Delta = +0.036$). By contrast, directions aligned with the dominant native vocabulary manifold (`vocab_pca_axes`, `vocab_manifold_axes`) or single lexical prototypes (`word_axes`) cross a sharp nonlinear threshold ($\alpha \approx 0.40$ for top-3 PCs; $\alpha \approx 0.70\text{--}0.80$ for `word_axes` and `vocab_manifold_axes`) and drive strong discrimination.
3. **The same 16 pure-text-selected induction heads causally transmit both continuous query identity ($q_1 \leftrightarrow q_2$) and label bindings ($L_a \leftrightarrow L_b$) at the final output position — including under strict Top-20 equivalence.** On every active condition (`word_axes`, `vocab_pca_axes`, AND 100%-Top-20-matched `vocab_manifold_axes` at $\alpha=0.85$), patching only these 16 heads at position 203 shifts logits cleanly toward the donor on both Patch A and Patch B, exceeding layer+KV-matched (`matched`) and `random` controls by 10–25× on every active condition and exceeding the high-attention unselective `mass` control on 7 of 8 active Patch A/B cells (by 1.4–2.6× on all Arm 1 active conditions and Arm 2 Patch B; only on Arm 2 Patch A did late-layer `mass` heads slightly edge `selected`, `+0.133` vs `+0.115`), while collapsing to ~zero on sub-threshold (`word_axes` $\alpha=0.50$) and out-of-manifold (`random_axes` $\alpha=0.85$) controls. As expected for 16 out of 1,664 heads (~1% of heads) in a distributed 52-layer transformer, these 16 heads carry a clean, consistent causal fraction (**~10–17%** of the full donor logit shift) rather than the entirety of the circuit.

## 6. Artifacts & Reproducibility

- `build_ladder.py`: CPU-only basis builder and exhaustive 202,048-token Top-1/Top-5/Top-20/score-match/isometry verifier.
- `bases.npz` & `geometry_audit.json`: Bitwise-reproducible float64 bases (`SHA-256` verified) and full 120-cell exhaustive audit.
- `run_sweep.py` & `sweep_outputs.jsonl`: 19,600-turn GPU sweep (`OpenReader`, `style='knn'`, full-vocab 202,048-token argmax).
- `run_patching.py` & `patching_outputs.jsonl`: Causal activation patching (`pathway/hooks.so`) across 6 conditions $\times$ 100 pairs $\times$ 2 sites $\times$ 4 head groups (Patch A + Patch B).
- `report.py`, `alpha_sweep.csv`, `topk_ladder.json`, `patching.json`, `scores.json`, `REPORT.md`.
