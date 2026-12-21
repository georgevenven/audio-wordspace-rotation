# Same Nearest Word, Different Nearest Reference

Counterfactual test of whether frozen **Muse-Glimmer-1.5-30B (Q4_K)** exploits **continuous sub-Voronoi geometry** inside a single English token's Voronoi cell, rather than discretizing continuous inputs to their nearest vocabulary word.

## Executive Summary

- **Motivation from the original 600 BEANS-Next episodes (`question/REPORT.md`):** Exhaustive audit against all 202,048 dequantized Q4_K embeddings reveals that in 600/600 original episodes, the 4 references map 1-to-1 to the 4 anchor words (`' lake'`, `' salt'`, `' rope'`, `' tank'`), and in **589/600** (`rigid`, 98.2%) and **590/600** (`translated`, 98.3%) episodes the query's #1 nearest word already matches the nearest reference's word. On the rare 11 `rigid` episodes where the query's #1 nearest word belonged to a *wrong* reference, Glimmer followed the acoustic nearest neighbor only **1/11 (9.1%)** (`translated`: **5/10, 50.0%**). This makes an explicit **same-nearest-word counterfactual** essential to test whether Glimmer can discriminate *inside* one word's Voronoi cell.
- **Arm 1 (Two references + both queries strictly inside `' lake'`'s Voronoi cell, $\alpha=0.85$, $n=200$ pairs = 400 turns):**
  - `word_axes`: **147/200 (73.5%, 95% CI [67.5%, 79.5%])** pairwise discrimination (both $q_1 \to L_a$ and $q_2 \to L_b$ with unconstrained EOS stop) vs **0.0%** deterministic discretizer ceiling; single-query accuracy **346/400 (86.5%)**; bias-free paired logit contrast $\Delta = +2.623$ (95% CI `[+2.453, +2.800]`, $\Delta>0$ on **196/200 = 98.0%**, $p=8.22e-53$).
  - `random_axes` (exact isometric control, max cosine discrepancy `2.46e-09`): **0/200 (0.0%)** both-right; single-query **194/400 (48.5%)**; $\Delta = +0.020$ ($\Delta>0$ on **123/200 = 61.5%**, $p=0.0014$).
  - `snapped` (queries replaced by $s\cdot w_{\text{lake}}$): **0/200 (0.0%)** both-right, $\Delta = +0.0000$ (deterministic 0% ceiling verified; still picked inside `{L_a, L_b}` on 99.5% of queries).
- **Arm 2 (ALL 4 references + BOTH queries strictly inside `' lake'`'s Voronoi cell, $n=200$ pairs):**
  - Moderate radius ($\alpha=0.50$, min Voronoi margin `+0.3799`): `word_axes` **1/200 (0.5%)** both-right, single-query **26.8%**, $\Delta=+0.003$ ($\Delta>0$: **101/200**, $p=0.9437$); vs `random_axes` **0/200 (0.0%)** both-right, single-query **27.3%**, $\Delta=-0.007$ ($\Delta>0$: **80/200**, $p=0.0057$).
  - Near-boundary radius ($\alpha=0.85$, min Voronoi margin `+0.0578`): `word_axes` **26/200 (13.0%)** both-right, single-query **40.2%**, $\Delta=+0.949$ ($\Delta>0$: **190/200**, $p=2.95e-44$); vs `random_axes` **0/200 (0.0%)** both-right, single-query **27.3%**, $\Delta=-0.006$ ($\Delta>0$: **93/200**, $p=0.3580$).
  - `snapped` (all 6 slots = $s\cdot w_{\text{lake}}$): **0/200 (0.0%)** both-right, $\Delta = +0.0000$.
- **Arm 3 (Letter-swap $L_a \leftrightarrow L_b$ with identical continuous vectors, $n=200$ pairs):**
  - Arm 1 swap: **129/200 (64.5%)** both-right, $\Delta=+2.901$; Glimmer tracked the exact same continuous reference across the swap on **315/400 (78.8%)** queries (letter flipped to follow vector on **314/397 = 79.1%** vs stuck on old letter 76/397).
  - Arm 2 ($\alpha=0.85$) swap: **34/200 (17.0%)** both-right, $\Delta=+1.018$; tracked the exact same continuous reference on **221/400 (55.2%)** queries (letter flipped to follow vector on **124/244 = 50.8%** vs stuck on old letter 71/244).

## 1. Exhaustive 202,048-Token Voronoi & Isometry Audit

Every injected vector (norm $s = 5 \times \text{median native norm} = 25.6572$) was exhaustively compared in full 6,656-D against all **202,048** dequantized Q4_K rows of Glimmer's `token_embd.weight`. In every condition, **100.0%** of in-cell vectors had `' lake'` (token ID `36454`) as their #1 nearest token by **both** cosine similarity and unit-normalized Euclidean distance.

| Condition | Audited Vectors | `#1 == ' lake'` | Min Cos Margin (vs #2 Token) | Median Cos Margin | Min Unit-Euc Margin | Max Norm Err | Max Cos Diff vs Matched Control (f64 / f32) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arm1_word` | 800 | **800/800 (100.0%)** | `+0.0595` (` tank`) | `+0.1478` | `+0.0814` | `5.41e-08` | `1.28e-15` / `2.46e-09` |
| `arm1_random` | 800 | **800/800 (100.0%)** | `+0.3428` (` Lake`) | `+0.3449` | `+0.3878` | `4.71e-08` | `1.28e-15` / `2.46e-09` |
| `arm1_snapped` | 800 | **800/800 (100.0%)** | `+0.0725` (` tank`) | `+0.4128` | `+0.0981` | `5.41e-08` | — |
| `arm2_a050_word` | 1200 | **1200/1200 (100.0%)** | `+0.3799` (` tank`) | `+0.4035` | `+0.5259` | `4.68e-08` | `9.99e-16` / `2.03e-09` |
| `arm2_a050_random` | 1200 | **1200/1200 (100.0%)** | `+0.3957` (` Lake`) | `+0.4038` | `+0.5418` | `4.36e-08` | `9.99e-16` / `2.03e-09` |
| `arm2_a085_word` | 1200 | **1200/1200 (100.0%)** | `+0.0578` (` tank`) | `+0.1339` | `+0.0792` | `6.71e-08` | `1.33e-15` / `2.59e-09` |
| `arm2_a085_random` | 1200 | **1200/1200 (100.0%)** | `+0.3316` (` Lake`) | `+0.3433` | `+0.3774` | `5.34e-08` | `1.33e-15` / `2.59e-09` |
| `arm2_snapped` | 1200 | **1200/1200 (100.0%)** | `+0.4527` (` Lake`) | `+0.4527` | `+0.9516` | `5.44e-09` | — |

- **Real BEANS-Next 5-encoder pairs (`n = 200`):** 67 `crow`, 67 `otter`, 66 `unseen`; 6 distinct recordings per pair; balanced across all 4 cyclic letter orders (`BDAC`, `CABD`, `DBCA`, `ACDB`: 50 each) and all 12 ordered target pairs `(a, b)` (14–19 each); matched 3D acoustic cosine gaps (median $q_1 = 0.7758$, $q_2 = 0.7727$).
- **Exact nearest-reference preservation:** In 200/200 pairs across every non-snapped condition, $\arg\max_j \cos(q_1, r_j) = a \neq b = \arg\max_j \cos(q_2, r_j)$.
- **Arm 1 outside distractors:** `e_wood` $\to$ `' wood'` (cos `0.9967`, margin `+0.5803`), `e_moon` $\to$ `' moon'` (cos `0.9966`, margin `+0.5250`), both strictly orthogonal ($\cos = 0$) to `span(w_lake, Q)` in both `word_axes` and `random_axes`.

## 2. Main Results Across All Three Arms

All runs use unconstrained full-vocabulary (202,048-token) decoding with the exact `question/` (`style='knn'`) prompt and mandatory EOS stop (`end=True`). Deterministic nearest-word discretization ceiling for **Both Right** is **strictly 0.0% (0/200)** and $\Delta = 0.000$.

| Condition | Valid / EOS Stop | Single-Query Acc (95% CI) | Pairwise Both Right (95% CI) | Both Flipped | $p$ (Right vs Flip) | Paired Logit $\Delta$ (95% CI) | $\Delta > 0$ ($p$ vs 50%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arm1_word` | 100.0% / 100.0% | **346/400 (86.5%)** [83.2%, 89.5%] | **147/200 (73.5%)** [67.5%, 79.5%] | 0/200 (0.0%) | 1.12e-44 | **+2.623** `[+2.453, +2.800]` | 196/200 (98.0%, 8.22e-53) |
| `arm1_random` | 100.0% / 100.0% | **194/400 (48.5%)** [47.2%, 49.5%] | **0/200 (0.0%)** [0.0%, 0.0%] | 1/200 (0.5%) | 1.0000 | **+0.020** `[+0.011, +0.028]` | 123/200 (61.5%, 0.0014) |
| `arm1_snapped` | 100.0% / 100.0% | **199/400 (49.8%)** [49.2%, 50.0%] | **0/200 (0.0%)** [0.0%, 0.0%] | 0/200 (0.0%) | 1.0000 | **+0.000** `[+0.000, +0.000]` | 0/200 (0.0%, 1.0000) |
| `arm2_a050_word` | 100.0% / 100.0% | **107/400 (26.8%)** [23.2%, 30.2%] | **1/200 (0.5%)** [0.0%, 1.5%] | 1/200 (0.5%) | 1.0000 | **+0.003** `[-0.006, +0.012]` | 101/200 (50.5%, 0.9437) |
| `arm2_a050_random` | 100.0% / 100.0% | **109/400 (27.3%)** [23.8%, 30.8%] | **0/200 (0.0%)** [0.0%, 0.0%] | 0/200 (0.0%) | 1.0000 | **-0.007** `[-0.013, -0.000]` | 80/200 (40.0%, 0.0057) |
| `arm2_a085_word` | 100.0% / 100.0% | **161/400 (40.2%)** [35.8%, 44.8%] | **26/200 (13.0%)** [8.5%, 18.0%] | 0/200 (0.0%) | 2.98e-08 | **+0.949** `[+0.842, +1.066]` | 190/200 (95.0%, 2.95e-44) |
| `arm2_a085_random` | 100.0% / 100.0% | **109/400 (27.3%)** [23.8%, 30.8%] | **0/200 (0.0%)** [0.0%, 0.0%] | 0/200 (0.0%) | 1.0000 | **-0.006** `[-0.013, +0.001]` | 93/200 (46.5%, 0.3580) |
| `arm2_snapped` | 100.0% / 100.0% | **109/400 (27.3%)** [23.8%, 30.8%] | **0/200 (0.0%)** [0.0%, 0.0%] | 0/200 (0.0%) | 1.0000 | **+0.000** `[+0.000, +0.000]` | 0/200 (0.0%, 1.0000) |
| `arm3_arm1_swap` | 100.0% / 100.0% | **327/400 (81.8%)** [78.2%, 85.2%] | **129/200 (64.5%)** [58.0%, 71.0%] | 0/200 (0.0%) | 2.94e-39 | **+2.901** `[+2.678, +3.132]` | 197/200 (98.5%, 1.66e-54) |
| `arm3_arm2_swap` | 100.0% / 100.0% | **175/400 (43.8%)** [39.2%, 48.5%] | **34/200 (17.0%)** [12.0%, 22.5%] | 0/200 (0.0%) | 1.16e-10 | **+1.018** `[+0.893, +1.151]` | 195/200 (97.5%, 3.24e-51) |

Additional diagnostics:

| Condition | In-`{L_a, L_b}` Rate | Same-Output Pairs | Forced Single-Query Acc | Forced Both Right | Mean A/B/C/D Mass | Exact $p$ Both-Right vs 25% | Exact $p$ Both-Right vs 6.25% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arm1_word` | 99.2% | 51/200 (25.5%) | 86.5% | 147/200 (73.5%) | 0.9926 | 9.10e-47 | 3.53e-130 |
| `arm1_random` | 97.5% | 197/200 (98.5%) | 48.5% | 0/200 (0.0%) | 0.9892 | 1.0000 | 1.0000 |
| `arm1_snapped` | 99.5% | 200/200 (100.0%) | 49.8% | 0/200 (0.0%) | 0.9919 | 1.0000 | 1.0000 |
| `arm2_a050_word` | 53.8% | 195/200 (97.5%) | 26.8% | 1/200 (0.5%) | 0.9652 | 1.0000 | 1.0000 |
| `arm2_a050_random` | 54.5% | 200/200 (100.0%) | 27.3% | 0/200 (0.0%) | 0.9643 | 1.0000 | 1.0000 |
| `arm2_a085_word` | 61.0% | 145/200 (72.5%) | 40.2% | 26/200 (13.0%) | 0.9823 | 1.0000 | 0.0003 |
| `arm2_a085_random` | 54.5% | 200/200 (100.0%) | 27.3% | 0/200 (0.0%) | 0.9637 | 1.0000 | 1.0000 |
| `arm2_snapped` | 54.5% | 200/200 (100.0%) | 27.3% | 0/200 (0.0%) | 0.9654 | 1.0000 | 1.0000 |
| `arm3_arm1_swap` | 97.8% | 66/200 (33.0%) | 81.8% | 129/200 (64.5%) | 0.9930 | 6.62e-32 | 9.23e-103 |
| `arm3_arm2_swap` | 62.7% | 124/200 (62.0%) | 43.8% | 34/200 (17.0%) | 0.9828 | 0.9974 | 1.10e-07 |

## 3. Paired Comparisons: Word-Axes vs. Random-Axes Inside `' lake'`'s Voronoi Cell

Because `word_axes` and `random_axes` share **identical** norms, **identical** cosines to `' lake'`, **identical** #1 nearest token `' lake'`, and **identical** pairwise cosines among all 6 vectors (`max diff < 2.6e-9` in float32), any gap between them isolates whether sub-Voronoi discrimination depends on aligning the perturbation directions to other native word directions (`' salt'`, `' rope'`, `' tank'`).

| Paired Contrast | Single-Query Acc Diff (95% CI) | Both-Right Diff (95% CI) | Wins / Losses (McNemar $p$) | Paired $\Delta$ Diff (95% CI) | $\Delta$ Wins / Losses ($p$) |
|---|---:|---:|---:|---:|---:|
| `arm1_word_vs_random` | **+38.0 pp** `[+34.8, +41.2]` | **+73.5 pp** `[+67.5, +79.5]` | 147 / 0 (1.12e-44) | **+2.603** `[+2.434, +2.781]` | 196 / 4 (8.22e-53) |
| `arm2_a050_word_vs_random` | **-0.5 pp** `[-1.8, +0.8]` | **+0.5 pp** `[+0.0, +1.5]` | 1 / 0 (1.0000) | **+0.009** `[-0.002, +0.020]` | 115 / 85 (0.0400) |
| `arm2_a085_word_vs_random` | **+13.0 pp** `[+9.0, +17.0]` | **+13.0 pp** `[+8.5, +18.0]` | 26 / 0 (2.98e-08) | **+0.955** `[+0.848, +1.072]` | 192 / 8 (7.15e-47) |
| `arm2_a085_vs_a050_word` | **+13.5 pp** `[+9.2, +17.8]` | **+12.5 pp** `[+8.0, +17.5]` | 25 / 0 (5.96e-08) | **+0.946** `[+0.838, +1.064]` | 190 / 10 (2.95e-44) |
| `arm2_a085_vs_a050_random` | **+0.0 pp** `[+0.0, +0.0]` | **+0.0 pp** `[+0.0, +0.0]` | 0 / 0 (1.0000) | **+0.000** `[-0.008, +0.009]` | 99 / 101 (0.9437) |

## 4. Arm 3: Letter-Swap Control & Original 600 BEANS-Next Audit

### 4a. Letter-Swap Control ($L_a \leftrightarrow L_b$, Bitwise-Identical Continuous Vectors)

| Swap Test | Orig Both Right | Swap Both Right | Both Right in Both Orders | Same Ref Index Tracked (95% CI) | Letter Flipped to Follow Vector (of `{a,b}` orig) | Stuck on Old Letter |
|---|---:|---:|---:|---:|---:|---:|
| `arm1_letter_swap` | 147/200 | 129/200 | 104/200 | **315/400 (78.8%)** [74.8%, 82.8%] | **314/397 (79.1%)** | 76/397 (19.1%) |
| `arm2_a085_letter_swap` | 26/200 | 34/200 | 12/200 | **221/400 (55.2%)** [49.5%, 60.8%] | **124/244 (50.8%)** | 71/244 (29.1%) |

### 4b. Natural Voronoi Cell Audit of the Original 600 BEANS-Next Episodes (`question/REPORT.md`)

| Original Mode | Distinct 4-Ref Cells | Query #1 == Nearest Ref #1 (Unique) | Glimmer Agrees w/ NN on Unique | Query #1 == Wrong Ref's #1 | Glimmer Still Agrees w/ NN on Wrong-Cell | Query #1 in Tied/Other Cell |
|---|---:|---:|---:|---:|---:|---:|
| `rigid` | 600/600 | 589/600 (98.2%) | 539/589 (91.5%) | 11/600 (1.8%) | 1/11 (9.1%) | 0/600 |
| `translated` | 600/600 | 590/600 (98.3%) | 554/590 (93.9%) | 10/600 (1.7%) | 5/10 (50.0%) | 0/600 |

## 5. Per-Domain Breakdown (`crow` / `otter` / `unseen`)

| Condition | Crow (`n=67`) Both-Right / $\Delta$ | Otter (`n=67`) Both-Right / $\Delta$ | Unseen (`n=66`) Both-Right / $\Delta$ |
|---|---:|---:|---:|
| `arm1_word` | 50/67 (74.6%) / `+2.582` | 47/67 (70.1%) / `+2.394` | 50/66 (75.8%) / `+2.897` |
| `arm1_random` | 0/67 (0.0%) / `+0.009` | 0/67 (0.0%) / `+0.028` | 0/66 (0.0%) / `+0.023` |
| `arm1_snapped` | 0/67 (0.0%) / `+0.000` | 0/67 (0.0%) / `+0.000` | 0/66 (0.0%) / `+0.000` |
| `arm2_a050_word` | 0/67 (0.0%) / `-0.008` | 1/67 (1.5%) / `+0.008` | 0/66 (0.0%) / `+0.009` |
| `arm2_a050_random` | 0/67 (0.0%) / `-0.009` | 0/67 (0.0%) / `-0.004` | 0/66 (0.0%) / `-0.006` |
| `arm2_a085_word` | 5/67 (7.5%) / `+0.835` | 9/67 (13.4%) / `+0.909` | 12/66 (18.2%) / `+1.105` |
| `arm2_a085_random` | 0/67 (0.0%) / `-0.009` | 0/67 (0.0%) / `-0.006` | 0/66 (0.0%) / `-0.003` |
| `arm2_snapped` | 0/67 (0.0%) / `+0.000` | 0/67 (0.0%) / `+0.000` | 0/66 (0.0%) / `+0.000` |
| `arm3_arm1_swap` | 41/67 (61.2%) / `+2.940` | 45/67 (67.2%) / `+2.826` | 43/66 (65.2%) / `+2.937` |
| `arm3_arm2_swap` | 11/67 (16.4%) / `+0.971` | 11/67 (16.4%) / `+0.974` | 12/66 (18.2%) / `+1.110` |

## 6. Mechanistic Interpretation

Taken together, the three arms establish two sharp, complementary conclusions:

1. **Frozen Glimmer exploits continuous sub-Voronoi geometry beyond nearest-word identity.** A system that discretizes continuous embeddings to their nearest vocabulary word receives literally identical inputs for $q_1$ and $q_2$ (verified here on `arm1_snapped` and `arm2_snapped`: **0/200** both-right, $\Delta = 0.000$). Yet when 100.0% of in-cell references and queries lie strictly inside `' lake'`'s Voronoi cell across all 202,048 tokens (`min cos margin >= +0.0578`), Glimmer achieves **73.5% (147/200)** pairwise both-right in Arm 1 ($\Delta = +2.623$, 98.0% positive, $p = 8.22 \times 10^{-53}$) and **95.0% (190/200)** positive bias-free logit contrast in Arm 2 ($\Delta = +0.949$, $p = 2.95 \times 10^{-44}$; 26/200 both-right vs 0/200 flipped, $p = 2.98 \times 10^{-8}$), and faithfully flips its output letter when $L_a \leftrightarrow L_b$ are swapped in Arm 3.
2. **Sub-Voronoi discrimination is anisotropic and requires alignment to native vocabulary directions, with a sharp radius threshold.** Holding norms, angle to `' lake'`, #1 nearest token (`' lake'`), and all 15 pairwise cosines identical to `< 2.6e-9`, rotating the perturbation from native word directions (`' salt'`, `' rope'`, `' tank'`) to random orthogonal directions collapses pairwise discrimination from **73.5% $\to$ 0.0%** in Arm 1 (147 wins, 0 losses, $p = 1.12 \times 10^{-44}$; $\Delta: +2.623 \to +0.020$) and from **13.0% $\to$ 0.0%** in Arm 2 ($\Delta: +0.949 \to -0.006$, 192 wins, 8 losses, $p = 7.15 \times 10^{-47}$). Moreover, deep inside `' lake'`'s cell ($\alpha = 0.50$, min margin `+0.380`), even `word_axes` drops to $\Delta = +0.003$ ($p = 0.94$). Thus Glimmer does not behave as an isotropic sub-Voronoi cosine comparator; it reads **continuous multi-word superpositions** along native token directions once secondary word components cross a nonlinear activation threshold.

## 7. Artifacts & Reproducibility

- `build_and_audit.py`: CPU-only stimulus builder and exhaustive 202,048-token Voronoi/isometry verifier.
- `geometry_audit.json`: Full pre-GPU audit record (`stimuli.npz` SHA-256 verified before GPU inference).
- `run_glimmer.py`: Resumable GPU inference runner (`OpenReader`, `style='knn'`, `end=True`).
- `outputs.jsonl`: Complete 4,000-turn raw model outputs (full-vocab top token, A/B/C/D logits, EOS stop verification, input vector SHA-256).
- `pairs.csv`: Per-pair table across all 10 conditions (2,000 rows).
- `scores.json`: Complete statistical summary, bootstrap CIs, exact binomial/McNemar $p$-values, and original 600-episode audit.
- `original_600_audit.json`: Exhaustive 202,048-token audit of the original 600 `question/` BEANS-Next episodes.
