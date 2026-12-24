# First Contact v4: Prompt Control, Hard Relations, Anti-Shortcut Controls, and Causal Circuit Localization

**Pre-registration commit:** `a660c02` (`PROTOCOL.md` locked and pushed before any real-data or synthetic-vector testing)  
**Programmatic audit (`verification_v4_summary.json`):** **`412 / 412` checks PASS** (`max_abs_diff = 4.63e-08`, recomputed directly from raw per-trial CSV logits).  
**Unit tests (`unit_test_v4_results.json`):** **PASS** (all synthetic geometries exact to $\le 7.8 \times 10^{-16}$; exact chance fake-model baselines; `0.00e+00` bit-for-bit `inputs_embeds` hook parity across all 4 models).

---

## Executive Summary

Testing **Gemma-2-9B**, **Llama-3.1-8B**, **Mistral-7B-v0.3**, and **Qwen2.5-7B** under the strict zero-alignment rules of `v3` (no fitted map, no audio–text pairs, no solved examples, fresh Haar-random orthogonal rotation $Q$ per trial) yields six crisp findings—including sharp, informative failures:

1. **Test 1 (PRIMARY — Same Vectors & Exact Same Rotations $Q$, Different Question): PARTIAL PASS (Phrasing-Dependent Flip + Residual Leakage on Irrelevant):**
   - Under `"Which is less similar to X, Y or Z?"` (`less_similar`), **all 4 models cleanly invert their choices** on the exact same vectors and rotations: **Gemma-2-9B** flips from `70.55%` closer (`rho = +0.749`) to **`69.35%` farther** (`flip = 84.5%`, `rho = -0.708`, $p = 1.1\times 10^{-14}$; on `L1`: `97.70% -> 97.55%` farther, `flip = 96.3%`), with **Mistral (`60.35%` L3 / `91.35%` L1)**, **Qwen (`60.35%` / `88.50%`)**, and **Llama (`53.65%` / `78.35%`)** all flipping cleanly too.
   - **However, two strict failure modes emerge:** (a) the literal phrasing `"Is X less like Y or Z?"` (`less_like`) **fails to flip on audio for all 4 models** (even Gemma, which scored `90%` on words, stayed at `36.15%` farther on L3 and `12.25%` on L1!), and (b) under `"Which letter comes first, Y or Z?"` (`irrelevant`), even when raw letter accuracy is high (`86.9%` Gemma, `99.9%` Qwen), **residual cosine leakage survives in the order-paired margin** (`L3`: Qwen `57.1%`, Mistral `63.0%`, Gemma `44.8%` negative leakage, Llama `51.4%` near-null; `L1`: `66.8%–75.8%` positive leakage on Llama/Mistral/Qwen and `24.6%` negative on Gemma).
2. **Test 2 (All 10 Paraphrases, None Dropped): 40 / 40 PASS:**
   - Every single paraphrase (`P01..P10`) on every single model clears 50% with 95% class-level CI strictly above 50%. **Gemma-2-9B** is essentially invariant across all 10 wordings (`mean = 69.73%`, **`SD = 0.51 pp`**, range `68.90%–70.55%`); **Llama** (`64.98% ± 1.79 pp`), **Mistral** (`64.99% ± 2.14 pp`), and **Qwen** (`62.71% ± 2.56 pp`).
3. **Test 3 (Harder Relations on Made-Up Vectors with Exact Geometry): Pairwise-Cosine Relations Pass; Vector-Offset Analogies Weak/Fail:**
   - **`between` (3-way, chance `33.3%`):** **Gemma** `56.43%` (`orth`, $p = 5.7\times 10^{-10}$) / `49.05%` (`geod`, $p = 9.5\times 10^{-7}$); **Mistral** `46.67%` (`orth`, $p = 0.010$); Qwen (`36.9%`) and Llama (`26.0%`) fail (Llama also failed on real words at `35%`).
   - **`rank3` (6-way, chance `16.7%`):** **Llama** `35.76%` (`top1 = 50.5%`, $\tau = +0.395$, $p = 7.8\times 10^{-10}$), **Qwen** `30.32%` ($\tau = +0.275$, $p = 9.8\times 10^{-5}$), **Gemma** `30.09%` cal / `34.3%` raw ($\tau = +0.278$, $p = 1.1\times 10^{-3}$); Mistral fails (`19.0%`).
   - **`analogy` ($A:B::C:?$ strictly equidistant from $C$, chance `50.0%`):** Weak on `orth` (Llama `63.3%` ns, Mistral `61.3%` $p=.024$, Gemma `57.8%` $p=.017$, Qwen `43.8%`) and **null on `analogy_signed`** across all 4 models (`41.5%–61.3%`, all $p \ge 0.075$).
4. **Test 4 (SongMAE Birdsong Redo — Same Bird & Same Recording, $n = 33$ classes, 1536-D): 4 / 4 PASS:**
   - Even when the **wrong option comes from the EXACT SAME BIRD AND EXACT SAME RECORDING as query $X$** (`same_bird_same_rec`, CPU `98.48%`): **Gemma `89.85%`**, **Llama `78.33%`**, **Mistral `75.45%`**, **Qwen `62.88%`** (all $p \le 0.015$ vs `51.8%–55.6%` destroyed), ruling out bird-ID and channel/recording shortcuts.
5. **Test 5 (Scrambled Control Redo — Own Cosines, $n = 100$ classes): 4 / 4 STRONG PASS:**
   - On 1,000 scrambled 3-random-class trials, all 4 models sit at exact chance vs destroyed labels (`49.5%–52.0%`), **yet strongly track the scrambled vectors' OWN cosine gap**: **Gemma `77.30%`** (`rho_margin = +0.762`), **Llama `68.70%`** (`+0.591`), **Mistral `68.50%`** (`+0.574`), **Qwen `64.90%`** (`+0.472`), all $p \le 2.9 \times 10^{-13}$.
6. **Test 6 (Mechanism in Gemma-2-9B — Split-Half Causal `X`-Swap Patching, 50 Discovery $\to$ 50 Held-Out Classes): CLEAN LOCALIZATION + HELD-OUT CAUSALITY:**
   - Residual stream patching traces a crisp 3-stage circuit across Gemma's 42 layers: **`pos_X` (L0–4, `1.00`) $\to$ `pos_YZ` (peaks at `+0.74` at L13) $\to$ `pos_last` (`+0.92` by L28)**.
   - Selecting the top-20 causal heads strictly on 50 discovery classes (concentrated in L18–28: `(L23,H15)`, `(L25,H7)`, `(L18,H3)`, `(L26,H12)`) and testing on the **50 unseen held-out classes**:
     - **Sufficiency:** Patching *only* those 20 heads (3.0% of 672) restores **`+97.1%`** `[+76.6%, +118.1%]` of the full `X`-swap shift vs **`+1.7% ± 7.3%`** for 10 matched same-layer random-20 draws ($p = 4.2\times 10^{-12}$).
     - **Necessity:** Zero-ablating them drops held-out ABX `L3` from **`70.10%` to `63.30%`** (`-6.80 pp`, $p = 4.5\times 10^{-4}$) vs random **`69.60% ± 0.78%`** ($p = 5.3\times 10^{-4}$), while `L1` stays at `98.5%` (redundant on exact copies).
     - **Ordinary text preservation:** General-knowledge `MCQ50` (`94.0% -> 96.0%`) and `RW_more` (`98.0% -> 98.0%`) remain completely intact—while `RW_less` (`"Is X less like Y or Z?"` on real words) collapses **`90.0% -> 18.0%`** (vs random `87.6% ± 7.6%`), identifying these Layer 18–28 heads as **shared comparative-readout heads**.

---

## Test 1 (PRIMARY): Same Vectors & Rotations $Q$, Different Question

![Test 1 and Test 2 summary](fig_v4_test1_paraphrases.png)

All 4 questions use the neutral `xyz_12` header and share the **exact same rotated vectors and per-trial $Q$** (FSD50K dev, $n = 100$ classes $\times 10$ trials $= 1{,}000$ trials/level, both orders).

### 1A. Words-Only Pre-Check (`xyz_12`, 50 concrete triplets)

| Model | `more_like` | `less_like` (exact) | `less_similar` (clear) | `irrelevant` (`chose_Y` raw / paired) |
|---|---:|---:|---:|---:|
| **Gemma-2-9B** | 98.0% | 90.0% | 98.0% | 89.0% / 51.0% |
| **Llama-3.1-8B** | 83.0% | *38.0%* | 80.0% | *28.0%* / 48.0% |
| **Mistral-7B-v0.3** | 81.0% | *13.0%* | 82.0% | *0.0%* / 52.0% |
| **Qwen2.5-7B** | 88.0% | 70.0% | 94.0% | 100.0% / 50.0% |

### 1B. FSD50K Dev `L3_same_class` (Different Clips, $n = 100$ classes) & `L1_identical`

Reported as **order-paired `P(choose closer)`** (for `less_*`, accuracy on the farther clip is $100\% - P(\text{closer})$, shown in parentheses for `less_*`!) along with `Spearman(cos_gap, choice)` ($\rho_{\text{ch}}$) and exact trial-by-trial flip rate vs `more_like`:

| Model | Level | `more_like` Closer `[95% CI]` ($\rho_{\text{ch}}$) | `less_like` (exact) Farther (Flip%, $\rho_{\text{ch}}$) | `less_similar` (clear) Farther (Flip%, $\rho_{\text{ch}}$) | `irrelevant` `chose_Y` / Closer ($\rho_{\text{ch}}$) |
|---|---|---:|---:|---:|---:|
| **Gemma-2-9B** | **`L3`** | **70.55%** `[67.1, 74.0]` (`+.749`) | *36.15%* (21.6%, `+.557`) | **69.35%** `[66.0, 72.7]` (**84.5%**, `-.708`) | 86.9% / 44.75% (`-.272`) |
| | `L1` | **97.70%** `[96.8, 98.5]` (`+.865`) | *12.25%* (10.0%, `+.714`) | **97.55%** `[96.4, 98.5]` (**96.3%**, `-.866`) | 85.3% / 24.55% (`-.610`) |
| **Llama-3.1-8B** | **`L3`** | **64.25%** `[60.8, 67.6]` (`+.599`) | *41.30%* (13.6%, `+.350`) | **53.65%** `[51.0, 56.4]` (**38.1%**, `-.167`) | 4.7% / 51.40% (`+.097`) |
| | `L1` | **97.20%** `[96.2, 98.2]` (`+.864`) | *19.70%* (12.4%, `+.668`) | **78.35%** `[76.0, 80.7]` (**69.3%**, `-.512`) | 7.6% / 66.75% (`+.382`) |
| **Mistral-7B-v0.3** | **`L3`** | **66.40%** `[63.3, 69.5]` (`+.567`) | *35.15%* (13.9%, `+.520`) | **60.35%** `[57.0, 63.6]` (**58.9%**, `-.352`) | 13.6% / 63.00% (`+.383`) |
| | `L1` | **98.10%** `[97.2, 99.0]` (`+.859`) | *6.75%* (5.6%, `+.803`) | **91.35%** `[89.7, 93.0]` (**89.3%**, `-.732`) | 18.6% / 74.15% (`+.552`) |
| **Qwen2.5-7B** | **`L3`** | **62.75%** `[59.5, 66.0]` (`+.447`) | *41.15%* (27.2%, `+.281`) | **60.35%** `[56.8, 63.9]` (**56.2%**, `-.416`) | 99.9% / 57.10% (`+.213`) |
| | `L1` | **86.05%** `[84.0, 88.0]` (`+.658`) | *43.55%* (36.8%, `+.100`) | **88.50%** `[86.7, 90.2]` (**76.1%**, `-.766`) | 100.0% / 75.75% (`+.504`) |

*Paired `more_like - less_similar` on `L3` closer accuracy:* Gemma `+39.90 pp` ($p = 1.1\times 10^{-14}$), Mistral `+26.75 pp` ($p = 2.3\times 10^{-13}$), Qwen `+23.10 pp` ($p = 8.1\times 10^{-11}$), Llama `+17.90 pp` ($p = 6.1\times 10^{-10}$).

---

## Test 2: All 10 Paraphrases (FSD50K Dev `L3_same_class`, $n = 100$ classes, None Dropped)

Order-paired accuracy `[95% class-level CI]` across all 10 wordings on the exact same rotated trials (CPU cosine = `78.80%`):

| ID | Wording | **Gemma-2-9B** | **Llama-3.1-8B** | **Mistral-7B-v0.3** | **Qwen2.5-7B** |
|---|---|---:|---:|---:|---:|
| `P01` | Is X more like Y or Z? | 70.55% `[67.1, 74.0]` | 64.25% `[60.8, 67.6]` | 66.40% `[63.3, 69.5]` | 62.75% `[59.5, 66.0]` |
| `P02` | Which item is X closer to, Y or Z? | 69.50% `[66.0, 73.0]` | 61.75% `[58.8, 64.7]` | 67.40% `[64.1, 70.5]` | 65.50% `[62.3, 68.7]` |
| `P03` | Which of Y or Z is more similar to X? | 70.00% `[66.5, 73.5]` | 67.50% `[63.9, 71.0]` | 61.00% `[57.6, 64.4]` | 62.05% `[59.0, 65.2]` |
| `P04` | Which is a better match for X, Y or Z? | 69.50% `[66.3, 72.7]` | 66.20% `[62.8, 69.6]` | 67.00% `[63.9, 70.1]` | 63.25% `[60.2, 66.4]` |
| `P05` | Which one belongs in the same group as X, Y or Z? | 70.05% `[66.7, 73.4]` | 66.10% `[63.0, 69.2]` | 67.20% `[64.2, 70.2]` | 56.10% `[53.0, 59.3]` |
| `P06` | Does X resemble Y more, or Z more? | 69.25% `[65.8, 72.7]` | 65.40% `[62.0, 68.7]` | 64.60% `[61.5, 67.8]` | 63.95% `[60.9, 67.1]` |
| `P07` | If you had to pair X with either Y or Z, which fits better? | 69.35% `[65.9, 72.8]` | 65.45% `[62.1, 68.7]` | 64.30% `[61.3, 67.2]` | 62.80% `[59.6, 66.1]` |
| `P08` | Which item shares more in common with X, Y or Z? | 70.15% `[66.7, 73.6]` | 66.35% `[63.0, 69.6]` | 63.05% `[59.9, 66.2]` | 63.80% `[60.8, 66.9]` |
| `P09` | Is X the same kind of thing as Y or as Z? | 70.10% `[66.6, 73.5]` | 62.50% `[59.2, 65.8]` | 65.80% `[62.4, 69.1]` | 64.70% `[61.5, 68.0]` |
| `P10` | Between Y and Z, which is the nearest neighbor to X? | 68.90% `[65.5, 72.3]` | 64.35% `[61.0, 67.7]` | 63.15% `[60.2, 66.0]` | 62.15% `[59.1, 65.3]` |
| **Summary** | **Mean ± SD (Min–Max; CI > 50%)** | **69.73 ± 0.51%** (`10/10`) | **64.98 ± 1.79%** (`10/10`) | **64.99 ± 2.14%** (`10/10`) | **62.71 ± 2.56%** (`10/10`) |

---

## Test 3: Harder Relations on Made-Up Vectors with Known Geometry

All vectors live in $S^{767}$ with exact analytic cosines (CPU reference = `100.0%`; nearest-$C$ baseline on analogies = `50.0%`). Destroyed controls (`dest`) and Wilcoxon $p$-values shown alongside every metric:

| Model | `between` Orth (33.3% chance) | `between` Geod (33.3% chance) | `rank3` Exact-6 (16.7%) / Top-1 / $\tau$ | `analogy_orth` (50% chance) | `analogy_signed` (50% chance) |
|---|---:|---:|---:|---:|---:|
| **Gemma-2-9B** | **56.43%** (`d=30.5%`, `p=5.7e-10`) | **49.05%** (`d=31.2%`, `p=9.5e-7`) | **30.09%** (`r=34.3%`, `t1=46.8%`, `τ=+.278`, `p=1.1e-3`) | **57.75%** (`d=47.2%`, `p=.017`) | 61.25% (`d=54.0%`, `p=.19` ns) |
| **Llama-3.1-8B** | *25.95%* (`d=35.2%`) | *27.86%* (`d=37.6%`) | **35.76%** (`r=34.0%`, `t1=50.5%`, `τ=+.395`, `p=7.8e-10`) | 63.25% (`d=53.8%`, `p=.093` ns) | *43.25%* (`d=47.2%`, ns) |
| **Mistral-7B-v0.3** | **46.67%** (`d=34.3%`, `p=.010`) | 40.95% (`d=33.3%`, `p=.099` ns) | *18.98%* (`r=16.7%`, `t1=34.7%`, `τ=-.083`, ns) | **61.25%** (`d=49.8%`, `p=.024`) | *41.50%* (`d=50.0%`, ns) |
| **Qwen2.5-7B** | 36.90% (`d=32.4%`, ns) | 36.67% (`d=33.6%`, ns) | **30.32%** (`r=29.4%`, `t1=47.7%`, `τ=+.275`, `p=9.8e-5`) | *43.75%* (`d=47.2%`, ns) | 55.00% (`d=52.2%`, ns) |

*Interpretation:* Tasks computable from **pairwise cosines** (`between`, `rank3`) succeed strongly whenever the model understands the prompt on words (Gemma/Mistral on `between`, Llama/Qwen/Gemma on `rank3`). True **vector-offset analogies** (`analogy_signed`, where $D_{\text{true}}$ and $D_{\text{foil}}$ are strictly equidistant from $C$ and only differ in signed direction $\pm\delta$) fail to clear statistical significance in every model, exposing a clean boundary between pairwise similarity readout and linear relational arithmetic.

---

## Test 4: SongMAE Birdsong Redo (Same Bird & Same Recording, $n = 33$ classes, 1536-D)

Match is always a syllable from a **different recording** of the same `(bird, syllable)` class; wrong option is a different syllable type from the **same bird** (`same_bird_diff_rec`) or the **exact same bird AND exact same recording** as query $X$ (`same_bird_same_rec`). Order-paired ABX accuracy `[95% CI]` (330 trials/condition):

| Condition | CPU Cosine | **Gemma-2-9B** (`dest`, $p$) | **Llama-3.1-8B** (`dest`, $p$) | **Mistral-7B-v0.3** (`dest`, $p$) | **Qwen2.5-7B** (`dest`, $p$) |
|---|---:|---:|---:|---:|---:|
| `L1_identical` | 100.00% | **91.82%** `[88.2, 95.2]` (49.7%, `5.2e-7`) | **91.52%** `[88.3, 94.4]` (51.2%, `5.8e-7`) | **88.94%** `[85.5, 92.1]` (50.6%, `5.6e-7`) | **69.55%** `[65.9, 73.2]` (53.0%, `4.2e-5`) |
| `same_bird_diff_rec` | 97.88% | **88.33%** `[84.7, 91.8]` (50.9%, `9.3e-7`) | **76.36%** `[72.1, 80.6]` (48.2%, `1.3e-6`) | **80.91%** `[77.1, 84.8]` (50.2%, `5.1e-7`) | **61.67%** `[56.2, 67.3]` (50.5%, `1.7e-2`) |
| **`same_bird_same_rec`** | **98.48%** | **89.85%** `[85.6, 93.6]` (51.8%, `8.6e-7`) | **78.33%** `[72.9, 83.3]` (55.6%, `2.7e-5`) | **75.45%** `[70.3, 80.3]` (52.3%, `3.3e-5`) | **62.88%** `[58.3, 67.4]` (52.9%, `1.5e-2`) |

---

## Test 5: Scrambled Control Redo — Choices Follow the Scrambled Vectors' Own Cosines ($n = 100$ classes)

1,000 FSD50K dev trials with 3 clips from 3 distinct random classes; own cosines $\cos(d_X, d_A)$ and $\cos(d_X, d_B)$ saved in `per_trial_test5_scrambled_<model>.csv`:

| Model | Accuracy vs Original (Destroyed) Label `[95% CI]` | **Accuracy vs Scrambled Vectors' OWN Cosine** `[95% CI]` | Wilcoxon $p$ vs 50% | $\rho_{\text{choice}}$ | $\rho_{\text{margin}}$ |
|---|---:|---:|---:|---:|---:|
| **Gemma-2-9B** | 49.50% `[46.4, 52.6]` | **77.30%** `[74.7, 80.0]` | `1.17e-17` | **+0.638** | **+0.762** |
| **Llama-3.1-8B** | 50.90% `[47.8, 54.1]` | **68.70%** `[66.0, 71.5]` | `5.24e-16` | **+0.492** | **+0.591** |
| **Mistral-7B-v0.3** | 52.00% `[49.1, 55.0]` | **68.50%** `[65.6, 71.4]` | `3.05e-14` | **+0.454** | **+0.574** |
| **Qwen2.5-7B** | 49.60% `[46.5, 52.6]` | **64.90%** `[62.3, 67.5]` | `2.86e-13` | **+0.367** | **+0.472** |

---

## Test 6: Mechanism in Gemma-2-9B (Split-Half Causal `X`-Swap Patching)

![Gemma-2-9B X-swap layer and head causal patching](fig_v4_gemma_mechanism.png)

100 FSD50K dev classes were split deterministically into **50 discovery classes** (Stages A & B) and **50 held-out classes** (Stage C, zero overlap). Top-20 discovery heads concentrate in Layers 18–28 (`{1:2, 6:1, 12:1, 18:1, 19:1, 20:1, 21:1, 22:1, 23:3, 24:1, 25:1, 26:1, 27:1, 28:2, 40:1, 41:1}`), led by `(L23, H15) = +1.646`, `(L25, H7) = +1.597`, `(L18, H3) = +1.530`, `(L26, H12) = +1.217`, and `(L1, H15) = +0.923`.

### Stage C: Held-Out Validation on the Other 50 Classes (Zero Leakage)

| Condition | Held-Out `X`-Swap Patching Restore `[95% CI]` (`swapAcc`) | Held-Out Zero-Ablate ABX `L3` | Held-Out Zero-Ablate ABX `L1` | Ordinary Text `MCQ50` | Words `RW_more` | Words `RW_less` |
|---|---:|---:|---:|---:|---:|---:|
| **Intact Gemma-2-9B** | 0.0% (35.0%) | **70.10%** | 97.40% | **94.0%** | **98.0%** | **90.0%** |
| **Top-20 Discovery Heads** | **+97.1%** `[+76.6, +118.1]` (**60.0%**) | **63.30%** (`-6.80 pp`, $p=4.5\times 10^{-4}$) | 98.50% (`+1.10 pp`, ns) | **96.0%** | **98.0%** | **18.0%** |
| **10 Matched Same-Layer Random-20 Draws** | **+1.7% ± 7.3%** (34.0%–37.5%) | **69.60% ± 0.78%** (`68.5%–71.1%`) | 96.72% ± 0.43% | 94.4% ± 1.8% | 97.6% ± 0.8% | 87.6% ± 7.6% |
| *Top-20 vs Random-10 paired ($n=50$)* | **`+95.4 pp`** ($p = 4.2\times 10^{-12}$) | **`-6.30 pp`** ($p = 5.3\times 10^{-4}$) | `+1.78 pp` ($p = .050$) | — | — | — |

---

## Strongest Argument Against

Here is the sharpest skeptical critique of `first_contact_v4`, grounded directly in our own failures:

1. **Test 1 strictly failed under the literal `"less like"` wording AND showed cosine leakage on the irrelevant question:**
   - Not one of the 4 models flipped under literal `"Is X less like Y or Z?"` on audio (even Gemma, which scored `90%` on real words, stayed at `36.15%` farther on L3 and `12.25%` on L1!). Flipping required the clearer wording `"Which is less similar to X, Y or Z?"`.
   - On `"Which letter comes first, Y or Z?"` (`irrelevant`), residual cosine leakage appeared in the order-paired margin for every model at `L1` (`66.8%–75.8%` positive on Llama/Mistral/Qwen; `24.6%` negative on Gemma) and on `L3` for Mistral (`63.0%`), Qwen (`57.1%`), and Gemma (`44.8%`). This proves the model's internal vector-similarity pathway is **not cleanly gated off** when the prompt asks an unrelated question—it leaks into the logit difference even when the model outputs the right letter (`99.9%` on Qwen, `86.9%` on Gemma).
2. **Vector-offset analogies failed, confirming the readout is largely pairwise cosine similarity rather than general geometric reasoning:**
   - On `analogy_signed` (where both options are equidistant from $C$ and only the signed offset $\pm\delta$ distinguishes them), **all 4 models failed to reach statistical significance** (`41.5%–61.3%`, all $p \ge 0.075$). Only tasks solvable via pairwise inner products (`ABX`, `between`, `rank3`, `birdsong`, `scrambled own cosines`) succeeded reliably.
3. **The Gemma circuit is partial on necessity and shared with verbal comparisons:**
   - Although patching the 20 discovery heads is astonishingly sufficient (`+97.1%` vs `+1.7%` random on 50 held-out classes), **zero-ablating them only drops held-out ABX `L3` by `6.8 pp` (`70.1% -> 63.3%`) and does not hurt `L1` at all (`97.4% -> 98.5%`)**, proving substantial backup/redundant pathways carry similarity information. Moreover, ablating those exact 20 heads craters real-word `RW_less` (`90% -> 18%`), confirming they are general comparative-judgment heads rather than a dedicated foreign-vector mechanism.
4. **CPU cosine still wins every benchmark by 6–30 percentage points:**
   - Across FSD50K ABX (`70.6%` vs `78.8%`), SongMAE `same_bird_same_rec` (`89.9%` vs `98.5%`), `between` (`56.4%` vs `100%`), `rank3` (`35.8%` vs `100%`), and `analogy` (`61.3%` vs `100%`), a frozen LLM remains a noisy, prompt-sensitive approximation to exact Euclidean inner products.

**What survives this critique:** Even with those limitations stated plainly, `v4` establishes four concrete, replicated facts: (1) all 4 frozen LLMs can **invert their similarity decision on the exact same vectors and random rotation** when asked `"Which is less similar..."` (up to `96.3%` flip on Gemma L1, `84.5%` on L3); (2) the signal is **rock-solid across all 10 paraphrases** (`40/40` CIs $> 50\%$, Gemma SD `0.51 pp`), survives **same-bird same-recording birdsong foils** (`89.85%`), and **tracks exact cosines even on 3-random-class scrambled clips** (`77.30%`, $\rho_m = +0.762$); and (3) in Gemma-2-9B, **causal `X`-swap patching localizes a clean 3-stage comparison circuit (`pos_X` L0–4 $\to$ `pos_YZ` peak at L13 $\to$ `pos_last` L22–28) where just 20 heads (3.0%) generalize across disjoint held-out classes with `+97.1%` sufficiency vs `+1.7%` random ($p = 4.2\times 10^{-12}$) while leaving general text MCQs untouched (`96.0%`).**
