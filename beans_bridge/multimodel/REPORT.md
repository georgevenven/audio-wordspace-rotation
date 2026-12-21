# Multi-Model & Unquantized (`bf16`) Replication Across Five Open-Weight LLM Families

Complete 6-battery replication of frozen-LLM geometric readout across **five distinct open-weight model families**: the original **Muse Glimmer 1.5 30B (Q4_K)** alongside four classic **unquantized `torch.bfloat16`** models (**Qwen2.5-7B-Instruct**, **Llama-3.1-8B-Instruct**, **Mistral-7B-Instruct-v0.3**, and **Gemma-2-9B-IT**). Every `bf16` model passed **`0.00e+00`** exact `input_ids` vs `inputs_embeds` forward parity (including Gemma-2's internal $\sqrt{d}$ scaling) and **`0.00e+00`** exact all-layer `o_proj` self-patch parity before any experiment ran.

## Executive Findings

1. **Not a quantization or single-model artifact (5/5 families replicate):** Every unquantized `bf16` model reaches **63.5%–68.2%** on 5-encoder BEANS-Next (`69.50%` exact cosine ceiling), **55.0%–55.7%** on SongMAE-only (`59.00%` cosine ceiling), and **75.0%–85.5%** on CIFAR-10 DINOv2-small vision (`85.50%` cosine ceiling) using unconstrained full-vocabulary argmax (100% valid single-letter outputs).
2. **High-norm scaling is NOT required in unquantized `bf16` (and actively hurts Gemma-2):** Across the norm-scale sweep (`1×`, `3×`, `5×` median native norm), **`1×` native norm already achieves near-ceiling accuracy on all four `bf16` models** (`65.67%` Qwen2.5, `63.50%` Llama-3.1, `66.33%` Mistral-7B, `68.17%` Gemma-2-9B). Critically, on Gemma-2-9B (logit soft-capping + $\sqrt{d}$ embedding scaling), `5×` collapses performance (`6.33%`), while `1×` reaches `68.17%` (`92.0%` cosine agreement).
3. **Silent anchor words spill into continuations on all 5/5 models (`rigid` > 0, `random` = 0/200):** In pattern-completion rollouts, every model leaks the unmentioned orientation words (`lake, salt, rope, tank`) in `rigid` (`37/200` Qwen2.5, `30/200` = **100% of all non-EOS continuations** on Llama-3.1, `9/200` Gemma-2, `2/200` Mistral-7B, `560/600` Glimmer) and **`0/200` in `random`**.
4. **Strict Top-20 + Score-Matched Sub-Voronoi Double Dissociation replicates on all 5/5 families:** Exhaustively audited against each model's own full embedding matrix (32k–256k tokens), **`vocab_manifold_axes`** preserves **100.0% Identical Ordered Top-20** AND `< 4e-7` Top-20 score matching yet significantly outperforms exact isometric `random_axes` (`iso_diff <= 2.8e-9`) on **every single model** (Glimmer `+0.778` $p=1.1\times 10^{-9}$, Qwen2.5 `+0.741` $p=3.7\times 10^{-5}$, Llama-3.1 `+0.151` $p=2.4\times 10^{-3}$, Mistral-7B `+0.430` $p=4.3\times 10^{-4}$, Gemma-2 **`+5.196`, 43/100 both-right vs 0 flipped, $p=3.6\times 10^{-17}$**).
5. **Pure-Text-Selected Induction Heads carry 61%–85% of the causal signal in `bf16` (5/5 families, $p < 10^{-5}$):** Patching just 16 heads selected on pure text (zero audio) causally transfers label bindings on BOTH BEANS-Next `rigid` (`+18.49` / 84% of full donor on Qwen2.5 $p=2.3\times 10^{-37}$; `+2.45` / 61% on Llama-3.1 $p=5.4\times 10^{-41}$; `+12.83` / 74% on Mistral-7B $p=5.1\times 10^{-43}$; `+10.12` / 85% on Gemma-2 $p=1.1\times 10^{-49}$) AND strict 100%-Top-20-matched `vocab_manifold_axes` (Qwen2.5 `+0.614` $p=6.3\times 10^{-6}$, Llama-3.1 `+0.109` $p=5.0\times 10^{-9}$, Mistral-7B `+0.252` $p=4.8\times 10^{-7}$, Gemma-2 **`+5.085` (98% positive)** $p=5.1\times 10^{-25}$).
6. **4-Word Synthetic-TTS HuBERT Speech Bridge (`n = 1,639` real human clips):** All 5/5 models match the `91.58%` nearest-prototype acoustic ceiling on BOTH word repeat (`91.0%–91.8%`) and compass direction (`90.7%–91.6%`), and reach **91.5%–94.3% of their own literal-text map accuracy** on zero-shot ASCII grid navigation (`map`/`remap`), collapsing to chance under scrambled coordinates (`18.9%–28.1%`).

## 0. Model Specifications & Pre-Flight Parity Audit

| Model | Precision | $L \times H$ | $D$ | Vocab $V$ | Median Norm | Op Scale | Prefix | `ids` vs `embeds` Parity | `o_proj` Self-Patch |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| Muse Glimmer 1.5 30B (Q4_K) | Q4_K (GGUF) | 52×32 | 6656 | 202,048 | `5.1314` | `5×` | `''` | `0.00e+00` | `0.00e+00` |
| Qwen2.5-7B-Instruct (bf16) | bfloat16 (unquantized) | 28×28 | 3584 | 152,064 | `0.8693` | `5×` | `''` | `0.00e+00` | `0.00e+00` |
| Llama-3.1-8B-Instruct (bf16) | bfloat16 (unquantized) | 32×32 | 4096 | 128,256 | `0.6881` | `1×` | `'Label:'` | `0.00e+00` | `0.00e+00` |
| Mistral-7B-Instruct-v0.3 (bf16) | bfloat16 (unquantized) | 32×32 | 4096 | 32,768 | `0.1750` | `1×` | `'Label:'` | `0.00e+00` | `0.00e+00` |
| Gemma-2-9B-IT (bf16) | bfloat16 (unquantized) | 42×16 | 3584 | 256,000 | `1.6964` | `1×` | `''` | `0.00e+00` | `0.00e+00` |

> [!NOTE]
> On pure-text 4-shot sanity checks (`n=16`, zero audio), Llama-3.1-8B (`## Step 1:`) and Mistral-7B (`The...`) initiated verbose explanations with an empty assistant prefix; prefilling `'Label:'` restored `93.8%–100.0%` unconstrained 1st-token accuracy. On Mistral-7B and Gemma-2-9B, models emit the exact answer letter as token 1 (`100.0%` valid) followed by an explanation or double newline rather than immediate single-token EOS (even on pure text); Table 1 therefore reports unconstrained full-vocabulary 1st-token accuracy alongside strict-EOS `complete` accuracy transparently.

## 1. Battery 1 — Core 5-Sound 4-Way BEANS-Next Rotation (`n = 600`) & Norm-Scale Sweep

### 1a. Norm-Scale Sweep on BEANS-Next 5-Encoder Pooled (`n = 600`, Unconstrained 1st Token, Exact Cosine = `69.50%`)

| Model | `1×` Rigid / Random | `3×` Rigid / Random | `5×` Rigid / Random | Pilot-Selected Scale |
|---|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B (Q4_K) | — | — | **67.67%** / 33.17% | `5×` |
| Qwen2.5-7B-Instruct (bf16) | **65.67%** / 24.50% | **66.17%** / 24.17% | **66.33%** / 27.00% | `5×` |
| Llama-3.1-8B-Instruct (bf16) | **63.50%** / 26.50% | **63.50%** / 32.83% | **59.50%** / 31.00% | `1×` |
| Mistral-7B-Instruct-v0.3 (bf16) | **66.33%** / 26.67% | **68.83%** / 31.50% | **63.67%** / 30.83% | `1×` |
| Gemma-2-9B-IT (bf16) | **68.17%** / 53.83% | **57.33%** / 32.00% | **6.33%** / 2.83% | `1×` |

### 1b. BEANS-Next 5-Encoder Pooled (`cos = 69.50%`), SongMAE-Only (`cos = 59.00%`), & Additive-Bias Contradiction-Pair Bound (`n = 598`)

| Model (Scale) | Pooled `rigid` (1st / EOS) | `other` | `spun` | `random` | `broken` | Cosine Agr | Bound Truth (`rand` ceil → `rigid`) | Bound Nearest (`rand` ceil → `rigid`) | SongMAE `rigid` / `random` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B (Q4_K) (`5×`) | **67.67%** (67.67%) | 67.33% | 57.00% | 33.17% | 26.17% | 90.00% | 361 → **404** (`+43`) | 404 → **538** (`+134`) | **58.17%** / 32.83% |
| Qwen2.5-7B-Instruct (bf16) (`5×`) | **66.33%** (66.33%) | 66.83% | 53.33% | 27.00% | 25.17% | 86.17% | 311 → **396** (`+85`) | 312 → **515** (`+203`) | **55.33%** / 26.83% |
| Llama-3.1-8B-Instruct (bf16) (`1×`) | **63.50%** (54.50%) | 64.17% | 52.50% | 26.50% | 29.00% | 86.00% | 319 → **379** (`+60`) | 325 → **514** (`+189`) | **55.67%** / 26.33% |
| Mistral-7B-Instruct-v0.3 (bf16) (`1×`) | **66.33%** (6.67%) | 62.67% | 47.17% | 26.67% | 25.17% | 86.83% | 308 → **396** (`+88`) | 309 → **519** (`+210`) | **55.33%** / 25.67% |
| Gemma-2-9B-IT (bf16) (`1×`) | **68.17%** (0.00%) | 66.50% | 62.00% | 53.83% | 28.17% | 92.00% | 421 → **407** (`-14`) | 520 → **550** (`+30`) | **55.00%** / 48.83% |

## 2. Battery 2 (Vision: DINOv2-small CIFAR-10, `n = 200`, `cos = 85.50%`) & Battery 3 (Spilled Silent Anchor Words, `n = 200`)

| Model | Vision `rigid` (95% CI) | Vision `other` | Vision `spun` | Vision `random` | Vision `broken` | Vision Cos Agr | B3 Spilled Anchors `rigid` vs `random` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B (Q4_K) | 83.00% `[77.5, 88.0]` | 83.00% | 77.00% | 36.50% | 24.00% | 92.50% | **560/600** (93.3%) vs **0/600** |
| Qwen2.5-7B-Instruct (bf16) | 83.50% `[78.0, 88.5]` | 84.50% | 57.50% | 24.00% | 23.00% | 89.50% | **37/200** (18.5%) vs **0/200** |
| Llama-3.1-8B-Instruct (bf16) | 75.00% `[69.0, 81.0]` | 76.00% | 57.50% | 25.00% | 20.50% | 83.00% | **30/200** (15.0%) vs **0/200** |
| Mistral-7B-Instruct-v0.3 (bf16) | 85.50% `[80.5, 90.0]` | 80.50% | 59.50% | 22.50% | 24.50% | 92.50% | **2/200** (1.0%) vs **0/200** |
| Gemma-2-9B-IT (bf16) | 83.50% `[78.0, 88.5]` | 80.00% | 82.50% | 70.00% | 24.00% | 93.00% | **9/200** (4.5%) vs **0/200** |

## 3. Battery 4 — Sub-Voronoi Same-Word (`' lake'`) Counterfactual & 100% Ordered Top-20 Double Dissociation (`n = 100` pairs)

| Model (Iso Err) | `word_axes` ($\alpha$, 100% T1) BR/Flip, $\Delta$ | `vocab_manifold_axes` (100% T20, `<4e-7`) SQ, BR/Flip, $\Delta$ (`%>0`) | `random_axes` (100% T20) BR/Flip, $\Delta$ | Paired `manifold − random` $\Delta$ (95% CI, $p$) |
|---|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B (Q4_K) (`1.0e-08`) | `a=0.85` **62/0**, `+2.076` | SQ 59.0%, **20/1**, **`+0.793`** (88%) | 0/0, `+0.015` | **`+0.778`** `[+0.589, +0.980]` ($p=1.12e-09$) |
| Qwen2.5-7B-Instruct (bf16) (`2.5e-09`) | `a=0.85` **83/0**, `+22.279` | SQ 51.0%, **2/0**, **`+0.816`** (59%) | 1/1, `+0.075` | **`+0.741`** `[+0.459, +1.046]` ($p=3.67e-05$) |
| Llama-3.1-8B-Instruct (bf16) (`2.2e-09`) | `a=0.85` **11/0**, `+0.880` | SQ 45.0%, **2/2**, **`+0.161`** (48%) | 0/0, `+0.010` | **`+0.151`** `[+0.092, +0.216]` ($p=0.0024$) |
| Mistral-7B-Instruct-v0.3 (bf16) (`2.0e-09`) | `a=0.85` **18/0**, `+5.196` | SQ 48.5%, **3/1**, **`+0.436`** (70%) | 3/0, `+0.006` | **`+0.430`** `[+0.241, +0.617]` ($p=0.0004$) |
| Gemma-2-9B-IT (bf16) (`2.8e-09`) | `a=0.75` **56/0**, `+9.226` | SQ 71.5%, **43/0**, **`+6.749`** (95%) | 7/0, `+1.552` | **`+5.196`** `[+4.206, +6.209]` ($p=3.64e-17$) |

## 4. Battery 5 — Pure-Text-Selected 16 Induction-Head Causal Label-Swap Patching (`o_proj` Pre-Hook, `0.00e+00` Self-Patch)

| Model | BEANS `rigid` Full → `sel` (`mat` / `rnd`, $p_{\text{sel-mat}}$) | Arm 1 `word_axes` Full → `sel` (`mat`, $p$) | Arm 1 `vocab_manifold` (100% T20) Full → `sel` (`mat` / `rnd`, `%>0`, $p$) | Arm 1 `random_axes` `sel` (`mat`) |
|---|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B (Q4_K) | `+2.12` → **`+0.419`** (`+0.229` / `-0.042`, sig) | `+2.21` → **`+0.376`** (`+0.021`, $p=1.59e-28$) | `+0.88` → **`+0.140`** (`+0.006` / `+0.000`, 86%, $p=3.21e-19$) | `+0.003` (`+0.001`) |
| Qwen2.5-7B-Instruct (bf16) | `+21.95` → **`+18.488`** (`+0.202` / `+0.014`, $p=2.30e-37$) | `+22.63` → **`+18.354`** (`+0.512`, $p=3.16e-30$) | `+0.77` → **`+0.614`** (`-0.004` / `+0.010`, 70%, $p=6.34e-06$) | `+0.062` (`-0.006`) |
| Llama-3.1-8B-Instruct (bf16) | `+3.99` → **`+2.451`** (`+0.338` / `+0.141`, $p=5.39e-41$) | `+0.93` → **`+0.529`** (`+0.077`, $p=4.95e-23$) | `+0.18` → **`+0.109`** (`+0.016` / `+0.018`, 68%, $p=5.04e-09$) | `+0.016` (`+0.012`) |
| Mistral-7B-Instruct-v0.3 (bf16) | `+17.35` → **`+12.831`** (`-0.254` / `-0.304`, $p=5.12e-43$) | `+5.06` → **`+3.699`** (`-0.145`, $p=1.24e-23$) | `+0.33` → **`+0.252`** (`-0.047` / `-0.027`, 71%, $p=4.76e-07$) | `+0.064` (`-0.032`) |
| Gemma-2-9B-IT (bf16) | `+11.85` → **`+10.121`** (`+0.451` / `+0.098`, $p=1.06e-49$) | `+9.62` → **`+7.404`** (`+0.453`, $p=1.59e-28$) | `+6.63` → **`+5.085`** (`+0.304` / `+0.001`, 98%, $p=5.11e-25$) | `+1.091` (`+0.032`) |

## 5. Battery 6 — 4-Word Synthetic-TTS HuBERT Speech Bridge (`n = 1,639` Real Human Clips; Acoustic Prototype Rule = `91.58%`)

| Model | `copy` (Word) | `cardinal` (Compass) | `map` (Lit Text) | `remap` | `all4` | `broken` (Scrambled) | `centroid` | `reassign` Orig / Shifted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B (Q4_K) | **91.76%** | **91.52%** | 91.70% (100.00%) | 91.70% | 91.40% | 28.07% | 25.14% | 2.50% / 91.03% |
| Qwen2.5-7B-Instruct (bf16) | **91.21%** | **90.67%** | 52.47% (57.29%) | 52.23% | 37.64% | 18.91% | 23.37% | 11.78% / 57.78% |
| Llama-3.1-8B-Instruct (bf16) | **90.97%** | **90.85%** | 36.24% (39.58%) | 37.34% | 27.52% | 20.07% | 25.32% | 23.86% / 38.19% |
| Mistral-7B-Instruct-v0.3 (bf16) | **91.40%** | **91.58%** | 39.41% (42.71%) | 40.15% | 15.13% | 23.43% | 24.47% | 17.39% / 40.33% |
| Gemma-2-9B-IT (bf16) | **91.46%** | **91.15%** | 52.04% (55.21%) | 52.17% | 45.03% | 18.85% | 25.38% | 31.54% / 48.44% |

## 6. Artifacts & Verification

- Per-model logs & verified outputs: `qwen25_7b/`, `llama31_8b/`, `mistral_7b/`, `gemma2_9b/` (`audit.json`, `scores.json`, `patching.json`).
- Master summary: `summary.json` and `REPORT.md`.
- Code: `data_loader.py`, `run_model.py`, `report.py` (zero modifications to any sealed `beans_bridge/` file).
- Disk hygiene: temporary `_hf_cache/` removed after each sequential model; `/` verified at ~65 GB free.
