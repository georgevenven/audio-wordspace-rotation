# Pre-Registered Protocol: `beans_bridge/first_contact_v3/`

**Status:** LOCKED BEFORE ANY REAL-DATA TESTING.  
**Directory:** `beans_bridge/first_contact_v3/` (strictly isolated from all earlier runs).

## 1. Core Experimental Rules
- **Zero training / zero alignment:** No fitted map between encoder and LLM, no audio-text (or image/text-embedding-to-LLM) pairs, and no solved examples in any prompt.
- **Per-trial random orthogonal rotation:** Every trial draws a brand-new Haar-random orthogonal matrix $Q \in O(d_{\text{in}})$, shared across all signals within that trial (and reused identically across both option/slot orders of the same ABX trial).
- **Development set isolation:** All prompt selection used **words only** (10 concrete noun categories completely disjoint from FSD50K). All injection scale selection (`scale_mult`) used **only** the 200 generated synthetic dev clips (`beans_bridge/first_contact/synth_dev_dasheng_steps.npz`, 50 non-ESC-50 concepts). Zero real audio, image, text-embedding, or birdsong test data was touched before this commit.
- **Inference integrity:** Uncached forward passes (`use_cache=False`), final-token-only `lm_head`, zero-padding exact-length bucketing for text prompts, and verified `0.00e+00` bit-for-bit `inputs_embeds` hook parity on all 4 models (including Gemma-2's internal $\sqrt{D}$ scaling).
- **Logging & inference:** Save **every raw and calibrated logit per trial** to CSV. Primary statistical unit is **$n = \text{classes}$** with 10,000-resample 95% class-level bootstrap CIs and paired Wilcoxon signed-rank tests. Every arm (including failures and null controls) is reported.
- **Execution order:** `1 -> 2 -> 3 -> 4 -> 6 -> 5 -> 7`.

## 2. Unit Test Verification (`unit_test_v3_results.json`)
- Orthonormality $\|U^\top U - I\|_{\max} \le 2.44 \times 10^{-15}$ for `word`, `random`, and `lowest_variance`; $\|U_{\text{word}}^\top U_{\text{low}}\|_{\max} = 1.66 \times 10^{-16}$.
- **Exact same L2 norm size** across all 6 cells of `{word, random, lowest_variance} × {with_mean, without_mean}`: $\max_i |\|v_i\|_2 - R_{\text{target}}| \le 2.13 \times 10^{-14}$ where $R_{\text{target}} = \sqrt{\|\mu_w\|_2^2 + (\text{med\_dev\_norm} \cdot \text{scale\_mult})^2}$.
- Pairwise cosine preservation: $\le 1.33 \times 10^{-15}$ (`without_mean`), centered cosine drift $\le 9.83 \times 10^{-5}$ (`with_mean`).
- Fixed-option + fixed-slot fake model: exact `50.000000%` on ABX (`paired`, `single_raw`, `single_cal`) and exact `25.000000%` on Odd-One-Out of 4.
- Calibrated noise (`cos = 0.85`): cosine error `1.11e-16`.

## 3. Locked Model Settings (`v3_dev_chosen.json`, Words-Only + Synth Dev Only)

All models inject at `layer_idx = -1` (`inputs_embeds`) using single-token placeholder `" something"`.

| Model | HF Repo | $D_{\text{llm}}$ | $\|\mu_w\|$ / `med_dev` | Words ABX (paired) | Words Odd4 (Cat / Id-3) | Hook Parity | Locked ABX Template (`opts`) | Locked Odd4 Template (`opts`) | Locked `scale_mult` | Synth Dev ABX `L1` / `L3` |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| **Qwen2.5-7B** | `Qwen/Qwen2.5-7B-Instruct` | 3584 | 0.082 / 0.853 | 98.0% | 98.0% / 100.0% | `0.00e+00` | `chat_direct_YZ` (`Y,Z`) | `plain_items` (`1..4`) | `2.0` | 67.5% / 61.3% |
| **Llama-3.1-8B** | `NousResearch/Meta-Llama-3.1-8B-Instruct` | 4096 | 0.086 / 0.679 | 97.0% | 92.0% / 100.0% | `0.00e+00` | `chat_direct_12` (`1,2`) | `chat_prefill_WXYZ` (`W..Z`) | `2.0` | 100.0% / 70.2% |
| **Mistral-7B-v0.3** | `mistralai/Mistral-7B-Instruct-v0.3` | 4096 | 0.026 / 0.172 | 94.0% | 76.0% / 98.0% | `0.00e+00` | `chat_direct_12` (`1,2`) | `chat_prefill_WXYZ` (`W..Z`) | `1.5` | 99.0% / 72.5% |
| **Gemma-2-9B** | `unsloth/gemma-2-9b-it` | 3584 | 0.827 / 1.496 | 100.0% | 100.0% / 100.0% | `0.00e+00` | `chat_direct_12` (`1,2`) | `chat_prefill_WXYZ` (`W..Z`) | `0.5` | 99.5% / 74.0% |

*Note:* Mistral-7B-v0.3 peaked at 76.0% raw on 1-token category-word Odd4 (+51 pp above 25% chance) and 98.0%–100.0% on identical-3 Odd4 across 7 tested prompt templates; all other models cleared $\ge 92\%$ on category-word Odd4 and 100% on identical-3 Odd4.

## 4. Planned Experiments (Strict Order: 1, 2, 3, 4, 6, 5, 7)

### Task 1 — Primary & Secondary Task Definitions
- **Primary (ABX, zero yes/no bias):** `"Is X more like Y or Z?"` Positions are balanced (50% Y-match, 50% Z-match per class), and **both orders** `(X, Y=A, Z=B)` and `(X, Y=B, Z=A)` are scored under the exact same trial rotation $Q$. Primary metric is the order-averaged paired accuracy (`margin_A = 0.5 * ((l1_o1 - l2_o1) + (l2_o2 - l1_o2))`), which identically cancels both option-token bias and slot/recency bias; `single_raw` and `single_cal` are also reported.
- **Secondary (Odd-One-Out of 4):** 3 same-class signals + 1 different-parent signal balanced across all 4 slots (2 per slot per class = 8 trials/class = 800 trials/level on FSD50K dev).

### Task 2 — Replication on FSD50K Dev ($n = 100$ classes, 3,586 clips, 4 LLMs)
- Dataset: `beans_bridge/fix_dec23/fsd50k_dev_dasheng_feats.npz` + `fsd50k_dev_groups_locked.json`.
- Ladder: `L1_identical`, `L2_noisy` ($\cos = 0.85$), `L3_same_class` (zero clip reuse within trial), `L4_same_parent` (on all classes having $\ge 1$ same-parent sibling).
- 10 trials/class = 1,000 trials/level for ABX (2,000 scored forward passes per arm); 8 trials/class = 800 trials/level for Odd4.
- Arms: `word_with_mean` (primary), `destroyed` (random-class clips in `word_with_mean`), `no_signal`, `real_words` (FSD50K `prompt_names`), `cpu_cosine`.
- **Pass criterion per model:** `L3_same_class` `word_with_mean` beats `destroyed` with class-level 95% CI strictly above 0 (and `L1_identical` succeeds cleanly).

### Task 3 — $3 \times 2$ Subspace × Mean Control (Exact Same L2 Norm Size)
- All 6 cells of `{word (top-d PCA of Ec), random (Haar-random d-D basis), lowest_variance (bottom-d PCA of Ec)} × {with_mean, without_mean}`, every vector scaled to the exact same norm $R_{\text{target}}$.
- Evaluated on FSD50K dev `L1_identical` and `L3_same_class` for both ABX and Odd4 across all 4 LLMs.

### Task 4 — Psychometric Curve (`P(choose Y)` vs Cosine Gap)
- From saved per-trial FSD50K dev `L3_same_class` ABX logits (2,000 decisions per model), bin $\Delta\cos = \cos(X, Y) - \cos(X, Z)$ symmetrically around 0 and plot calibrated $P(\text{choose } Y)$ with 95% CIs alongside CPU step function and `destroyed` control (`fig_v3_cosine_gap_curve.png`).

### Task 6 — Mechanism on Qwen2.5-7B (Run Right After Task 4, Before Task 5)
- Compute $M_{\text{sub}} = U_{\text{word}}^\top W_{Q,h}^\top W_{K,\lfloor h/7 \rfloor} U_{\text{word}}$ for all $28 \times 28 = 784$ heads (handling GQA $28:4$ mapping exactly) and rank by $\operatorname{tr}(M_{\text{sub}}) / \|M_{\text{sub}}\|_F$.
- Zero-ablate the **top 20** heads vs **10 independent draws of 20 random heads from the exact same layers** (disjoint from top-20 where capacity allows) via `forward_pre_hook` on `self_attn.o_proj`.
- Evaluate on FSD50K dev ABX `L3_same_class`, ABX `L1_identical`, Odd4 `L3_same_class`, AND three ordinary text benchmarks (50 real-word ABX, 50 real-word Odd4, 50 ordinary general-knowledge 4-way MCQs).

### Task 5 — Other Senders, Same Receivers (4 Senders × 4 LLMs)
- Senders:
  1. **SongMAE on birdsong** (`multi/bf/bird0..9/*/arrays.npz`, 1536-D `feat6`, all `(bird, syllable)` classes with $\ge 20$ segments, cross-recording match preference).
  2. **DINOv2 (`facebook/dinov2-base`, 768-D)** on CIFAR-100 test (50 classes × 20 images).
  3. **Sentence encoder (`BAAI/bge-base-en-v1.5`, 768-D)** on multi-class text (`mteb/banking77` or `SetFit/20_newsgroups`, up to 50 classes × 20 texts).
  4. **UNTRAINED Dasheng** (freshly random-initialized `Dasheng` weights, zero checkpoint loaded, 768-D) on raw ESC-50 WAVs (50 classes × 40 clips).
- Evaluate ABX (`L1_identical`, `L3_same_class`, 10 trials/class, both orders) on all 4 frozen LLMs with locked settings (adapting $d_{\text{in}} \in \{768, 1536\}$ dynamically from `embed_tokens`), reporting LLM (`word_with_mean`, `destroyed`, `lowest_var_no_mean`) and **CPU cosine** side by side.

### Task 7 — Next Rung (Exploratory, Qwen2.5-7B & Llama-3.1-8B on FSD50K Dev)
- **(a) Sort 6 signals into 2 groups of 3** (`U..Z`, 3 from class A + 3 from class B, all 10 balanced `{3,3}` partitions as options `A..J`, chance = 10.0%; 200 trials = 100 classes × 2).
- **(b) Match 3 signals to 3 names** (`X, Y, Z` to 3 sound names, all $3! = 6$ permutations as options `1..6`, chance = 16.7%; 200 trials = 100 classes × 2), evaluated under both:
  - `7b_zero_anchor` (no reference clips — theoretical symmetry check), and
  - `7b_relational` (3 labeled reference clips + 3 test clips, all 6 under the same trial random rotation $Q$, zero fitted map).
