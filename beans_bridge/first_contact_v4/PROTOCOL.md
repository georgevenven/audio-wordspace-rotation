# Pre-Registered Protocol: `beans_bridge/first_contact_v4/`

**Status:** LOCKED BEFORE ANY REAL-DATA OR SYNTHETIC-VECTOR EVALUATION.  
**Directory:** `beans_bridge/first_contact_v4/` (strictly isolated from `v1`, `v2`, `v3`).

## 1. Core Rules (Identical to v3)
- **Zero training / zero alignment:** No fitted map, no audio–text pairs, no solved examples in any prompt, and a brand-new Haar-random orthogonal rotation $Q \in O(d_{\text{in}})$ drawn per trial.
- **No real-data tuning:** Injection scales (`scale_mult`) are carried straight from `first_contact_v3/v3_dev_chosen.json` (which was tuned strictly on 200 generated non-ESC-50 synthetic clips): `Gemma-2-9B = 0.5`, `Llama-3.1-8B = 2.0`, `Mistral-7B-v0.3 = 1.5`, `Qwen2.5-7B = 2.0`, all at `layer_idx = -1` (`inputs_embeds`), `word_with_mean`.
- **Same vectors and rotations across Test 1:** All Test 1 questions share the exact same pre-rotated `(V_o1, V_o2)` tensor and per-trial rotation $Q$.
- **Logging & statistics:** Save every raw and calibrated logit per trial to CSV; `n = classes` with 10,000-resample 95% class-level bootstrap CIs and paired Wilcoxon signed-rank tests; report every arm and every paraphrase (none dropped).
- **Models:** Primary: `unsloth/gemma-2-9b-it` (Gemma-2-9B), `NousResearch/Meta-Llama-3.1-8B-Instruct` (Llama-3.1-8B), `mistralai/Mistral-7B-Instruct-v0.3` (Mistral-7B-v0.3); also reporting `Qwen/Qwen2.5-7B-Instruct` (Qwen2.5-7B).

## 2. Unit Tests & Words-Only Pre-Check (`unit_test_v4_results.json`, `v4_words_check.json`)
- **Unit tests:** All synthetic geometry invariants (`between_orth`, `between_geod`, `rank3`, `analogy_orth`, `analogy_signed`) pass to $\le 7.8 \times 10^{-16}$ (including exact equidistance $\cos(C, D_{\text{true}}) = \cos(C, D_{\text{foil}})$); fixed-option fake models score exact `50.000000%` (ABX more/less), `33.333333%` (between), `16.666667%` (rank3).
- **Hook parity:** Bit-for-bit `0.00e+00` max logit diff across all 4 models and all locked templates.
- **Critical finding from words-only pre-check (before touching audio):**
  - The `"Compare X to Option 1 (Y) and Option 2 (Z)."` header (`direct_12`) primed all 4 models to compare `X` to `Y/Z` even on the irrelevant question (`paired_match = 65%–88%` on real words!). Switching to the neutral header `xyz_12` (`"You are given three items: X, Y, and Z."`) dropped irrelevant word-matching to exact chance (`48%–52%` across all 4 models). Therefore **`xyz_12` is locked for all 4 models in Tests 1, 2, 4, 5, and 6**.
  - On real words, the exact phrasing `"Is X less like Y or Z?"` flipped cleanly on Gemma (`90.0%`) and Qwen (`70.0%`), but suffered 1-token negation blindness on Llama (`38.0%`) and Mistral (`13.0%`). Testing `"Which is less similar to X, Y or Z?"` jumped Qwen words-only from `70.0%` to `94.0%`. Therefore Test 1 runs **both** `"Is X less like Y or Z?"` (exact wording) **and** `"Which is less similar to X, Y or Z?"` alongside `"Is X more like Y or Z?"` and `"Which letter comes first, Y or Z?"` on the exact same vectors and rotations, and logs words-only scores for all 4 questions on all 4 models.

| Model | Locked `scale_mult` | Locked Test 1/2 Header | Words-Only `xyz_12` (`more` / `less` / `irrel_pair`) | Locked `between` (words raw/cal) | Locked `rank3` (words raw/cal) | Locked `analogy` (words paired) |
|---|---:|---|---|---|---:|---:|
| **Gemma-2-9B** | `0.5` | `xyz_12` | 98.0% / 90.0% / 51.0% | `chat_prefill_123` (60.0% / 76.7%) | `chat_rank6` (54.2% / 54.2%) | `chat_direct_12` (100.0%) |
| **Llama-3.1-8B** | `2.0` | `xyz_12` | 83.0% / 38.0% / 48.0% | `chat_123` (35.0% / 36.7%) | `chat_rank6_prefill` (39.6% / 50.0%) | `chat_xyz_12` (100.0%) |
| **Mistral-7B-v0.3** | `1.5` | `xyz_12` | 81.0% / 13.0% / 52.0% | `chat_prefill_123` (53.3% / 50.0%) | `chat_rank6_prefill` (35.4% / 25.0%) | `chat_xyz_12` (100.0%) |
| **Qwen2.5-7B** | `2.0` | `xyz_12` | 88.0% / 70.0% / 50.0% | `chat_prefill_123` (66.7% / 50.0%) | `chat_rank6` (60.4% / 58.3%) | `chat_xyz_12` (100.0%) |

## 3. Pre-Registered Tests (1–6)

1. **Test 1 (PRIMARY — Same Vectors & Rotations, Different Question):**
   - Dataset: FSD50K dev ($n = 100$ classes $\times 10$ trials/class $= 1{,}000$ trials/level on `L3_same_class` and `L1_identical`), both orders scored.
   - Four questions run on the **exact same rotated vectors and per-trial $Q$**: `more_like` (`"Is X more like Y or Z?"`), `less_like` (`"Is X less like Y or Z?"`), `less_similar` (`"Which is less similar to X, Y or Z?"`), and `irrelevant` (`"Which letter comes first, Y or Z?"`).
   - **Pass criterion:** On `L3_same_class`, `more_like` paired accuracy $> 50\%$ (95% CI $> 50\%$), `less_like` (and `less_similar`) flips to pick the farther item (`farther_paired` $> 50\%$, $\rho < 0$, positive flip rate), and `irrelevant` does not track cosine (`closer_paired` near $50\%$, $|\rho_{\text{irrel}}| \ll |\rho_{\text{more}}|$).
2. **Test 2 (10 Paraphrases, None Dropped):**
   - All 10 wordings (`P01_more_like` through `P10_nearest_neighbor`) on the exact same 1,000 FSD50K dev `L3_same_class` rotated trials, both orders. Report all 10 individually with 95% class-level CIs.
3. **Test 3 (Harder Relations on Made-Up Vectors with Known Geometry):**
   - `between_orth` ($\cos(a,b)=0.0$, 210 trials) & `between_geod` ($\cos(a,b)=0.3$, 210 trials), 3-way (chance `33.3%`).
   - `rank3` ($\cos(X,\cdot) = (0.90, 0.55, 0.15)$, 216 trials), 6-way (chance `16.7%`) + top-1 (chance `33.3%`) + Kendall's $\tau$.
   - `analogy_orth` & `analogy_signed` (200 trials each, both orders, strictly equidistant from $C$: $\cos(C, D_{\text{true}}) = \cos(C, D_{\text{foil}}) = 1/\sqrt{2}$, chance `50.0%`).
   - Every task paired against random-unit-vector `destroyed` control and exact CPU reference (`100%`).
4. **Test 4 (SongMAE Birdsong Redo, $n = 33$ classes, 1536-D):**
   - `same_bird_diff_rec`: query and different-recording match from `(bird b, syl s1)`, foil from `(bird b, syl s2 != s1)` (same bird, different recording).
   - `same_bird_same_rec`: foil from `(bird b, syl s2 != s1)` in the **exact same recording file** as query $X$ (hardest anti-shortcut control!).
   - Both orders, 10 trials/class = 330 trials/condition, reported side by side with `L1_identical`, `destroyed`, and CPU cosine.
5. **Test 5 (Scrambled Control Redo — Own Cosines):**
   - 1,000 FSD50K dev 3-random-class trials (`n = 100` classes), both orders. Save each scrambled triplet's own cosines $\cos(d_X, d_A)$ and $\cos(d_X, d_B)$ in the CSV, and test whether LLM choices track `own_cos_gap` (expected $> 50\%$ vs own cosine, $\rho > 0$) while remaining $\sim 50\%$ vs original destroyed labels.
6. **Test 6 (Mechanism in Gemma-2-9B — Split-Half Causal X-Swap Patching):**
   - Split the 100 FSD50K dev classes deterministically (`SEED + 6000`) into **50 discovery classes** and **50 held-out classes**.
   - Counterfactual `X`-swap pairs keep $Y$, $Z$, and $Q$ identical and swap only $X$ between `class(Y)` and `class(Z)`.
   - **Stage A (Discovery, 50 classes):** Layer-by-layer residual stream patching (42 layers $\times$ `{all_pos, pos_X, pos_YZ, pos_last}`).
   - **Stage B (Discovery, 50 classes):** Head-by-head pre-`o_proj` patching across all $42 \times 16 = 672$ heads; pick top-20 causal heads strictly on discovery classes.
   - **Stage C (Held-Out, other 50 classes):** Evaluate top-20 vs 10 independent matched same-layer random-20 draws on: (i) held-out `X`-swap patching sufficiency (200 pairs), (ii) held-out ABX zero-ablation necessity (500 `L3` + 500 `L1` trials, both orders), and (iii) ordinary text preservation (50 real-word ABX `more`/`less` + 50 ordinary 4-way MCQs).
