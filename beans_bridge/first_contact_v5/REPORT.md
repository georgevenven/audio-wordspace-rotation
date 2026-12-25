# first_contact_v5: final confirmation

**Question.** If only one word of the question changes ("more" → "less"), do frozen language models change their answer about the same foreign vectors?

**Answer.** Yes for Gemma, Mistral and Qwen, on sounds, birdsong and images. Llama does it on birdsong only, so it fails. When a model is asked just once, the effect is much smaller: 0–4 points from chance for Llama, 0–9 for Mistral.

- Three of four models pass the pre-registered test on all three datasets.
- Asked once, the best single result is Gemma's 71% (birdsong, "more"). Mistral passes on single answers too, but mostly by small margins.
- Gemma's 20 heads carry part of the **comparison** (24–39% of the more/less gap), not only its direction. Most of the ability survives without them.
- **Gemma was run twice.** A software bug made its first run invalid. The fix was pushed before the rerun; see "Gemma rerun".

![Minimal pair](fig_v5_minimal_pair.png)

## 1. Minimal pair (primary)

"Which is **more** similar to X, Y or Z?" / "Which is **less** similar to X, Y or Z?" Same vectors, same rotations, new clips. Scores are % choosing the match, so "more" should be above 50 and "less" below 50. A dataset passes if both 95% CIs clear 50; a model passes if all three datasets do.

| Model | Both orders | Asked once | Asked once, corrected |
|---|---|---|---|
| Gemma | **pass** (3/3) | **pass** (3/3) | **pass** (3/3) |
| Llama | fail (1/3) | fail (0/3) | fail (1/3) |
| Mistral (answer position) | **pass** (3/3) | **pass** (3/3) | **pass** (3/3) |
| Mistral (v3/v4 readout) | **pass** (3/3) | **pass** (3/3) | **pass** (3/3) |
| Qwen | **pass** (3/3) | **pass** (3/3) | **pass** (3/3) |

Llama answers "more" correctly everywhere, but "less" stays at 50% on FSD50K and images: it stops following similarity instead of reversing. On real words it does reverse (88% → 22%).

Cosine similarity computed directly on the same trials gets 77.1% (FSD50K), 96.9% (birdsong) and 95.3% (images). No model beats it. Mistral passes with either readout. Resampling the 11 birds instead of the 88 syllables does not change any birdsong verdict.

## 2. Real answers

- **Both orders:** the question is asked twice with Y and Z swapped, and the two answers' margins are combined. This was the v3/v4 headline score.
- **Asked once:** what the model answers to one question. Read this as the real accuracy.
- **Corrected:** asked once, after subtracting a bias toward "1" or "2" measured on 2,000 random-vector triplets and fixed before testing.

% choosing the match [95% CI over classes: 83, 88, 100]:

| Dataset | Model | Question | Both orders | Asked once | Asked once, corrected | Picks "1" |
|---|---|---|---|---|---|---|
| FSD50K | Gemma | more | 73.5 [70.1, 76.8] | 66.1 [63.6, 68.6] | 71.0 [68.3, 73.7] | 74% |
| FSD50K | Gemma | less | 29.0 [25.7, 32.5] | 45.5 [43.9, 47.0] | 33.0 [29.9, 36.0] | 11% |
| FSD50K | Llama | more | 66.6 [63.0, 70.2] | 53.5 [52.5, 54.5] | 61.6 [59.5, 63.8] | 4% |
| FSD50K | Llama | less | 49.4 [45.9, 52.9] | 50.0 [50.0, 50.0] | 49.5 [47.2, 51.7] | 0% |
| FSD50K | Mistral (answer position) | more | 62.5 [59.4, 65.7] | 51.8 [51.0, 52.6] | 58.7 [56.6, 60.8] | 97% |
| FSD50K | Mistral (answer position) | less | 34.2 [30.7, 37.7] | 44.6 [43.0, 46.2] | 41.7 [39.7, 43.6] | 89% |
| FSD50K | Mistral (v3/v4 readout) | more | 61.3 [58.2, 64.6] | 53.0 [51.9, 54.1] | 58.4 [56.2, 60.5] | 94% |
| FSD50K | Mistral (v3/v4 readout) | less | 40.7 [37.1, 44.3] | 46.9 [45.4, 48.4] | 45.1 [43.0, 47.0] | 84% |
| FSD50K | Qwen | more | 64.2 [60.7, 67.7] | 61.0 [58.2, 63.7] | 61.0 [58.2, 63.8] | 59% |
| FSD50K | Qwen | less | 39.3 [35.5, 43.0] | 45.9 [44.0, 47.8] | 42.2 [39.7, 44.6] | 24% |
| Birdsong | Gemma | more | 90.3 [88.3, 92.3] | 70.6 [68.6, 72.7] | 76.5 [74.4, 78.7] | 79% |
| Birdsong | Gemma | less | 15.3 [12.6, 18.2] | 40.2 [38.6, 41.7] | 19.5 [17.7, 21.4] | 28% |
| Birdsong | Llama | more | 77.6 [74.2, 81.0] | 50.7 [50.3, 51.1] | 64.3 [62.2, 66.4] | 1% |
| Birdsong | Llama | less | 35.9 [32.7, 39.1] | 50.0 [50.0, 50.0] | 44.1 [42.4, 45.9] | 0% |
| Birdsong | Mistral (answer position) | more | 74.4 [71.0, 77.7] | 52.6 [51.8, 53.3] | 67.0 [64.8, 69.2] | 97% |
| Birdsong | Mistral (answer position) | less | 30.3 [27.2, 33.6] | 49.7 [49.4, 49.9] | 40.0 [38.3, 41.6] | 100% |
| Birdsong | Mistral (v3/v4 readout) | more | 75.1 [71.8, 78.3] | 55.8 [54.5, 57.1] | 64.4 [62.3, 66.6] | 91% |
| Birdsong | Mistral (v3/v4 readout) | less | 37.6 [34.7, 40.6] | 48.2 [47.3, 49.0] | 43.9 [42.2, 45.5] | 96% |
| Birdsong | Qwen | more | 63.3 [60.0, 66.5] | 57.0 [55.6, 58.4] | 58.4 [56.6, 60.2] | 89% |
| Birdsong | Qwen | less | 38.5 [35.2, 41.8] | 46.0 [44.4, 47.7] | 46.0 [44.5, 47.5] | 78% |
| Images | Gemma | more | 80.2 [77.4, 83.1] | 67.8 [65.8, 69.7] | 78.2 [75.8, 80.6] | 79% |
| Images | Gemma | less | 22.2 [19.4, 25.0] | 48.0 [47.2, 48.6] | 26.2 [23.6, 28.8] | 2% |
| Images | Llama | more | 70.7 [67.7, 73.5] | 51.5 [51.0, 52.0] | 64.1 [62.0, 66.2] | 2% |
| Images | Llama | less | 49.6 [46.7, 52.4] | 50.0 [50.0, 50.0] | 52.2 [50.5, 54.0] | 0% |
| Images | Mistral (answer position) | more | 61.1 [58.3, 63.9] | 50.6 [50.2, 51.0] | 58.0 [55.9, 60.0] | 99% |
| Images | Mistral (answer position) | less | 32.4 [29.4, 35.3] | 40.9 [39.2, 42.5] | 37.1 [35.2, 39.1] | 83% |
| Images | Mistral (v3/v4 readout) | more | 61.3 [58.3, 64.2] | 51.4 [50.7, 52.0] | 57.0 [55.1, 58.9] | 97% |
| Images | Mistral (v3/v4 readout) | less | 38.4 [35.2, 41.6] | 43.0 [41.3, 44.7] | 41.9 [40.1, 43.6] | 76% |
| Images | Qwen | more | 67.0 [63.9, 70.1] | 63.1 [60.8, 65.5] | 64.8 [62.2, 67.5] | 66% |
| Images | Qwen | less | 41.1 [37.8, 44.4] | 45.3 [43.5, 47.1] | 42.6 [40.2, 45.0] | 20% |

For "less", accuracy is 100 minus the number shown.

- **Option bias hides much of the signal.** Llama almost always answers "2"; Mistral almost always answers "1". Gemma answers "2" to 72–98% of "less" questions.
- The random-vector correction recovers part of it with no real data: Gemma images "less" goes from 48.0 to 26.2, Mistral birdsong "more" from 52.6 to 67.0. It does little for Qwen, and it does not rescue Llama's "less" on FSD50K or images.
- **Mistral was read one token too early in v3 and v4.** It always outputs a bare space before its digit. Both readouts are shown; the conclusion is the same.

## 3. Gemma heads

Same 20 heads as v4, zero-ablated, against 10 draws of 20 random heads from the same layers. FSD50K uses only the 41 classes not used to choose the heads. Both-orders score:

| Dataset | Question | Intact | Top 20 removed | Random 20 removed (mean of 10) | Top 20 − random |
|---|---|---|---|---|---|
| FSD50K | more | 72.9 [67.6, 78.0] | 68.5 [63.4, 73.7] | 73.4 [68.6, 78.3] | -4.9 [-8.5, -1.3] |
| FSD50K | less | 26.3 [21.5, 31.2] | 33.9 [28.8, 38.8] | 27.4 [22.6, 32.3] | 6.5 [2.9, 10.0] |
| Birdsong | more | 90.3 [88.3, 92.3] | 79.4 [76.6, 82.3] | 88.8 [86.8, 90.8] | -9.4 [-12.2, -6.8] |
| Birdsong | less | 15.3 [12.6, 18.2] | 24.1 [21.0, 27.4] | 15.8 [13.4, 18.4] | 8.2 [5.0, 11.5] |
| Images | more | 80.2 [77.4, 83.1] | 68.4 [65.1, 71.7] | 80.8 [78.2, 83.4] | -12.4 [-15.3, -9.4] |
| Images | less | 22.2 [19.4, 25.0] | 33.0 [30.3, 35.6] | 22.4 [19.7, 25.2] | 10.6 [8.0, 13.2] |

**Verdict by the pre-registered table: comparison, on all three datasets and all three scores.** "More" falls and "less" rises toward 50, and "less" never crosses above 50, which is what a direction-only role would look like.

How much: the more/less gap shrinks from 46.0 to 34.6 points on FSD50K (25% lost), 73.0 to 55.3 on birdsong (24%) and 58.4 to 35.4 on images (39%). On every dataset the loss is larger than for any of the 10 random draws. So these heads contribute; they are not "the" comparison circuit.

They also affect which option Gemma prefers. Without them it answers "2" to 99–100% of "less" questions, so its single answers to "less" drop to chance:

| Dataset | Question | Intact, once | Top 20, once | Random, once | Intact, corrected | Top 20, corrected | Random, corrected |
|---|---|---|---|---|---|---|---|
| FSD50K | more | 67.2 | 59.4 | 66.7 | 70.8 | 51.8 | 70.0 |
| FSD50K | less | 44.5 | 50.0 | 43.1 | 32.8 | 50.0 | 33.4 |
| Birdsong | more | 70.6 | 57.2 | 68.5 | 76.5 | 52.0 | 75.0 |
| Birdsong | less | 40.2 | 49.9 | 35.5 | 19.5 | 50.0 | 20.6 |
| Images | more | 67.8 | 54.9 | 66.3 | 78.2 | 50.1 | 77.1 |
| Images | less | 48.0 | 50.0 | 47.0 | 26.2 | 50.0 | 30.1 |

The corrected columns use the intact model's bias, as locked in advance. That bias no longer fits the ablated model, so their collapse to 50 mostly reflects a changed option bias. The both-orders score is the fair one here.

Side checks: ordinary multiple-choice questions are unaffected (94% intact, 96% ablated). On real words, "more" is intact (98% → 100%) but "less" weakens (2% → 32% choosing the match). For words, then, the damage is mainly to "less".

## 4. Asked-once scores for v3 and v4

All 543 saved cells were recomputed: [V3_V4_ASKED_ONCE.md](V3_V4_ASKED_ONCE.md) (also as CSV). Main rows, % correct, asked once / both orders:

| Result (asked once / both orders) | Gemma | Llama | Mistral | Qwen |
|---|---|---|---|---|
| v3 FSD50K, identical clip | 91.12 / 95.50 | 97.17 / 98.65 | 52.33 / 97.65 | 61.72 / 63.80 |
| v3 FSD50K, same class | 63.10 / 72.35 | 67.97 / 69.75 | 50.52 / 66.50 | 57.33 / 60.40 |
| v3 birdsong, same syllable | 61.40 / 92.65 | 80.66 / 84.41 | 50.29 / 86.18 | 46.69 / 46.32 |
| v3 images, same class | 65.00 / 81.30 | 71.20 / 75.50 | 50.20 / 71.10 | 56.25 / 55.50 |
| v3 text encoder, same class | 65.50 / 87.90 | 77.05 / 82.30 | 50.60 / 86.30 | 59.45 / 60.80 |
| v4 "Is X more like Y or Z?" | 64.00 / 70.55 | 52.08 / 64.25 | 51.40 / 66.40 | 60.68 / 62.75 |
| v4 "less similar" (scored on the farther clip) | 55.57 / 69.35 | 49.95 / 53.65 | 53.52 / 60.35 | 55.32 / 60.35 |
| v4 "Is X less like Y or Z?" (scored on the farther clip) | 43.38 / 36.15 | 49.90 / 41.30 | 49.75 / 35.15 | 49.98 / 41.15 |
| v4 birdsong, foil from same recording | 64.85 / 89.85 | 50.68 / 78.33 | 50.61 / 75.45 | 57.42 / 62.88 |
| v4 analogy | 57.50 / 57.75 | 51.12 / 63.25 | 50.25 / 61.25 | 44.25 / 43.75 |

- **Mistral's v3 and v4 same-class results are about 50–54% when asked once.** The headline 60–86% exist only after combining two orders (and with the early readout).
- **Llama's v4 results are about 50–52% asked once.** In v3, with a different prompt, its single answers were good (68–81%).
- Gemma's and Qwen's single answers are above chance on most rows but usually lower than the headline. Qwen's v3 birdsong was at chance on both scores.
- The random-vector correction cannot be given for v3/v4: it needs new runs.

## The strongest argument against this

**The models may be reporting a similarity signal whose sign depends on the wording, without understanding the question or the vectors.**

1. **The flip depends on the phrase.** In v4, "Is X *less like* Y or Z?" did not flip any model: on same-class sounds all four still chose the match (Gemma 63.8%, Llama 58.7%, Mistral 64.8%, Qwen 58.8%). v5 uses the one "less" wording that had worked, tested against a single "more" wording.
2. **Similarity leaks into unrelated questions.** In v4, asked which *letter comes first*, Mistral still chose the match 63.0% of the time and Qwen 57.1%.
3. **Attention can compute this almost for free.** Rotation preserves dot products, and attention is built on dot products. The encoder has already done the hard part, and plain cosine on the CPU is better in every case.
4. **Real answers are weak.** The combined score needs access to logits and two presentations. A user asking Llama once would see almost nothing, and little from Mistral.

What the data do support: with vectors, rotations and layout fixed, one word changes how three of four models use similarity, across three unrelated encoders. That is a claim about routing a similarity signal by instruction, not about understanding sounds.

Other limits:
- Clips are new, but classes and 10 of the 11 birds are not.
- Zeroing heads pushes the model off its normal operating range.
- One prompt layout and one injection scale per model, both chosen in earlier rounds.

## Gemma rerun

In the first run Gemma was at chance everywhere (both-orders "more" 50.8 / 46.8 / 53.6, "less" 55.3 / 56.2 / 50.9 on FSD50K / birdsong / images). The installed transformers version applies Gemma's ×60 embedding scaling to words but no longer to injected vectors, so Gemma received vectors about 60 times too small.

The problem was noticed because of the bad result, so the fix was tested on something else:
- Injecting a word's own embedding now reproduces the plain text prompt exactly, for every model.
- Rescoring 200 saved v4 trials reproduces v4's margins: correlation 0.9995 for Gemma, 0.998 Qwen, 0.994 Mistral, 0.928 Llama. Llama's margins on that question are tiny, so small numerical differences weigh more. The Llama and Mistral replays were done after the amendment.

The amendment, the new calibration and the invalid logits (`INVALID_unscaled_*`) were pushed before the rerun. Trials, rotations, heads and pass rules did not change. The other three models have no such scaling and were not rerun. An earlier launch of all models crashed on a plotting import before scoring anything.

## Checks

- An independent script recomputed all 408 result cells from the raw logits: largest difference 0.005 points, which is rounding (`verify_v5.py`).
- Trials are identical across models, questions and ablations.
- Every logit is in `per_trial_*.csv`.

Protocol: commit `a1635f5`. Amendment: commit `8a32673`.
