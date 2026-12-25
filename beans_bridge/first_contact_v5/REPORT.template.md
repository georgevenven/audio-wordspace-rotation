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

{{VERDICT}}

Llama answers "more" correctly everywhere, but "less" stays at 50% on FSD50K and images: it stops following similarity instead of reversing. On real words it does reverse (88% → 22%).

Cosine similarity computed directly on the same trials gets 77.1% (FSD50K), 96.9% (birdsong) and 95.3% (images). No model beats it. Mistral passes with either readout. Resampling the 11 birds instead of the 88 syllables does not change any birdsong verdict.

## 2. Real answers

- **Both orders:** the question is asked twice with Y and Z swapped, and the two answers' margins are combined. This was the v3/v4 headline score.
- **Asked once:** what the model answers to one question. Read this as the real accuracy.
- **Corrected:** asked once, after subtracting a bias toward "1" or "2" measured on 2,000 random-vector triplets and fixed before testing.

% choosing the match [95% CI over classes: 83, 88, 100]:

{{MAIN}}

For "less", accuracy is 100 minus the number shown.

- **Option bias hides much of the signal.** Llama almost always answers "2"; Mistral almost always answers "1". Gemma answers "2" to 72–98% of "less" questions.
- The random-vector correction recovers part of it with no real data: Gemma images "less" goes from 48.0 to 26.2, Mistral birdsong "more" from 52.6 to 67.0. It does little for Qwen, and it does not rescue Llama's "less" on FSD50K or images.
- **Mistral was read one token too early in v3 and v4.** It always outputs a bare space before its digit. Both readouts are shown; the conclusion is the same.

## 3. Gemma heads

Same 20 heads as v4, zero-ablated, against 10 draws of 20 random heads from the same layers. FSD50K uses only the 41 classes not used to choose the heads. Both-orders score:

{{HEADS}}

**Verdict by the pre-registered table: comparison, on all three datasets and all three scores.** "More" falls and "less" rises toward 50, and "less" never crosses above 50, which is what a direction-only role would look like.

How much: the more/less gap shrinks from 46.0 to 34.6 points on FSD50K (25% lost), 73.0 to 55.3 on birdsong (24%) and 58.4 to 35.4 on images (39%). On every dataset the loss is larger than for any of the 10 random draws. So these heads contribute; they are not "the" comparison circuit.

They also affect which option Gemma prefers. Without them it answers "2" to 99–100% of "less" questions, so its single answers to "less" drop to chance:

{{HEADS_ONCE}}

The corrected columns use the intact model's bias, as locked in advance. That bias no longer fits the ablated model, so their collapse to 50 mostly reflects a changed option bias. The both-orders score is the fair one here.

Side checks: ordinary multiple-choice questions are unaffected (94% intact, 96% ablated). On real words, "more" is intact (98% → 100%) but "less" weakens (2% → 32% choosing the match). For words, then, the damage is mainly to "less".

## 4. Asked-once scores for v3 and v4

All 543 saved cells were recomputed: [V3_V4_ASKED_ONCE.md](V3_V4_ASKED_ONCE.md) (also as CSV). Main rows, % correct, asked once / both orders:

{{OLD}}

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
