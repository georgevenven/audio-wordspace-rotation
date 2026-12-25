# first_contact_v5: final confirmation. Protocol

Pushed before any test vector was scored by any model. Vectors were extracted, compared with cosine on the CPU, and checked for overlap; the language models have so far seen only random vectors and real words in v5.

Carried over from v3/v4: no fitted map, no pairs, no examples, one fresh random rotation per trial, injection scales locked earlier on generated data (Gemma 0.5, Llama 2.0, Mistral 1.5, Qwen 2.0), same prompt header, same word subspace. Every logit is saved. n = classes; 95% CIs from 10,000 class-level bootstrap resamples. Every arm is reported.

## Models
Gemma-2-9B, Llama-3.1-8B, Mistral-7B-v0.3, Qwen2.5-7B (instruct versions, frozen).

## Trials (`v5_core.build_trials`, seed 20261228)
| Dataset | Encoder | Trials | Classes | Match | Foil | Cosine on CPU |
|---|---|---|---|---|---|---|
| FSD50K | Dasheng | 830 | 83 | same class | different parent class | 77.1% |
| Birdsong | SongMAE | 880 | 88 syllables, 11 birds | same syllable, another recording | other syllable, same bird, same recording as X | 96.9% |
| CIFAR-100 images | DINOv2 | 1,000 | 100 | same class | other class | 95.3% |

All clips are new relative to v3/v4: unused FSD50K files, new recordings (one new bird), CIFAR-100 training images. New FSD50K files with cosine ≥ 0.99 to an old clip were dropped. Classes, and 10 of the 11 birds, are not new.

## Test 1 (PRIMARY): minimal pair
"Which is **more** similar to X, Y or Z?" / "Which is **less** similar to X, Y or Z?" One word differs. Vectors, rotations and orders are identical for the two questions and for all models.

The score is always P(choose the match).
- **Dataset pass:** "more" CI entirely above 50% and "less" CI entirely below 50%.
- **Model pass:** all three datasets pass, on the paired (both-orders) score, as in v3/v4.
- The same verdict is computed and reported for the two asked-once scores below. A model that passes only on the paired score will be described that way.
- Birdsong also gets a bird-level bootstrap (11 birds) as a sensitivity check.

## Test 2: real answers
Reported side by side everywhere:
1. **both orders**: margin averaged over the two presentations (Y/Z swapped).
2. **asked once**: "1" vs "2" from a single presentation, averaged over the two orders.
3. **asked once, corrected**: as 2, after subtracting a fixed option bias.

The bias is the median of logit(1) − logit(2) over 2,000 random-vector triplets, per model × question × vector size. No real data. Values are fixed in `calib_*.json`:

| Model | more, 768-d | less, 768-d | more, 1536-d | less, 1536-d |
|---|---|---|---|---|
| Gemma | +10.85 | −9.31 | +10.93 | −9.46 |
| Llama | −0.90 | −0.94 | −1.03 | −1.01 |
| Mistral (v3/v4 readout) | +2.34 | +0.50 | +2.25 | +0.72 |
| Mistral (answer position) | +4.28 | +2.04 | +4.25 | +2.85 |
| Qwen | +1.49 | −1.58 | +1.31 | −0.80 |

We also report how often the model picks option 1, and how often "1" or "2" is the top token of the whole vocabulary.

**Problem found during calibration.** Mistral always says a bare space token first and the digit second (2,000 of 2,000 random triplets, 100 of 100 word prompts). v3 and v4 read its options at the first position, where the digit is never the top token. v5 scores Mistral both ways: `intact` (v3/v4 readout) and `intact_answer` (after the space, where the digit is always the top token). **Mistral passes only if both readouts pass**; if they disagree, that is the result. Its "real answer" score is the `intact_answer` one.

## Test 3: Gemma heads
Zero-ablate the same top 20 heads as v4, and the same 10 draws of 20 random heads from the same layers. The heads were chosen in v4 on 50 discovery classes, so FSD50K uses only the 41 other classes, with foils from that half too. Birdsong and images use all classes.

Decision per dataset, on the both-orders score. "Falls" and "rises" mean the paired CI of top-20 minus the mean of the random draws excludes 0:

| "more" | "less" | Verdict |
|---|---|---|
| falls | rises, CI not entirely above 50% | **comparison** |
| does not fall | CI entirely above 50% (answers the opposite question) | **direction only** |
| falls | CI entirely above 50% | mixed |
| does not fall | rises, not above 50% | less-only loss |
| falls | does not rise | more-only loss |
| does not fall | does not rise | neither |

"Comparison" means the heads contribute to it. How much of it is lost is reported separately. Side checks: rank correlation of margin with cosine gap, the two questions on real words, and 50 ordinary multiple-choice questions.

## Test 4: asked-once scores for v3 and v4
Recomputed from the saved logits, no new runs (`recompute_v3_v4.py`, `v3_v4_asked_once.csv`). Already done; 779 cross-checks against the saved columns agree to within rounding. v3/v4 did not save random-vector bias runs, so the corrected score cannot be given for them.

## Differences from v4
Option logits are read out in float32 (bfloat16 made ties); Mistral has the second readout.

## Stop rule
`run_tests.py` runs once per model. `analyze.py` was written before the tests and checked on fake data with a planted answer. A crash may be rerun with the same trials; any such rerun is reported. No other tests follow.
