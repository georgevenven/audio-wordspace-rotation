# What can Astra infer from eight numbers about an audio embedding?

**Counterfactual edits gave the best accuracy on both encoders.** Perch went from 57.1% with synthetic directions to 70.8% with edits. SongMAE went from 58.1% to 65.0%. Giving Astra both sets of scores did not improve either point estimate. Eight direct acoustic measurements reached 64.0%. The case for neural features is stronger for Perch than for SongMAE in this experiment.

[Interactive results](comparison.html) · [Individual predictions and targets](scored.csv) · [Frozen protocol](protocol.md) · [Full metrics and paired intervals](summary.json) · [Exploratory analyses](diagnostics.json)

## Design

Eight independent calls to GPT-6.3 Astra at low reasoning, default service tier. Each call saw the same 480 questions in the same order, with the requested animal and anonymous numeric evidence. There were no worked examples, label quotas, model names, spectrograms, species predictions or audio files in the prompts. The two encoders stayed frozen. No audio-to-language adapter or decision threshold was fit. [Perch 2.0 was trained for species classification](https://arxiv.org/pdf/2508.04665#page=1). This tests transfer without additional training. It cannot establish that the underlying representations were learned without supervision.

The sample comes from the [pinned BEANS-Next release](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1). Each of the four tasks has 60 positive and 60 negative iNaturalist recordings. There are 480 distinct recordings and 270 focal species. A separate 128-recording pool sets the centering and deciles without its labels. We restricted observation creation dates to April 1, 2025 or later and excluded files previously shown in selected prompt panels. Earlier experiments used this benchmark, including some of these files in unlabeled graphs. The date filter cannot certify absence from pretraining. [Selection code](choose.py) and [sample counts](strata.json) document the restrictions.

A fixed procedure chose one excerpt from the first ten seconds of each file. 440 lasted five seconds and 40 were shorter, down to 1.5 seconds. Every condition used the same excerpts. The model rated presence from 0 to 9. Ratings of 5 or above counted as Yes. No ranking quota or post-hoc calibration was applied. The sample, prompts, features, decoding, scoring and planned contrasts were [hashed](locked.sha256) before inference. The target join came after saving all [blind decisions](blind.csv).

### What the numbers mean

1. **Directions** average the embedding difference between matched pairs of synthetic sounds, then project a field recording onto that direction. Each of eight axes used 32 pairs. The contrasts encode register, tonality, harmonics, rising contour, pitch variation, pulse rate, timing regularity and note length.
2. **Edits** measure how much a recording's embedding changes under time reversal, shuffling 50 ms blocks, leveling the amplitude envelope, raising pitch 20%, or removing one of four bands below 1, from 1–2, from 2–4 and above 4 kHz. The measure is cosine distance. Shuffling uses a matched boundary-fade control. Other edits can introduce artifacts.
3. **Both** gives Astra all 16 scores. The untrained log-mel control uses both types of probe. The direct control gives measured frequency percentiles, tonal concentration, frequency slope, activity, burst count and duration. Only the embedding and log-mel probes use deciles.

[Perch directions prompt](inputs/n54.txt) · [Perch edits prompt](inputs/p37.txt) · [SongMAE joint prompt](inputs/r19.txt) · [Direct control](inputs/x75.txt)

## Results

Task columns and the mean show percent accuracy. Mean AUROC averages within-task positive versus negative rankings, giving half credit for ties. Sensitivity and specificity use the original cutoff. All eight prompts returned 480 valid ratings on the first attempt.

| Input | Correct | Birds | Amphibians | Insects | Mammals | Mean | AUROC | Sens. | Spec. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Perch directions | 274 | 54.2 | 70.0 | 52.5 | 51.7 | 57.1 | 0.588 | 51.7 | 62.5 |
| **Perch edits** | **340** | **79.2** | **79.2** | 70.0 | 55.0 | **70.8** | **0.768** | 77.5 | 64.2 |
| Perch both | 330 | 72.5 | **79.2** | 65.8 | 57.5 | 68.8 | 0.747 | 70.0 | 67.5 |
| SongMAE directions | 279 | 56.7 | 61.7 | 58.3 | 55.8 | 58.1 | 0.623 | 49.2 | 67.1 |
| SongMAE edits | 312 | 70.0 | 75.8 | **70.8** | 43.3 | 65.0 | 0.696 | 61.7 | 68.3 |
| SongMAE both | 301 | 59.2 | 70.0 | 65.8 | 55.8 | 62.7 | 0.672 | 55.8 | 69.6 |
| Log-mel both | 283 | 54.2 | 70.0 | 60.8 | 50.8 | 59.0 | 0.625 | 48.8 | 69.2 |
| Direct measurements | 307 | 64.2 | 72.5 | 60.8 | **58.3** | 64.0 | 0.723 | 60.8 | 67.1 |

The fixed 2 kHz median-dominant-frequency rule scored 63.3% on birds and 60.8% on amphibians, 149 of 240 overall. It has no predictions for the other tasks.

### Paired differences

Gains and losses count clips where only the first or second condition was correct. Intervals are pointwise 95% percentile intervals from 20,000 paired resamples of focal species shared across tasks. They reflect sampling variation conditional on the eight batches. They do not include variation between independent Astra calls or adjust for multiple comparisons.

| First minus second | Gained | Lost | Difference in points | 95% interval |
|---|---:|---:|---:|---:|
| Perch edits minus directions | 125 | 59 | +13.75 | +8.19 to +19.03 |
| SongMAE edits minus directions | 109 | 76 | +6.88 | +0.84 to +13.00 |
| Perch both minus edits | 36 | 46 | −2.08 | −5.79 to +1.75 |
| SongMAE both minus edits | 63 | 74 | −2.29 | −7.27 to +2.77 |
| Perch both minus log-mel both | 108 | 61 | +9.79 | +4.69 to +14.90 |
| SongMAE both minus log-mel both | 51 | 33 | +3.75 | −0.06 to +7.67 |
| Perch edits minus direct, exploratory | 89 | 56 | +6.88 | +1.86 to +11.73 |
| SongMAE edits minus direct, exploratory | 68 | 63 | +1.04 | −3.73 to +5.75 |

The [preselected comparisons](contrasts.json) include both versus direct. We added edits alone versus direct after scoring. Log-mel was tested only in the joint condition, so its score cannot isolate the effect of the encoder for edits alone.

### Limits on interpretation

- **Negative examples are skewed.** Birds are the focal animal in 59 of 60 amphibian negatives, 56 of 60 insect negatives and 58 of 60 mammal negatives. Learning to recognize birds can help on several tasks. There are only seven non-bird negatives across those three tasks. A stronger test would balance the competing animal groups.
- **Mammals are unresolved.** Perch edits found 34 of 60 mammal positives and rejected 32 of 60 negatives. SongMAE edits found 24 and rejected 28. Direct measurements performed best here but scored only 58.3%.
- **One batch per condition.** The model could use the other rows in its prompt. Correct formatting does not guarantee that every row was interpreted independently. The sample and excerpt rules differ from earlier graph experiments and published full-split evaluations. These scores do not establish a win over a benchmark system.

## Follow-up checks on saved data

These exploratory diagnostics used no further model calls or fitted predictors.

**Does the signal survive similar dominant frequency?** Within each task, compare all positive-negative pairs whose median dominant frequencies are within one semitone. Of the 480 clips, 392 contribute to 533 pairs. Pairs can share recordings. Each task has equal weight and ties receive half credit. This is a conditional ranking measure, distinct from accuracy. See [diagnostics](diagnostics.json) for half-semitone and two-semitone checks.

| Input | Birds | Amphibians | Insects | Mammals | Matched mean AUROC |
|---|---:|---:|---:|---:|---:|
| Perch directions | 0.568 | 0.651 | 0.572 | 0.415 | 0.552 |
| Perch edits | 0.836 | 0.828 | 0.774 | 0.485 | 0.730 |
| SongMAE directions | 0.616 | 0.752 | 0.698 | 0.523 | 0.647 |
| SongMAE edits | 0.692 | 0.815 | 0.808 | 0.323 | 0.660 |
| Direct measurements | 0.808 | 0.706 | 0.720 | 0.627 | 0.715 |

On these pairs, Perch edits exceed Perch directions by 0.179, with a paired interval of +0.078 to +0.276. The difference from direct measurements is only +0.015, with an interval of −0.078 to +0.108. This check leaves the incremental value of neural features over direct acoustics uncertain.

**Do the directions transfer?** Each frozen encoder ordered all 128 held-out synthetic pairs correctly, including 16 pitch pairs with a fivefold change. Log-mel got 108 of 128. In a harder check on real audio, the pitch direction increased after a 20% upward shift for 346 of 480 Perch clips and 192 of 480 SongMAE clips. The measured dominant frequency itself increased on 390. Among those 390 it was 279 and 175 respectively. The much smaller manipulation, synthesis differences and pitch-shifting artifacts all limit interpretation. [Per-clip values](pitch_shift.csv) · [Feature checks](embedding_checks.json)

**Does a simple frequency rule suffice?** For birds, subtract the two low-band removal deciles from the two high-band deciles. Reverse the sign for amphibians. On those two tasks the Perch rule had 0.755 mean AUROC, versus 0.851 for Astra with all eight Perch edits. The equivalents for SongMAE were 0.569 and 0.787. This compares a four-number rule with an eight-number model input. It cannot tell us whether Astra needed the time and pitch edits. [Band rule](band_rule.json)

**Best next experiment.** Compare the four band removals alone with the four other edits alone on the same recordings, and include log-mel edits alone as the untrained control. Balance the non-target animals independently of the requested animal. That would test whether the useful information comes from frequency sensitivity, higher-order temporal structure or an interaction.

## Verification and replay

Run `python3 -I -B review.py` in the unpacked folder with Python 3.10 or later. This portable check needs only the standard library and reads no external files. It checks the hashes, decile rows, raw ratings, answers, task metrics, paired gains and losses, and matched-frequency rankings against the packaged data. It trusts the saved gold labels. [Audit](audit.json) and [request settings](requests.json) document eight first responses with one assigned file read each. The decoder ignores Unicode formatting characters, including two zero-width spaces in one saved response.

The original workspace also supports `bash rescore.sh`. This replays prompt construction, decisions, the pinned metadata join, the official scorer, bootstrap, diagnostics, chart and portable checks. It depends on the existing sibling data and packages. All 3,840 model decisions and 240 pitch-rule decisions agreed with the official evaluator. The full rescore matched the saved hashes.

The archive includes prompts, replies, numeric features, scripts, labels, scores and checks. Audio, model weights, the official package and intermediate encoder outputs remain outside it. [Reproduction notes](reproduction.md) list the dependencies. No additional model calls are required for checking scores.
