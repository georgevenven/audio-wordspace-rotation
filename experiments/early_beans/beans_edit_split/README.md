# Which changes to a recording help Astra identify its animal?

**Adding the three timing measurements to the four band measurements raised Perch accuracy by 11.46 points.** The change corrected 70 mistakes and introduced 15. Birds and insects accounted for 51 of the 55 additional correct answers. SongMAE gained 5.63 points, with greater uncertainty.

**The experiment also exposed a shortcut.** A rule using just two Perch scores answered 358 of 480 questions correctly. The best Astra prompt answered 357. The rule ignores which non-bird the question names. Its performance puts a limit on what this panel alone can establish about general audio-language alignment.

[Interactive comparison](comparison.html) · [Frozen analysis plan](protocol.md) · [Every rating and label](scored.csv) · [All comparisons](summary.json) · [Offline checks](reproduction.md)

## What went to Astra

Eight independent GPT-6.3 Astra calls used low reasoning and the default service tier. Each saw one anonymous text prompt with 480 rows. The prompts gave the question and a few digits, with the meaning of each column. They contained no audio, spectrograms, species scores, recording IDs, solved examples or class quotas. We made no weight updates, fit no adapter and used the same cutoff of 5 on the 0–9 rating scale throughout. The [request audit](audit.json) documents one intact file read and 480 valid ratings per call. No retries. The estimated new prompt text totaled 52,946 tokens, excluding model and tool overhead.

Every digit records how much a frozen embedding changed under an edit, relative to 128 other recordings. It is the decile of the cosine distance. A 9 means the change was in the highest tenth. The input builder preserved the old task order, recordings, examples, scales and text. It dropped the excluded columns and their definitions.

- **Bands** removed one of four frequency ranges at a time. The ranges are below 1 kHz, 1–2 kHz, 2–4 kHz and above 4 kHz. [Perch prompt](inputs/u43.txt)
- **Timing** reversed time, shuffled 50 ms pieces and flattened the amplitude envelope. The shuffle used a matched fade control. These edits can affect spectra and introduce artifacts too. [Perch prompt](inputs/w35.txt)
- **Bands + timing** showed all seven. The three timing values were followed by the four frequency values. [Perch prompt](inputs/a57.txt)
- **All eight** added the earlier 20% upward pitch shift. We reused the old Perch, SongMAE and direct-measurement answers. The log-mel control used the same edits, summaries and weights as SongMAE with no learned encoder. Two log-mel calls tested bands and timing separately. No seven-edit log-mel prompt was run.

We reused the same 480 previously scored iNaturalist excerpts from the [pinned BEANS-Next release](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1). The sample contains 270 focal species, 60 positives and 60 negatives per task and one question per clip. Each excerpt is at most five seconds. This is a paired ablation on familiar data. It is not a full benchmark score. See the [original protocol](previous/protocol.md) for selection and processing.

## Results on the 480 original recordings

All task values are percent correct. Each task has equal weight in the mean. The last two columns average within-task AUROC, giving half credit to tied ratings. Matched AUROC uses only positive-negative pairs within one semitone of median dominant frequency.

| Evidence | Correct | Birds | Amphibians | Insects | Mammals | Mean | AUROC | Matched |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Perch bands | 302 | 52.5 | 77.5 | 60.8 | **60.8** | 62.9 | 0.660 | 0.595 |
| Perch timing | 335 | **82.5** | 70.0 | **80.8** | 45.8 | 69.8 | 0.737 | 0.746 |
| **Perch bands + timing** | **357** | 78.3 | **83.3** | 77.5 | 58.3 | **74.4** | **0.789** | **0.759** |
| Perch all eight, earlier | 340 | 79.2 | 79.2 | 70.0 | 55.0 | 70.8 | 0.768 | 0.730 |
| SongMAE bands | 280 | 65.0 | 59.2 | 60.0 | 49.2 | 58.3 | 0.616 | 0.534 |
| SongMAE timing | 299 | 70.0 | 61.7 | 70.0 | 47.5 | 62.3 | 0.652 | 0.639 |
| SongMAE bands + timing | 307 | 73.3 | 65.8 | 70.8 | 45.8 | 64.0 | 0.669 | 0.593 |
| SongMAE all eight, earlier | 312 | 70.0 | 75.8 | 70.8 | 43.3 | 65.0 | 0.696 | 0.660 |
| Log-mel bands | 260 | 49.2 | 64.2 | 60.0 | 43.3 | 54.2 | 0.586 | 0.533 |
| Log-mel timing | 253 | 57.5 | 42.5 | 69.2 | 41.7 | 52.7 | 0.560 | 0.543 |
| Direct measures, earlier | 307 | 64.2 | 72.5 | 60.8 | 58.3 | 64.0 | 0.723 | 0.715 |

### Four primary comparisons

A gain means only the first condition was correct. A loss means only the second was correct. Intervals resample all recordings of a focal species together, across tasks and conditions, in 20,000 paired bootstrap draws. The wider column uses 98.75% limits to account for the four planned comparisons. These intervals are conditional on one call per condition. They do not cover the variability of another model run.

| First minus second | Gains | Losses | Points | 95% interval | Adjusted interval |
|---|---:|---:|---:|---:|---:|
| Perch bands − timing | 85 | 118 | −6.88 | −12.99 to −0.71 | −14.54 to +0.92 |
| **Perch both − bands** | **70** | **15** | **+11.46** | **+7.60 to +15.25** | **+6.55 to +16.42** |
| SongMAE bands − timing | 105 | 124 | −3.96 | −10.41 to +2.63 | −12.15 to +4.53 |
| SongMAE both − bands | 70 | 43 | +5.63 | +1.26 to +10.00 | −0.04 to +11.17 |

Only the Perch gain from adding timing clears zero after adjustment. Perch timing alone scored higher than bands alone on birds and insects, but lower on amphibians and mammals. The seven-edit prompt exceeded timing alone by 4.58 points overall, with a nominal 95% interval from −0.72 to +9.89. The benefit of adding bands to timing remains uncertain.

### Where the information came from

- **Perch gains by task.** Adding timing to bands yielded 31 extra correct bird answers, 7 amphibian, 20 insect and 3 fewer mammal answers. Timing alone ranked birds and insects well, with AUROC of 0.897 and 0.909 respectively. Mammal AUROC was 0.419.
- **A learned representation helped with the timing edits.** On the same three edits, Perch exceeded untrained log-mel by 17.08 points and SongMAE by 9.58. The corresponding nominal 95% intervals were +10.47 to +23.30 and +3.99 to +14.82. These comparisons do not isolate temporal reasoning from spectral changes induced by the edits. [Perch was trained with species labels](https://arxiv.org/pdf/2508.04665#page=1). Its species output was hidden here.
- **Matching dominant frequency.** Across 533 pairs from 392 distinct clips, the Perch gain from adding timing was +0.164 AUROC, with a nominal interval from +0.093 to +0.242. Pairs may share clips. The bootstrap weights both sides of every pair by species. Matching one frequency statistic cannot account for all spectral information.
- **Direct acoustic measurements.** Perch with seven edits beat direct measurements by 10.42 points, 95% interval +5.38 to +15.27. Its advantage on the matched ranking measure was +0.044, interval −0.039 to +0.130. SongMAE with seven edits had exactly the same number correct as the direct control, with lower AUROC.
- **Pitch shift.** The old eight-edit result was 3.54 points lower for Perch and 1.04 higher for SongMAE than the new seven-edit result. Since each result came from one call, this comparison also reflects run variation.
- **Repeated evidence.** Within each task, 34 sets of repeated band-only patterns across Perch and SongMAE received consistent binary answers. Of 100 repeated timing patterns, 97 received consistent answers. This is a check within batches, not a replication between batches.

## Why a bird detector can do well here

The non-bird questions contain 173 bird recordings among 180 negatives. The breakdown is 59 of 60 amphibian negatives, 56 of 60 insect negatives and 58 of 60 mammal negatives. A detector can earn credit on all three tasks by responding to birds. It has very few chances to confuse two non-bird classes on the negative side.

After seeing the scores, we checked the three individual timing deciles, the sum of reversal and shuffle, and the sum of all three. The strongest Perch result in this set uses **reversal + shuffle ≥ 9** as a bird indicator. For any non-bird question it simply gives the opposite answer. It has no way to distinguish a frog from an insect or a mammal. This rule is an exploratory diagnostic selected on the panel. It is not a preselected rival model.

| Perch evidence | Correct | Birds | Amphibians | Insects | Mammals | Mean | AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Two-edit rule | 358 | 80.0 | 73.3 | 81.7 | 63.3 | 74.6 | 0.828 |
| Astra with seven edits | 357 | 78.3 | 83.3 | 77.5 | 58.3 | 74.4 | 0.789 |

The two methods disagree on 109 questions. The rule alone was correct 55 times and Astra alone 54 times. Astra's timing-only ratings correlated strongly with the unsigned reversal-plus-shuffle score on birds and inversely on insects, with Spearman correlations +0.978 and −0.935. We cannot infer that Astra used this rule. [All five exploratory rules](rule_panel.json)


**Is there any signal beyond that shortcut?** In an exploratory check we paired positive and negative clips with exactly the same Perch reversal-plus-shuffle total and the same task. The rule ties on every pair by construction. On 546 pairs spanning 333 clips, the seven-edit Astra result reached 0.620 mean AUROC, with a nominal species-bootstrap interval of 0.525 to 0.707. The direct acoustic control reached 0.623. The neural input carried information beyond the shortcut, but on this comparison it gave no clear improvement over conventional acoustic features. [Matched analysis](same_sum.json)

## How well does the shortcut transfer?

We fixed the two-decile rule and applied it locally to the remaining eligible audio, with no further language model calls. The original 480 recordings, all 128 calibration files and 11 files under one second were excluded. The 3,114 remaining excerpts had unique waveform hashes and no overlap in source observation or sound IDs with the original 608. The threshold and reference deciles stayed fixed. Earlier research on this benchmark has already used some of the recordings.

**Bird versus other on distinct files.** Here the target is whether the labeled foreground animal is a bird. There are 1,956 bird recordings and 1,158 others. Balanced accuracy gives equal weight to sensitivity and specificity. A score of 50% is chance. Intervals resample focal species 10,000 times.

| Frozen representation | Balanced accuracy | 95% interval | Sensitivity | Specificity | AUROC |
|---|---:|---:|---:|---:|---:|
| Perch | **69.6%** | 65.1–73.8% | 61.7% | 77.5% | 0.768 |
| SongMAE | 59.6% | 57.2–62.1% | 61.7% | 57.6% | 0.637 |
| Log-mel | 48.8% | 46.5–50.9% | 44.7% | 52.8% | 0.476 |

On 1,653 files whose focal species were absent from all 608 original recordings, Perch reached 69.7% balanced accuracy and 0.791 AUROC. Species can still overlap encoder pretraining. Sensitivity fell to 54.8% on this subset. Across sources, balanced accuracy was 72.0% on iNaturalist and 74.6% on Xeno-canto. The pooled estimate is lower because the sources contribute very different proportions of the positive and negative classes. Only 102 of 1,140 Xeno-canto clips were non-birds.

**Four-task benchmark questions.** Those same recordings correspond to 4,062 questions. Some files appear in several tasks. The Perch rule reached 68.2% mean accuracy and 68.4% mean balanced accuracy. For non-bird questions it correctly rejected 708 of 1,159 bird negatives and just 17 of 60 non-bird negatives. The method detects a difference between birds and other sounds while remaining unable to identify which other animal is present. This follow-up measures the fixed rule only. No Astra result is claimed on the 3,114 extra clips.

[Fixed rule](shortcut.md) · [Separate recording scores](transfer_blind.csv) · [Question-level results](transfer_questions.csv) · [Source breakdown](transfer_summary.json)

## Research conclusion

The learned embeddings respond to time order in a way that helps detect birds. The clearest result for Astra is that adding timing to Perch band sensitivities improves the paired decisions. The benchmark's negative mix permits a simple bird detector to earn a similar overall score. A stronger test of zero-shot alignment would hold out whole species, balance the competing animal classes, and ask about frogs, insects and mammals on recordings where birds are absent. Keep the two-edit rule and direct acoustic control in that comparison.
