# BEANS-Zero beyond the five focal tasks

The main procedures exceed the published point estimate on **8 of 16 tasks**. Six of those eight use a species classifier to answer the same two holdouts in three different naming conventions. The remaining two use supervised species recognizers for detection. None of the eight is evidence of anonymous, direct vector recognition by the language model. The other comparison column is ahead on 14, often with an extra list of possible classes or an expert rule. Selecting that column as a general winner would conceal the extra information it uses.

These are 30,623 public task rows with 25,296 distinct audio hashes. One name experiment has 1,246 recordings under each of three instructions. The corresponding genus and family studies have 950 and 450. These counts exclude the separate captioning corpus and the five focal tasks. [The source](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Zero/tree/e9e45ffff7500867c885ef74c245c07e66677084), [evaluation rules](../docs/survey-scoring.md) and [option access](../docs/survey-options.md) describe the split and evidence available to each method.

## Task results

All metrics below use the unit interval and higher is better. The first two prediction columns are fixed procedures with different information sources. “Literal” means the main prediction before the official evaluator remaps unrecognized names. “Mismatched” gives the main procedure the wrong recording. Individual intervals and complete alternate runs are in [scores.json](scores.json) and [scores.csv](scores.csv).

| Task or holdout / response | Rows | Metric | NatureLM | Main | Secondary | Literal | Mismatched |
|---|---:|---|---:|---:|---:|---:|---:|
| Cornell birds | 3,620 | Accuracy | 0.808 | 0.675 | 0.850 | 0.651 | 0.004 |
| ESC-50 | 400 | Accuracy | 0.820 | 0.762 | 0.740 | 0.762 | 0.020 |
| Watkins | 339 | Accuracy | 0.788 | 0.012 | 0.047 | 0.012 | 0.015 |
| HumBugDB | 1,859 | Accuracy | 0.114 | 0.012 | 0.219 | 0.012 | 0.016 |
| HICEAS | 1,485 | Macro F1 | 0.336 | 0.104 | 0.605 | 0.104 | 0.038 |
| Enabirds | 4,543 | Macro F1 | 0.314 | 0.489 | 0.379 | 0.544 | 0.047 |
| RFCX | 10,406 | Macro F1 | 0.025 | 0.054 | 0.058 | 0.054 | 0.001 |
| Species / common | 1,255 | Accuracy | 0.181 | 0.172 | 0.545 | 0.066 | 0.011 |
| Species / scientific | 1,255 | Accuracy | 0.238 | 0.203 | 0.716 | 0.100 | 0.005 |
| Species / taxonomy | 1,255 | Accuracy | 0.343 | 0.242 | 0.716 | 0.089 | 0.007 |
| Genus / common | 951 | Accuracy | 0.116 | 0.315 | 0.570 | 0.282 | 0.013 |
| Genus / scientific | 951 | Accuracy | 0.041 | 0.310 | 0.807 | 0.278 | 0.015 |
| Genus / taxonomy | 951 | Accuracy | 0.148 | 0.341 | 0.807 | 0.273 | 0.016 |
| Family / common | 451 | Accuracy | 0.035 | 0.341 | 0.519 | 0.317 | 0.060 |
| Family / scientific | 451 | Accuracy | 0.035 | 0.366 | 0.590 | 0.335 | 0.073 |
| Family / taxonomy | 451 | Accuracy | 0.308 | 0.361 | 0.590 | 0.330 | 0.104 |

Published comparisons use [NatureLM-audio Table 3](https://arxiv.org/pdf/2411.07186#page=9) and [Table 5](https://arxiv.org/pdf/2411.07186#page=10). For Cornell, ESC-50 and HumBugDB we also checked [BEANS-Next Table 1](https://arxiv.org/pdf/2610.10663#page=6) and kept the higher of the two NatureLM versions. The later paper reports 0.808 for Cornell v1.1. The earlier model is stronger on the other two. The underlying NatureLM predictions and exact training exposure are unavailable.

* **Animal names and Cornell.** Main takes the largest Perch activation from its entire output space and uses an external name registry. Secondary fuses frozen classifiers and restricts them to the task inventory. Glimmer also translates the selected scientific name on the common-name tasks. That list is absent from the immediate question. All these results can benefit from species supervision.
* **ESC-50.** Glimmer reads candidate tags from AST and Perch. Its 305/400 is above 228/400 from lexical matching, with 8/400 on the prior-only prompt. The secondary method precomputes a tag-to-label dictionary with Glimmer. The question supplies all 50 options.
* **Watkins, HumBugDB and HICEAS.** Main uses Glimmer reading measured acoustic properties. Secondary uses a closed species inventory on Watkins, an estimated female wingbeat grid on HumBugDB and an expert detector on HICEAS. The Watkins main Accuracy and separate Top-1 fields both give 4/339. The secondary gives 16/339 on both. On HumBugDB a single constant label gives 0.354, above either main procedure. The acoustic evidence does not support reliable species naming there.
* **Enabirds and RFCX.** Main combines frozen species classifiers. Secondary uses Perch alone. The evaluator can change predictions even for detection. Both scores refer to the [official postprocessor](https://github.com/earthspecies/beans-zero/blob/31d4487ee6452ae6c31853d45fd38b7d4150372d/beans_zero/evaluate.py#L347), independently checked on those processed predictions.

## How much do the names matter?

On unseen species the open classifier emitted the exact scientific name in 126/1,255 questions. The evaluator changed 1,128 strings, resulting in 255 correct. Its final score can vary from 0.191 to 0.218 with the handling of equally near names. The predefined run used Python hash seed zero. Restriction to the 200 allowed names raises the ensemble to 899 correct. The distinction between open generation, remapping by an evaluator and selection from known options is material here.

We then disabled the output of all target species, genera or families as required by each split. We also removed known name equivalents and unresolved ancestry. Only the input to the final decision changes. This cannot undo exposure during pretraining. In particular, 1,211 of the 1,246 distinct species-holdout clips have a target name in at least one recognizer's vocabulary. Glimmer sees the top three remaining names and the complete target inventory. The original hierarchy comparator votes using five proxies and their scores. See [the mask](species.py), [predictions](reports/unseen-species-sci.csv), [full exposure counts](scores.json) and [follow-up plan](../docs/proxy-audit.md).

| Holdout | Classes | Five-name rule | Glimmer | Wrong recording | Equal weight per class | Glimmer order agreement |
|---|---:|---:|---:|---:|---:|---:|
| Species | 200 | 0.296 | 0.222 | 0.007 | 0.201 | 0.272 |
| Genus | 101 | 0.104 | 0.129 | 0.018 | 0.057 | 0.127 |
| Family | 36 | 0.024 | 0.208 | 0.055 | 0.068 | 0.075 |

On the family split 78 of 94 correct answers came from two species. The two randomly ordered inventories produce the same answer only about 7.5% of the time. The apparent 20.8% average is fragile. The [per-species breakdown](by-species.csv) is more useful than the raw difference from the published score.

An exploratory comparison matches the three proxies used by Glimmer exactly. On the species split, choose among the top tied taxa by a uniform random draw and the expected accuracy is 25.5%. Let Glimmer break those ties and it is 28.4%. The difference is 2.9 percentage points, with a 95% interval of 0.6 to 5.4 points when resampling species. The original five-name rule is still stronger at 29.6%. See [all paired checks](calibration.json) for conditional results, prior subtraction and the equal-species estimates. These exploratory comparisons share answers and are unadjusted for multiplicity.

## A language model as a source of acoustic hypotheses

A different HICEAS experiment asks Glimmer about likely frequencies, modulation and duration on a fixed grid before evaluating a single field recording. With those species-only values a direct waveform detector gives 0.607 F1. A detector using tones decoded from SongMAE gives 0.496. The literature rule gives 0.605 on waveforms. Always predicting a call gives 0.420, above the reported 0.336 for NatureLM. Letting Glimmer read the latent events directly gives only 0.104. Replacing the grid with unconstrained numerical estimates drops the waveform score to 0.051. The choice of quantities, the detector and the response format all supply substantial domain knowledge. [Detector construction and references](../docs/carriers.md) and [the free-response test](../docs/free-facts.md) detail that dependency.
