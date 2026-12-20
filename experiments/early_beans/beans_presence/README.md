# Bird and amphibian presence with GPT-6.3 Astra Low

**Birds gave the clearest evidence that the frozen encoder helped.** With named synthetic references, SongMAE beat log-mel on the same bird clips by 10.5 percentage points. On amphibians, the highest score came from combining direct measurements and SongMAE. Its two-point gain over measurements alone was uncertain. Both tasks showed evidence that Astra followed the supplied sound clues.

This pilot used five blind Astra calls on 400 different field recordings. A separate local experiment reused those predictions on 400 additional recordings, with no further model calls. The two experiments answer different questions.

## What Astra received

The [BEANS-Next release](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1) contains 2,000 bird and 1,856 amphibian presence questions. Each question within a task has identical wording. In the bird task 462 of 518 Xeno-canto recordings are positive, versus 26 of 438 for amphibians. We selected 80 positive and 80 negative recordings from iNaturalist and 20 of each from Xeno-canto per task. Any fixed response based on the question or source alone scores 50%. We excluded repeated recordings across tasks and previous experiments. The pilot estimates performance on these matched samples. Full-split model scores are not directly comparable.

Each of the five prompts included 200 bird questions followed by 200 amphibian questions. We used GPT-6.3 Astra, low reasoning, default service tier. All 2,000 predictions were valid on the first pass. Each model run saw only its assigned prompt with the binary questions and evidence in groups of ten. There were no solved examples, species names, file paths, source identifiers or target labels. We showed acoustic features as text. Astra never received audio directly.

- **SongMAE** used the frozen sixth layer of georgeven/songmae-base-32x1 at d47970abb03ad01c575bd98ed21932283d00eaa0. Each clip was compared with 154 synthetic sounds spanning 11 named families, seven reference frequencies and two variants. The model received two closest distinct families, their nominal frequencies and rounded similarities. Descriptors summarized the mean, spread and change over two lags. The vocabulary is a hand-designed bridge to language. No adapter was trained.
- **Swapped** used exactly the same profiles reassigned in disjoint pairs within task and source. Pairs were chosen by an independent hash without consulting the labels. Scores use the original targets.
- **Log-mel** used the same reference sounds, scoring method and prompt, replacing the neural representation with spectrogram features.
- **Direct** used three dominant-frequency percentiles, tonal concentration, pitch movement, active fraction, energy burst count and typical burst duration. **Combined** supplied both direct measurements and SongMAE clues.
- **2 kHz rule** was a fixed local baseline with no Astra call. It predicted bird above or at a median dominant frequency of 2 kHz and amphibian below it. Silence yielded No.

All features came from the first ten seconds or less, mono at 16 kHz before encoder preprocessing. One positively labeled bird file consisted of 26 milliseconds of zeros. The correct-input conditions reported digital silence for that item. The main score retains it. Removing the silent file changes the bird SongMAE score from 130/200 to 130/199.

## Direct results

Each row has 100 positive and 100 negative recordings per task. Sensitivity is the share of positives found. Specificity is the share of negatives rejected.

| Input | Bird accuracy | Sensitivity | Specificity | Amphibian accuracy | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|---:|
| SongMAE | **65.0%** | 64% | 66% | 62.5% | 69% | 56% |
| Swapped SongMAE | 50.0% | 58% | 42% | 53.0% | 64% | 42% |
| Log-mel | 54.5% | 62% | 47% | 67.5% | 67% | 68% |
| Direct measurements | 61.0% | 72% | 50% | 69.0% | 70% | 68% |
| Direct + SongMAE | 61.5% | 69% | 54% | **71.0%** | 78% | 64% |
| 2 kHz rule | 52.0% | 67% | 37% | 57.0% | 45% | 69% |

### Paired changes in accuracy

| Comparison | Birds, points (95% interval) | Amphibians, points (95% interval) |
|---|---:|---:|
| Correct vs swapped SongMAE | +15.0 (+4.5 to +25.5) | +9.5 (+1.0 to +18.5) |
| SongMAE vs log-mel | +10.5 (+3.7 to +17.3) | −5.0 (−13.5 to +2.6) |
| SongMAE vs direct | +4.0 (−4.4 to +12.1) | −6.5 (−14.7 to +1.0) |
| Combined vs direct | +0.5 (−2.8 to +3.7) | +2.0 (−3.6 to +7.2) |

The pilot used 30,000 paired bootstrap draws, resampling intact exchange pairs within source for the swapped comparison and focal species for other comparisons. These intervals describe sample variability conditional on one output batch per condition. They do not capture random variation across model calls. No adjustment for multiple exploratory comparisons was made.

**Did Astra track the sound?** Restoring the swapped predictions to their actual donor clips recovers 65% on birds and 61% on amphibians. The predictions agreed with the original run on 180/200 and 179/200 clips, compared with 102/200 and 105/200 when the rows stay swapped. For fixed SongMAE predictions, exact two-sided tests against all balanced within-source reassignments of the targets give p = 0.000038 and 0.000601. These row-level tests assume exchangeable items within source. The paired intervals above address sample dependencies separately.

**What drove the scores?** Among 45 amphibian recordings counted as bird negatives, SongMAE rejected 30 versus 16 for direct measurements. On true bird clips it found 64 versus 72 for direct measurements. For amphibians, adding SongMAE to direct measurements found eight additional positives and introduced four additional false positives. Of the 100 amphibian negatives, 92 were birds, five mammals and three insects. This sample mostly tests amphibian versus bird vocalizations.

**Source sensitivity.** The bird SongMAE results were 103/160 on iNaturalist and 27/40 on Xeno-canto. The combined amphibian results were 110/160 and 32/40. Giving all focal species equal weight within each answer class yielded 62.2% for bird SongMAE and 70.1% for combined amphibian predictions.

### Exploratory shortcut checks

We recomputed the chance distributions while keeping both recording source and nearest reference frequency fixed. The resulting mean was 108.1/200 correct for birds, versus 130 observed, and 123.1/200 for amphibians, versus 125 observed. Conditioning on the nearest sound family instead gave means of 129.0 and 111.3. This suggests that sound family accounts for much of the bird result and that a coarse frequency cue accounts for much of the amphibian result. It does not establish what the model actually used internally. The reference frequency is the nominal frequency of the best synthetic match, distinct from the measured acoustic frequency.

## Local transfer to new species

This was a separate follow-up. Astra did not receive these 400 recordings. Each task used 200 additional iNaturalist recordings, one per species within task and equal positive and negative counts. Across both tasks, 364 species were distinct from the 253 in the original bank. This is a split by recorded species in this experiment, without any claim about pretraining. We kept a 52 ms nonzero amphibian-task recording and right-padded it to 200 ms to support the longest feature lag. Removing it gives 116/199 for the main transfer rule.

The primary rule grouped original reference clips by Astra's own SongMAE answers, excluding the silent reference. Each new clip was assigned to the group with higher mean cosine similarity. The classifier had no human answers. The release labels served only for selecting the matched sample and scoring it.

| Local method | Bird hits / 200 | Amphibian hits / 200 |
|---|---:|---:|
| SongMAE means with Astra answers | 114 (57.0%) | 116 (58.0%) |
| SongMAE means with swapped answers | 104 (52.0%) | 92 (46.0%) |
| Log-mel means with the same Astra answers | 106 (53.0%) | 103 (51.5%) |
| Seven nearest SongMAE neighbors voting | 116 (58.0%) | 125 (62.5%) |
| 2 kHz rule | 106 (53.0%) | 115 (57.5%) |
| Exploratory lookup by synthetic family | 137 (68.5%) | 116 (58.0%) |

Permuting the original answer assignments within recording source 20,000 times produced one-sided p-values of 0.164 and 0.112 for the main transfer rule. The test does not establish reliable generalization for that rule. We inspected simpler rules after seeing the initial scores. Predicting bird only when the nearest synthetic family was “varied notes” got 136/200, with 55% sensitivity and 81% specificity. Assigning each family Astra's majority answer in the original bank got 137/200. The two rules were added after the initial transfer analysis and need independent confirmation. Their results show why a language-model contribution needs a strong non-LLM comparison.

## Reproduce and inspect

Run `bash rescore.sh` from this directory for an offline replay using the saved blind outputs. The script uses the existing songmae-song-lab Python environment at c71d445. Set PYTHON to override its path. The official binary scorer is in the sibling beans_tier4/official checkout at f737a44a97abe8cf867ccc14ea4b33fed3be07d3. The release metadata is in beans_crow/cache. The verification checks all input and response hashes, prompt lines, group order, conditional tests, duplicate audio and independent recomputation of transfer margins.

To regenerate the inputs in this workspace use the same Python environment with `-I -B` and run select_clips.py, extract.py, batches.py, transfer/prepare_holdout.py, transfer/embed.py and transfer/predict.py. The download code only fetches missing or invalid cached files, and the frozen encoder must be locally available. These scripts do not start a language model.

[Interactive results](chart.html) · [Protocol](protocol.md) · [Predictions](predictions.csv) · [Detailed scores](summary.json) · [Astra input](inputs/m47.txt) · [Raw response](responses/m47.txt) · [Execution audit](audit.json) · [Conditional checks](condition.json) · [Transfer protocol](transfer/protocol.md) · [Transfer results](transfer/summary.json) · [Exploratory rules](transfer/rules.json)
