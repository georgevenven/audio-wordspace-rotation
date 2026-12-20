# Can Astra tell which animal is calling when bird is off the menu?

**Yes, with meaningful limits.** GPT-6.3 Astra on low reasoning identified the focal animal class in **141 of 270 clips (52.2%)** from seven digits describing changes in a frozen Perch embedding. Chance was 33.3%. The old bird detector could have scored at most 41.5% using its binary decision alone. Four frequency removals gave exactly the same number correct as all seven edits.

**How much does the learned encoder help?** Direct acoustic measurements gave 121 correct, 20 fewer. On the 150 clips from species absent from the previous sample, the difference shrank to two correct answers, 76 versus 74. The present evidence supports a training-free way to interpret edit sensitivities. It leaves open how much a learned encoder or the language model contributes beyond simple acoustic rules.

[Interactive results](comparison.html) · [Study plan](protocol.md) · [Predictions and labels](scored.csv) · [Analysis](summary.json) · [Verification guide](reproduction.md)

## What Astra saw

We used the labeled foreground class of 270 iNaturalist recordings in the [pinned BEANS-Next release](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1). This custom three-way test has 90 amphibians, 90 insects and 90 mammals, spanning 228 species. Background birds can be audible. Official presence-task scores and NatureLM results use different questions and cannot be compared directly.

Astra got a list of candidate classes, a definition of each column and numeric rows. For example, the first row of the [primary prompt](inputs/m42.txt) was `B9 J1 E6 L0 M5 N1 X0`. Each digit describes the size of the change in a frozen representation after an audio edit, relative to 128 separate reference clips. The high B value says reversing this recording produced an unusually large change. L0 says removing the lowest band had little effect relative to the same edit on the reference clips.

- **B, J and E** reverse time, shuffle 50 ms chunks and level the amplitude envelope. A matched control applies the same fades without shuffling.
- **L, M, N and X** remove frequencies below 1 kHz, from 1–2 kHz, from 2–4 kHz and above 4 kHz, one at a time.
- **Direct measurements** summarize dominant frequency, tonal concentration, pitch movement, activity and bursts. [Direct prompt](inputs/v35.txt)

The eight calls received no solved examples, audio, spectrograms, model names, recording IDs, class quotas or classifier outputs. Each call ranked the three classes on all 270 clips in one batch. The first choice determined accuracy. All 2,160 rankings were valid on the first reply. Estimated input text totaled 34,499 tokens before host, tool and response overhead. [Request audit](audit.json)

The encoder and Astra remained frozen. The column descriptions supply human knowledge about the edits. [Perch 2.0 used species labels and iNaturalist recordings during training](https://arxiv.org/pdf/2508.04665#page=2). Zero-shot here means we trained no additional mapping and supplied no labeled examples. The experiment cannot establish that either model has never encountered a recording or species.

## Results

All entries are percentages. The last three columns give class recall on the full sample. “Different species” refers to the 150 clips from 140 species absent from the previous 480 test recordings and 128 reference recordings.

| Input | All 270 | Different species | Amphibian | Insect | Mammal |
|---|---:|---:|---:|---:|---:|
| **Perch, seven edits** | **52.2** | **50.7** | 54.4 | 50.0 | 52.2 |
| Perch, reordered repeat | 53.0 | 50.7 | 52.2 | 58.9 | 47.8 |
| Perch, four bands | 52.2 | 52.0 | 57.8 | 45.6 | 53.3 |
| Perch, reverse and shuffle | 48.5 | 46.7 | 54.4 | 61.1 | 30.0 |
| Perch, three timing edits | 32.6 | 31.3 | 26.7 | 37.8 | 33.3 |
| SongMAE layer six, seven edits | 46.3 | 47.3 | 50.0 | 46.7 | 42.2 |
| Direct measurements | 44.8 | 49.3 | 53.3 | 56.7 | 24.4 |
| Untrained log-mel, seven edits | 43.0 | 42.7 | 50.0 | 56.7 | 22.2 |
| Fixed three-band Perch rule without Astra | 46.5 | 46.7 | 47.8 | 58.5 | 33.3 |
| Fixed frequency rule without Astra | 43.0 | 42.7 | 57.8 | 41.1 | 30.0 |
| Chance | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 |

**Mammal recognition accounted for the gain over direct inputs.** Perch found 47 of 90 mammals versus 22 for direct measurements. Both prompts made 58 false mammal calls. Perch gained one amphibian and lost six insects. The mammal advantage was smaller on the different-species subset, 27 versus 17 of 50.

**The four bands reproduced 252 of 270 full-prompt choices.** Adding the timing columns corrected eight errors, introduced eight and changed two wrong answers into other wrong answers. The 95% paired interval for the overall change was −2.9 to +3.0 points. Timing may still contain information. Reverse and shuffle alone yielded 48.5%, while adding envelope leveling to those two yielded 32.6%. One call per version limits what we can infer about that change.

**A similar score can hide different choices.** The reordered repeat changed both class codes and clip order. It got 143 correct and agreed with the original on 226 of 270 first choices (83.7%, Cohen’s κ 0.755). We retained the original as primary. [Paired changes](details.json)

**Astra separated amphibians from insects most reliably.** On the 180 recordings from those two classes, the correct class outranked the other in 134 cases (74.4%). Amphibian versus mammal gave 107 of 180 (59.4%), and insect versus mammal gave 118 of 180 (65.6%). These comparisons reuse the three-way rankings. Chance is 50% for this readout.

## How much can a shortcut explain?

The earlier bird flag used a sum of at least 9 for B and J. Below that threshold, the three class counts were 74, 81 and 59. At or above the threshold they were 16, 9 and 31. Even assigning the most common true class to each flag after seeing the answers gives only (81 + 31) / 270, or **41.5%**. This upper bound applies only to a decoder of that single bit.

We also balanced the three classes at each value of a possible shortcut. At a given value each class contributes weight equal to the smallest of its three counts. Values missing any class receive zero weight. These checks use labels for scoring only.

| Feature held fixed | Contributing clips | Weight per class | Perch, seven | Perch, four bands | Perch, B and J | Direct |
|---|---:|---:|---:|---:|---:|---:|
| B + J | 255 | 50 | 51.4% | 53.1% | 37.8% | 45.4% |
| Exact ordered pair (B, J) | 153 | 29 | 49.6% | 50.1% | 33.3% | 43.9% |
| Dominant frequency band | 270 | 54 | 46.9% | 46.0% | 49.1% | 35.5% |
| B + J and frequency band, exploratory | 133 | 24 | 43.7% | 45.1% | 38.2% | 33.9% |
| Bird flag and frequency band, exploratory | 270 | 49 | 47.6% | 47.3% | 43.4% | 34.2% |

The 33.3% for B and J in the second row follows by construction for a fixed mapping of those two digits. Astra ranked every repeated digit pair consistently. The informative observation is the **49.6%** for all seven values on that same weighted sample. This still leaves room for other acoustic shortcuts.

## Additional checks using the saved predictions

**Closer frequency matching.** We formed 40 triplets without reuse, one clip of each class, spanning at most one semitone of median dominant frequency. Perch and untrained log-mel both got 53 of 120 right (44.2%). Their errors differed. Perch got 23 mammals versus 9 with log-mel, while log-mel got 24 amphibians and 20 insects versus 18 and 12 with Perch. Direct measurements gave 43 of 120 (35.8%). These groups cover 110 species. Matching on this statistic still allows other acoustic differences. [Triplets](pitch_matches.json)

**Possible training overlap.** Perch’s authors [report downloading iNaturalist in March 2025](https://arxiv.org/pdf/2508.04665#page=2). We used cached iNaturalist observation creation dates, taking April 1, 2025 UTC as the dividing line. A later observation limits one route for overlap. Copies elsewhere, earlier recordings of the species and other model exposure remain possible. These subsets have uneven class counts, so each number averages the three recalls with equal weight.

| Observations | Clips | Amphibian / insect / mammal | Perch, seven | Four bands | Direct | Log-mel |
|---|---:|---:|---:|---:|---:|---:|
| Since April 2025 | 177 | 69 / 62 / 46 | 54.4% | 53.8% | 45.9% | 46.4% |
| Before April 2025 | 93 | 21 / 28 / 44 | 48.8% | 50.4% | 45.7% | 37.9% |
| Since April, different species | 92 | 35 / 34 / 23 | 51.1% | 52.6% | 52.6% | 46.9% |

The frequency triplets and date checks were exploratory. The strictest date and species subset includes only 23 mammals. [Class counts and scores](date_audit.json)

**Raw energy removed by each filter.** The [fixed three-band rule](energy_protocol.md) scored 46.5% on Perch and 43.3% on raw energy. Both scored 46.7% on species absent from the earlier sample. Under the same rule SongMAE scored 43.4% overall and untrained log-mel scored 39.8%. Across the four bands, the Spearman correlations between the continuous Perch changes and actual energy loss were 0.52, 0.64, 0.39 and 0.44 in ascending frequency order. Energy and embedding changes are related, but rank clips differently. This local control did not ask Astra to interpret the energy rows. [Measurements and scores](energy.json)

## Uncertainty and interpretation

The primary result has a species-bootstrap 95% interval of **45.9% to 58.5%**. Giving each species equal weight within its class yields 51.0%. The four comparisons below were fixed before inference. Intervals use 20,000 paired resamples of species within class and previous species coverage, keeping the original stratum weights. The adjusted column uses a Bonferroni correction for four comparisons. All changes are in percentage points.

| Primary Perch minus | Difference | 95% interval | Adjusted 98.75% interval |
|---|---:|---:|---:|
| Chance | +18.9 | +12.6 to +25.1 | +10.7 to +26.9 |
| Reverse and shuffle | +3.7 | −5.1 to +12.3 | −7.3 to +14.6 |
| Untrained log-mel | +9.3 | +1.7 to +16.6 | −0.4 to +18.8 |
| Direct measurements | +7.4 | +0.5 to +14.2 | −1.4 to +16.1 |

Only the comparison with chance clears zero after adjustment. These intervals reflect species sampling conditional on the replies. They omit variation across fresh model calls, prompts or reference banks. Some clips appeared in older experiments. All 270 came from a pool used in a previous local check of the bird rule. None shared a recording, excerpt digest, observation or sound ID with the immediate 608-clip comparison pool. [Source check](source_check.csv)

**The most useful next test** would keep the four frequency columns and compare Perch changes with the energy actually removed by each filter, expressed on the same decile scale. Give Astra the same neutral description of the columns for both representations on a fresh panel, and keep the same fixed rule as a control. That would distinguish a useful neural sensitivity from a compact description of the spectrum.
