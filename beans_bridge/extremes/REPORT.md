# When the question reverses, so does the evidence Glimmer uses

In a recording with several species, the benchmark asks which animal makes the highest or lowest call. On both tasks Glimmer exceeds the published [NatureLM tier specialist](https://arxiv.org/pdf/2610.10663#page=8). A simple frequency calculation is competitive too. The clearest result is that we can intervene on **which candidate owns each frequency band** and predict how the answers will change.

## Reading the bands

The [scene measurement procedure](../docs/scenes.md) uses frozen Perch and BirdNET species recognizers. For every choice we print detection strength and estimates for its strong band, peak, median and extent. Glimmer picks among the letters in the question. Frequencies are noisy estimates of energy associated with a species. They need not be the fundamental of its call.

| Information given to the reader | Highest of 782 | Lowest of 594 | Both of 293 |
|---|---:|---:|---:|
| NatureLM specialist, published | 61.8% | 58.1% | — |
| Names and question only | 53.3% | 48.3% | 28.0% |
| Names and detection strength | 57.2% | 45.3% | 26.6% |
| All measurements and names | **70.1%** | **78.1%** | **54.9%** |
| All measurements with names hidden | 67.3% | 77.6% | 54.3% |
| Shift only the names by one choice | 68.2% | 77.4% | 52.2% |
| Shift only the bands by one choice | **19.4%** | **12.0%** | **3.1%** |

The model followed the displaced bands on 563 of 782 high and 447 of 594 low questions. Hiding names leaves a link between the letter and the species, because the recognizers used each candidate identity upstream. This is a test of using localized observations.

The last column uses every recording that appears with **exactly the same candidates and measurements in both directions**. The option order changes on 213 of the 293 recordings. The model must get both answers right, including 35 cases where one species is the correct answer both times. Glimmer got 6 of those 35 pairs and 155 of the other 258 pairs. Among those 258, shifting frequency bands leaves only 3 correct pairs.

## What can be done by arithmetic?

| Calculation on the printed fields | Highest | Lowest | Both |
|---|---:|---:|---:|
| Median marker | 520 | 470 | 151 |
| Peak | 505 | 454 | 138 |
| Upper or lower edge of strong band | 543 | 467 | 152 |
| Geometric mean of all six landmarks | 535 | 467 | 152 |
| Median of log frequencies | 514 | 464 | 145 |
| Reliability-adjusted geometric mean | 514 | 454 | 143 |
| Glimmer, original | 548 | 464 | 161 |

The [first numerical control](../docs/extremes.md) also used Glimmer's text prior and reached 502, 442 and 133 correct. A later [name-free control](../docs/pitch-control.md) compared the six calculations above. Glimmer gained 18 correct pairs over the specified reliability adjustment, a difference of 6.1 percentage points with a paired 95% resampling interval of 2.0 to 10.2. The band edge alone comes within five answers of Glimmer on high questions, and the median alone gets six more low questions right. This comparison offers little basis for claiming an essential language-model advantage.

These diagnostics followed inspection of the original task scores. They leave the benchmark columns unchanged. The joint endpoint is a local diagnostic with no published NatureLM counterpart. The [interventions](scores.json) and [arithmetic controls](rule-check.json) include counts and within-sample comparisons. Run `bash tools/python.sh extremes/control.py` in the research directory to recheck the latter.
