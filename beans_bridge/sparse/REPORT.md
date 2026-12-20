# Can a few names give meaning to thousands of acoustic channels?

A classifier knows much more than a list of species names. Perch 2.0 stores four prototype vectors for each of its 14,795 outputs. Even when their names are hidden, many of the outputs that detect related sounds are neighbors. We used that neighborhood to ask a practical question. How much of the vocabulary does a text model need to read to turn a pretrained species classifier into four presence detectors?

**Glimmer supplied 63 usable labels from 64 revealed channel names.** With those labels and a walk across Perch's output weights, we reached **86.87%** mean accuracy across the four [BEANS-Next taxon presence tasks](https://arxiv.org/pdf/2610.10663#page=7). When we removed the 64 named channels from the audio predictions and renormalized, only **two answers changed out of 4,940**. The accuracy was 86.86%. This indicates that the mapping carried information into the unnamed part of the classifier. One influential mammal anchor makes the absolute score sensitive to selection.

## How to read this result

* **Supervision.** Perch had already learned to recognize named species. We use its weights, its 14,795 output probabilities and the published pretraining frequencies of the four groups. No downstream examples, gradient updates or fitted adapter are involved. The walk is a form of semi-supervised inference on the classifier vocabulary.
* **Label budget.** The full language dictionary was computed first. Each prompt contained just one name. The sparse studies simulate limiting access to subsets of those independent answers. We saw earlier presence results. The outcomes are exploratory. The 64-name example was selected for closer inspection after comparing budgets.
* **What the language model contributed.** It reads scientific names once, before individual audio files are processed. It receives no animal recordings in this experiment. The separate five-vector experiment tests direct use of sound inputs. Keeping these questions separate matters when making claims about alignment.
* **Scoring.** The public questions cover 2,000 bird, 1,856 amphibian, 448 mammal and 636 insect decisions on 3,733 distinct recording hashes. The reported percentage weights each of the four task accuracies equally. The ordinary fraction correct in the 64-name experiment was 4,374/4,940 or 88.54%. Results can differ substantially by taxon.

## The walk

1. Take a weighted sum of the four 1,536-dimensional prototypes using the classifier's own weights. Subtract the mean across channels and normalize each result. Form a graph by connecting each row to its 16 closest neighbors in cosine. Symmetrize and normalize the edges. This stage needs no names.
2. Select a channel which belongs to many different local neighborhoods. Repeatedly select the next one covering the largest number of remaining channels. Coverage here includes a channel itself and any row for which it is among the closest 48. The 64 revealed rows cover 7,534 channels by this criterion. We also ran independent random selections.
3. For a Latin binomial, take the largest of Glimmer's four taxon logits. One revealed channel, “Dishes_and_pots_and_pans,” was ineligible. Of the 63 used, 44 were labeled bird, eight amphibian, two mammal and nine insect. Of these labels, 57 matched an external registry. The forced four-way choice makes mistakes for species outside the four groups.
4. Give each seed its one-hot label. Starting from zeros elsewhere, repeat a damped neighbor average 24 times. Reinstate the anchor labels at each step. Read the winning group on each row. The learned species recognizer stays unchanged.
5. For each recording, sum the Perch probability assigned to each group. As in the main acoustic control, average short windows at the original rate and two changed speeds with weights 2, 1 and 1. Compare the four masses with the taxon frequencies from pretraining. The same probability vector answers all questions about that recording.

## Do the identities matter?

| Change to the 64-name run | Mean accuracy | Interpretation |
|---|---:|---|
| Original | 86.87% | 95% recording-resampled interval 85.55–88.15% |
| Remove the 64 probability channels | 86.84% | Six answers changed |
| Remove them and renormalize | 86.86% | One gain and one loss |
| Remove channels sharing those genera and renormalize | 85.80% | 1,103 channels masked, 77 answers changed |
| Keep only those 64 channels without renormalizing | 50.00% | Every answer becomes “no” |
| Use the single strongest channel anywhere | 77.61% | Ignores accumulated evidence |
| Label the same 64 rows with the external registry | 87.40% | A separate source of identity |
| Shuffle the 63 labels, average of 255 permutations | 52.63% | Range 42.79–71.66% |

A named channel was the largest contributor on only four of the 3,733 recordings. The 64 channels together held 0.17% of the average probability mass. Removing their **probabilities** leaves the rest of the dictionary intact. Removing one of their **labels** can change the interpretation of many other channels. The median score after omitting one label was unchanged. Dropping *Arctocephalus australis*, one of only two mammal anchors, reduced the score to 78.43%. The next largest decrease was to 86.16%. The [anchor ledger](anchors.csv) includes all omissions and the reference taxonomy comparisons.

## How many names?

| Revealed names | Random choice, mean over 8 draws | Range across draws | Geometry-selected, one draw | Random choice, macro recall on hidden channels |
|---|---:|---:|---:|---:|
| 64 | 74.15% | 61.52–86.86% | 86.87% | 55.38% |
| 256 | 85.75% | 80.61–88.93% | 89.07% | 62.19% |
| 1,024 | 89.21% | 87.60–90.42% | 89.38% | 68.04% |
| 4,096 | 91.28% | 90.99–91.85% | 91.10% | 72.91% |

The prespecified follow-up comparison used the eight random 1,024-name draws. The walk scored 89.21% and the five nearest anchors alone scored 88.53%, a gain of 0.68 percentage points with a paired interval from 0.29 to 1.06 points. Shuffled labels gave 52.31%. Hidden-channel recall ranges widely. Of the hidden mammal channels, only 34.39% were correctly assigned in the random 1,024-name condition. A strong recording-level score does not imply recovery of every species category.

## Full dictionary and the published baseline

| Source of the taxon mapping | Mean of the four task accuracies |
|---|---:|
| Glimmer probabilities over four groups plus “other” | 82.19% |
| Glimmer hard labels with “other” | 89.64% |
| Four-way Glimmer labels restricted to Latin binomials | 93.15% |
| Same, pooling logits by genus | 93.18% |
| External taxonomy with the same acoustic evidence | 93.33% |
| [NatureLM-audio T2, published](https://arxiv.org/pdf/2610.10663#page=7) | 92.30% |

The four-way restriction explains nearly all of the improvement in the full dictionary. Pooling by genus changed the mean by only 0.04 percentage points. With genus pooling we observed 93.95%, 94.99%, 90.40% and 93.40% in task order. The mean's 95% recording-resampled interval was 92.24–94.11%. The difference against the external taxonomy was −0.14 points, with an interval of −0.36 to +0.04 points. The language dictionary's point estimate exceeds the specialist average on these four tasks. The interval includes that published value, individual NatureLM outputs are unavailable, and this covers only four of ten Tier 2 tasks. These follow-ups leave the originally specified comparison columns unchanged.

## Verification

The [offline guide](GUIDE.md) explains how to reconstruct the graph walk and certify predictions using stored probabilities. Inspect the [64-name decisions](sixty_metrics.json), the [walk draws](walk_rates.csv), the [walk comparisons](walk_results.json), or the [earlier nearest-neighbor study](results.json). See the original plans for [partial names](../docs/sparse-names.md), [diffusion](../docs/channel-walk.md), [masking](../docs/sixty-four.md) and [the correction for the generic channel](../docs/sixty-four-correction.md).
