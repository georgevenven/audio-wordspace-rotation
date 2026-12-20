# Asking different questions of the same continuous input

The four-vector message gave **4,512 correct complete replies on 4,940 BEANS-Next presence questions**. One recording could have several questions. We kept the same four input vectors for each of them. Glimmer gave a literal Yes or No followed by a stop in all 4,940 cases. Accuracy averaged equally over the four animal groups was **91.56%**, compared with 92.30% for the published NatureLM T2 specialist.

A follow-up averaging two Glimmer scores reached **93.37%**. It beat the published average by 1.07 points. Direct arithmetic using the same classifier and the same Glimmer-built dictionary scored **93.18%**. The paired local difference was +0.19 points with a 95% interval of −0.44 to +0.84. We have no evidence of a clear advantage over thresholding the acoustic evidence directly. The most interesting result is that a short continuous message supports more than one question.

## Four presence tasks

| Question | n | Four slots, full answer | One slot, first token | Two-prompt mean | Direct arithmetic | NatureLM T2 |
|---|---:|---:|---:|---:|---:|---:|
| Bird | 2,000 | 87.50% | 92.55% | 93.85% | 93.95% | 91.50% |
| Amphibian | 1,856 | 95.04% | 95.53% | 95.80% | 94.99% | 96.40% |
| Mammal | 448 | 90.63% | 84.15% | 91.07% | 90.40% | 87.90% |
| Insect | 636 | 93.08% | 87.89% | 92.77% | 93.40% | 93.40% |
| Equal task mean | 4,940 | **91.56%** | **90.03%** | **93.37%** | **93.18%** | **92.30%** |

The [published table](https://arxiv.org/pdf/2610.10663#page=7) covers more than presence. These four tasks are a subset. The two-prompt mean led on two groups and trailed on two. It was added after observing separate performance, and it reads first-token scores. Only the original four-slot condition checked the stop signal. These are follow-ups to the [fixed scorecard](../results/SCORECARD.md), which retains the earlier soft dictionary method. All results use real public recordings and a ten-second cap. No reference label from the evaluated recording was used in forming the message.

## Where the semantics come from

Perch 2.0 was trained to predict named species. Glimmer read the 14,795 output names individually. For two-part Latin names we averaged Glimmer’s four taxon logits within each genus and chose the strongest group. Other names contributed no group votes. We summed the corresponding Perch probabilities over species, averaging the native recording with two time scales using weights of 1/2, 1/4 and 1/4. We compared the resulting evidence with published pretraining group frequencies. All four numbers precede any question about the recording. The [64-name study](../sparse/REPORT.md) asks how much of this vocabulary could be hidden.

The [pilot](../docs/message.md) used 3,072 artificial decisions to select two prompt formats. The selected four-slot method expresses each group’s prior-adjusted probability as a mixture of the input embedding for a tag and that for “none”. A hash of the four acoustic masses fixes the order. The text defines eagle, frog, dog and bee as tags for the four groups. Glimmer classified all 128 artificial cases correctly in the chosen setup. For the one-slot version we instead summed four weighted word vectors and an absence vector, then normalized. It scored 97/128 in the selected artificial setup. Thus the two inputs have different words, scales and instructions. The comparison cannot isolate the number of slots alone.

For 3,733 distinct recordings, the numerical input in each format was byte-identical across questions. Only the question changed. Moving the four tag identities one place while keeping evidence strengths fixed reduced mean accuracy to **40.25%**. The displaced answers agreed with the thresholded value of the deliberately substituted channel **98.3%** of the time on an equal-task basis. This supports a specific binding between the tags and the instruction. The input already contains strong evidence for the answers and uses a supervised classifier. This is a different claim from interpreting [anonymous sound vectors](../question/REPORT.md).

## Does the answer follow a new instruction?

On 1,147 recordings the public data have at least two distinct group questions. We asked which of two groups were present, assigning arbitrary letters to “first only”, “second only”, “both” and “neither”. We then changed all four letter assignments with the very same tags. Every first token was a legal letter. No published result exists for these extra questions.

| Readout | Correct | Accuracy |
|---|---:|---:|
| Ask the four-way question | 1,005 | 87.62% |
| Change all letter assignments | 1,010 | 88.06% |
| Correct under both assignments | 951 | 82.91% |
| Ask the two Yes/No questions separately and combine | 1,049 | 91.46% |
| Apply the logic to the two direct thresholds | 1,062 | 92.59% |

The answer followed the reassignment to the same outcome 1,018 times. The original literal letter persisted 21 times. Interpretation is limited by the outcome frequencies. There were 526 first-only cases, 572 second-only, one both and 48 neither. The lone both case was missed by every method. On the two common categories the first four-way reading got 90.1% and 85.8% correct. On neither it got 40 of 48. A high overall score cannot establish reliable handling of simultaneous calls.

## How much does the extra readout buy?

The predeclared primary result was the four-slot complete reply. Its recording-clustered 95% interval is 90.58–92.51%. In a [secondary analysis](../docs/presence-offset.md) we computed a Yes preference from artificial messages. Subtracting the average margin for each question type raised the four-slot readout to 92.01% and the one-slot readout to 91.32%. Combining these signals after artificial centering and scaling gave 93.15%. The simple average of **uncorrected** Yes-minus-No logits gave 4,653 correct and the 93.37% task mean above. Its local interval was 92.40–94.31%. It corrected 60 threshold errors and cost 48 successes. The mean is sensitive to weights. Giving the four-slot margin 40%, 50% and 60% weight resulted in 92.04%, 93.37% and 93.19%, respectively. No weighting was optimized against the natural answers.

The direct acoustic decision variable had higher ROC AUC than the two-prompt score for every group. The small difference in accuracy at one threshold does not establish that the tag readout added discriminative information. Intervals use 9,999 joint resamples of recording identity across tasks. The comparisons to NatureLM are with published values only. These exploratory intervals do not adjust for repeated testing or uncertainty in its score.

[Generation plan](../docs/message.md) · [Original results](scores.json) · [Response log](responses.jsonl) · [Two-question decisions](changes.csv) · [Calibrations](offset.json) · [Paired counts and uncertainty](ensemble.json) · [Individual margins](ensemble.csv)
