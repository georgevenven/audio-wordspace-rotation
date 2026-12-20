# What does a biological caption score reward?

**Giving only the classifier's top name scored 4.886. Glimmer's full sentence scored 2.264.** These are the official corpus CIDEr scores multiplied by 100 on 2,999 biological caption questions. The [NatureLM T2 specialist](https://arxiv.org/pdf/2610.10663#page=7) reports 1.2 for a 3,000-row test. Our lead over that published number is weak evidence of an ability to describe calls. A species classifier and a short string can do better on the metric.

The original procedure gives Glimmer acoustic measurements and ranked species hypotheses. It asks for a one-sentence description. The tests below followed inspection of the original results and a few example references. They are diagnostics and do not change the [scorecard](SCORECARD.md).

| Text submitted for the same recording | CIDEr × 100 |
|---|---:|
| The original Glimmer sentence | 2.264 |
| Literal top source name, without an action | **4.886** |
| “The microphone picked up a [name].” | 1.509 |
| Glimmer with the exact top name masked | 0.184 |
| Glimmer caption from a different recording, random reassignment | 0.152 |

The name is taken directly from the first source in the supplied evidence. If there is no common name, the printed source label is retained. The masking procedure replaced complete occurrences of the top name in 2,557 sentences. It left whitespace and word count intact. There was no corresponding edit to the human or machine-generated reference. The unmodified sentence was 17 words at the median, versus 9 for its reference. The [length analysis](caption-lengths.json) also isolates the contribution of the metric's length penalty.

## Would another recording of the same predicted species do as well?

For this question we restricted attention to cases where the classifier emitted the same top source on at least two distinct recordings. This left 2,540 questions in 436 source groups. Each question kept its original reference. We compared its own sentence with the mean score of every other recording's sentence in that group. All scores used the original document frequencies and length penalty. There were 30,050 possible substitutions.

| Which recording supplied the caption? | CIDEr × 100 on the same 2,540 questions |
|---|---:|
| Original | 2.248 |
| Another recording with the same predicted source | 2.263 |

The paired difference of −0.015 has a descriptive 95% interval of −0.099 to +0.072 when resampling predicted source groups. The measurement failed to distinguish those two conditions reliably. A high score may arise from naming the animal. The test cannot establish how accurate the additional prose is, whether the classifier's name is correct, or whether the same pattern holds for NatureLM itself.

## Recheck

The [analysis plan](../docs/caption-source.md), [code](caption_source.py), [per-example scores](caption-source.csv) and [summary](caption-source.json) are included in the research record. The per-item implementation agrees with the pinned [BEANS-Next CIDEr code](https://github.com/earthspecies/beans-next/tree/f737a44a97abe8cf867ccc14ea4b33fed3be07d3/beans_next/metrics/_cider) on the full model outputs, the three controls, and an explicit within-source reassignment. From the study workspace use `bash tools/python.sh results/caption_source.py`. For an independent check of the original benchmark answers, use the [clean score replay](../release/beans-next-regrade.zip).
