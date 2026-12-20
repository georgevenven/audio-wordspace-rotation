# One user question, five sound vectors

On 600 BEANS-Next trials the **same five continuous vectors** in random coordinates gave 199 correct answers. A rotation toward four unrelated word embeddings raised this to **406**. The first 600 replies and the second 600 replies were all one legal letter followed by an immediate model stop. Each candidate letter competed with every other token in the vocabulary. There was no decoding constraint or retry.

The gain was 34.5 percentage points, with a paired 95% interval of 29.8 to 39.3 points. **244 errors became correct and 37 correct answers became errors.** Ordinary cosine lookup was unchanged at 417 correct. The language model became much better at using the information in the inputs, while the evidence for improving on cosine is weak.

## What Glimmer received

The [full user question](../letters/templates.py) asks Glimmer to give the label of the most similar example. The original task has four options. A trial might assign temporary labels A, C, D and B to the examples in that order. Each bracket below occupies exactly one embedding position. Neither the brackets nor these descriptions are text in the prompt.

~~~
Classify the last item by matching it to one of the four examples.
 [clip 1] A
 [clip 2] C
 [clip 3] D
 [clip 4] B
 [query]
Give the label of the most similar example. Output exactly one of A, B, C, D.
~~~

Answer C selects the second reference in this example. All accuracy measurements map the literal answer back to the original reference order. A [synthetic pilot](../speak/selection.json) chose this wording before the first animal experiment with this question. The initial success of that experiment motivated the matched follow-up here. The earlier [pattern completion](../METHOD.md) uses different text and a different scoring rule.

The geometry is computed using the four examples in the question. All recordings are centered on the reference mean and normalized. The query is projected onto their span and normalized again. That projection preserves the nearest reference, while removing all directions uninformative for this comparison. The configuration has three dimensions. Rigid rotation toward arbitrary word directions preserves all ten cosines **after** projection. The words lake, salt, rope and tank are absent from the prompt. No audio-to-text checkpoint or trained connector is used. Each question still provides four labeled examples. This is zero additional training with one example per option.

## Outcomes

All counts are out of 600. The three BEANS-Next tasks contain 200 trials each. The 40 supplementary zebra questions are evaluated separately.

| Acoustic representation | Random coordinates | Word coordinates | Turn just the query | Exact cosine | Agrees with cosine in word coordinates |
|---|---:|---:|---:|---:|---:|
| Five whole-clip means | 199 | **406** | 157 | 417 | 540 |
| Six encoders including timing and texture | 197 | **403** | 146 | 411 | 541 |
| Timing and texture without Perch | — | **390** | 162 | 397 | 540 |
| SongMAE alone | See [follow-up](../docs/direct.md) | **349** | 161 | 354 | 545 |

The first bank uses SongMAE, AVES, BirdAVES, Dasheng and Perch. Perch uses species supervision. The richer [texture bank](../docs/timbre.md) adds EAT-Bio as well as activity-weighted summaries. Every word-coordinate response in this table ended immediately. Turning just the query preserves its length and leaves all four examples intact, while breaking its relation to them. With SongMAE by itself, preserving the relation gained 31.3 points against this disruption, with a paired 95% interval of 26.1 to 36.5. Chance for four choices is 25%.

| Task | Five means, random | Five means, word | Five means, cosine | SongMAE, word | SongMAE, cosine | NatureLM T4 |
|---|---:|---:|---:|---:|---:|---:|
| Crow | 30.0% | 66.5% | 67.5% | 54.5% | 54.5% | 71.5% |
| Giant otter | 35.0% | 71.0% | 75.5% | 69.5% | 70.5% | 64.5% |
| Unseen species | 34.5% | 65.5% | 65.5% | 50.5% | 52.0% | 65.0% |
| Supplementary zebra, 40 | 30.0% | 72.5% | 75.0% | 65.0% | 72.5% | — |

NatureLM values are from [BEANS-Next Table 6](https://arxiv.org/pdf/2610.10663#page=8). The five-encoder question clears two of three specialist figures, one by a single question at the published denominator. Glimmer by itself has no audio input in this test. The measurements include the frozen encoders and a reference-dependent transformation. They are separate from the [45-task comparison](../results/SCORECARD.md), whose Tier 4 system supplies more explicit acoustic evidence.

## How stable is the result?

* Relabeling every reference with a different letter left the chosen recording unchanged on 534/600. The remapped trial scored 405/600. The almost identical aggregate hides 66 changes of choice.
* In the word orientation Glimmer corrected 17 cosine errors and lost 28 cosine successes. It trailed by 1.83 points, with a paired 95% interval of −4.08 to +0.34. Cases where it differed and both answers were wrong account for 15 more trials. Translating to the native word centroid scored 414/600. Translation changes cosines.
* The three tasks contain 543 unique query hashes. Removing the two exact query-to-reference waveform duplicates leaves 404/598 in the pooled setting, 347/598 with SongMAE and 415/598 for pooled cosine. Intervals resample query identities 9,999 times. Shared references remain, and the intervals do not correct for previous exploration of these data.
* With a single frozen model and quantization, this demonstrates that the orientation of sound vectors can control whether a model uses them. The experiment does not show that it learns what the animal sounds mean. An ordinary nearest-neighbor rule is a strong practical baseline.

## Verification

The [plan](../docs/question.md), [slot digests](slots.json), [per-token outputs](outputs.jsonl), [paired answers](paired.csv), [intervals](scores.json) and [scoring code](measure.py) are here. Run `bash tools/python.sh question/measure.py` from the study root to validate and rescore. A small [runnable archive](../release/ask-five-sounds.zip) supports offline examples and new recordings. The [additional experiment](../docs/direct.md) checks the particular choice of orientation, a longer list of examples and a different audio corpus.

## Does it only fix an answer bias?

Random coordinates made Glimmer pick the first clip 305 times and the second only 31. Word coordinates changed those counts to 163 and 125. We tested whether simply correcting a fixed preference could reproduce the result.

* **A deterministic bound.** On the 598 questions without an internal repeat, any fixed additive adjustment of the four answer scores, allowed to vary by animal task and letter order, can get at most 361 correct in the random frame. Word coordinates gave 404. The [proof](../limits/README.md) uses 237 separate pairs of contradictory requirements. The [1.6 MB archive](../release/check-the-rotation.zip) verifies every pair with standard Python.
* **Matched comparisons.** On two questions with different correct letters, compare the intended assignment of those two letters to its reverse. Each letter occurs once either way, cancelling any fixed boost. At pairing the correct answers, random logits scored 72.4%, word logits 87.0% and a turned query 52.2% over 9,823 pairs. The corresponding numbers for pairing the nearest references were 82.3%, 99.1% and 52.5% over 9,863 pairs. Random coordinates already carry substantial relative information. This [two-alternative diagnostic](exchange.json) supplies both answers to the scorer. It has a 50% chance rate.
* **Shared files.** Each of the 1,000 pooled [subsets with no file reuse](variation.json) favored orienting the vectors. Median subset size was 77. The median improvement was 31.6 points, ranging from 15.2 to 48.0. These overlapping subsets are a sensitivity analysis. Leaving out every question involving one recording at a time gave an advantage of 33.8 to 35.2 points.
* **Close calls.** In the 173 questions where the top two centered cosines differed by less than 0.10 before projection, word-oriented Glimmer agreed with direct cosine on 125. Agreement was 415/427 on the rest. Of all 183 cases with the wrong acoustic nearest neighbor, word-oriented Glimmer followed it on 151 and found the right answer on 17. This places most of the remaining task error upstream of language decoding.
