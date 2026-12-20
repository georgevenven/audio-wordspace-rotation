# Can Astra read the language of a frozen audio encoder?

**Astra tracked structure in SongMAE. It struggled to attach the right words to it.** After changing every recording number, the model kept the same description attached to a recording 116 times. We would expect 78 repeats if the change of numbers had no effect. Only **26 of those 116** were correct.

**Astra seems to read returning letters as evidence of a repeated call.** Across 199 within-group comparisons, it matched a repetition word to the more recurrent SongMAE string 63.3% of the time. The dataset itself did so 52.5% of the time. This association was stronger with untrained log-mel letters. A separate local test showed that six numbers can preserve exact repeats under noise while predicting little about natural caption wording. [What the model read and what the code retained](recurrence.md)

**Perch sensitivity gave a higher point estimate than raw energy on a separate animal classification panel.** Four digits describing the effect of removing frequency bands from a Perch embedding yielded 55.0% on 180 additional recordings. Four digits measuring the raw energy lost from the same filters yielded 46.1%. The entire net advantage came from improved mammal recall. The statistical evidence for a difference is sensitive to one malformed answer block.

[Interactive results and all 72 cases](comparison.html) · [First experiment plan](protocol.md) · [Renumbering plan](relabel.md) · [Reproduction guide](reproduction.md)

## Can an unlabelled representation be matched to words?

We took 288 distinct recordings from the [BEANS-Next description task](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1). We randomly grouped recordings from the same source into 72 sets of four. We removed the original distractors and independently shuffled the four genuine target descriptions. Each recording appeared without audio, species ID, model name, or any solved example. Astra assigned descriptions A–D to recordings 1–4, using each description once. Some descriptions can fit more than one clip. Chance accuracy for one recording is 25%. A random permutation gets all four right once in 24 groups on average.

Astra received one of three views of the same excerpts.

- **Six similarities.** We passed the six pairwise cosine similarities between summaries of frozen SongMAE layer-six features. The task was to line up a pattern of relationships in sound with one in language. We used the same format for untrained log-mel summaries. [Example prompt](inputs/k13.txt)
- **Anonymous letters.** Each recording became 32 successive symbols. We centered the short-time embeddings on each clip’s average and clustered them across the four recordings. Similar states shared one of 12 letters. Every group had a new alphabet. The controls used untrained log-mel features or shuffled each SongMAE sequence while preserving its letter counts. [Example prompt](inputs/y39.txt)
- **Named measurements.** Eight conventional measurements, including dominant frequency, tonal concentration, activity and burst timing, made the physical meaning explicit. [Example prompt](inputs/e28.txt)

We used a crossover design. Each group received both similarity conditions across two calls, and all three letter conditions across three calls. Each call mixed conditions with identical instructions. The fourth column below counts groups with a completely correct assignment. Intervals are 95% bootstrap intervals over whole groups, stratified by audio source.

| View | Correct | Accuracy and interval | All four correct / 72 |
|---|---:|---:|---:|
| SongMAE similarities | 90 / 288 | 31.3% [24.7, 38.2] | 7 |
| Log-mel similarities | 70 / 288 | 24.3% [18.4, 30.6] | 4 |
| SongMAE letters | 86 / 288 | 29.9% [24.3, 35.8] | 4 |
| SongMAE letters with time shuffled | 52 / 288 | 18.1% [13.2, 23.3] | 1 |
| Log-mel letters | 73 / 288 | 25.3% [19.4, 31.6] | 4 |
| Named measurements | 124 / 288 | 43.1% [35.8, 50.7] | 13 |
| SongMAE similarities, renumbered follow-up | 59 / 288 | 20.5% [15.6, 25.3] | 1 |

The planned one-sided exact tests permuted the four recording identities within each group. After Holm correction for the two SongMAE tests, the probabilities were 0.0449 for similarities and 0.0589 for letters. The first result narrowly met the threshold. The follow-up below materially changes its interpretation. The one-sided tests and two-sided bootstrap intervals answer different questions.

The original similarities gave a 6.9-point advantage over log-mel, with a paired interval of −1.7 to +15.6 points. Letters gave a 4.5-point advantage, with an interval of −2.4 to +11.5. Ordered SongMAE letters beat shuffled letters by 11.8 points [4.9, 18.8]. The shuffle performed unusually poorly, even relative to chance. The difference alone cannot establish that Astra understood the sequence. Only 16 of 72 closest SongMAE pairs received the right pair of descriptions in either order, compared with 12 expected by chance. [Scores and paired comparisons](summary.json)

## Did the answer follow the sound or its position?

After the first experiment, we kept the descriptions fixed and reassigned all four recording numbers in each group. The six acoustic relationships stayed the same. The repeat contained only SongMAE relationships, while the earlier calls mixed SongMAE and log-mel across cases. Both the ordering and batch composition changed. The two presentations together gave **149 / 576 choices correct, or 25.9%** [21.7, 30.4]. A paired exact permutation test that kept both views of each recording together gave p = 0.361. This was a repeat on the same 288 clips.

Astra repeated 116 assignments by recording and 54 by screen position. To check the first count, we fixed the observed replies and enumerated all nine ways to change all four recording numbers. Under independence of the second reply from that reassignment, we expected 78 repeated choices, with a central 95% range of 62–95. The observed 116 indicates the model responded to the relationship structure. In a stronger check, it repeated all four choices in 11 groups. None of those 11 assignments was entirely correct. These agreement analyses were exploratory. [Derived checks](diagnostic_results.json)

A separate call saw only the four descriptions and estimated how similar each pair should sound. For every group we correlated those six estimates with the six SongMAE similarities. We averaged the correlations across groups, giving each group equal weight.

| Pairing used for the comparison | Mean correlation |
|---|---:|
| Original Astra assignment | 0.460 |
| Reordered Astra assignment | 0.457 |
| Actual dataset pairing | 0.071 |

This is a measure of **consistency with Astra’s own judgments**. A model can arrange descriptions in a plausible pattern even when that arrangement disagrees with the source recording. The correlation under the actual pairing had a one-sided permutation p of 0.085. Solving for the highest correlation over all 24 possible assignments using the text-only judgments gave 27.1% correct. A simple baseline using shared three-character strings gave 30.2%. In either calculation we split credit among tied optima. [Text-only estimates](responses/a82.txt) · [All geometry checks](geometry.json)

## What to listen for

The two local listening files contain the 288 excerpts and links to the original sources and licenses. Press a numbered play button to highlight each symbol as the recording plays. The scoring archive contains a lighter version without recordings.

- **Case 27, iNaturalist.** The first group with all four descriptions correct from SongMAE letters included repeated clicks, low notes, a quiet buzz and a wavering whistle. Four of 72 groups achieved this score with letters.
- **Case 06, iNaturalist.** The first assignment that stayed identical after renumbering. Both calls paired the two closest clips with descriptions mentioning descending sounds. The key associates one of those clips with a click instead. Two of four matches were right.
- **Case 02, Xeno-canto.** The first complete success with the original SongMAE similarities. Case 01 is provided as the first group in the experiment. The cases illustrate the range of behavior. No clip was removed because of its score.

## Four physically meaningful digits

We compared frozen Perch 2.0 embedding changes with fractional raw energy loss. The filters removed below 1 kHz, 1–2 kHz, 2–4 kHz and above 4 kHz in that order. Each quantity was ranked into ten bins against the same 128 separate reference recordings. The two [matched](inputs/d54.txt) [prompts](inputs/t91.txt) used identical instructions, row order and formatting. Each call used Perch on half of each panel and energy on the other half. The second call exchanged them. No condition name was visible.

| Class-balanced panel | Perch + Astra | Energy + Astra | Difference in points and 95% interval |
|---|---:|---:|---:|
| Additional 180 | 99 / 180 · 55.0% | 83 / 180 · 46.1% | +8.9 [0.25, 17.18] |
| Previous 270 | 125 / 270 · 46.3% | 114 / 270 · 42.2% | +4.1 [−2.3, 10.4] |
| All 450 | 224 / 450 · 49.8% | 197 / 450 · 43.8% | +6.0 [0.8, 11.2] |

The new panel includes 60 recordings per class. Perch and energy got 27 versus 28 amphibians, 36 versus 36 insects and **36 versus 19 mammals** right. There were only 12 mammal species, including 18 recordings of *Canis latrans*. The previous 270 appeared in an earlier experiment with different instructions, so compare within this new matched prompt design. The two panels cover different species and sources.

**Formatting sensitivity matters.** One call produced a P in an otherwise well-formed 10-letter block. The frozen decoder rejected the whole block. Counting only the single invalid letter as wrong gives 99 versus 84 on the new panel. The new difference is +8.3 points with an interval of −0.21 to +16.56. Using only complete pairs gave 98 versus 82 on 176 clips. No reply was regenerated. [Sensitivity checks](sensitivity.json)

The original fixed three-band rule without Astra got 51.9% from Perch and 50.9% from energy on the new recordings. Its difference of +0.9 points had an interval of −7.8 to +9.4. It used only the lowest, second and highest bands and split ties. The two experiments have different descriptions, target classes, encoders and chance levels. Their raw accuracies cannot establish a ranking of interfaces across tasks.

## The next useful experiment

First test whether a model can bind a sound to an arbitrary name in context and answer several questions about that same sound. The [repetition study](recurrence.md) describes a design using different renditions, distractors and name swaps. It separates reading an acoustic sequence from already knowing what a species sounds like.

**Give the model relevant acoustic neighbors and a way to ground one relationship.** Only four of the 288 recordings had their closest same-source SongMAE neighbor in their random group. In the full pool, mean character-trigram cosine between descriptions was 0.164 for nearest SongMAE neighbors versus 0.129 for random same-source pairs. Untrained log-mel neighbors reached 0.153. Most of the increase came from Xeno-canto. Shared wording is a weak proxy for acoustic meaning. This [offline check](neighborhood.md) establishes a reason to test context selection, and leaves the effect on Astra open.

A clean follow-up would give each query its closest unlabeled neighbors, include the same brief synthetic reference sounds in every condition, and describe those references in words. Repeat with randomly chosen neighbors and with the reference names scrambled. Keep the same encoder and question throughout. If performance tracks the correct reference names and survives changing all clip numbers, that would be stronger evidence of grounding.

## Scope

These are diagnostic tasks derived from a familiar benchmark. They do not give an official BEANS-Next score or a direct NatureLM comparison. We trained no new weights and supplied no solved examples. [Perch 2.0 was pretrained with labeled species recordings](https://arxiv.org/pdf/2508.04665#page=2). Prior training exposure cannot be ruled out. Batch context, possible mismatches between a five-second excerpt and a whole-recording description, and differences between datasets all limit generalization.

Eight planned GPT-6.3 Astra Low calls and two subsequent checks used an estimated 50,554 tokens of input file text in total, excluding tool overhead, generated output and reasoning. Every call read one assigned prompt. No other language-model calls were made for the experiment.
