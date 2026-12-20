# When does a returning letter mean a repeated call?

Astra appears to use a simple clue. If the same letter keeps coming back, it tends to choose a description mentioning repetition. The human descriptions track that clue only weakly. These checks are exploratory. We chose them after the main experiment. They used the ten existing replies and no new language-model requests.

## An example you can hear

In iNaturalist case 01, these are the first two SongMAE strings that Astra saw. Each letter represents a short acoustic state, with the local recording average removed.

| Clip | String | Returns | Astra selected | Dataset description |
|---|---|---:|---|---|
| 1 | `jckgjjkkgjckkjjckkkjceeeeeeeeeee` | 11 | a repetitive, high-pitched, brassy whistle | constant harsh sounds interspersed with warbling |
| 2 | `jjhhhhhkkkkkkkkkkkkkkkkkdjjjnnnn` | 1 | constant harsh sounds interspersed with warbling | a repetitive, high-pitched, brassy whistle |

Both descriptions were in the prompt. Astra swapped them. In the interactive results, open Repeats and select the first row. The marked letters show each return. The listening edition plays the exact windows under Listen. This is the first group in the original randomized order.

## What did the language model associate with recurring letters?

Count a return when a letter comes back after a different one. For example, `ababa` has three returns and `aaaaa` has none. Mark each description containing a form of “repeat” or the word “series.” The [word list and analysis plan](reading_plan.md) specify the rule. In each group compare a marked description with every unmarked one. A win means the string assigned to the marked description has more returns. Ties receive half credit.

There were 109 marked descriptions. The 199 comparisons came from 59 groups with both kinds of description. A 50% rate means no directional association. These percentages measure how often a clue was used. Accuracy in identifying an entire description is a separate outcome.

| Strings | Astra assignment | Actual pairing | Paired gap in points, 95% interval |
|---|---:|---:|---:|
| SongMAE | 63.3% | 52.5% | +10.8 [0.5, 20.7] |
| SongMAE, time shuffled | 58.8% | 51.0% | +7.8 [−6.3, 21.9] |
| Untrained log-mel | 71.1% | 53.0% | +18.1 [7.0, 28.9] |

After shuffling time, 78 of the 109 marked descriptions moved to another string. In 44 moves the new string had gained more returns than the previous one. Six tied and 28 moved in the other direction. That gives 60.3% with ties split [51.7, 69.4]. The prompt explicitly encouraged looking for repetition. These results are consistent with a general strategy for reading strings. They give no evidence that the model knows what an arbitrary letter sounds like.

Removing “series” left 145 comparisons and gave 63.1% versus 53.1% for SongMAE. There is a plausible confound. Longer descriptions also went to more recurrent SongMAE strings 58.2% of the time versus 51.1% in the key. Restricting the repetition comparison to the 59 pairs in which the marked text was no longer gave 59.3% versus 51.7%, with a wide difference interval [−9.6, 24.0]. All intervals here resample whole groups within source and hold model replies fixed. They do not account for variation across model calls or selection of this analysis. [All comparisons and per-case counts](patterns.json)

## What information survives the conversion to text?

The remaining tests use a **fixed numerical rule without any LLM**. They separate information present in the display from an LLM's ability to read it.

We took two consecutive one-second excerpts, A and B, from a single field recording. We constructed AABB, ABAB or ABBA, balancing the orders over 72 recordings. In two variants we added a continuous four-second excerpt from a different recording. The boundaries are known. The task is to recover the order. Each format yields six similarities between the four blocks. Select the order maximizing the sum of similarities between its two A blocks and its two B blocks. Share credit on ties. Chance is 33.3%.

| Display from SongMAE | Clean | Background at equal power | Background 6 dB louder |
|---|---:|---:|---:|
| Cosine between block averages | 88.9% | 62.5% | 56.3% |
| Matching letters at corresponding positions | 98.6% | 73.6% | 61.3% |
| Mean cosine of eight aligned bins | 100% | 86.1% | 74.3% |
| Mean cosine after removing each block’s own average | 100% | **94.4%** | **84.0%** |
| Same last calculation with untrained log-mel | 100% | 95.8% | 87.5% |

The last two numeric SongMAE displays use the same six-number format. Subtracting each block's average instead of the whole recording average improved recovery by 8.3 points [1.4, 16.7] at equal power and 9.7 points [0.7, 18.8] with the louder background. At equal power, the SongMAE score differed from log-mel by −1.4 points [−5.6, 2.8]. The matched control suggests the helpful operation is preserving change over time. No special advantage for a neural encoder emerged.

For a concrete example, case 01 at equal power gives these six SongMAE similarities after local centering, multiplied by 100. The pair order is 12, 13, 14, 23, 24, 34.

```text
-20  -26   6  -14  -7  -5
```

Pairing blocks 1 and 4, then 2 and 3, gives a sum of −8. The other two sums are −25 and −33. The rule therefore selects ABBA, the true order. Block averages give the wrong order here. In Blocks, change the background or the selected row to see what changes. The listening versions include the mixtures.

We ran this harder [same-file design](local_repeat_plan.md) after spotting a shortcut in the [first test](motif_plan.md). With A and B taken from different recordings, log-mel letters recovered source identity in all 72 cases even when the second occurrence came from a different second of that source. Background and recording fingerprints could suffice. The two designs reuse the same groups and are dependent. Intervals resample 18 alphabet groups stratified by source. [First test scores](motif_scores.json) · [Same-file scores and decisions](local_repeat_scores.json) · [All displays](local_repeat_displays.json)

## What carries over to real descriptions?

On the original, unmodified clips, take the highest of the three order scores as a measure of repetition strength. Does the description mentioning repetition belong to the higher-scoring clip in the same 199 comparisons? Real clips have unknown event boundaries, can change tempo, and may contain only part of the call described in the dataset.

| SongMAE measure | Higher score on the marked recording | 95% interval |
|---|---:|---:|
| Simple letter returns | 52.5% | 44.6–60.4% |
| Block averages | 48.0% | 38.3–58.1% |
| Aligned letter matches | 48.2% | 40.7–55.9% |
| Aligned cosine | 46.0% | 37.0–55.1% |
| Within-block changes | 51.5% | 42.7–60.2% |
| Best two nonoverlapping eight-bin windows | 54.0% | 45.3–62.4% |

None shows a clear association. “Series” can describe notes with different sounds. Some repeating calls are never described that way. A result on exact copies cannot establish that a format conveys this natural-language concept. [Transfer plan](transfer_plan.md) · [All transfer scores](natural_scores.json)

## A more direct language test

Keep the cue and question separate. Give the LLM two unnamed reference sounds as codes and ask which reference returns after a gap in a new sequence. Randomize their names and order every time. Use alternate takes of the same call over different backgrounds and include questions for which neither returns. Hold the reference evidence fixed while changing the question from “which returned?” to “which came first?” and “which lasted longer?” A useful representation should let it answer several questions without recomputing a score for each one. Swap the two reference names, scramble the timing, and repeat with log-mel. Keep an analytic matcher for each question. This would test whether the model can bind a sound pattern to an arbitrary name, a step toward reading the encoder before asking for species or a natural caption.
