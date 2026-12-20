# Do vocabulary scores locate the syllables?

On the 12 development songs we read out a vocabulary distribution every 5 ms, so the language model never had to count time. The speech-like pattern in individual scores was real. The recovered syllables were poor. **The primary 24-word readout gave .137 joint F1**, compared with .147 for projecting the same inputs onto the words before the first transformer layer. There were 401 annotated events.

[Per-clip data](paired.csv) · [Full results](scores.json) · [Word plan](../docs/song-states.md) · [Alternative two-word test](../docs/song-gate.md) · [Free responses](../syllables/REPORT.md)

## The 24 anchors

All 1,000 acoustic positions remain continuous. A separate program treats the most stationary fifth of the frames as a candidate for silence, thresholds distance from that state, then uses the largest mean centered logit in each detected interval to name the syllable. An alternative uses Ward clustering of the averaged outputs. The top token at a sound position is an internal measurement. The model was never asked to print a word after each position.

| Input and assignment | Proposed intervals | Timing F1 | Joint F1 |
|---|---:|---:|---:|
| Word orientation, read 24 anchor words | 338 | .195 | .137 |
| Random orientation, same words | 754 | .141 | .086 |
| Same rotation, frames out of order | 249 | .023 | .023 |
| Word orientation, read 24 unrelated words | 642 | .187 | .112 |
| Dot products before Glimmer | 388 | .280 | .147 |
| Raw SongMAE with Ward | 324 | .325 | .217 |
| Word orientation with Ward | 338 | .195 | .156 |
| Energy timing with anchor words | 429 | .887 | .510 |
| Energy timing with Ward on model scores | 429 | .887 | .598 |
| Energy timing with Ward on SongMAE | 429 | .887 | .689 |

All scores are means over recordings, with overlap greater than .5 required. Joint F1 also requires consistency after a one-to-one renaming within each song. Energy timing uses the source spectrogram. Keeping a valid time axis is valuable, but the choice of a stationary state can confuse a prolonged note with silence. The [shuffled grouping task](../song_groups/REPORT.md) lets Glimmer emit its own letters when an acoustic detector supplies intervals.

## Can a word pair expose a chosen acoustic coordinate?

Apply one additional reflection to orient an estimated quiet-to-active direction toward the difference between “salt” and “lake”. A fixed copy instruction asks for the word at each step. Both the continuous input and a literal “equals” appear at every step. No model answer is fed back. In the first experiment the frequent acoustic state estimates quiet. The second uses another SongMAE pass on a synthetic quiet spectrogram. These are exploratory choices on the development recordings. For these tests the model can change **timing only**, with Ward always assigning types from the original encoder.

| Cue and rule | Correlation with acoustic coordinate | Timing F1 | Joint F1 |
|---|---:|---:|---:|
| Frequent, omit final reflection | .007 | .092 | .069 |
| Frequent, copy | .832 | .308 | .201 |
| Frequent, swap poles and undo swap | .847 | .351 | .263 |
| Frequent, native word scale and midpoint | .842 | .568 | .383 |
| Frequent, use original coordinate | 1.000 | .646 | .447 |
| Synthetic quiet, native word scale and midpoint | .838 | .584 | .410 |
| Synthetic quiet, use original coordinate | 1.000 | .721 | .543 |

The correlations are mean within-clip Spearman coefficients. Each decision uses zero as the cutoff. The alternative percentile midpoint improves the original coordinate to .468 and .582. Even the high correlation in the copy test was a comparison of two selected logits. One of the two words won over the entire vocabulary only **12 times in 12,000 positions**. The alternate instruction asking for a new A/B label instead of a word produced .101 joint F1 with the frequent cue. This is a useful example of a detectable signal with very little direct instruction following.

[All two-word scores](../song_gate/scores.json) · [Two-word diagnostics](../song_gate/diagnosis.json) · [Exploratory pole comparison](../song_gate/initial.csv)

## Numerical limits

The first attempted run stopped at a prefix consistency check before saving a song. We [preserved the failure](../song_batches/first-failure.txt) and [added a separate check](../docs/song-batches.md) before obtaining scores. For 70 sampled positions from the vocabulary experiment and 42 from the two-word test, changing the entire suffix and reading the flattened output by a separate C++ path reproduced the measured logits exactly with batch sizes fixed. Shortening the prefix changed the unrestricted winner at 5 of 70 and 0 of 42 positions. The worst selected logit differences were 3.068 and 1.610. Only 0 of 14 and 3 of 14 audited prompts passed the original short-prefix criterion, respectively. The first generated token matched all 24 earlier free runs. These diagnostics support offline fixed-size analysis. Streaming equivalence remains unverified.
