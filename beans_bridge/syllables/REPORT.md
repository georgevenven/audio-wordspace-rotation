# Glimmer writes the clock more reliably than the song

**The direct unmarked sequence produced only two different answers across twelve songs.** In nine recordings Glimmer divided the five seconds into ten half-second intervals and called them A through J. In the other three it divided the recording into 100 equal pieces. It filled every silence. All four zebra finches got the same ten-interval answer. Adding frame numbers every 100 ms helped a little, but 630 of 632 accepted endpoints landed on the printed grid, including 611 of 613 interior endpoints.

[Explore the recordings](../song_view/songs.html) · [All 84 literal responses](outputs.jsonl) · [Per-recording scores](paired.csv) · [Frozen design](../docs/syllables.md) · [Summary and paired comparisons](scores.json)

## What Glimmer actually saw

For each song, 24 diverse frames from the 1,000 layer-six SongMAE vectors defined one transformation into 6,656-dimensional input space. We assigned anchors to unrelated single words by a hash of their features. An orthogonal Procrustes fit brings the anchor directions as close to those words as the geometry permits. A sequence of reflections extends that rotation to the rest of the signal. **No frame was replaced by its nearest word.** The original 1,536 coordinates can be recovered, with a worst coordinate discrepancy below 0.00000009 across all 12,000 vectors. One common scale sets the median norm to five times the reference word norm. The origin and map stay fixed within each song.

We sent the complete stream to a frozen local [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) in Q4_K. No codebook, similarity table, acoustic measurements, species, marked examples, song detector, or trained adapter went in. No vocabulary restriction, second attempt or manual correction was used. One prompt requested recurring types, gaps, boundaries and a motif. The clocked input interleaved the vectors and indices in 50 rows. The bare input put the 1,000 vectors side by side with no indices. [Question and inference](ask_song.py) · [Words, anchors and rotation](rotation.py) · [Per-recording checks](rotations.json).

## The original benchmark

Each entry is the mean of per-recording F1 scores. Each species has four clips. There are 401 human events from 11 birds. Joint F1 requires temporal intersection over union strictly above one half and a correct type after one-to-one relabeling within each clip. Event F1 ignores types. The 20 ms score requires both endpoints in tolerance and ignores types. We independently recomputed the prior results from saved annotations.

| Input | Joint F1 | Event F1 | 20 ms F1 | Zebra joint | Bengalese joint | Canary joint |
|---|---:|---:|---:|---:|---:|---:|
| Glimmer, uninterrupted vectors | .025 | .102 | .077 | .012 | .012 | .050 |
| Glimmer, vectors with time marks | .150 | .283 | .079 | .226 | .158 | .065 |
| Same, no word orientation | .085 | .240 | .068 | .153 | .062 | .039 |
| Same, shuffled frames | .119 | .301 | .096 | .128 | .198 | .030 |
| Answer from another song of that species | .136 | .258 | .064 | .236 | .115 | .056 |
| Only the 23 anchor dimensions, amplified | .131 | .221 | .061 | .301 | .064 | .028 |
| Only those dimensions at natural word scale | .108 | .189 | .056 | .187 | .116 | .019 |
| Earlier Astra, discrete codes and descriptors | .540 | .663 | .430 | .587 | .662 | .371 |
| Earlier Astra, plus full similarity | .593 | .684 | .450 | .694 | .712 | .374 |
| Energy boundaries with Ward clustering | .689 | .887 | .908 | .657 | .698 | .713 |
| Energy boundaries with Astra and four neighbors | .743 | .887 | .908 | .849 | .685 | .695 |

The marked stream beat the answer from a different song on four recordings, lost on seven and tied on one. The mean difference was +.014. Leaving out one bird at a time gave differences from −.021 to +.028. Rolling every frame by 1.4 seconds gave .122 on the original clock and .150 after undoing the shift. The result does not support reliable unsupervised parsing by free generation.

**Errors go beyond format.** The clocked arm proposed 316 accepted notes. Of these, 91 matched a human interval and 52 also had the right type. It invented 192 clip-local types across the 12 songs where people had used 66. One answer followed the whole format. Across all twelve, 80 rows failed the single-letter rule, eight responses named a one-letter motif, and one omitted the motif. Admitting multi-letter names gives .140 joint F1. Rejecting imperfect answers completely gives .010. No answer hit the output cap. No motif was supported on either primary direct condition. The human labels only specify syllables, so motif support means two disjoint occurrences matching consecutive human syllables after the same one-to-one assignment.

**There is a reason to inspect the model internally.** On exactly the human-marked vocal frames, grouping agreement (adjusted Rand index, counting a predicted gap as one extra class) was .429 for the marked stream, .281 using another recording's answer and .050 after scrambling time. This measure can reward coarse contiguous regions and ignores false positives during silence. It does not show that attention found motifs. The [attention analysis](../docs/song-attention.md), [time-aligned vocabulary readout](../docs/song-states.md) and [separate grouping task](../docs/song-grouping.md) test distinct explanations. Those analyses are exploratory on this development set.

## Reproduction

From the study root, use the pinned SongMAE and Glimmer files, the prior study's original data, and the local build described in [the project overview](../README.md). The transcript and numeric grades remain available without model weights.

```bash
bash tools/python.sh syllables/extract.py
bash tools/python.sh syllables/rotation.py
bash syllables/compile.sh
bash tools/python.sh syllables/ask_song.py plan
bash tools/python.sh syllables/ask_song.py
bash tools/python.sh syllables/report.py
```

The scripts check the immutable receipts and reuse existing finished outputs. [Source](source.json), [input hashes](turns.json), [output receipts](outputs.sha256), [scoring checks](scores.sha256) and [all intervals with rejected rows](details.json) are retained. The 12 earlier recordings were already known to the experimenter. No syllable labels enter the transformation or a model question.
