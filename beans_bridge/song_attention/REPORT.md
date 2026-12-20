# The network retains information about repeated sounds

On the uninterrupted frame stream, Glimmer gave only two distinct written answers across 12 recordings. Inside the model, attention distinguished repeated syllable types with **0.626 AUC**. Direct SongMAE cosine scored **0.664** on those same pairs. We see a signal surviving inside Glimmer. This test gives no evidence that it exceeds the relation in the encoder or that the model used that signal to write a motif.

[Listen and inspect](../song_view/songs.html) · [Plan](../docs/song-attention.md) · [All recording scores](paired.csv) · [Aggregate and paired tests](scores.json) · [Text-based head selection](../heads/REPORT.md)

## What the test measures

Take two frames from **different** human-marked syllables, for example 1.25 seconds apart. The score is how much the later frame attends to the earlier one. Compare a repeated-type pair with a different-type pair exactly 1.25 seconds apart on the same recording. AUC counts how often the repeated pair wins, with half credit for a tie. Any score based only on temporal separation gets 0.5. Use lags of 0.2–3.5 seconds with at least five pairs of each kind. Average first within lag, then within recording, then across recordings. The 4,016 eligible recording-lag groups use 253,842 same-type and 551,638 different-type pairs. Frames and syllables recur in these comparisons. There are just **12 recordings and 11 birds**.

No syllable information or pairwise score entered the model. The primary group of 16 heads was chosen earlier for copying labels in text. We reconstructed probabilities from the recorded queries and keys after position coding, including all preceding text and audio in the softmax denominator. A separate check compared the weighted value sum to the model's actual pre-gate output. The worst relative discrepancy over checked head and prompt combinations was 0.61%. All 84 complete input hashes, first generated tokens and first-token probabilities matched the originals.

| Model input | Text-copying heads | Matched heads | Random heads | High attention to labels | Input cosine |
|---|---:|---:|---:|---:|---:|
| Uninterrupted | .626 | .620 | .623 | .631 | .664 |
| Clock marks | .623 | .623 | .638 | .641 | .664 |
| Clock marks, random orientation | .607 | .625 | .620 | .635 | .664 |
| Clock marks, shuffled time | .497 | .495 | .500 | .491 | .495 |
| Clock marks, delayed 1.4 s | .458 | .467 | .469 | .467 | .466 |
| Same delay, labels moved to follow it | .608 | .597 | .635 | .615 | .670 |

The indexed stream beat its shuffle on all twelve recordings, with a mean difference of .126. Leaving out each bird in turn left differences from .114 to .135. Word alignment improved on the indexed random orientation on 8 of 12, with mean difference .016. On the unmarked stream, the text-copying heads exceeded matched heads by .006 and direct cosine by −.038. The syllable preference was widespread. These data do not isolate a special role for text copying or word alignment.

| Unmarked input | Repetition AUC | Input cosine AUC | First-frame change AUC | Four-frame change AUC |
|---|---:|---:|---:|---:|
| Zebra finches | .583 | .630 | .716 | .820 |
| Bengalese finches | .649 | .737 | .863 | .817 |
| Canaries | .648 | .627 | .588 | .633 |
| All recordings | .626 | .664 | .722 | .756 |

The zebra finch result was uneven. Z1 and Z2 each scored .665. Z3 and Z4 were near .500. On the boundary test we already know each scored frame is vocal. We compare attention to its predecessor for the first vocal frame and for a frame inside a syllable. Less attention indicates change. A separate variant averages across four frames on each side. Raw cosine reached .776 and .866 across species on those two tests. They are diagnostics of local change, not unrestricted onset detection.

## Conditioning on the input angle

For a [second check](../docs/song-residual.md), use the same lag and require the input cosines to differ by at most .01. Give each score access to at least 200 ms of preceding context. The 728,339 qualifying comparisons in 3,917 recording-lag groups gave the following results.

| Score | All angles on this subset | Angles matched to .01 |
|---|---:|---:|
| Instantaneous cosine | .661 | .504 |
| Selected attention | .625 | .554 |
| Matched attention | .619 | .569 |
| High-mass attention | .631 | .587 |
| Cosine of preceding 50 ms averages | .704 | .637 |
| Cosine of preceding 200 ms averages | .738 | .708 |

The preference persisted at .550 using a .0025 tolerance and fell to .500 with shuffled time at .01. It is larger than can be explained by the instantaneous angle alone. But the 200 ms causal average exceeded the attention score on 11 of 12 recordings at the .01 tolerance. That average can encode surrounding context and neighboring notes. It isn't an isolated syllable classifier. [Exact matched counts and effects](../song_residual/scores.json) · [All recorded checks](../song_residual/paired.csv).

## Does the hidden output give us a parser?

The [untrained readout](../docs/song-heads.md) took the pre-gate outputs of those same heads, used distances to a stationary prototype for activity and grouped detected intervals by Ward clustering. Joint F1 on the uninterrupted stream was **.077** against .217 with the raw frames. Given the automatic energy timings, the outputs scored .626 against .689 from raw frames. These are different metrics from AUC. A signal in attention does not guarantee useful boundaries or type assignments. [Full readout results](../song_heads/scores.json).
