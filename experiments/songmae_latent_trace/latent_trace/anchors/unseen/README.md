# SongMAE self-similarity helps group syllables, but fast trills need finer timing

**GPT-6.3 Astra Low · 60 blind text-only calls · 12 five-second recordings · 11 birds · 401 human syllables**

[Explore all recordings](explorer.html) · [Print figure](songmae_astra.pdf) · [Trial table](trials.csv) · [Methods and reproduction](METHODS.md) · [Numerical summaries](summary.json)

Adding the full SongMAE similarity matrix to acoustic codes improved mean joint F1 from **0.540 to 0.593**. The direction held on both six-recording batches. Astra recovered more of the type structure than the exact timing. The clearest failure was a canary trill where a single printed span could cover many notes.

The best exploratory result came from separating the two tasks. A simple energy detector proposed intervals on a 5 ms grid. Astra then saw the order and four closest SongMAE matches of each candidate. This used about 800 input tokens per recording and reached **0.743 joint F1**. The advantage over Ward clustering was concentrated in four zebra finch clips. This small sample does not establish general superiority.

![Full versus compressed similarities and a canary timing failure](songmae_astra.png)

## The two new canaries

Both were selected before inspecting syllable labels. They came from different birds than the original 20-syllable demonstration. The choice of examples matters here.

| Recording | Human events | Code spans | Codes alone | Full matrix | 8 anchors + links |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 · llb3 | 92 | 69 | 54 predicted, 25 correct | 28 predicted, 25 correct | 29 predicted, 25 correct |
| C2 · llb16 | 48 | 29 | 18 predicted, 0 correct | 17 predicted, 0 correct | 15 predicted, 0 correct |

A correct event needs temporal intersection over union (IoU) above 0.5 and the right type after a one-to-one relabeling within that clip. Joint F1 is twice the number correct divided by the combined human and predicted counts. On C1, full similarities improved precision by removing extra predictions. They did not increase the number of correct events. On C2, full similarities improved type agreement on shared vocal frames from 0.193 to 0.611 adjusted Rand index (ARI). The model still merged many pulses into each interval.

The full and anchor runs each recovered **zero of 12** complete human label sequences. Codes alone recovered one, C4. The earlier overlap trick was applicable to four recordings and never improved joint F1 over the full run on those four.

## What the controlled ablation shows

All four prompts used identical SongMAE codes, start and end times, loudness and peak mel bins. The eight-anchor format also included previous-span and strongest nonadjacent matches. In the shuffled control, the rows and columns of the matrix were permuted together. That preserves every value and the token count while breaking the alignment with the spans.

| Input | Mean tokens | Joint F1 | Timing F1, 20 ms | Event F1 | Common-frame ARI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Codes and descriptors | 965 | 0.540 | 0.430 | 0.663 | 0.695 |
| Full similarity | 4,496 | **0.593** | 0.450 | **0.684** | **0.799** |
| Eight anchors + links | 2,304 | 0.559 | **0.453** | 0.653 | 0.785 |
| Shuffled similarity | 4,496 | 0.541 | 0.413 | 0.651 | 0.712 |

All means weight recordings equally. Timing F1 requires both endpoints within 20 ms. Event F1 ignores type and uses IoU above 0.5. Common-frame ARI uses exactly the same frames in all four conditions, averaging 83.8% of human-marked song. The full condition beat shuffled on this measure on 11 of 12 clips. A large reversal on B2 makes the estimated average effect uncertain.

| Group | Codes | Full | Anchors | Shuffled |
| --- | ---: | ---: | ---: | ---: |
| Two primary canaries | 0.171 | 0.208 | 0.207 | 0.130 |
| First six, including the two above | 0.439 | 0.513 | 0.450 | 0.461 |
| Reserved six | 0.642 | 0.674 | 0.668 | 0.621 |
| All four canaries | 0.371 | 0.374 | 0.373 | 0.314 |
| All four Bengalese finches | 0.663 | 0.712 | 0.703 | 0.757 |
| All four zebra finches | 0.587 | 0.694 | 0.600 | 0.551 |

These are joint F1 scores. Full similarity beat codes on nine recordings, tied on one and lost on two. Omitting one bird at a time left a mean gain between 4.2 and 6.3 percentage points. On B2, humans used the same label for 16 of 20 units. Every prompt found all 20 times. The shuffled run grouped most units together and outscored the full run 0.800 to 0.300. A single-type prediction also scores 0.800 there.

## The timing bottleneck

Using only the available code boundaries, even an ideal decoder could place both endpoints within 20 ms for at most 18 of 92 notes on C1 and 4 of 48 on C2. Astra sometimes interpolated inside spans, so this ceiling applies only to predictions restricted to those edges. All reported predictions retain their original times.

We inspected the first six recordings, froze one energy threshold rule, then checked it on 300 other recordings with 8,859 valid human intervals. There were no language model calls on this set.

| 100 clips per species | Best 20 ms F1 on old edges | Energy detector F1 | Clips beating the old edge limit |
| --- | ---: | ---: | ---: |
| Canary | 0.343 | 0.709 | 76 |
| Bengalese finch | 0.865 | 0.893 | 74 |
| Zebra finch | 0.750 | 0.808 | 68 |
| Overall | 0.653 | **0.803** | **218 / 300** |

The detector still scored below 0.5 on 32 recordings. On the original 12, assigning each new note the Astra label at its midpoint raised full-matrix joint F1 to 0.697. Anchors reached 0.694 with 49% fewer estimated prompt tokens. This calculation reused the original outputs.

## Giving Astra just the four nearest neighbors

In a separate exploratory test, we kept the 429 automatically detected intervals fixed. For each note, Astra received only an ordered ID and the IDs and scores of its four closest other notes. It had no species, pitch, energy, timestamps, spectrogram or human labels. [Example input](neighbors/inputs/df8469.txt) · [Response](neighbors/responses/df8469.txt)

| Type assignment on identical intervals | Mean joint F1 | Shared-frame ARI |
| --- | ---: | ---: |
| Astra, four neighbors | **0.743** | **0.789** |
| Connected components, cutoff 0.40 selected on 300 separate clips | 0.704 | 0.722 |
| Ward clustering, silhouette-selected cluster count | 0.689 | 0.764 |
| Connected components, fixed cutoff 0.50 | 0.664 | 0.671 |
| All notes assigned one type | 0.371 | 0.000 |

Astra correctly matched 289 events and Ward matched 277. Pooling events instead of averaging clips narrows the joint F1 gap to 0.696 versus 0.667. Astra won six clips, tied four and lost two. On zebra finches it averaged 0.849 versus 0.657. Ward was slightly higher on canaries (0.713 versus 0.695) and Bengalese finches (0.698 versus 0.685).

**Research direction.** Keep the cheap timing detector and compare correct, shuffled and order-only neighbor lists on new birds, with the same candidate intervals and local baselines. That would test how much the model uses the acoustic links versus the repetition patterns already visible in time order. The four-neighbor result above used the same recordings that motivated its design.
