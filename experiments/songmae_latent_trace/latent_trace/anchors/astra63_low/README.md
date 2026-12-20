# Canary syllable annotation with GPT-6.3 Astra Low

Both text prompts recovered the human count, all four syllable types and the exact order of all 20 events on one five-second canary clip. The eight-anchor prompt used 47% fewer estimated tokens. Timing errors differed, especially in the six D repeats.

[Interactive comparison](canary.html) · [High-resolution figure](canary_comparison.png) · [Per-syllable timing](syllables.csv) · [Scores](results.json)

![Spectrogram and the three annotation tracks](canary_comparison.png)

## What the model saw

The source was the first five seconds of the previously selected canary demo `llb11_01201_2018_05_07_16_00_37`. Two separate GPT-6.3 Astra runs at low reasoning each read one text prompt. There was one prediction per prompt, with no retries. Neither received the audio, spectrogram, human annotations, expected count or other prediction. The spectrogram is included here for inspection.

Both prompts used the same 58 spans, with times, arbitrary acoustic codes, loudness and peak mel bins. The task was to group spans, skip background and reuse labels for repeated syllable types.

- The [full prompt](../canary_exact.txt) preserved the full rounded SongMAE self-similarity matrix by printing its lower triangle. See the [raw response](exact.txt).
- The [compressed prompt](../canary_example.txt) used eight columns selected within the recording. Each row also gave the previous span's similarity and the ID and score of its strongest nonadjacent match. These extra links matter when interpreting the result. See the [raw response](anchors.txt).

## What matched

The human IDs 10, 14, 6 and 7 map to A, B, C and D in order of first appearance. Both predictions gave `A B C×8 D×6 A×4`, including the return of A after the two repeated phrases. Every event overlapped its corresponding human event by more than 0.5 intersection over union (IoU). Both normalized mutual information and adjusted Rand index were 1.0 on frames labeled as song by both the model and the annotator. These clustering metrics exclude disagreements over silence.

| Measure | Full matrix | 8 anchors plus links |
| --- | ---: | ---: |
| Estimated prompt tokens | 4,566 | 2,418 |
| Mean absolute onset error | 11.5 ms | 20.1 ms |
| Mean absolute offset error | 20.4 ms | 5.7 ms |
| Mean absolute error across all 40 endpoints | 16.0 ms | 12.9 ms |
| Both endpoints within 20 ms | 14/20 | 12/20 |
| Both endpoints within 50 ms | 15/20 | 18/20 |
| Mean per-syllable IoU | 0.863 | 0.888 |
| Voiced-frame IoU | 0.919 | 0.901 |
| Positive gaps overlapping the corresponding human gap | 12/19 | 9/19 |

Counts use chronological pairing, checked against every possible pairing at each tolerance. The 20 and 50 ms thresholds are exploratory. Onsets 12, 13, 14 and 16 fall more than 20 ms from any available span edge. The best possible score using these edges is therefore 16/20 at 20 ms. The first and last events include the window edges. Token estimates use `o200k_base` on the complete prompt text and exclude orchestration overhead.

## Exploratory overlap calculation

The full matrix run included too much sound at the ends of the first five D syllables. The anchor run started the following syllables too early. Both ran across the gaps between D syllables. The anchor run also filled the three gaps between the last four A syllables.

After inspecting the results, we kept only the time interval both runs assigned to each corresponding syllable, using the later start and earlier end. This requires both predictions and adds no model calls. Here it left **17 of 19 gaps**, with mean absolute endpoint error **8.6 ms**, 15/20 events within 20 ms at both ends and 20/20 within 50 ms. It chose the nearest available edge for 39 of 40 endpoints. Rounding each human endpoint to its closest edge would yield 8.3 ms mean error on this clip.

This calculation assumes the two outputs already agree on the ordered syllables. It was chosen after looking at the same clip and needs independent validation. The two runs also cannot establish whether similarity values helped beyond the acoustic codes and span descriptors. The most useful control is to remove just the similarity fields while keeping the same spans and instructions on new recordings.

## Reproduce the analysis

Run these commands from this directory in the original workspace. They use the saved responses, the local SongMAE demo files and annotations, and the tokenizer under `latent_trace/vendor`. The scoring script verifies both input and response checksums and compares the prompt values with the saved span matrix before scoring.

```bash
py=/home/george-vengrovski/Documents/projects/songmae-song-lab/.venv/bin/python
"$py" -I -B score.py
"$py" -I -B view.py
"$py" -I -B figure.py
```

The CSV gives times in milliseconds and signed errors as prediction minus human time. The `intersection` columns contain the exploratory overlap calculation.
