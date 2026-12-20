# Do shared acoustic sequences help GPT-6.3 Astra Low?

## Sequences-only follow-up

Astra answered **32/72 (44.4%)** correctly from shared acoustic symbols alone. The new [blind prompt](../pilot/sequences.txt) preserves the 360 sequences, 72 row IDs and option order of the combined prompt. It removes the numerical similarities and their explanation. One separate GPT-6.3 Astra Low batch returned 72 valid predictions on the first try. Its sole tool action loaded the prompt. No prior answers or labels were provided.

| Task | Sequences alone | Scores alone | Scores + sequences | Sequence algorithm | Equal-weight rule |
| --- | ---: | ---: | ---: | ---: | ---: |
| Crows (29) | 17 | 17 | 18 | 15 | 15 |
| Giant otters (28) | 10 | 11 | 9 | 12 | 14 |
| Unseen species (15) | 5 | 6 | 6 | 6 | 7 |
| **Disagreements (72)** | **32** | **34** | **33** | **33** | **36** |
| Including 528 shared local choices (600) | 405 | 407 | 406 | 406 | 409 |

The sequences-only answer agreed with the longest common subsequence algorithm on 55 questions. Among the 17 differences, Astra fixed seven mistakes, lost eight correct answers and changed two wrong choices to other wrong choices. Comparing sequences alone with the combined prompt, 12 answers changed, with four gains, five losses and three wrong-to-wrong changes. One batch per format on these deliberately selected disagreements gives little evidence that hiding the numerical scores helps. The 405/600 hybrid score includes 373 correct choices made entirely by the local algorithms.

[Raw sequences-only response](sequences.txt) · [All three runs by question](all_arms.csv) · [Three-way metrics](all_arms.json) · [Recompute from saved responses](sequence_test.py)

## Original two-prompt comparison

In this pilot, adding sequences yielded **33 correct answers out of 72**, compared with **34** using only the two numerical scores. The equal-weight local baseline got **36**. The two model runs agreed on 57 answers. Of the 15 changes, six fixed mistakes, seven lost correct answers and two switched between wrong choices.

### Paired results

| Task | Questions | Scores only | Scores + strings | Local equal-weight rule |
| --- | ---: | ---: | ---: | ---: |
| Crows | 29 | 17 | 18 | 15 |
| Giant otters | 28 | 11 | 9 | 14 |
| Unseen species | 15 | 6 | 6 | 7 |
| **Total** | **72** | **34 (47.2%)** | **33 (45.8%)** | **36 (50.0%)** |

Both prompts contained the continuous SongMAE similarity and normalized longest common subsequence score for each candidate. The second added the shared symbols and an explanation of their meaning. Thus the test measures the incremental value of exposing the raw sequence when the model already knows the overlap score. The numerical baseline standardizes each of the two scores across the four options within a row, sums the standardized scores and chooses the maximum. The scores-only run matched that baseline on 66/72 rows.

One separate blind batch per prompt used `gpt-6.3-astra`, low reasoning, default service tier. Each run read only its assigned prompt, then returned all 72 choices in order. No retries, fallbacks or answer cleaning were needed. Both transcripts contained the full assigned prompt. The same 576 displayed values and option order were verified in both inputs.

The difference of one answer has a two-sided exact paired p-value of 1.0. Interpret this descriptively. One repeated query, reused references and one batch per condition limit inference. Different prompt lengths and run variability could also affect the result. These previously studied, selected examples cannot establish equivalence or a general effect.

### Including the shared local decisions

The two original local methods agreed on 528 questions, with 373 correct. Keeping those choices fixed yields the following hybrid accuracies. Only the 72 disputed questions were sent to Astra.

| Task | Scores only | Scores + strings | Local equal-weight rule |
| --- | ---: | ---: | ---: |
| Crows | 148/200 | 149/200 | 146/200 |
| Giant otters | 139/200 | 137/200 | 142/200 |
| Unseen species | 120/200 | 120/200 | 121/200 |
| **Total** | **407/600 (67.8%)** | **406/600 (67.7%)** | **409/600 (68.2%)** |

## Audit

[Scores-only prompt](../pilot/scores.txt) · [Sequence prompt](../pilot/strings.txt) · [First response](scores.txt) · [Second response](strings.txt) · [Paired predictions](predictions.csv) · [Metrics](results.json)

Run [score.py](score.py) followed by [sequence_test.py](sequence_test.py) with the existing SongMAE environment to rescore without further model calls. They check the input and response hashes, question ordering, exact candidate scores and symbol strings, routing membership, and all 600 targets against the cached release. The printed baseline counts are checked against the earlier local pilot.
