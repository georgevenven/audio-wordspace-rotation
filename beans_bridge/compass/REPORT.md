# A synthetic dictionary makes four speech commands accessible

The question here is narrow. Given one natural utterance of “up”, “right”, “down” or “left”, can Glimmer choose a match to a dictionary made entirely with eSpeak NG? We used all 1,639 corresponding entries from the [Speech Commands v2 test archive](https://arxiv.org/abs/1804.03209). The four average synthetic pronunciations supply explicit sound–word pairs. HuBERT Base supplies the speech features and Glimmer sees continuous input embeddings. Human speech and transcripts did not train a mapping. These are conditional four-answer tests.

On the first comparison, the three-seed mean chose **704 of 1,639** correctly. We kept the prompt, reference directions, label order and audio fixed and removed from the query the component perpendicular to all four centered references. This leaves at most three dimensions. The three-seed mean now chose **1,464 correctly**. Relative to the original, it corrected 792 decisions and lost 32. The difference was 46.37 percentage points, with a paired 95% interval of 42.69 to 49.94 points resampling 229 speaker codes. On the 1,595 byte-distinct recordings the latter accuracy was 89.28%.

| Direction task | Accuracy |
|---|---:|
| Original random orientation, first seed | 41.55% |
| Keep only the reference span, same seed | 83.83% |
| First seed with one quarter of the perpendicular component | 72.67% |
| First seed with unrelated query coordinates | 15.19% |
| First seed with only the perpendicular component | 19.71% |
| Original three-seed mean | 42.95% |
| Projected three-seed mean | 89.32% |
| Direct nearest synthetic pronunciation | 91.58% |

Removing a perpendicular component cannot change the exact dot-product ranking against those same references. Renormalizing the projected query changes the margins. The mean gap between the top two cosines went from 0.359 to 1.041. The three-seed answer agreed with direct lookup 95.79% of the time. This is evidence for making a pre-existing relation easier to read. The projection discards most of the query and differs from a reversible rotation.

## Can it do something with the answer?

In a separate prompt the four directions identify objects on a map. An arbitrary reassignment of the objects changes the correct response without touching the audio. With the projected query, Glimmer chose the correct object 60.95% of the time, compared with 40.02% before projection and 15.25% with unrelated query coordinates. On a reassigned map accuracy was 60.22%. It chose both objects correctly on 53.69% of recordings. Its choices followed the reassignment on 84.08%, which includes consistently selecting the wrong direction. An exact lookup followed by the given map would still reach 91.58%.

[Design](../docs/compass.md) · [Projection and controls](../docs/span.md) · [Initial scores](scores.json) · [Projected and original results](../span/speech-scores.json) · [Per-utterance decisions](../span/speech-scored.csv)

## Holding all ten pairwise cosines fixed

Another intervention kept the same four projected references and projected query, their gain and their common origin. It placed the resulting three-dimensional space along the directions between “lake”, “salt”, “rope” and “tank”. All four words were assigned by reference hashes. The speech dictionary and this placement were fixed throughout.

Glimmer answered **1,488 of 1,639** correctly with this orientation (90.79%), up from 1,374 (83.83%) in the matched single random frame. The change was +6.96 percentage points, with a speaker-resampled 95% interval from +5.34 to +8.68. This included 127 corrections and 13 losses. Performance was 90.78% on byte-distinct inputs and 26.85% when we turned just the query. Among the 138 direct cosine errors the word-oriented run recovered 16. It also lost 29 correct matches, leaving the direct rule ahead by 13.

The object question rose to 71.02% in the rigid orientation and 70.29% on the reassigned map. Both were correct on 59.91%. Translating and scaling the vectors to the word centroid and radius gave 72.67% and 71.63%. Translation changes cosine angles. In the [one-slot transfer](../native/REPORT.md) we give the acoustic dictionary explicit direction names during placement. Its higher scores involve a stronger assumption.

[Orientation plan](../docs/orientation.md) · [Intervals and controls](../orient/speech-scores.json) · [All paired decisions](../orient/speech-scored.csv)

These results concern four specified keywords in a public test subset. They say little about open vocabulary recognition or arbitrary animal categories. The word correspondences are supplied by the synthetic dictionary. The [unlabelled song task](../syllables/REPORT.md) is a much stronger test of spontaneous structure.
