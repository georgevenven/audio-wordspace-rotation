# The letters follow the sounds when we scramble the song

A shuffled list of continuous inputs is the clearest positive syllable result in the initial twelve recordings. The model assigned a letter to every one of 429 entries, with no class examples, audio descriptors, neighbor indices or explicit similarities. Each entry was the average of the rotated SongMAE frames in one **automatically proposed interval**. The prompts did supply these intervals as separate items, so this measures discovery of types after segmentation.

Reading those letters against the original timeline gave **.324 joint F1**. Putting the same letters back with their actual sounds gave **.547**. This recovered 220 correctly timed and typed notes, up from 121. Ten recordings improved and two tied. Removing any one bird left a mean increase between .205 and .244. The 9,999 random reassignments of the same transcripts averaged .326 and the largest was .380. The two-sided bird sign randomization gave .0039. These follow-up calculations are exploratory. [Permutation check](order-check.json) · [Every clip](order-check.csv) · [Actual responses](outputs.jsonl).

## Interpretation

The random ordering denies Glimmer the correct neighbor sequence. Every item in this test has precisely one continuous vector. All rows carry the printed ID and nothing else. The question still described the list as in time order. This deliberate perturbation tests whether Glimmer types a position or a sound. Its own letters retained type information after shuffling. A fixed label per acoustic direction, a dependence on amplitude or an arbitrary projection of features could all explain such an effect. Recurrence need not be inferred by attention for that to happen.

The ordering comparison isolates whether the output carries information about the vectors. **It cannot tell us whether the rotation into words was necessary.** When we instead supplied every frame inside each proposed event, the random orientation nearly matched the word orientation. A new rotation based on event means did worse than its random control. The [separate study design](../docs/song-validation.md) adds a matched random orientation to the shuffled-mean condition.

## Same automatic boundaries in every row

| Input to grouping | Joint F1 | Strict F1 | Type ARI | Assigned |
|---|---:|---:|---:|---:|
| Continuous frames, word orientation | .498 | .481 | .410 | 425 |
| Continuous frames, random orientation | .506 | .468 | .380 | 410 |
| Same vector at all frames, retaining duration | .418 | .418 | .093 | 429 |
| One mean vector per interval | .535 | .514 | .431 | 427 |
| Shuffled means, scored in list order | .324 | .324 | −.002 | 429 |
| The same letters returned to their sounds | .547 | .547 | .426 | 429 |
| New rotation from event means | .361 | .347 | .194 | 399 |
| Corresponding random orientation | .497 | .458 | .355 | 414 |
| Projected event directions | .381 | .336 | .210 | 394 |
| Projected at natural word scale | .379 | .332 | .194 | 410 |
| Glimmer with four explicit nearest neighbors | .649 | .649 | .638 | 429 |
| Earlier Astra with identical neighbor text | .743 | .743 | .794 | 429 |
| Ward grouping of the original encoder vectors | .689 | .689 | .721 | 429 |
| One label for the entire song | .371 | .371 | .000 | 429 |

All 120 new replies were ordinary, unrestricted, greedy generations that ended on their own. Joint F1 counts all proposed events in the denominator. Missing letters cannot receive credit. Strict F1 assigns zero to a malformed reply. ARI here concerns typed, temporally matched **events**. It is different from frame-level ARI in [the full unsegmented experiment](../syllables/REPORT.md). Glimmer's numbers for the neighbor text use the exact twelve user messages previously sent to Astra. These are comparisons on familiar examples, with no claim of superiority on a new population.

[Method](../docs/song-grouping.md) · [All condition scores](scores.json) · [Paired data](paired.csv) · [Per-note alignments](details.json) · [Original audio and transcripts](../song_view/songs.html)
