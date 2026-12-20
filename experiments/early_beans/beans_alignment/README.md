# Can Astra connect a frozen audio encoder to words?

In a paired test derived from BEANS-Next, GPT-6.3 Astra Low matched sounds to descriptions **61.5%** of the time using only SongMAE similarities to synthetic references. Chance is 50%. Simple acoustic measurements scored **70.8%** in the initial order. Adding SongMAE fixed three answers and lost three. The experiment shows some audio grounding through a hand-designed vocabulary. It gives no evidence of an incremental benefit from adding SongMAE to the direct measurements here.

No adapter was trained. We gave the synthetic sounds names by construction. The results do not imply that arbitrary latent coordinates have an inherent language interpretation, or that the pretrained models never encountered the original recordings or text.

## Two real descriptions for two recordings

The paired test used 192 recordings excluded from the initial pilot. It is a new diagnostic built from the [BEANS-Next test data](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1), separate from the official score. We paired recordings by hash within each data source. Each row contained two genuine target descriptions and evidence about two recordings. Astra picked the description for recording 1. The correct letter was balanced within each source. Both descriptions can sometimes fit both recordings. The score measures recovery of the recorded assignment.

| Information given to Astra | Correct out of 96 | Accuracy | iNaturalist / 48 | Xeno-canto / 48 |
|---|---:|---:|---:|---:|
| Direct acoustic measurements | 68 | 70.8% | 32 | 36 |
| Measurements plus SongMAE | 68 | 70.8% | 33 | 35 |
| SongMAE synthetic references | 61 | 63.5% | 31 | 30 |
| Same SongMAE evidence shown in reverse order | 57 | 59.4% | 31 | 26 |
| Log-mel synthetic references | 52 | 54.2% | 27 | 25 |

**Reversal check.** We swapped the two SongMAE profiles while keeping the descriptions and option order fixed. The correct letter must flip. Astra flipped on 76 pairs. It was right in both orders on 49, wrong in both on 27 and gave the same letter on 20. A fixed text-only rule would average exactly 50% across orders. The mean of the two SongMAE runs was 61.5%, with a 95% bootstrap interval of 52.6–69.8% resampling the 96 pairs within source. An exact two-sided randomization test under the balanced allocation gives p = 0.014. We count each pair once. One batch per condition limits inference about run-to-run variability.

**Controls.** In the original order SongMAE improved on log-mel by 9.4 percentage points (paired interval −2.1 to +20.8), while adding it to direct measurements changed accuracy by 0.0 points (−5.2 to +5.2). Direct measurements beat SongMAE by 7.3 points (−3.1 to +17.7). The differences between methods are uncertain. Only the SongMAE-only condition was run in both orders.

**What the clues mean.** We generated 11 sound families, including rising and falling whistles, raspy noise and pulsed trills, in seven frequency bands with two reference variants. For each clip we summarized the mean, standard deviation and absolute changes at two lags in either frozen SongMAE layer 6 or log-mel features. Each summary was centered on the synthetic bank. The language model saw the two nearest distinct families, nominal frequencies and similarity scores. On a third synthetic variant the encoder identified 74/77 families and log-mel 56/77. The synthetic task is much simpler than real calls. The direct baseline used eight signal measurements covering dominant frequency distribution, tonal concentration, pitch change, active fraction, energy burst count and median burst duration. No syllable labels were used.

## Why the original questions needed a control

| Same rows and option order | Four-choice acoustic description, 96 items | Three-choice behavior, 48 items |
|---|---:|---:|
| Text only | 91 (94.8%) | 28 (58.3%) |
| SongMAE synthetic references | 46 (47.9%) | 29 (60.4%) |
| Wrong recording, same source and task | 43 (44.8%) | 29 (60.4%) |
| Log-mel synthetic references | 60 (62.5%) | 24 (50.0%) |

The primary pilot comparison was correct versus swapped SongMAE profiles. On descriptions the difference was +3.1 points (95% interval −9.4 to +16.7), with 20 gains and 17 losses. On behavior it was zero (−12.5 to +12.5), with five gains and five losses. The pilot gives little evidence that the correct profile helped in this format.

**Text-only replication.** On the other 192 description recordings we changed both row and answer order. Astra got 183/192 (95.3%) with no audio. Combined with the first 96, it got 274/288 (95.1%). We selected one question per unique audio file from 289 rows. These were two large batched prompts, with the repeated question instruction consolidated. The second text check and the paired diagnostic share the 192 recording IDs, with separate prompts and no exchange of answers. The batches may expose regularities across questions. This result is not a single-question leaderboard score. The [paper's Appendix E.6 and Table 11](https://arxiv.org/pdf/2610.10663#page=31) already report no-audio controls with different models and prompting.

**Exploratory explanation.** An unsupervised rule choosing the option with the highest mean inverse document frequency of its words got 217/288 (75.3%). It estimated frequencies across the 1,152 choices without answer keys. Estimating word frequencies on the other data source only gave 210/288 (72.9%). A word appearing in only one option occurred in 110/288 correct choices versus 24/864 distractors. These findings show a wording cue exists. They do not establish how Astra solved each item. In a post-hoc split, SongMAE averaged 37/56 on pairs mentioning high, higher, low, lower, pitch or pitched and 22/40 on the rest. The distinction is exploratory.

## Implication

Use the paired reversal as a check that choices track the audio. For a next official task, the balanced Tier 2 bird and amphibian presence questions remove the changing list of distractors. Compare the same frozen acoustic representation with correct and exchanged audio and a matched signal-processing baseline. Keep any decisions about the representation separate from the evaluation clips.

## Reproduce

The local run used frozen georgeven/songmae-base-32x1 at d47970abb03ad01c575bd98ed21932283d00eaa0, zero-based layer 5, via songmae-song-lab at c71d445. Each recording was limited to the first 10 seconds, made mono and resampled to 16 kHz before extraction. Exactly ten separate GPT-6.3 Astra Low calls at the default service tier were used, with no retries. All 1,248 choices were recoverable. Parsing removed whitespace and two zero-width spaces and mapped two Cyrillic С characters to C in the 192-row text run. Treating both characters as missing cannot reduce the combined text-only result below 272/288. Each run read only its assigned prompt. All input and response hashes and the execution audit are retained.

Run the following commands from this folder using the shared environment. No API calls are needed. The independent check also verifies the originals in the local audio cache, the first 10 seconds of each audio file, disjointness from the earlier Tier 4 cache, both assignment orientations and the exact test using a second computation.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
py=/home/george-vengrovski/Documents/projects/songmae-song-lab/.venv/bin/python
"$py" -I -B score.py
"$py" -I -B paired/results.py
"$py" -I -B exploratory.py
"$py" -I -B check.py
"$py" -I -B chart.py
```

To rebuild the prompts, use the same Python environment and run sample.py, anchors.py, behavior.py, prompts.py, paired/prepare.py, paired/options.py, paired/measurements.py and paired/match.py in that order. The fetchers verify content hashes and download missing audio to cache. They use the sibling beans_crow metadata and model loader. Token counts use the sibling latent_trace tooling. The response files suffice for rescoring. The original materials stay local.

## Files

- [Visual comparison](./chart.html), [pilot protocol](./protocol.md), [paired protocol](./paired/protocol.md)
- [Pilot predictions](./predictions.csv), [pilot scores](./summary.json), [assignment results](./paired/assignments.csv), [paired scores](./paired/summary.json), [text controls](./paired/text_predictions.csv)
- [Paired SongMAE input](./paired/inputs/p21.txt), [reversed input](./paired/inputs/v81.txt), [direct input](./paired/inputs/k75.txt), [text-only replication](./paired/inputs/e02.txt), [paired audit](./paired/audit.json)

In assignments.csv, the reversed column is Astra's original response to swapped evidence. Compare it to reverse_gold. All other prediction columns use gold. Each first or second field starts with the eight direct measurements followed by its two synthetic references.
