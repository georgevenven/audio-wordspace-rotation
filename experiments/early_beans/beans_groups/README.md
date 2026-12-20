# Can Astra name acoustic groups from three examples?

**Astra named the most common animal in 25 of 27 Perch groups.** Averaging its judgments on the identical recordings shown separately named 17. Across four animal-presence tasks, the original scoring rule gave 73.72% and 73.23% respectively. The difference was small because naming a group leaves minority animals inside it hard to detect.

[Interactive comparison](comparison.html) · [Inspect all 54 triplets and answers](groups.html) · [Individual question results](scored.csv) · [Group composition](groups.csv) · [Frozen protocol](protocol.md)

## What the model received

Four independent GPT-6.3 Astra Low calls used the default tier, two per encoder. Each grouped call showed 27 rows of three recordings along with embedding similarities, the fraction of links within each group and the two most connected neighboring groups. Each control call presented the same 81 spectrograms and measurements individually in a shuffled order. The control retains the same graph for subsequent averaging and propagation. It removes the grouping and link information from the model's view and changes the number of judgments. This design cannot isolate the effect of graph links alone.

- All 216 probability vectors summed to 100 on the first attempt. [Run audit](audit.json) and [checks](checks.json) cover prompt access, model settings, all 324 input tiles, and independent recomputation of predictions. The two conditions per encoder use identical tile pixels. The instructions, anonymous panels and responses are saved in the inputs and responses folders.
- The model had no supervised outputs, recording IDs, source names, species annotations, task membership or worked examples. We made no updates to model weights. [Perch](https://arxiv.org/pdf/2508.04665#page=2) has earlier supervised species training. The second graph uses frozen SongMAE layer six. We did not fit an audio-to-language projection.
- All four presence tasks share one unlabeled pool of 3,733 distinct recordings. For each encoder, we linked each non-silent recording to its 32 closest cosine neighbors and applied Louvain community detection. Resolution was set separately by group count alone. Each group contributed the three recordings that greedily improved cosine coverage, starting at the medoid. The model saw a 2.5 s high-activity view and acoustic measurements of the first ten seconds or less. Each spectrogram is linear from 0 to 8 kHz. Two silent files bypassed the graph and received No.
- The two sets of 81 examples overlapped by three recordings. The primary comparison excludes all 159 displayed files. The remaining 3,574 recordings yield 4,724 questions from 1,196 focal species. This is **transductive**. Unshown audio helped define the graph. Some species may occur in pretraining, and earlier experiments have used this benchmark. This is a fresh model trial on familiar data.
- For the primary rule, each file begins with its group's four probabilities. In the control those are the mean of three individual judgments. We then average each file's 32 neighbors three times. The highest-scoring class yields Yes for that animal only. We use the [paper's release](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1) and cross-check binary top-1 accuracy against the [official evaluator](https://github.com/earthspecies/beans-next/blob/main/docs/reproduction.md).

## Primary result on the same unshown audio

Accuracy in percent. The mean gives each task equal weight. Individual ratings are pooled into exactly the same groups and propagated with exactly the same graph as joint ratings.

| Input and rule | Birds | Amphibians | Insects | Mammals | Mean |
|---|---:|---:|---:|---:|---:|
| Questions | 1,904 | 1,782 | 610 | 428 | |
| Perch grouped | 83.25 | 91.02 | 70.16 | 50.47 | **73.72** |
| Perch separate | 85.03 | 69.47 | 81.64 | 56.78 | 73.23 |
| SongMAE grouped | 58.61 | 54.94 | 58.69 | 52.34 | **56.14** |
| SongMAE separate | 61.19 | 54.49 | 61.48 | 51.87 | 57.26 |
| Perch grouped before averaging neighbors | 82.35 | 89.00 | 75.25 | 55.61 | 75.55 |
| SongMAE grouped before averaging neighbors | 68.17 | 63.24 | 60.00 | 53.27 | 61.17 |
| Perch group pitch vote | 53.10 | 54.71 | | | |
| SongMAE group pitch vote | 54.88 | 56.79 | | | |
| Frozen Perch with its supervised species outputs | 92.02 | 95.17 | 90.82 | 89.95 | 91.99 |

The pitch vote calls a representative bird at or above 2 kHz and amphibian below, then applies the same group averaging. On the earlier spectral partition's overlapping subset, grouped Perch reached 83.74% and 91.10% versus 83.45% and 88.96% for the pitch-oriented spectral partition. That older rule uses balanced ranks, with separate graphs per task. On those rows, the earlier Astra reference-graph method scored 84.09% and 89.97%. [Complete breakdown](summary.json)

### Uncertainty

The Perch improvement on the primary decision is **+0.49 percentage points**. Resampling focal species 10,000 times with shared weights across tasks gives a conditional 95% interval of −3.47 to +4.88 points. Swapping joint and separate probability vectors within the 27 groups and recomputing propagation gives a two-sided randomization p of 0.874. We have little evidence of an overall gain under this rule. For SongMAE the difference is −1.11 points with a group-swap p of 0.403.

In a different test, scrambling the links between the 27 joint answers and their groups gave a null mean of 50.67% for Perch. None of 10,000 permutations reached its actual 73.72%. For SongMAE, 22 of 10,000 reached its 56.14%. The judgments contain group-specific information. That comparison does not establish an advantage over individual judgments. [Resampling and permutation results](inference.json)

## Group naming and minority classes

This is a post hoc diagnostic using one vote per community. The answer key is the most common focal class among unshown members, with no ties. The group condition uses the top of Astra's four scores before neighbor averaging.

| Encoder | Grouped | Separate | Always bird | Actual most common classes |
|---|---:|---:|---:|---|
| Perch | 25/27 | 17/27 | 18/27 | 18 bird, 7 amphibian, 2 insect |
| SongMAE | 20/27 | 16/27 | 22/27 | 22 bird, 4 amphibian, 1 insect |

On Perch, the joint answer fixed nine individual mistakes and lost one correct answer. A two-sided exact paired test gives p = 0.0215, exploratory and unadjusted. All 27 Perch groups had an outright majority. Four of the SongMAE groups had only a plurality. The outcomes of groups read together in one prompt can be dependent. Only one run per condition was made.

**No group had a mammal majority.** In the highest-mammal Perch group they accounted for 26 of 83 unshown recordings. Astra initially gave one group a mammal label. After propagation it ranked mammals first on zero recordings. Mammal accuracy was 50.47% with **0 of 212 positives found**, even though mammal AUROC was 0.841. Insect sensitivity was 41.12%. A [post hoc graph check](resolution.json) found one mammal-majority group at each of 48 and 89 Perch communities. These partitions were not sent to Astra.

## Thresholds matter

The pre-specified **balanced ranking** predicts presence on the top half of each full task, then filters to unshown rows. It uses the known benchmark balance. **Above the pool mean** was tried after seeing the failure on mammals. It tests each animal independently against its mean score across the 3,731 non-silent recordings. This second rule uses the unlabeled pool and allows multiple positive animals on one file. Both remain batch methods.

| Input and rule | Birds | Amphibians | Insects | Mammals | Mean |
|---|---:|---:|---:|---:|---:|
| Perch grouped, balanced ranking | 86.03 | 90.18 | 86.39 | 77.80 | **85.10** |
| Perch separate, balanced ranking | 84.87 | 82.15 | 87.05 | 58.41 | 78.12 |
| SongMAE grouped, balanced ranking | 64.18 | 67.96 | 64.59 | 60.98 | 64.43 |
| SongMAE separate, balanced ranking | 64.65 | 67.96 | 64.92 | 60.51 | 64.51 |
| Perch grouped, above pool mean | 84.19 | 89.00 | 84.92 | 73.60 | **82.93** |
| Perch separate, above pool mean | 82.98 | 83.16 | 85.90 | 60.75 | 78.20 |
| SongMAE grouped, above pool mean | 64.65 | 67.68 | 65.90 | 54.21 | 63.11 |
| SongMAE separate, above pool mean | 65.39 | 66.84 | 65.08 | 53.27 | 62.64 |

The Perch differences were +6.98 points with balance and +4.73 above the pool mean. The [27-group paired checks](secondary_checks.json) gave two-sided p values of 0.083 and 0.070, respectively. These are encouraging estimates with limited independent evidence. On 2,390 recordings of species absent from all example tiles, the corresponding grouped results were 82.70% and 80.75%. The latter method recovered 193 of 212 mammal positives but flagged 94 of 216 negatives. A second exploratory rule divided scores by their pool means and kept only the highest class, scoring 80.49% overall. [All exploratory thresholds](exploratory.json)

Using the seven closest individual examples directly and smoothing their scores recovered 46 of 212 mammals under the top-class rule. Its four-task mean was 74.41%. An equal blend with grouped judgments scored 74.46% and again missed all mammal positives. The balanced variants scored 80.52% and 84.67%. [All local retrieval variants](local.json)

### Full-split comparison

On all 4,940 questions, including representatives, Perch with Astra averaged 73.63% under the primary rule, 85.25% with balanced ranking, and 82.99% above the pool mean. The previous [frozen Perch species baseline](../beans_gap/README.md) averaged 92.07%. The equal mean of the four [published NatureLM-audio T2 scores](https://arxiv.org/pdf/2610.10663#page=7) is 92.30%. These four presence tasks cover part of Tier 2. We did not run T2 locally. It was fine-tuned using ROOTS. Protocols differ in access to batch statistics and prior supervision.

**Next test.** Keep the graph and selection budget fixed on fresh audio. Ask the model for evidence for each animal independently, with separate ratings for the medoid and the two less typical examples. Vary only the presence of similarity links while keeping the same triplets and output format. Evaluate per-class sensitivity and false positives at a threshold fixed on a different unlabeled collection. This tests whether context can preserve rare sounds.

## Reproduction

Run `bash rescore.sh` in this folder. It uses cached embeddings and the four saved replies, makes no model requests, checks hashes and recreates the evaluation, controls and displays. The full local path requires the nearby beans_gap, beans_presence, beans_tier4 and beans_crow folders from the earlier work. [Verification](verify.py) independently averages neighbors and compares all individual decisions. The only code fix made after the calls and before scoring was [renaming a duplicate NumPy output field](io_fix.md). Initial code, checksums, and the four prompts are retained. [Frozen analysis](protocol.md) · [Post hoc threshold design](followup.md) · [Local retrieval design](local_protocol.md)

For the portable archive, run `python3 review.py` after extracting it. Only the standard library is needed to verify and rescore the saved question-level decisions and compare them with the summaries. Open `groups.html` and `comparison.html` directly in a browser. Full feature extraction and inference require the original sibling directories. The archive contains no model weights or original WAV files.
