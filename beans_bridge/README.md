# What a frozen language model can read from sound

**Turning five audio vectors together changed Glimmer’s accuracy from 33.2% to 67.7%, even though every pair of sounds stayed equally similar.** Every one of the 1,200 replies was a single valid letter followed by a stop. Direct cosine scored 69.5%. This is strong evidence that input orientation affects the model’s access to acoustic relationships. It also shows why an acoustic nearest-neighbor rule deserves a place in every comparison.

[Listen to the recordings](exhibit/study.html) · [Run the question demo](release/ask-five-sounds.zip) · [Verify the key result](release/check-the-rotation.zip) · [Compare all 45 tasks](results/SCORECARD.md)

## What the model saw

For each question, four recordings serve as examples. Each gets a temporary letter. A fifth recording is the query. We ask the frozen language model for the letter of the most similar example. Every sound takes up **one continuous embedding position**. Glimmer receives no species names, spectrogram, similarity table or printable identifier in this experiment.

1. Average frozen frame embeddings, take unit vectors and combine the audio encoders. The first study uses SongMAE, AVES, BirdAVES, Dasheng and Perch. A separate test uses SongMAE alone.
2. Center the recordings on the reference mean. Project the query onto the space spanned by the four reference directions and normalize it. The projection preserves the ranking of centered cosine similarities and increases their separation. The query now depends on the examples.
3. Assign the four examples to four arbitrary Glimmer word embeddings by a hash of each example vector. Rotate the entire configuration toward the word directions using orthogonal Procrustes. The words lake, salt, rope and tank have no relevant meanings and never appear in the question. Compare to an otherwise identical random orientation. Both contain exactly the same ten pairwise cosines up to numerical precision.
4. Ask the same [ordinary user question](question/REPORT.md) with the same letter assignment. Decode over all 202,048 tokens. A correct first letter must be followed immediately by a stop token. Invalid or longer replies count as errors.

This is a **training-free, reference-dependent interface**. Each question supplies one labeled example per candidate. There is no gradient update, semantic pairing to the four arbitrary words or learned mapping between checkpoints. Calling the task zero-example recognition would hide the role of these references. Perch also has species supervision. The [geometric derivation](METHOD.md) explains how the earlier completion test led to this question.

## Can a simple answer bias explain the gain?

On the 600 BEANS-Next four-way recognition questions, rotating the inputs corrected 244 answers and spoiled 37. The paired difference was +34.5 percentage points, with a query-clustered 95% interval of +29.8 to +39.3 points. A shared word frame gave 540 matches to the exact cosine choice. An independent turn of the query reduced task accuracy to 26.2%. SongMAE alone scored 58.2%, falling to 26.8% with a separately turned query.

The random orientation favored the first position. We found pairs of questions where correcting that preference enough to recover one answer necessarily breaks the other. On the 598 questions without an internal duplicate, there are 237 such pairs with no question used twice. **Any fixed additive corrections to the original answer scores can get at most 361 correct. Rotating the inputs gave 404.** The bound permits separate corrections by animal task, prompt and answer letter. It remains below the observed 404 even with a small rounding allowance. The [proof and its limits](limits/README.md) can be verified using only standard Python. No shared-clip independence assumption is needed for that finite-set result.

The same messages support other checks. Changing all four letter assignments preserved the chosen recording on 534/600. Among 1,000 subsets that never reuse a waveform as an example or query, every pooled subset favored the word orientation. These subsets overlap with one another. We have [paired cases and diagnostics](question/REPORT.md) including failures.

## What beat NatureLM?

There are two different comparisons. The continuous five-position study above is a controlled experiment. The broader benchmark uses task-specific procedures, including classifiers, acoustic instruments and several ways of supplying the language model with evidence. Our [fixed scorecard](results/SCORECARD.md) names all 45 tasks and [the ledger](results/comparison.csv) records the method, sample count and scoring rule for every entry.

| Reference in the BEANS-Next paper | Higher local score | Printed tie | Lower local score |
|---|---:|---:|---:|
| NatureLM-audio v1.0 | 26 | 0 | 9 |
| NatureLM-audio v1.1 | 30 | 1 | 9 |
| Tier-specific NatureLM-audio | 14 | 2 | 24 |

These are counts at the paper’s precision for the fixed Glimmer-focused column. The local release has 37,718 questions. Forty tasks have tier-specialist figures. The paper and public data have different counts in seven of those comparisons. Numerical errors may also be reported over subsets with different parse rates. The [paper's acoustic and biological tables](https://arxiv.org/pdf/2610.10663#page=7) and [scene and reference tables](https://arxiv.org/pdf/2610.10663#page=8) give published point estimates. We have no paired NatureLM outputs. Tasks share sounds and use different metrics. The counts describe this collection of procedures and do not establish one generally stronger model.

**Tier 4 gives the clearest task-specific result.** Direct input vectors and the system with explicit evidence are kept separate below. The first three rows use accuracy. The last two use macro F1. All values are percentages on 200 questions per task.

| Task | Five-slot user question | Glimmer with explicit evidence | Arithmetic comparison | NatureLM T4 |
|---|---:|---:|---:|---:|
| Crow | 66.5 | **72.5** | 74.0 | 71.5 |
| Giant otter | **71.0** | **73.0** | 78.5 | 64.5 |
| Unseen species | **65.5** | **68.0** | 68.5 | 65.0 |
| DCASE | — | **48.23** | 48.67 | 45.2 |
| Gibbon | — | 21.13 | 18.78 | 24.3 |

In the first column the angle of the vectors carries the comparison. In the next two columns the underlying audio pipeline computes multiple explicit measures of similarity from whole clips, activity and timing. The arithmetic column uses that richer evidence, which differs from the plain cosine rule on five pooled means. It clears the same four specialist scores. The half-point advantage for the five-slot unseen-species question is one additional correct answer at this denominator.

**Tier 2 presence improved in a separate follow-up.** Glimmer interpreted Perch’s species vocabulary, which let us group the classifier probabilities by animal type. We sent the same continuous message for every question about a recording. An ordinary four-vector answer scored 91.56% averaged across birds, amphibians, mammals and insects. Averaging the Yes/No scores of two prompt formats raised this to **93.37%**, versus 92.30% for NatureLM T2. The two-prompt method led on birds and mammals. This is a secondary result on four of the ten Tier 2 tasks. Simple arithmetic got 93.18%, and the 95% interval on the paired difference was −0.44 to +0.84 points. See [what the model could read from a fixed message](taxa/REPORT.md).

## Where the information came from

* **Recognition from sound alone.** In [the ordinary turn](question/REPORT.md) the in-context sound examples supply the associations. In [the text-copying experiment](heads/REPORT.md), we selected attention heads on text alone and found that they carried some information about audio-to-letter binding on a different completion prompt.
* **Named animal categories.** The [64-name experiment](sparse/REPORT.md) used Glimmer to interpret a small subset of a supervised audio classifier’s vocabulary. Its frozen classifier weights carried those labels to many other output channels. The result is sensitive to individual anchor names and uses class-frequency information.
* **Perception and scenes.** The [pitch experiment](extremes/REPORT.md) asked Glimmer to compare the frequency ranges of named animals. Hiding their names retained most of the performance. Simple arithmetic was competitive. The [signal-to-noise audit](audit/README.md) and [caption control](results/CAPTIONS.md) identify cases where an apparently good score could be driven by recording details or the species name alone.
* **Benchmark scope.** [BEANS-Zero](survey/REPORT.md) uses a different set of tasks, metrics and information constraints. Keep those comparisons separate. A label learned during supervised audio pretraining can make a class-name question much easier.

## Run locally

The model was [Meta Muse Glimmer 1.5 30B, INT4 Q4_K](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), with local inference on a 24 GB RTX 4090. The audio encoders and language model stayed frozen. There was no hosted inference, paid API or model upload.

| Goal | Where to start |
|---|---|
| Listen and change the input | Open [the listening study](exhibit/study.html) locally, with no server. It contains selected audio examples. |
| Supply four examples and a query | Unpack [the demo](release/ask-five-sounds.zip) and follow [the guide](talk/guide.md). Replay recorded turns offline or use a local Glimmer checkpoint. |
| Try a different encoder or language model | Use the [standalone NumPy adapter](release/sound-keys.zip) with your own reference and word vectors. See [the integration notes](kit/README.md). |
| Verify the additive bias bound | Unpack [the small proof](release/check-the-rotation.zip) and run `python -I -B limits/stronger.py`. |
| Reconstruct all four presence results | Use [the presence replay](release/check-presence.zip) and its [CPU guide](taxa/GUIDE.md). |
| Recompute every BEANS-Next score | Unpack [the score replay](release/beans-next-regrade.zip) and follow [the scoring guide](results/README.md). |
| Review experimental dependencies | Run `bash tools/python.sh tools/preflight.py` in the original workspace. Local caches, libraries, pretrained weights and neighboring checkouts are needed for full reproduction. |

The full record is local. The weights and original corpora remain outside the research archive. Consult the individual data and model licenses before redistribution. This is exploratory work on one quantized language model. The strongest follow-up is an independently fixed test on new sources and another model family. The [related-work discussion](docs/position.md) identifies earlier demonstrations of training-free multimodal inputs and the narrower question tested here.
