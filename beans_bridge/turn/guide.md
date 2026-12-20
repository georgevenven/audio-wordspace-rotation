# Five sounds and four unrelated words

The local Meta Muse Glimmer 1.5 30B model sees the same 194 positions in every trial. We replace five positions with continuous vectors. The four known sounds appear alongside the four output letters. We ask for the letter of the unknown sound. This is an in-context task. It needs four supplied reference recordings. No one trained a connection to Glimmer.

## Quick start

Use Python 3.11. The offline commands require NumPy and SciPy. All three commands work without a GPU, a network connection or the 30B checkpoint once those packages are installed.

```sh
python -m pip install numpy==2.3.4 scipy==1.16.3
python turn/test_frame.py
python turn/listen.py --example crow
python turn/rescore.py
```

The example prints conditional probabilities from stored logits. The four examples are the first items in the original shuffled order within each task. The rescorer verifies the archive manifest, derives the query and exact acoustic ranking from stored features, checks their hashes, reads every language response and recomputes all primary paired results. The [earlier replay](proof/README.md) reconstructs the underlying acoustic projection and the original random orientation from scratch. To inspect a single example, see [the reported logits](orient/beans.jsonl), the [question order and released answers](proof/questions.csv) and the [fixed prompt](proof/format.json).

## What changed

Center each audio vector on the four examples and normalize. Project the unknown recording into the span of the four examples and renormalize. In this study that span always has three dimensions. One fixed isometry maps this geometry into Glimmer's input coordinates by signed permutation and cosine transform. Another uses [an orthogonal Procrustes alignment](orient/rotate.py) to point the four reference vectors toward the input embeddings for *lake, salt, rope* and *tank*. The assignment is by hash of each reference vector, independent of presentation order and the query. None of those four words has to appear in the prompt. A single rotation places the full configuration, with all ten pairwise similarities intact. A separate translated condition adds the word centroid, preserving only distances up to a common scale.

The model gets no scores or ranking as text. In this construction a linear readout of the projected query could recover the relative scores. This experiment asks how a particular frozen language model uses that information. It tests a training-free, reference-dependent interface. It does not test recognition without examples or establish that sounds have an intrinsic meaning in language space.

## Main results

The same one-pass model produced the following outcomes on BEANS-Next crow, giant otter and unseen species recognition, 200 examples each. Every row uses the same acoustic features. The translated row changes scale and origin.

| Input | Correct out of 600 | Agreement with cosine |
|---|---:|---:|
| Random orientation | 364 | 468 |
| Random turn in the same three word directions | 372 | 465 |
| Rigid orientation toward the four word embeddings | 410 | 539 |
| Rigid with the query turned independently | 163 | 158 |
| With word centroid added | 414 | 563 |
| Direct centered cosine | 417 | 600 |

The rigid rotation gained 73 and lost 27, a 7.67 percentage point difference. Resampling 543 distinct query hashes gives a 95% interval of 4.43 to 10.96 points. The references are reused. Removing every episode involving any one file leaves a gain of 6.94 to 8.12 points. In 964 of 1,000 overlapping subsamples selected with no recording reused within the subsample, the gain was positive. These subsamples have a median of 77 questions. Their range is a sensitivity check. This was a follow-up on repeatedly inspected tasks. It does not replace a fresh test.

Direct cosine is still competitive. See [the paired analysis](turn/paired.json) for the individual tasks, alternative controls, 40 supplementary zebra examples and duplicate-excluded scores. The original [full input check](turn/checks.json) verified the hashes of 8,960 complete model tensors against the local checkpoint. The largest deviation of any cosine between the random and rigid versions after float32 scaling was 1.17 × 10⁻⁸. All four ranks were identical on all 640 episodes.

## Live local model

For new inputs follow the [live Glimmer setup](demo/README.md). The example pairs use pooled SongMAE, AVES, BirdAVES, Dasheng and Perch embeddings. The latter received species supervision. The WAV route uses just the final layer of SongMAE and needs the lab repository. The NumPy route accepts five floating-point rows in one encoder space, in A through D order followed by the query. Use four distinct, nondegenerate references. No model weights or audio files are in the package.

```sh
bash tools/python.sh turn/listen.py --check --live
bash tools/python.sh turn/listen.py --example otter --live
bash tools/python.sh turn/listen.py --vectors five.npy --live --save-slots inputs.npz
bash tools/python.sh turn/listen.py --audio a.wav b.wav c.wav d.wav q.wav --live
```

The live check rebuilds all four input tensors for each example and verifies the token hashes, answers and four selected logits. It targets the original hardware and model build. Different numerical libraries or GPUs may give small differences that fail the strict check. For the full study, [checks.csv](turn/checks.csv) records maximum angular and distance errors per episode. The offline commands cannot independently verify the provenance of the supplied logits. The local forward pass is the way to check those.

This archive contains derived measurements and public benchmark identifiers for local research. The original data and model remain subject to their respective terms. See the [BEANS-Next release](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1), [Meta checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), [input template licence](sources/LICENSE) and [usage policy](sources/USAGE_POLICY.md).
