# Give Glimmer five sounds and ask an ordinary question

This is a small, local research demo. Four sounds are examples. The fifth is a query. A frozen text model receives each sound as **one continuous input vector**. An ordinary user message asks for the label of the closest example. The model gets no table of scores, names, transcripts or ranking. It can output any of its 202,048 tokens. We accept one of the four expected letters followed immediately by an end marker. The decoder has no retries.

## Replay a question

With Python 3.11 installed, run these commands in the unzipped folder.

~~~sh
python -m pip install numpy==2.3.4 scipy==1.16.3
python talk/ask.py --example crow
python talk/ask.py --example otter --row 9
python talk/check.py
~~~

The example command rebuilds the audio representation and reads the stored model response. The check rebuilds the projections, confirms the links between the conditions, regrades all 640 trials and checks the archive. It needs no checkpoint, network or GPU after installing those packages. For the stronger projection and rotation checks use [the companion guide](ROTATION.md).

The first crow example shows why two letters appear in the output. In episode order, the four clips receive the temporary labels A, C, D and B. The model emits C followed by the end marker. C identifies the **second** clip. It is reference B in the released question. The 95.7% probability on this instance is the model's full first-token probability for that answer, before any renormalization. Other examples include errors. The printed bracketed names mark where vectors sit. Those names never reach the model.

## Run a fresh forward pass

Follow the [Linux and CUDA setup](demo/README.md#setting-up-glimmer-elsewhere) for the official [Meta Muse Glimmer 1.5 30B GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF). Then run any of the following.

~~~sh
bash tools/python.sh talk/ask.py --check --live
bash tools/python.sh talk/ask.py --example unseen --row 3 --live
bash tools/python.sh talk/ask.py --vectors five.npy --live --save-slots acoustic-input.npz
bash tools/python.sh talk/ask.py --audio a.wav b.wav c.wav d.wav q.wav --live
~~~

Use five rows of finite floating-point vectors with the same width from 4 to 6,656. Supply the four references in order and the query last. The code uses a nonsequential assignment for new examples. It returns the chosen reference or null if the response is not a complete one-letter message. A separate cosine calculation provides a comparison after the model runs. The optional slot export contains the five numerical inputs, positions, binding and tokenized template. The output file must be new. The WAV route requires the SongMAE lab and checkpoint. It uses a single encoder. The saved examples use five encoders.

## What changed in the study

We used the 600 four-way recognition questions for crows, giant otters and unseen species from [BEANS-Next](https://arxiv.org/pdf/2610.10663#page=8). We kept 40 zebra questions separate. We did not train or fine-tune a connection. Each question supplies its own examples. The procedure centers audio on the references, removes the part of the query orthogonal to their span and rotates the whole configuration toward four unrelated word directions. This is a reference-dependent transformation. One of the five encoders, Perch, had species supervision.

| Interface | Valid first letters | Correct first letters | Correct with immediate stop |
|---|---:|---:|---:|
| Original continuation A, B, C, D | 6 | 5 | — |
| Change only the order of the four letters | 580 | 410 | — |
| Explicitly ask to reuse a label | 570 | 405 | — |
| Change order and explicitly ask for reuse | 599 | 414 | — |
| Pattern completion chosen on artificial examples | 598 | 421 | 31 |
| Ordinary question chosen on artificial examples | 600 | 406 | 406 |

An em dash means the second token was not tested in that condition. In 591 of 600 trials the original prompt produced the space-prefixed E. Restricting it to A–D gave 410 correct for the same input. Pattern completion frequently emits a line break after the letter. Only the ordinary question had a correct one-letter format on every trial. Its 406 answers include 17 successes on cases where the direct acoustic comparison was wrong, and 28 misses on cases where the comparison was right. The direct calculation got 417 correct. These are exploratory rescores of tasks that informed earlier studies.

The [full readout table](speak/paired.csv), [artificial prompt pilot](speak/selection.json), [unrestricted design](docs/unrestricted.md) and [initial free-choice test](docs/free-choice.md) separate selection from evaluation. The same source can appear in multiple roles. Intervals in [the paired report](speak/scores.json) resample 543 query identities. No arithmetic comparison proves that the language model knows what the sounds mean without examples.

The archived [research release](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1) supplies the benchmark identifiers and reference answers. The local replay includes derived acoustic features. The dataset, tokenizer template and checkpoint have their own terms. See the [licence](sources/LICENSE) and [usage policy](sources/USAGE_POLICY.md). No pretrained checkpoint or raw audio is included. Different numerical libraries can alter the last bits of the projection. The checker recognizes a specific one-coordinate rounding difference on the ninth otter example, documented in [the recorded comparison](proof/roundoff.json). All other unrecognized digest differences fail verification.
