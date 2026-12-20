# Turn a SongMAE sequence into continuous input embeddings

This small CPU example rebuilds the **actual 1,000 × 6,656 inputs** used for one five-second zebra finch recording. The package contains layer-six frame features, the 24 input embeddings used as landmarks, the two ordinary chat templates, selected checksum rows and the nearest-token IDs measured on this machine. It does not contain the waveform, weights or annotations.

## Reproduce the geometry

In an extracted copy, use Python 3.11 or newer with NumPy and SciPy. The tested versions are NumPy 2.3.4 and SciPy 1.16.3.

```bash
python example.py
```

The example chooses 24 actual frames and fits one centered, scaled isometry to the recording. It checks that reversing the placement recovers the original features and that **all 499,500 distinct pairwise cosines** of the centered sequence are preserved. It recomputes the nearest of the 24 words and compares this with the previously recorded full-table winner at every frame. The cosine and inverse checks use numeric tolerances because libraries can differ by a few floating-point bits. A byte-level match is reported separately.

To rerun the independent 202,048-token search, install the `gguf` Python module from llama.cpp and provide the same [local Q4_K checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF).

```bash
python example.py --gguf /path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
```

The nearest names are diagnostics. The full floating-point sequence goes into the model. On this recording every closest token came from the 24 reference names, but this is an observation about the data. The algorithm includes no guarantee that a closest token must belong to that bank.

## Use your own recording

Give `SongPlacement` a finite array of continuous frame vectors and a second array of input embeddings for unrelated, distinct single tokens. Use a width at least as large as the encoder width. In this experiment 24 rows at 1,536 dimensions determine the orientation in 6,656 dimensions. Dimensions outside the 23 directions spanned by the centered landmarks are preserved. All gain and centering decisions are shared across the entire song.

```python
import numpy as np
from song_frames import SongPlacement, inject

# frames has shape (time, audio_width). words has shape (24, model_width).
placement = SongPlacement(frames, words, target_norm=5 * median_native_norm)
slots = placement.transform(frames)
control = placement.transform(frames, oriented=False)
np.testing.assert_allclose(placement.inverse(slots), frames, atol=2e-6)

# Tokenize the chat template first. The template reserves one position per frame.
prefill = inject(prompt_embeddings, prompt_ids, placeholder_id, slots)
```

Use the language model's **input** embedding table for `words` and `prompt_embeddings`. The original target length was 5 × 5.131447792053223. Set `contiguous=False` in `inject` for the clocked version. The included templates reserve the leading-space token ` @` for each vector. Check that token under the exact tokenizer you run. Use a new context and pass the prefill matrix to the native generation interface. Turning vectors into nearest token IDs would discard the differences this experiment tests.

There is no fitted adapter or labelled example. This mapping is computed separately per recording. Arbitrary names like “lake” have no shared meaning from one song to the next. Reuse a single placement if you need to compare frame coordinates within a recording. A single transform for different recordings is a separate scientific question.

## What this package can establish

The geometric checks do not measure whether the language model parses the song. Model inference and evaluation remain separate. The recorded nearest tokens are input-table comparisons. No generated answer or ground truth enters this demonstration. All included data are derived from the local research recordings and weights. Check their original terms before redistributing.
