# From sound vectors to language model inputs

Copy [sound_keys.py](sound_keys.py) into a project using NumPy. Build a reference set once. Each subsequent recording uses one continuous input position, regardless of the width of the audio code. This computes a geometric transformation. Your language model still has to interpret its inputs.

## Try it on a CPU

~~~sh
python -m pip install numpy==2.3.4
python example.py
python test_sound_keys.py
~~~

The example uses synthetic arrays. Its four centered similarities are about −0.034, 0.108, −0.005 and −0.065. After projection and rotation they are −0.287, 0.907, −0.041 and −0.542. The nearest reference is still number 2. No language model output is simulated.

## Use your own encoder and model

1. Run a frozen encoder on four references and one query. Use the same normalization and pooling for every recording. Let `R` have shape `(4, audio_width)` and `q` have shape `(audio_width,)`.
2. Get the language model's **input** embeddings for four unrelated single tokens, one row per token. We used the tokens for lake, salt, rope and tank, each with a leading space. Call this array `words`. Estimate `native_norm` with the median length of a sample of ordinary input embeddings. The factor of five below was selected on artificial trials for one Glimmer model.
3. Tokenize a real chat prompt with five placeholders. Verify that each placeholder is one token and record its position in the final tokenized sequence. Use the model's own chat template. For example, the user portion in one of our trials read

~~~
Classify the last item by matching it to one of the four examples.
 @ A
 @ C
 @ D
 @ B
 @
Give the label of the most similar example. Output exactly one of A, B, C, D.
~~~

4. Replace the placeholder vectors after the text embedding lookup, before any decoder block. The function accepts a single embedded prompt with shape `(tokens, language_width)`. It leaves the input array unchanged.

~~~python
from sound_keys import make_space, insert

space = make_space(R, words, scale=5 * native_norm, ids=clip_ids)
five_vectors = space.sequence(q)
inputs = insert(prompt_embeddings, positions, five_vectors)
~~~

5. Give `inputs` to a local model that supports continuous input embeddings. For a compatible PyTorch decoder, one possible first-token readout is

~~~python
import torch

model.eval()
with torch.inference_mode():
    weight = model.get_input_embeddings().weight
    x = torch.as_tensor(inputs, device=weight.device, dtype=weight.dtype)
    result = model(inputs_embeds=x.unsqueeze(0), use_cache=False)
    first_id = result.logits[0, -1].argmax().item()
~~~

This sketch assumes an unpadded prompt and a model that accepts `inputs_embeds`. Check the decoded piece and continue generation to verify the actual stop. A first token of C would denote the second reference in this example. A different prompt may elicit explanation, invalid letters or a continuation of the alphabet. Never silently map an invalid answer to the nearest legal token. Local model wrappers differ. The tested Glimmer experiment used a custom llama.cpp reader.

## What the map preserves

The reference centroid is computed **without the query**. Projecting the centered query onto the centered reference span multiplies every reference cosine by the same positive factor after normalization. It preserves their ordering. Next, the orthogonal map obtained by a small singular value decomposition places the projected configuration into the subspace of centered word embeddings. This last step preserves all pairwise cosines. A dot product is an essential comparator. The operation already isolates the information needed for matching.

* Use `space.encode(Q)` for a matrix of additional queries with the same reference set. Keep the references and the query in the same coordinate system.
* Supply stable, unique strings as `ids` for repeatable ordering by reference identity. IDs are used only for a permutation and never passed to the language model. Omit them to reproduce the study's ordering by hashes of centered float32 vectors. That option can change with very small input perturbations. Set `normalized=True` only for pre-normalized codes.
* Use at least two distinct examples. The two centered sets must each span exactly `n - 1` dimensions. A query perpendicular to the reference span has no distinguishing information. Degenerate inputs raise an error. Do not assign a default answer.
* The implementation matched the recorded input bytes for all 640 original recognition questions and 3,138 wider reference tests in the research environment, with IDs omitted and normalized codes. The [counts](matches.json) are checks of the input construction. Accuracy depends on the model, encoder, references and prompt. Transfer to a different language model is unverified.

This method uses labeled reference examples and no learned adapter. The arbitrary word vectors help orient a comparison. They do not supply the identity of a sound.
