# Can a frozen text model use a recording as a key?

Suppose you play a listener four clips, label them A through D and then play a fifth. Can the listener use the first four to interpret the fifth? Here we use a text model as the listener. We put one vector per recording directly into its input. We can then turn all five vectors together and test whether the answer changes, even when **every pair of sounds stays equally similar**.

## A worked trial

The first crow question in the saved order has answer B. Here is the complete pattern after the instruction. Each bracket occupies one input position. Its content is the continuous representation of that recording. No brackets or clip names reach the model.

~~~
[first sound]  A
[second sound] B
[third sound]  C
[fourth sound] D
[query sound]
~~~

Only the next token is scored. With the five projected sounds in random coordinates the local model assigned 33.7% to C and 23.7% to B, conditional on the four letters. After a shared rotation it assigned 74.6% to B. The nearest reference by exact cosine was B in both cases. Turning the query independently put A first. You can [replay the trial](turn/guide.md) with `python turn/listen.py --example crow`, look up its [recording hashes](proof/questions.csv), and inspect the [actual prompt](proof/format.json). The full study retains failures and successes.

## 1. Make a code for each recording

Use at most the first ten seconds of each file. The initial experiment takes one unit vector from each of SongMAE, AVES, BirdAVES, Dasheng and Perch. For a time series, average frames. For the retained layers of the two AVES models, normalize each time average before averaging the three layers. Concatenate the five unit vectors and normalize again. This gives 5,632 coordinates per recording. Perch received species supervision, so this ensemble cannot isolate self-supervised representations. The [follow-up specification](docs/replication.md) isolates one encoder at a time.

A strict control passes these codes independently to the language model. The main comparison first gives all five codes the same origin. Subtract the mean of the **four reference clips only** and normalize each row. Write the four centered unit rows as \(r_1,\dots,r_4\) and the centered unit query as \(q\). The unnormalized centered references sum to zero. After normalization there is still a linear dependence. Their span therefore has at most three dimensions.

## 2. Remove the component that cannot discriminate these four sounds

Stack the reference rows into \(R\). Take an orthonormal row basis \(V\) for the span by singular value decomposition. Keep singular values larger than one millionth of the largest. With column-vector notation for the query, compute

\[
p = V^\top V q,\qquad e = q-p,\qquad q_\lambda =
\frac{p+\lambda e}{\lVert p+\lambda e\rVert}.
\]

Compare the original \(\lambda=1\), partial removal \(\lambda=0.25\), and full removal \(\lambda=0\). The reference rows stay fixed. Because \(Re=0\),

\[
R q_\lambda = \frac{R q}{\sqrt{\lVert p\rVert^2+\lambda^2\lVert e\rVert^2}} .
\]

For a nonzero projection the denominator is a single positive number shared by all four candidates. **All four scores change by the same factor. Their order cannot change.** The angular gap can grow considerably. Keeping only the perpendicular residual is a negative control. A zero projection contains no directional evidence and should be flagged in a new application.

This is an operation on the query **relative to the supplied examples**. Its coefficients contain the information needed to reconstruct the relative similarities. We give the model no printed scores, selected answer or sorted list. Directly multiplying \(R q\) remains a valid and usually cheaper classifier. The point of the experiment is to measure whether the language model can access that information.

## 3. Move the same configuration through the text model

After full projection, all five directions lie in a common three-dimensional space. Compare two ways of placing them in the 6,656 input dimensions of Meta Muse Glimmer 1.5 30B.

* **Random placement.** Pad with zeros, permute and flip signs with a fixed seed, and apply an orthonormal discrete cosine transform. Use seed 100 for one pass. For the three-pass readout, average the four-way probabilities from seeds 100, 101 and 102.
* **Word placement.** Order the four centered reference vectors by hashes of their values. Pair them in that order with the input embeddings for *lake, salt, rope* and *tank*. The four words are unrelated to the animals and answer letters. Center those embeddings. Write the ordered acoustic reference coordinates and the word coordinates in their own orthonormal bases as \(X,Y\in\mathbb{R}^{4\times3}\). If \(X^\top Y=U\Sigma W^\top\), use the orthogonal map \(UW^\top\). This is a closed-form Procrustes solution with reflections allowed. Apply it to **all five** coordinate rows and expand in the word basis. Keep the original presentation order throughout the prompt. The query never determines the pairing or the transform.

Both maps preserve all ten pairwise inner products before rounding. Both use the same vector norm and the same token positions. A third control rotates the configuration at random *inside the same word subspace*. That separates the choice of subspace from how the four examples point within it. Further controls change the words or the pairing, or disrupt only the query. Adding the word centroid after scaling each direction is a separate test. It preserves relative distances but generally changes cosines.

## 4. Read the answer

Replace five positions in a fixed 194-position template with the resulting vectors. Give each a norm five times the median norm of 1,024 sampled native embeddings. The scaling, placement family for the random baseline and prompt were selected with artificial examples. The word frame was a follow-up. All ordinary token embeddings and all model parameters stay fixed. The first forward pass yields the four legal logits. Take their argmax for one pass. Use conditional softmax probabilities for averaging passes. The [free-choice check](docs/free-choice.md) instead takes the highest logit over the entire vocabulary, records how much probability remains on the four answers and counts invalid first tokens as errors.

The primary animal analysis uses the same 600 questions across the three [BEANS-Next](https://arxiv.org/pdf/2610.10663#page=8) four-way recognition tasks. The 40 zebra finch questions stay separate. The two endpoints are correctness against the released key and agreement with centered cosine. They answer different questions. Matching an erroneous cosine answer improves only agreement. We compute paired effects with 9,999 resamples of query identities. Reuse of reference recordings and repeated investigation of these tasks limit those intervals. We also remove duplicate pairs, exclude one source at a time and subsample episodes with no reused recordings within each draw.

## What “zero-shot” means here

There are zero gradient updates to the audio encoder, the interface and the language model. The model receives labeled references in context, and word placement solves a small, instance-specific geometry problem. This is one example per candidate with a training-free interface. The experiment tests binding and retrieval. Naming a bird from one unpaired vector is a stronger problem. A vocabulary supplied by a species classifier, synthetic examples paired with direction words, and language generated from acoustic measurements are three additional, explicitly different sources of meaning.

## Implementation and verification

| Operation | Implementation | Independent check |
|---|---|---|
| Build pooled codes | [clips.py](induction/clips.py) | [Source and dimension checks](induction/codes.sha256) |
| Center and embed | [carrier.py](induction/carrier.py) | [Synthetic selection](induction/selection.json) |
| Split and renormalize | [geometry.py](span/geometry.py) | [Rebuild from stored codes](proof/replay.py) |
| Align and rotate | [rotate.py](orient/rotate.py) | [Compare every pair after injection](turn/check_inputs.py) |
| Measure decisions | [One-pass and repeated readout](span/grade.py) | [Recompute the rotation comparison](turn/rescore.py) |
| Interpret controls | [Study boundaries and prior work](docs/position.md) | [Reuse analysis](docs/reuse.md) |

The compact [replay package](release/rotate-and-listen.zip) works offline with precomputed encoder outputs. A live run also needs the matching model and runtime. The [setup guide](demo/README.md) covers both. An offline replay verifies the arithmetic and the consistency of the stored evidence. Verifying the language model itself requires a new forward pass.
