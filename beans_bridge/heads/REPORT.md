# Do the same parts of a text model help it look up sounds?

**A small, measurable part of the signal transfers.** We located 16 attention heads by watching Glimmer copy text. On new animal questions, changing the label information carried by those heads moved its letter scores in the expected direction. The effect was largest when the changed binding belonged to the nearest sound. These heads alone rarely overrode the rest of the network.

This is a study of an internal computation during a specific four-way completion. The older template often predicts E when unconstrained. The results below describe conditional letter scores or internal activations. They cannot identify the mechanism of the improved user prompt without a separate intervention on it. See [the first-token check](../docs/free-choice.md) and [the repaired interface](../talk/guide.md).

## A text-only selection criterion

We used 256 artificial cases. Each has four different vocabulary tokens, one label after each token, and a final token repeating one key. For each of 1,664 attention heads we measured how much attention the last position paid to the **letter following the repeated key** relative to the other three letters. We chose the 16 highest scoring sites subject to a cap of four per layer. These sites were fixed without using animal audio or labels.

We also used 16 controls from the same layers and key/value groups, a random group matched by location, and a group with high total attention to letters but less selectivity for the correct one. The selection task exposed a mismatch. On the text pilot the chosen group put 85.2% of its attention on letters, the same-location control 47.8%, the random control 14.8% and the high-attention group 78.9%. The latter relaxes location matching and shares two sites with the first control. No one control matches every property.

## Which label moves?

A donor run changes the four labels cyclically. The receiver keeps the original prompt. At each chosen site we replace the last position's pre-gate attention output with the donor's and allow the remaining network to run. The output statistic is the change in the logit of the new label minus that of the old one. The old label belongs to the closest centered cosine match, which can differ from the benchmark answer. All 600 questions count.

| Intervention | Mean change in the new versus old letter contrast | 95% interval |
|---|---:|---:|
| Change all four labels in the prompt | +2.124 | +1.995 to +2.255 |
| Transfer the selected 16 heads | +0.363 | +0.325 to +0.401 |
| Transfer the first four selected heads | −0.001 | −0.006 to +0.005 |
| Transfer the 16 location-matched heads | +0.229 | +0.200 to +0.258 |
| Transfer the 16 high-attention heads | −0.319 | −0.371 to −0.267 |
| Transfer the 16 random heads | −0.042 | −0.050 to −0.034 |

The selected-versus-location difference was +0.134 logits, with a query-resampled 95% interval from +0.091 to +0.178. It was positive on each of the three main animal tasks. It was also positive on a held-out text set. **The same comparison reversed on constructed Gaussian vectors**, at −0.060 with an interval from −0.118 to −0.003. This qualification matters for any general claim about unfamiliar inputs.

The new target letter won the four-way comparison in 56/600 unmodified cases, 77 after transferring the selected 16 and 377 after changing the full prompt. Even after the small transfer, the old match remained the winner on 448 trials.

## Hold the sites fixed and change just two labels

We repeated the transfer for every pair of labels on each question. Of 3,600 pair swaps, exactly 1,800 involve the closest sound. We orient each change using the acoustically closer of the two swapped keys. Resolving an exact zero as half a success, the selected heads shifted the relative logit in the predicted direction in 79.7% of the nearest-involved swaps and 55.1% of the others.

The mean signed change was +0.425 logits when the closest match moved and +0.023 otherwise. The difference was +0.402 with an interval from +0.361 to +0.442. The **same sites**, the same amount of intervention and every possible pair were used on each question. This controls for a general preference to copy a letter. Pair swaps within one question were averaged before resampling.

## Does the sound representation matter at these sites?

1. **Remove the perpendicular residual.** The centered one-pass readout agreed with direct cosine on 235/600 cases. Transfer the 16 activations from the projected run and agreement rises to 290. Transfer the same-location controls and it rises to 262. The unmodified projected model reached 468. Moving the centered activations in the other direction cost 38 agreements. The paired advantage of the chosen over the location controls was 4.67 percentage points, with an interval from 1.81 to 7.69.
2. **Rotate the same five vectors.** Now keep the receiver in its original projected random coordinates. Run ordinary and relabeled donors in each frame. The selected group carried a mean binding contrast of +0.363 in random coordinates and +0.419 after rigid word placement. This +0.056 change had an interval from +0.028 to +0.084. The change exceeded that of the same-location group by +0.061, with an interval from +0.028 to +0.094. A random turn inside the very same word span yielded a smaller signal.
3. **Transfer the ordinary rigid activations.** Cosine agreement increased by 19 and correct animal answers by 17 in the fixed random-coordinate receiver. The paired changes were +3.17 points [1.14, 5.32] and +2.83 [0.84, 4.83]. Mean probability on the four legal answers fell 0.52 points. The reverse transfer cost only three agreements [−1.65, +0.51 points]. This asymmetry and potential out-of-distribution states make a proportion-mediated claim inappropriate.

## An internal readout is different from a model answer

Simply summing attention to the four labels across the selected sites correctly identified 529/600 cosine choices and 405/600 benchmark answers. The unmodified one-pass output identified 468 and 364. But the random location-matched group also identified 502 and 399. That proximity makes prediction accuracy alone a weak way to isolate a mechanism. No attention-derived prediction replaced a benchmark answer.

## Checks and files

The first intervention experiment used 28,328 forward passes, including held-out text, artificial inputs and the 40 zebra examples. The instrumented receiver matched all 1,280 earlier four-letter logit vectors exactly. Every full donor replacement and all 40 self-replacements had zero maximum logit discrepancy. The independent attention reconstruction had maximum relative error 0.000402 or less. In the rotation intervention 1,920 complete input hashes and all corresponding letter logits matched. The checks use one local checkpoint, quantization and runtime.

The intervals resample 543 distinct query recordings 9,999 times. Shared reference clips and repeated use of this benchmark limit interpretation. The studies are exploratory. For the motivation and limits see [induction heads](https://arxiv.org/abs/2209.11895), [activation patching](https://arxiv.org/abs/2309.16042) and [the related work notes](../docs/position.md).

* [Selection and original protocol](../docs/heads.md), [added controls](../docs/swaps.md), [rotation protocol](../docs/rotation-patch.md).
* [Chosen locations](selection.json), [mass control](mass-control.json), [first study](scores.json), [rotation study](../rotor/scores.json).
* [Independent offline check](../results/check_heads.py) replicates the site selection and 55 summary quantities from stored responses and pooled audio codes. Run it with Python 3.11 and NumPy.
