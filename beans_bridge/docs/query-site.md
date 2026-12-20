# When does a sound become coupled to a letter?

In [the first intervention](../heads/REPORT.md) the last position of the assistant prefix was also the sound being looked up. That answer often continued the alphabet. In the complete [ordinary question](question.md) there are 28 additional input positions after the query. The selected attention heads might carry the new binding at the audio input itself, at the final position, later in the instruction or nowhere useful. This study uses the same 16 text-selected sites, the same 16 other heads from the same layers and key/value groups and the same 16 high-attention controls. There is no new site selection on audio, text or interventions. These choices and the earlier results are known.

## Rebinding a key

Use the 600 original pooled animal questions. Keep the separate zebras, two exact repeats and their existing identifiers. Reproduce the ordinary full-vocabulary user question with random and word-oriented projected keys and the existing non-sequential assignment of A–D. Repeat the forward pass with the **letters alone** advanced one step. These are the donors. Replace the pre-gate outputs of the designated heads and let the receiver finish its forward pass. Within either orientation, interchange one of four sets of positions per group.

1. Only the acoustic query, position 175 with indexing starting at zero.
2. Only the position at which Glimmer predicts its answer, 203.
3. All 28 positions after the query.
4. The query and all following positions.

Define a binding contrast for the specific label of the nearest example, as before. If the nearest example's original letter is B and its new letter is C, subtract the original (C minus B) logit difference from the same difference after the transfer. Every case counts, including when the example is wrong, or when the model picks some third letter. Apply exactly the same comparison to the entire changed prompt and to a change of all heads at the query. Changing every head at the final position should reproduce the donor's logits. A transfer from a run to itself should leave the receiver unchanged. Verify these facts by input and output checks. Record first tokens and probabilities on the four letters, separately from the logit endpoint. Interventions never enter a benchmark score.

The primary comparison is between the selected heads and the same-layer controls **at the acoustic query in the word-oriented condition**. Secondary comparisons include how the effect differs by position, high-attention controls, analogous results with random coordinates and how often the prediction switches to the new label. Many more sites are replaced in a range intervention than in a single-position intervention. Their effects need not add. These results ask where a replacement has an effect on later computation. They do not tell us that a component constructs the correct answer by itself.

## Change orientation at a fixed receiver

With the random receiver fixed, transfer either ordinary or rebound word-oriented activations. Take their difference in the binding statistic. Compare to transfer between random runs at those same sites. Run the reverse intervention with a fixed word-oriented receiver. Do this at the query and at the final position for each of the three site groups. Measure the change in agreement with the acoustic comparator after an ordinary transfer. A shared frame rotation preserves every cosine. It can still modify how much information about letters is passed on. The activation combinations need not occur naturally. Do not interpret the results as a fraction mediated.

Check the complete prompts and logits against the earlier saved decisions. Use paired 95% intervals resampling whole query file groups 9,999 times and retain the no-duplicates and task-specific results. There are many secondary endpoints. No special treatment of favorable signs or post hoc replacement of the original intervention. This is an extension on already seen prompts and a single quantized model.
