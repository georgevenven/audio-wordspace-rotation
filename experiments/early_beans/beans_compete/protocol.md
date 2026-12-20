# Three-way identification with no bird category

## Question

Can a language model interpret the embedding changes caused by editing a recording well enough to distinguish amphibians, insects and mammals? The previous presence panels allowed a rule that could label birds versus everything else to perform well. Here every correct answer must name a non-bird class. This is a custom balanced diagnostic built from the focal species metadata of BEANS-Next revision bef51eaa9cba023266505ccbd276f87e19c7fef1. It is not an official benchmark task. A non-bird annotation does not guarantee the total absence of background birds.

## Selection

Start from the 3,114 separate recordings in the earlier local shortcut check. Exclude ambiguous labels and restrict to one source, iNaturalist. There is no audio overlap with the earlier 480-recording ablation and its 128-file reference bank. Keep 90 clips per class. In each class use 50 from species absent from those 608 recordings and 40 from species present. Match the earlier panel coverage flag across classes, respectively 33 and 13 in the earlier cache lists, 17 and 27 outside those lists. The flag is a proxy for prior use. Some of the audio was used in previous experiments. Maximize distinct species in each cell, cap at four clips per species, break selection ties by fixed hash order, then reshuffle by a separate hash. Select without reference to any model output, distance, pitch, or previous success. The selection uses metadata to define the sample. Predictions use only the assigned acoustic evidence.

## Model trials

Use eight separate GPT-6.3 Astra calls at low reasoning and default service tier, one per anonymous prompt, with no solved examples, model names, clip identifiers, file metadata, answer quotas, audio or spectrograms supplied. The model gets only the three candidate class names and numeric rows with column descriptions. Each response must rank the three classes for each of 270 clips. The first choice is the primary prediction. Group IDs and row positions align responses. Require all groups, strip Unicode format characters, and audit missing or invalid values. Report any malformed group without replacement calls. A missing or invalid first choice counts as an error. Disclose any malformed ranking and omit it from rank-only analyses.

Use the first five-second-or-shorter excerpt chosen by the previous procedure within ten seconds. Check the exact waveform digest and offset. Reuse the earlier reference bank, centering, weighting and deciles without any fitting. The scores describe changes in the frozen representation after individual waveform edits. Time reversal and 50 ms shuffling use the same definitions as the earlier shortcut. Shuffling uses control fades. Leveling flattens the amplitude envelope. The four band removals cover below 1, 1–2, 2–4 and above 4 kHz. Keep the upward pitch shift out of all conditions.

1. Perch with all seven edits, the designated primary method.
2. The same Perch scores in a different row order with a cyclic permutation of class codes, a sensitivity check. Do not pool ratings or choose the better run.
3. Perch with only the two reversal and shuffle scores. This asks how much Astra can recover from the underlying measurements without the old binary threshold.
4. Perch with the three timing measurements.
5. Perch with the four band measurements.
6. SongMAE layer six with all seven measurements.
7. Untrained log-mel summaries with the same seven measurements.
8. Eight direct acoustic statistics from the same waveform.

## Analysis

Freeze protocol, input generation, prediction decoder, scoring, and comparisons before the first request. Save raw replies and verify the exact settings, assigned text and single command. Write the blind predictions and their hash before joining the focal labels. Score accuracy on all 270 and in the 150-recording subset of new species. Report confusion counts, recall for every class, per-species macro accuracy, pairwise ranking accuracy and stability under the order and code change. With equal numbers per class, top-1 chance is one third. Pairwise ranking chance is one half. A ranking is a secondary readout from the same call, not a separate binary experiment.

The four primary contrasts are primary Perch accuracy above one third, and primary Perch minus the Perch two-measurement, log-mel, and direct controls. Use 20,000 paired species bootstrap draws stratified by class and earlier-608 species status. Draw each focal species as one cluster and keep the original stratum weights. Report pointwise 95% and Bonferroni-adjusted 98.75% percentile intervals for those four contrasts. All intervals condition on the sampled calls. Other results are descriptive. In particular, a repeated prompt tests order and class-code sensitivity jointly.

## Shortcut checks

The previous binary threshold says bird when the two Perch deciles sum to at least nine. There is no unique three-way prediction from it. Report an optimistic ceiling by assigning each of the two outputs to the most frequent true class in that output using these same answers. This is deliberately label-informed and serves only as a bound on any decoder of that one bit. Also compare a fixed direct rule using the median dominant frequency. Predict mammal below 1 kHz, amphibian from 1 to below 4 kHz, and insect at or above 4 kHz. For a three-band Perch rule choose the class with greatest removal sensitivity among below 1 kHz for mammal, 1–2 kHz for amphibian and above 4 kHz for insect, splitting ties equally.

For a stronger test, exactly balance the distribution of the Perch two-edit sum across all three classes. At each sum, assign each clip weight equal to the smallest of the three class counts at that sum divided by its class count. Unsupported sums receive zero weight. This keeps every eligible clip and removes all class information carried by that sum in the weighted table. Report the retained class-equivalent mass, number of contributing files and accuracies. Also report this diagnostic with the two digits held fixed separately as an ordered pair and with the median dominant frequency grouped in the four original frequency bands. These are descriptive overlap analyses. They use labels to define weights, never to change a prediction.
