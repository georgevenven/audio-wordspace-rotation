# Rechecking the five-vector result

This package contains the 946 pooled audio vectors, the public question identifiers and reference labels for 640 four-way trials, and 7,680 recorded Glimmer reads. You can check the main result offline. A model download is unnecessary. The three paper tasks have 600 questions in total. The 40 zebra questions are always reported separately. The vectors and derived data are included for local research use.

From the unpacked directory run these commands using Python 3.11.

```sh
python -m pip install numpy==2.3.4 scipy==1.16.3
python proof/replay.py
```

The replay rebuilds each sequence of five continuous vectors. It checks hashes at two stages, first on normalized audio codes and then on the rotated vectors that occupy five prompt positions. It independently solves the projection in the four example coordinates. It verifies all four ranks, computes the four-choice distribution from the saved logits for each rotation, averages three distributions where applicable and compares with the public labels. Run `python proof/replay.py --scores-only` when other numerical libraries change the last bits of an SVD or DCT. This version verifies the geometry, reads the same logits and checks all counts. It skips the strict intermediate hash comparisons. Neither mode reruns Glimmer.

* [format.json](format.json) contains the exact rendered prompt, token IDs, five positions, answer IDs, gain, norm and weight identity. [outputs.csv](outputs.csv) provides four raw logits, the log probability mass of the four legal next tokens, and hashes. This is constrained next-token classification. The four-token distribution does not represent free-form generation.
* [questions.csv](questions.csv) lists one row per episode. A through D and Q are the original SHA-256 recording identifiers. A source hash can recur in multiple rows and roles. The code table is [codes.npz](../induction/codes.npz), with one row per unique recording. Its five blocks are SongMAE, AVES, BirdAVES, Dasheng and Perch. Perch has labeled species pretraining. No species scores or labels enter this experiment.
* [expected.json](expected.json) has all recalculated counts, changes, gains and losses. Uncertainty resamples query identities 9,999 times while keeping each query's observations together. The deletion range removes all episodes involving any one recording in any role, one file at a time. This is an influence diagnostic. It does not give a confidence interval. [The disjoint-file sensitivity](../results/reuse.json) and [associated contrasts](../results/accessible.json) report a separate check.
* [The direct assay](../docs/induction.md), [the change to the query](../docs/span.md) and [the reuse protocol](../docs/reuse.md) define the comparisons. The prompt and gain were selected on artificial vectors. Several approaches had already been tried on these natural questions before this follow-up. There are no trained cross-modal parameters. There are four in-context references in every prompt. The main result concerns access to relative acoustic information, with no claim of learning species names from arbitrary coordinates.

The original export reloaded the local Meta token embeddings and checked the entire prompt tensor against each recorded input digest. This archive omits the 30B language model, model embedding table and waveform files. It therefore cannot independently reproduce the original forward computations or prove the provenance of the model's outputs. The small five-sounds demo has a live option for that purpose.

## Numerical portability

The original environment used Intel MKL. A clean environment using the PyPI OpenBLAS wheels and the same library versions rounded one coordinate of one otter query differently, by one float32 step of 3.55 × 10⁻¹⁵. That vector is reused in four reads. The replay recognizes the exact alternative input and rotation digests listed in [roundoff.json](roundoff.json), prints a count when used and checks the same rank and statistics either way. It does not modify a vector. The archived logits and full model input hashes remain those from the original MKL computation. A new difference still fails strict checking.
