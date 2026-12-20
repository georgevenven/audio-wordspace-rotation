# Reporting the additional BEANS-Zero experiments

Use the full public [BEANS-Zero release](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Zero/tree/e9e45ffff7500867c885ef74c245c07e66677084) with classification accuracy or named-class macro F1 through the [public compute_metrics function](https://github.com/earthspecies/beans-zero/blob/31d4487ee6452ae6c31853d45fd38b7d4150372d/beans_zero/evaluate.py#L347). Freeze the complete answer ledger separately from the hidden label columns before joining any row. All previous documentation and the information access correction in [survey-options](survey-options.md) apply. This is exploratory work. Some taxonomic tasks share a common set of examples. Count the unseen-taxa holdouts only once per distinct recording when discussing the number of recordings.

Report these procedures consistently even if another performs better. Use the original tables for all tasks and the larger of the two NatureLM values for the six comparisons also in the newer paper. Compare rounded results at published precision, retaining raw values. Scores in the first two columns below answer different questions. Never pool them as independent observations or select a method on the answer key.

| Group | Main procedure | Secondary comparison |
|---|---|---|
| Unseen animal identification | Highest unrestricted Perch score, external name | Inventory-restricted frozen ensemble and Glimmer name translation for common names |
| Cornell Bird Identification | Highest unrestricted Perch score, external name | Inventory-restricted frozen ensemble |
| ESC-50 | Glimmer reading both sets of top sound tags | Compiled matrix, with one Glimmer judgment per tag and order |
| HumBugDB | Glimmer interpreting peaks decoded through synthetic tones from SongMAE | Glimmer's female frequency grid and direct harmonic measurements |
| Watkins | Glimmer reading acoustic events with restricted names | Frozen ensemble restricted to the inventory |
| HICEAS | Glimmer reading peaks decoded through synthetic tones from SongMAE | Prior knowledge of boing combined with direct waveform detector |
| Enabirds, RFCX | Fused recognizers with the fixed central threshold | Perch at the fixed threshold |

The masked test uses a separate pair of columns for the nine taxon releases. Compare the strongest prediction after a hierarchical vote over the five nearest unmasked species with Glimmer conditioned on the three nearest unmasked species. The latter converts back to common names with the independent common-name study. Use two option orders, average aligned logits and report one overall prediction per question. Compare a prompt with no matches and a shuffled control. Compare systems to [the original NatureLM tables](https://arxiv.org/pdf/2411.07186#page=9) including the [taxonomic holdouts](https://arxiv.org/pdf/2411.07186#page=10), and [both NatureLM releases](https://arxiv.org/pdf/2610.10663#page=6) where applicable.

The nearest-label step is part of the benchmark. A classification answer outside the inventory is always moved to a closest reference name. On detection the public post-processor first computes nearest strings against complete multi-label answers and the absence token, then splits on commas for scoring. Verify each official number with a separate implementation. Fix Python hash seed zero and additionally bound the effect of classification ties. Report the unmodified output as well. With comma-containing marine names show the difference between ordinary accuracy and the separate Top-1 accuracy field. Do not treat small differences between rounded point estimates as significance tests. Model exposure to the exact recordings is unknown.

Use 1,999 resamples to describe sensitivity to repeated exact waveforms. For classification, draw whole waveform groups with replacement. For macro F1, use the Bayesian bootstrap with one exponential weight per distinct waveform. This keeps all observed classes in every replicate, which matters when a class occurs only once. These uncertainty bands do not cover pretraining overlap or variation among sites.
