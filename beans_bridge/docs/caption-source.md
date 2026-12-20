# How much of biological captioning comes from a name?

Glimmer scored 2.264 on the biological caption task, about twice the published specialist score of 1.2. The public release has 2,999 rows versus 3,000 in the paper. We have inspected outcomes and example references. This is a post hoc diagnostic. Two limitations motivate it. A single species name can give several rare words to a caption metric. The benchmark scores wording and length against one reference. It cannot check every detail of a vocal description.

Hold the dataset and all original model outputs fixed. Use the first species hypothesis already printed to the model. When it has an English name use that name, falling back to the printed source label when absent. Compare three controls to the original, each without changing the reference.

* Submit just the top name, with no action or other text.
* Submit a generic sentence about a microphone picking up that name. Use the same sentence frame for every row, no other acoustic information and no language-model pass.
* Mask any literal occurrence of the complete top name in the Glimmer output, case-insensitively, preserving whitespace and token count. Do not mask the reference, aliases or names that appear only in abbreviated form.

Finally, compare each Glimmer caption to the captions from **every other recording with the same top source** as determined by the frozen classifier. Remove exact duplicates from the list of eligible alternative recordings. Use the mean of alternatives per question. Keep the scorer's reference document frequencies fixed over the full release. Verify the per-question scoring implementation on the original and control outputs and one explicit within-source reassignment using the benchmark code. Report coverage, mean scores and the paired difference with a resampling interval grouped by top source. This contrast is descriptive. A result close to zero can reflect weak coverage by the metric. Equal predicted sources are an imperfect proxy for equal actual species. No diagnostic will be substituted into the main scorecard.
