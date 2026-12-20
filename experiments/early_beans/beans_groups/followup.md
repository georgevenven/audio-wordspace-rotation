## Exploratory score correction after the primary results

On the fixed analysis, a mammal never had the highest score after three rounds of smoothing, despite a mammal AUROC of 0.84 for the grouped Perch condition. We will therefore check two corrections using the same saved ratings and no new model calls. We will not select a threshold by accuracy or alter the primary predictions.

1. For each condition calculate the average score of each class over all 3,731 unique non-silent recordings, once for the pooled graph. Answer each binary question independently. A score must exceed the corresponding class mean. This can return more than one class on a file.
2. Divide each of the four scores by its pooled mean and take the highest ratio. This preserves the assumption that one group supplies the foreground animal.

These decisions use the composition of the unlabeled pool. They do not force an expected number of positives in any evaluation task. Report both versions for both encoders and both prompts. The checks are exploratory because we have already inspected the main results. Do not use species labels to generate any new decisions.
