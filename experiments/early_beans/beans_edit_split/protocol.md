# Which edits help Astra judge animal presence?

This is a paired follow-up on a previously scored BEANS-Next panel. The earlier experiment motivated the hypotheses. It is not an independent test split. Freeze the new prompts, transformations, thresholds, comparisons and analysis code before asking the model. Use no benchmark examples in the instructions, additional training, quota rule, reordering by answers or repeated runs to improve a result.

## Inputs and design

Use the original 480 excerpts, their order, encoder states and independent reference deciles exactly as saved. Each presence task has 60 positives and 60 negatives. The same prompt template and group layout apply everywhere. Delete only omitted columns and their explanations. Each retained digit from 0 to 9 measures how much an edit changes the embedding compared with the same edit on 128 other recordings. The original scale is based on cosine distance. Each recording lasts up to five seconds.

- F uses four band removals below 1 kHz, 1–2 kHz, 2–4 kHz and above 4 kHz (LMNX).
- T uses reversal, shuffling 50 ms pieces with matched fades, and leveling the amplitude envelope (BJE). These operations affect temporal structure. They can also change spectral content and create artifacts.
- FT uses BJE and LMNX in the original order. It holds pitch shift out of both families. Comparing FT with F tests whether timing information adds value. The comparison of the old full prompt with FT estimates the effect of adding a 20% upward pitch shift, conditional on the other seven edits and the two runs.
- Run F, T and FT on Perch and SongMAE. Include matching F and T prompts on untrained log-mel summaries. Retain the prior full prompts and direct acoustic control as references. No additional all-edits or direct control call.
- Use exactly eight fresh GPT-6.3 Astra calls with low reasoning at default service tier. Each receives only one anonymous text file. Record every first response and verify the single file read. Check ID and length of each output group. Ignore Unicode formatting characters as in the earlier decoder. Treat missing, duplicated or malformed rows as an audit issue. Stop and document any lost information. No replacement call.

## Main analysis

Freeze answers with scores 5 to 9 as Yes, then join the pinned benchmark labels. Check each decision with the official binary evaluator. Primary outcome is the equally weighted mean of bird, amphibian, insect and mammal presence accuracy. The four primary paired comparisons are F minus T and FT minus F for each neural encoder. Report nominal 95% intervals and Bonferroni 98.75% intervals across the four primary differences. Include gains and losses. Resample the 270 focal species jointly across tasks and conditions, recomputing task means in 20,000 draws. All intervals are conditional on these batches, with no estimate of between-call uncertainty. Task and secondary results are descriptive.

Report task results, sensitivity, specificity, and task-mean AUROC with half credit for ties. Compare FT with T, prior all-eight with FT, each neural F and T with the corresponding log-mel control, and the neural conditions with the direct measurement reference. Check the frequency-only model against an elementary scoring rule on birds and amphibians. The rule sums high-band removal deciles minus low-band removal deciles and reverses the sign for amphibians. Reuse the earlier within-task frequency matching rule using all positive-negative pairs within one semitone of median dominant frequency. Count unique clips, allow repeated participation and use the same focal-species bootstrap for uncertainty. Record conflicting decisions on pairs of exactly identical evidence for the same task as a diagnostic of response consistency.

## Interpretation

A strong F result alone does not imply that the temporal probes contain no useful information. Inspect the marginal benefit of T within FT, any task differences, comparisons with the untrained controls and ranking versus thresholded decisions. A masked frequency band's effect on an embedding need not equal its original acoustic energy. One prompt per condition leaves uncertainty from model sampling, row order, and context effects. The skew in the negative classes and previously explored sample limit inferences about other populations and full benchmark scores.
