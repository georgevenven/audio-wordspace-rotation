# Looking for pulse shapes

This extension was designed before scoring either BEANS-Zero detector and after the salience study on BEANS-Next. The six support pictures and some unlabeled examples from the latter helped set the frequency range and motivated distinguishing flat, slowly rising and complex contours. All tests on these 200 questions are exploratory. Never infer a BEANS-Next answer from any release match. The two experiments run independently at a common 9,600 Hz.

## Hypothesis

The 1 to 2 kHz band in [Dufourq et al.](https://doi.org/10.1002/rse2.201) is especially relevant to these signals. [Figure 4 in Jeantet & Dufourq](https://jeantetlorene.github.io/assets/pdf/jeantetetal2023.pdf#page=7) shows an example in which the extra pulses are steep sweeps following a shallower rising track. A stationary tone may be a background sound. Simply counting peaks can mistake the modulation of a single continuous sound for several calls, or conflate these steep tracks with the sustained one. Look for directed contours at several fixed rates and durations, compare with descending and flat tracks, and check simultaneous contour strength. Reuse the existing independent SongMAE measurements to test corroboration.

This is a task-specific signal processing experiment. Use no other natural sounds to calibrate the detector. Define the shape tests, decision rules and language presentations on the article, support examples and artificial signals. Check them on fresh generated examples before the natural labels are available. Give negative artificial controls with no calls, stationary distractors, descending sweeps and isolated accents. The synthetic distributions do not imply the same sensitivity on wild gibbons. Distinguish any-event detection from type discrimination and include all-types-at-once controls. Retain every computed arm, with earlier primary scores unchanged.

## Releases

On BEANS-Zero all three call type names are supplied in the original question. Run on all 18,560 windows and the overlap sensitivities. Never use chronology, labels, a decision from another query, or information from related audio in inference. Use the official post-processor and give per-class results. Report results after removing windows associated with the previous BEANS-Next exposure alongside the full task.

On BEANS-Next give Glimmer only the three supports, optional background, query, acoustics and a description of candidate shapes. Never give a fixed relation between a support letter and a class. Rotate support order, include an identical presentation without the query and a deterministic matcher. Separate use of mere label priors or event detection from reference discrimination. No changes to the locked official comparison columns.
