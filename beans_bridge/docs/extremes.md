# Which evidence helps Glimmer select the pitch extreme?

This is a post hoc diagnostic. In Tier 3 the two multiple-choice pitch questions improved by roughly ten percentage points over a numerical rule. Other comparisons such as duration and call frequency went the other way. Keep the original scores and every released item, including unrecognized options. Do not tune predictions or use these diagnostics to replace the previously specified suite.

Keep the same system messages, the same recording length, the original order and options, and the same two frozen recognizers. Change only the indicated fields.

* **Anonymous** replaces scientific names in both occurrences with neutral identifiers. It retains all strength and frequency estimates.
* **Confidence** preserves names and strengths, withholding the frequency estimates.
* **Rotated bands** moves each set of frequency estimates to the next choice, preserving the unmodified names and recognition strengths. A missing estimate moves as a missing estimate. This tests dependence on *which animal* made a high or low sound.
* **Rotated names** moves names through the choices in the same direction while the observations, letters, and evaluation target remain in place. Modify both occurrences together. This tests conflicting species knowledge.

Compare with the original system, no audio, maximum estimated support, and numerical aggregation. For a stronger control, combine the no-audio distribution with each species' estimated detection probability and the observed mid-band pitch by the fixed formula specified in the analysis script. It is an exploratory control and has no fitted parameters.

There are 400 recordings for which the benchmark asks both questions. Use the 293 for which the species options also match, including questions with different letter order. First check that the reported measurements for a species are identical. Then compare the proportion where the model correctly resolves both questions on the same recording. Include any recordings on which the two reference species coincide, and show their count. Report the two tasks separately, with the joint task as a diagnostic. Use the recording as the resampling unit for all comparison intervals. Question triples, other recordings, and reference labels are never prompt inputs.
