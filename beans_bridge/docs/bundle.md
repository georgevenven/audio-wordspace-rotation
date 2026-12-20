# Can one continuous vector answer four different questions?

The earlier [scene result](../extremes/REPORT.md) used a separate table of measurements for each question. Here the input should be **independent of the question**. For each candidate species place four acoustic properties in one continuous vector. Ask our fixed Glimmer model to choose the animal with the highest pitch, lowest pitch, longest individual call or most calls. Test the same interface on a synthetic factorial experiment in which there is no relation between the properties. Distinguish Glimmer's ability to extract one property, its ability to transfer to a different way of asking, and how often the acoustic measurements themselves are correct.

## Physical measurements

Use the [existing traces](scenes.md) based on Perch and BirdNET. No new fitted thresholds or labels. For each candidate compute four statistics independently. Take the natural logs of the upper and reciprocal lower markers of its strong band, the duration of the longest event times detection weight to power 0.45, and a call count proxy times detection weight to power 0.50. The proxy is the number of events plus 0.16 times the number of peaks and 0.20 times the seconds active. Use the same detection weight as before, the sigmoid of the score divided by 1.25. Normalize the four physical units to 4 kHz, 2 kHz, 0.8 seconds and three calls before taking logs. These formulae are informed by earlier experiments on these same scenes. Pitch is an energy band estimate. It is not a fundamental frequency measurement.

Two forms of one vector are studied. In the primary version center and scale each log statistic across the options, with standard deviation floored at 0.1 in log units. Keep the same measurement field without reference to the other choices in the absolute version. In both use a hyperbolic tangent after scaling (by 1.0 and 1.5 respectively) to keep the result within ±1. Use −1 if no identity resolved. Never omit an item. The first representation is fixed for each recording and option set. The second is fixed for each recording and candidate regardless of who else is proposed.

## Four channels in one word position

Let T have as rows the normalized input embeddings for the four words `high`, `low`, `long` and `many`. Let b be the direction of the word `neutral` after removing its projection onto the row span. For a candidate with row of properties v, use

    u = c v (T Tᵀ)⁻¹ T
    x = u + sqrt(1 − ||u||²) b

where c is 0.49 times the smallest singular value of T. Then x has unit norm, and its inner product with any one of the four word directions is precisely c times the corresponding attribute. No predicted class or selected reference is needed to encode a vector. This construction deliberately supplies a linear readout for the measurements. It encodes four engineered features of supervised recognizers and gives each an explicit word association. A dot product can solve the resulting numerical comparison exactly. It differs from the study of the anonymous sound vectors.

The main question uses the same matching template as before, adapting the counts and answer list for two or three choices. One input slot for each candidate. One final query uses the indicated word direction. All gains are the same as the main animal matching experiment. Generate the first letter and the following stop over the unmasked vocabulary. The same test is applied to the absolute version. Order the candidates by fixed hash, hiding species names and replacing option letters by a separate deterministic permutation. Keep the order, letters and candidate vectors identical for the same scene and set of options. For each subset of questions with those choices verify the actual candidate bytes are identical.

Test the following changes.

1. Use the literal native embedding for the same request, unamplified.
2. Ask with `higher`, `lower`, `longer` and `frequent`, using normalized directions at the original gain. Do not realign the keys. Calculate separately what these directions would retrieve arithmetically.
3. Ask the anonymous question in normal English without any inserted request vector. Only the candidate slots remain.
4. Rotate all candidates and the query together into unrelated directions, preserving the inner products.
5. Move just the requested channel cyclically across the candidates and reconstruct each vector. Then do the converse, moving all other fields while leaving the requested channel in place. In both cases recalculating the filler preserves unit norms. Measure whether the prediction follows the requested channel, as well as ordinary accuracy.

## Controls and grading

Test 192 synthetic four-choice tables. Use four different ordered values in each column. Independently permute each column. Ask for every property separately. The primary synthetic endpoint is correct retrieval, including the immediate stop. Among cases requiring different responses, report the proportion where the model gets them both right on an unchanged input table. Check the effect of moving the distractor channels. No prompt or parameter choice from any of these scores.

For the actual study use all 782 highest, 594 lowest, 863 longest and 871 most-frequent questions. Keep each score, including the two-case difference in public versus paper denominators for call frequency. Report the ordinary letter with a stop as the primary endpoint. Also report first-token validity and top choice on each method, agreement with the acoustic statistic, and movement under the controls. Check agreement against the exact statistic before rounding. Break ties by the fixed anonymous order. Keep the proportion of ties visible. Group confidence intervals by recording over 9,999 resamples. The main joint endpoint is the count of both high and low questions correct on the 293 recordings with the same candidate set, even when the two answers are the same. Run an additional joint check on all scenes with multiple different questions over exactly the same candidate set.

The input assignments for this study were designed after observing the stronger pitch and weaker duration and count results on these questions. It is a follow-up about addressable information. No new result replaces a score in the original suite.
