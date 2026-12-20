# A common direction for background

The [initial analysis](song-events.md) can get the sign of activity wrong. On Z1, using the mean direction of all unit-length attention profiles gave zero timing hits. Try a secondary, fixed readout from the same uninterrupted pass. No additional Glimmer inference. The readout is an unsupervised analysis of the internal data, separate from the response in text.

## Derivation and prior observations

For each of the 16 heads selected using text copying, take the attention probabilities at acoustic positions. Average the probabilities first. Use the [previous residual calculation](../song_internal/factors.py) on their logarithms. Three iterations remove the average effect of lag, query and key over the causal triangle, dividing the query and key marginal sums by the number of observations plus five. Reflect the result across the diagonal to form one profile per position. For each profile component subtract its mean over time. Take the first principal component of this array as a signed series. The absolute sign is arbitrary.

Split the series at the midpoint of its 5th and 95th percentiles. Identify the more diverse side as active, where diversity means the average variance of the original, centered profile coordinates over the frames on that side. In a completely constant series record no intervals. Smooth the signed series with a one-frame Gaussian standard deviation, apply the same percentile rule to the result and retain runs of two frames or longer. Average the original residual profiles over each third of each interval and group the concatenated averages by the preexisting Ward and silhouette rule.

The development screens included kernel distances, several sign criteria, raw acoustic and angle profiles, multiple groups of heads, derivative-based temporal filters and different smoothing. [All initial measurements](../song_axis/pilot.csv) · [All filter tests](../song_axis/pulse-pilot.csv). On the twelve development recordings the above rule gave **.517** timing F1. Concatenating four head groups and filtering them more heavily gave .541. Applying the basic rule to raw encoder coordinates without smoothing gave .721. Development effects are descriptive. The simpler, text-selected rule is the primary readout for this extension.

## Before reading any of the 90 new annotations

Use the exact same array extraction, upper-triangle reflection and sign rule. Remember that the model itself is causal. The calculation afterwards is offline and has access to the entire clip. No explicit similarity matrix, energy, reference duration, or label enters the input or activity readout.

Compare the main timing F1 on the real order against the same procedure on the permuted frame stream, the random orientation, the matched and high-mass heads, the earlier lag-centered rule, and the direct encoder. Also include the concatenated, filtered rule, which uses the first principal direction after differencing Gaussian smoothing at 2 and 10 frames, projected back on the original profiles. Report joint F1 and both silence and voiced intersection over union. For an acoustic baseline run the same raw-variance procedure directly on the encoder coordinates with and without the one-frame smoothing. Repeat the main attention timing with acoustic grouping as a diagnostic. Keep the unprocessed main timing plus its unprocessed type assignments separate from any hybrid.

Predict on every clip, lock the full output, and use the predeclared event matching and bird-stratified paired analysis. Compare to energy with acoustic three-part grouping and to the clocked free answer for context. No selection of a method using the 90 outcomes.
