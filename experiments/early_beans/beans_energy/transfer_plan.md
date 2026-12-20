# Do the controlled repetition scores predict wording on real clips?

We have seen the model's predictions and the controlled repetition test. This final local check asks if the measured property actually tracks the same repetition words in the natural descriptions. The 288 unmodified recording excerpts are reused, with no new model calls.

Use the marker list in the [recurrence plan](reading_plan.md), the same 199 comparisons of 59 groups and the dataset's own description assignments. Count a win when the marked text belongs to a higher-scoring recording, splitting ties. Report scores with 20,000 bootstrap draws of whole groups within source. Keep the same rule and cases for the two encoders. Report paired differences against simple symbol returns. Also report scores without the word series. No learned thresholds or pooling weights.

First apply the exact four-block display from the constructed mixtures. Use the highest of the three sums of paired similarities as evidence for a recurring pattern. Average or sum of two similarities gives the same rankings. Score all three numeric views and the eight-position letter match. In real clips the four parts have equal relative duration and need not each be one second long.

The exact partition assumption is strong. As a second check, allow two nonoverlapping windows of eight bins to start anywhere in the 32 bins, and take their largest aligned cosine after subtracting each window's own mean. Quantize to hundredths as before. This score needs only one repeated fragment. It still assumes the two copies use the same timescale. The 32 time bins, descriptions and examples stay unchanged. This check measures a property of the display and the caption key only. It is not an LLM score or a new held-out result.
