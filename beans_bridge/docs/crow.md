# First crow comparison

All 200 official questions, four descriptions each, in their public order. The test is choosing acoustic descriptions from one audio file. No support descriptions or animals from other questions enter any given model context. Judge the top logit among the four answer letters at the start of the final response, using Meta's official chat template set to low. No sampled reasoning, tools, retries, reranking or tuning with keys. Use exactly the same system message throughout. The assistant is prefilled to the final response channel.

The primary method is **neural**. Given only the final 5 ms SongMAE states, render log-mel values via 448 update steps on a blank spectrogram under the frozen encoder. No model weights or latent projection are trained. Segment near the central foreground call, summarize timing, frequency and modulation with a fixed measurement routine, and estimate change points and persistence from centered final states. Feed these observations and the unmodified MCQ alternatives to Glimmer. The inverse problem is per item, with no waveform, data-specific starting point or decoder in the optimization. This is a route through recoverable acoustics. It does not demonstrate natural semantics in arbitrary coordinates.

Compare the following on all questions.

* **render** uses the same inferred log-mel values without the second direct path from latent similarity.
* **decoder** uses only the checkpoint's unmasked decoder applied to the final latent array. No input optimization.
* **mel** uses direct log-mel measurements on the input audio. It has no neural feature extractor.
* **duration** uses only the event's estimated duration from that same direct signal.
* **swapped** uses another recording's full neural observations. Shift by one on the fixed hash-sorted list. No labels enter the permutation.
* **text** uses the alternatives without any measurement.
* A transparent non-LM reference translates the acoustic ranges stated in each option into a simple consistency score, defined before key access. This baseline has hand-specified domain knowledge. Compare its duration-only and multi-attribute variants.

Keep methods fixed before opening the key. Report accuracy, a paired comparison against the controls, and interval estimates. Separate accuracy on the published items from any wider claim about unseen species. Further work on the same questions after opening the key is exploratory.
