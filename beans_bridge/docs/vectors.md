# Can one frozen language model read a continuous mixture of binding tokens?

Before new Tier 4 scores. This is a revisit of the previously studied 200 questions per paper task. The hidden vector connection and new encoders were not used in that study. We will report the first locked pass on all five tasks, with later diagnostics separated. The task is already few-shot by construction. "Training-free" here means zero fitting of an encoder–language interface or task head, not the absence of the supplied in-context examples.

## Input

Use exactly the candidate recording slots, optional background and query in the released order. Per file, use at most ten seconds of signal. No species names, identity fields, earlier episode answers, recording identifiers, gold labels, or retrieval across episodes. No assistant turns. Use frozen SongMAE, AVES, BirdAVES, and Perch **embedding** views. Perch has species supervision in pretraining. Do not load species logits for these questions. Disclose that provenance even for a vector-only path.

Each encoder expresses the similarity of the query to each support in its own feature space. Multiple estimates represent the whole sound, the foreground and the time course. For the neural path, obtain temporal foreground weights only from SongMAE's own attached decoder. Translate the within-episode relative distances into normalized weights across the four possible symbols. The text vocabulary itself provides a common coordinate system. For each evidence slot inject the weighted average of the unit vectors of Glimmer’s native letter tokens at the input. Do not update or learn any matrices. Ordinary text, the number of evidence slots and the question template are constant across examples of a given type, so the signals enter through the vectors.

## Tests

1. Compare direct vector inputs with hard assignments to the strongest letter at the same slots, and a simple weighted vote of those exact distributions. No fitted pilot labels. Preserve untuned individual encoders, a no-language alternative, the same vectors bound to the wrong letters, and a consistent renaming test. Measure how often the answer changes under relabeling after undoing the permutation.
2. Use the same decoder on all 600 four-choice episodes. For the two detection tasks allow no or multiple predicted labels. Keep the original task metrics. Score each question independently. Check the effect of removing the two exact duplicate query/support recordings in unseen species.
3. Use official grading code and a direct count. An effective interface need not improve on the strongest deterministic readout. A better claim requires a positive paired gain over the vote. Neither a numerical gain against one NatureLM result nor results on these five tasks constitute a 42-task benchmark win.
