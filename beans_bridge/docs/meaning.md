# Independent audio semantics and note-order experiment

These are fresh evaluations of the three animal call-type presence tasks, the five-label vocabulary, and captions in Tiers 1 and 2. Additional general description and behavior tests are follow-ups. Compare all released examples with the corresponding scores in [Tables 3 and 4](https://arxiv.org/pdf/2610.10663#page=7). The extra plains zebra task has no specialist score. Do not use task labels to create acoustic descriptions or examples for other questions.

Make a note record for each excerpt from frozen SongMAE. Recover approximate spectral peaks, pulse length, spacing and clarity from decoded log-mel levels. Compare mean 25 ms final-layer vectors within each excerpt to assign repeated timbres a local letter. Show the ten strongest events in their original order. Since inspection revealed edge artifacts, compare standard and five-view readings. Prefer the five-view reading for new tasks only if its pooled loud-frame accuracy within two bins exceeds ordinary decoding on both the crow and general description recordings, measured against the original spectrum without consulting any answers.

For the call-type tests, use independent binary questions about an alarm call, flight call, begging call, song and unspecialized call. On the multi-label task preserve the five vocabulary items as distinct concepts. A more specific type does not automatically imply a generic call. Include the whole vocabulary in the prompt for that task. Keep the likelihoods and every binary decision. Score all yes or all no controls. Use three arms.

* The primary arm shows the note record and up to three likely names from Perch. The estimator sees no recordings from other questions.
* The acoustic arm shows the same note record without any species recognition.
* The names arm shows only the same identity cues. Any strength of this control reflects both a pretrained species classifier and semantic priors.

For the general acoustic description follow-up, compare the note sequence, only the summary, the same sequence in a new hash-shuffled order, a single decoder pass, and a mismatched note sequence. Use the same scoring as the earlier attempt and include every answer. For Tier 2 behavior, add a follow-up using the same primary call-type prompt content as the new tests and the given options.

For free-form captioning use greedy generation with a hard limit of 128 output tokens. Retain short, incorrect and truncated responses. Tier 1 uses just the note record. Tier 2 permits the pretrained species recognizer. Include an unedited acoustic or taxonomic description as a deterministic control. Use the full official corpus-level CIDEr metric per task, multiplied by 100. Do not report CIDEr as accuracy. No synthetic or reference captions from test questions may be used as templates.
