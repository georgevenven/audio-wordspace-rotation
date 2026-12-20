# Locked evaluation choices

Run the five remaining Tier 4 tasks from the same pinned BEANS-Next test split as the crow pilot. Include the standalone zebra task separately. Preserve all released questions and the 10 s prefix cap per clip. Also report unseen-species accuracy after removing any same-question exact query/reference audio duplicate.

The main baseline is frozen SongMAE layer 6 with symmetric 50 ms loud-block matching (`local`). Compare whole-clip and loud-mean pooling, centered log-mel matching, quiet-background subtraction, rounded local matching and simple voting. For four-way tasks also score mean similarity and nearest duration. For detection also score always choosing the closest reference, selecting every sound and ignoring the optional background. No tuning on the answer keys.

For each detection reference, subtract its strongest similarity to another reference or the optional background from its similarity to the query. Predict present when positive. Voting uses loud mean, local and background-subtracted local matching. Matching uses whole, loud and local. For the two text models, route only four-way rows where the three rounded columns lack a single unanimous winner and detection bits where the signs disagree. Preserve the undisputed decisions. For a missing or malformed block, keep the rounded local choices and record the fallback. Do not retry. Reject repeated block IDs.

Send the identical blind prompt to GPT-6.2 Sol and GPT-6.3 Astra, both at low effort, one batch per model. Verify the blocks before consulting the gold labels. Use four-way accuracy and the official detection macro-F1, treating no detection as an empty set. Report the published NatureLM-audio T4 values as external context only. No aggregate across accuracy and macro-F1.
