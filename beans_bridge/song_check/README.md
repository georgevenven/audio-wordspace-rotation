# Check the song results without a model

Run the following inside the extracted folder with Python 3.11 or newer. No packages, audio, server, network or GPU are needed.

    python3 -I -B regrade.py
    python3 -I -B regrade.py --show Z01 groups/primary

The second command prints Glimmer’s original text, the decoded time intervals and the human reference for one example. Change the recording code or method to audit a different case. Development recordings use Z1–Z4, B1–B4 and C1–C4. The new recordings use two-digit numbers from 01 to 30 for each species. Z denotes zebra finch, B denotes Bengalese finch and C denotes canary. Bird identifiers are local to each study. The recording codes do not imply which birds coincide.

## What the numbers mean

The script verifies the included checksums and independently parses **2,370 Glimmer replies**. It keeps every recording. For the free-response tasks it accepts valid in-range, non-overlapping intervals in the order written. Each unit lasts a multiple of 5 ms. For grouping it reads a row ID and a single uppercase letter. Each row keeps its first valid assignment. A missing letter receives no credit and its proposed interval stays in the denominator. The Good column counts recordings with a clean answer ending on its own. The main grades include recoverable answers.

A time match requires intersection over union **strictly greater than one half**. Every candidate and reference can be used only once. For joint F1, the type names must also agree after a one-to-one renaming inside that recording. A separate maximum-weight assignment program recomputes the match. Twice the number of hits divided by the total number of predicted and human events gives the recording's F1. The table averages recordings equally. The uncertainty analysis by bird is separate.

* **bare** and **full** are the 1,000-frame continuous inputs without and with a clock mark every 100 ms. **permuted** shuffles the sound frames under the same clock.
* **groups/restored** and **groups/swapped** on development recordings use the same reply. Their counterparts on validation recordings are **groups/primary** and **groups/printed**. The first puts the letters back with the sounds Glimmer received. The second leaves them in printed order. Compare the recorded order lists to see exactly what changed.
* **thirds/ordered** and **thirds/constant** use three consecutive continuous slots per detected sound. The first keeps three phases. The second repeats the average three times. **thirds/printed** is the printed-order control.
* **derived/**, the acoustic grouping baselines and earlier Astra conditions regrade stored intervals. Their predictions require no Glimmer transcript here. The earlier Astra transcripts, the internal attention measurements, code for generating acoustic features and all model weights are outside this small package.

The comparison checks reproducibility of event and joint scores given the recordings' numeric references, preserved replies, mappings and estimates. Hashes check internal consistency. They cannot prove the origin of a transcript or the timing of a research decision. Keep this local and review the original data terms before redistribution.
