# Exploratory check of the energy removed by each filter

This follow-up was specified after inspecting the main results, before computing the raw energy values. It uses no new Astra calls. The question is whether a fixed rule on the amount of energy removed works as well as the same rule on Perch embedding changes.

Use the same excerpts, four filters and 128-file reference bank. For each filter compute one minus the ratio of output to input sum of squares before normalizing the edited waveform. Rank that fraction against the reference values for the same band. Assign deciles exactly as in the main test. Verify the original waveform digest on all 398 recordings.

Apply the original three-band rule to the raw energy, Perch, SongMAE and untrained log-mel deciles. Select the largest of the below 1 kHz, 1–2 kHz and above 4 kHz values to predict mammal, amphibian and insect respectively. Give equal fractional credit for ties. Report accuracy and recall on the full panel and on species absent from the earlier 608. Also report Spearman correlations by band between raw energy loss and the representation changes on the test recordings. Use continuous measurements for correlations. These checks test one fixed decoder and do not estimate how Astra would interpret energy alone.
