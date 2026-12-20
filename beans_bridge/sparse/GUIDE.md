# Reproduce the 64-name classifier experiment

After unzipping `sixty-four-names.zip`, open a shell in the extracted folder. The check runs locally with Python 3.11 on a CPU. It uses NumPy and SciPy. The version pair below was tested. No GPU, model weights, audio, network or additional repositories are needed after installation.

~~~sh
python -m pip install numpy==2.3.4 scipy==1.16.3
sha256sum --check --strict --quiet SHA256SUMS.txt
python -I sparse/check64.py
~~~

The [report](REPORT.md) explains what is being tested and the limitations. The check obtains the following results from the supplied evidence.

* It reconstructs which 64 channels were revealed in the original experiment, from the 48 nearest channel indices for each of 14,795 outputs. It checks that the nearest-neighbor lists contain no repeated rows and that the edge weights are in decreasing order.
* It reads only the [64 revealed names and Glimmer responses](sixty_four.json). It applies the original binomial rule, rebuilds the 16-neighbor graph from those similarities, performs the 24 updates and verifies every channel assignment.
* It proves all 74,660 threshold decisions for 3,733 recordings, four groups and five channel-masking conditions. The [public question ledger](episodes.csv) identifies each of 4,940 questions, the source waveform by SHA-256, its group and its expected binary answer.
* It regrades all 327 sets of stored answers. These include 64 omission tests, 255 shuffles, the top-channel and registry controls, the full-dictionary comparison and the five main interventions. Only the five main interventions have their acoustic decisions independently reconstructed in this package.

## Why probability bounds suffice

Each row of the full classifier posterior has 14,795 entries. Store its nonnegative probabilities rounded **down** to a power-of-two grid. The total missing mass is the difference between the original total and the sum of those lower bounds. For a detected group, add the retained entries for that group to get a lower bound. Add all the missing mass to get an upper bound.

After removing channels, call the retained total across allowed channels B, the retained mass of the relevant group A and the total remaining uncertainty E. The true renormalized mass lies between A/(B+E) and (A+E)/(B+E). If the original input was digital silence its total is zero and all presence answers are negative. The exporter increases precision until **both** bounds are on the same side of each threshold for every intervention. The independent check verifies this condition for every row. It fails if a decision is ambiguous. The bit depth of a recording depends on these margins. It never uses the correct answer.

The verifier starts from recorded Glimmer logits, stored graph neighborhoods and bounded posterior evidence. It establishes consistency of calculations on those inputs. It does not rerun either neural network, verify neighbors against unreleased head tensors or rule out exposure during pretraining. The genus removal mask in the evidence is a diagnostic generated with additional name information. Neither that mask nor the registry contributes to the original 64-name channel mapping. The data and code are for local inspection. Check the original model and dataset terms before redistribution.
