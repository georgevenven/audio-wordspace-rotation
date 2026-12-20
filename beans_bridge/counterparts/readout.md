# Reading the same versus different endpoints

This follow-up was specified after the first Tier 4 study, before seeing scores for the graded-word experiment or these new comparisons. Use the log of the cosine distance, so a change in key distance by a factor of two has a consistent size. Combine mean, temporal variability and nearest-frame measurements at weights 43%, 14% and 43%. Average layers 8 and 12. These weights emphasize the frame and clip descriptions, with a contribution from variability. They are design choices. No trial values have been chosen by comparison with the key.

## Primary readout

Show Glimmer actual endpoints of a reference-dependent scale. For example, each candidate has two figures from each model, one on the raw and one on the enhanced audio. Each figure has three values. The first measures the distance of a recording to its altered copies. The second measures its distance to other sounds. The last one measures its distance to the query. Convert all three with exactly the same affine map within each column of observations. A lower number is a closer resemblance. Finite integer rounding is shared across all examples. Use all candidate letters and the original order, including an anonymous background where supplied. Predict a single letter or make an independent yes/no decision for each detection label. This is a numeric interface with four measurements per candidate. No binary vote, rank, calibrated match probability or favored candidate is given to the model. Include a wrong assignment of the labels as a control.

## Comparisons

The direct readout treats each example as a one at the altered-copy endpoint and a zero at the different-sound endpoint. Constrain the scale to avoid overreacting when those endpoints coincide. Use a midpoint rule for detection and the strongest aggregate for single selection. Test individual encoders and isolated foreground, whole-recording and estimated background-only views. Treat the optional ambient reference as a possible explanation for an apparent match.

Also combine these two encoders with the earlier five methods, with AVES counted only once. Use the earlier score scaled to bring its detection threshold to the same midpoint. Average the two readings for AVES, then give each encoder one vote. Expose both this fixed fusion and the unsupervised version omitting Perch. A hybrid adds Glimmer's log evidence to this fusion at the same weight as one more independent vote. The inputs for that hybrid are correlated, so it is an empirical rule. Keep the Glimmer and direct readouts available so the hybrid cannot obscure their separate effects.

