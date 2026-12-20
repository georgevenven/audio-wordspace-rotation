# What accounts for success after hiding names?

The original 16 extra BEANS-Zero tasks have been scored. On the unseen-family scientific-name release the masked Glimmer procedure got 94/451. Two of the 36 target species accounted for 78 of those correct answers. Its class-balanced accuracy was 6.8%. The task contains the same recordings under three naming conventions, so further diagnosis uses the scientific form only. This analysis is exploratory and uses previously saved logits. It cannot establish performance on species absent from encoder pretraining.

Keep the three proxy names and the complete target inventory fixed. The signal available to Glimmer is a list of names from a pretrained recognizer whose outputs for the target taxa have been masked. Compare the original Glimmer average over two inventory orders with four fixed alternatives.

1. Remove the Glimmer preference elicited by the no-evidence prompt, subtracting its logits within each order before averaging. Use every class. Keep this step independent of other recordings.
2. Vote on taxonomic distance for the *same three proxies*. Give each proxy equal weight and each additional matched rank a factor of three. Use a stable hash to break ties. This differs from the original five-proxy procedure which used score weights unavailable to Glimmer.
3. Combine the raw language logits and the log of that taxonomic vote with coefficient one on each. Also show the same mixture after the no-evidence correction.
4. Within only the top tied taxonomic candidates use the language logits as a tie breaker. Compare this approach to fractional credit for choosing at random among those ties and to the fixed hash.

Include the two single-order predictions and their agreement. Score query-weighted and class-balanced accuracy, the fraction of correct counts from the two highest-contributing classes, the largest share of all predictions assigned to any one class, a deterministic mismatch between proxy and signal, and stratification by whether a supervised vocabulary contains the actual name. Use paired intervals resampling the target species, recomputing both micro and macro effects. Include all rows. Report both the tie-breaking and the prior correction even when unhelpful. Do not use a parameter sweep or infer a target prior from the test recordings.
