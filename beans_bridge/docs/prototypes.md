# Can Glimmer match its own synthesized sounds?

This follow-up closes the loop on [the sound program experiment](sketch.md). On the 200 crow descriptions a frozen SongMAE comparison with synthetic references scored 92 correct, log-mel 75, and SongMAE with mismatched recordings 55. The centered cosine rule changed the comparison and got 83. Feeding the unprojected centered codes to Glimmer got 64 in three passes. The new procedure keeps the *raw* cosine decision as a fixed control, preserves its ordering geometrically, and tests whether the changed language interface can use that information without forcing an answer. All real labels in this study have been seen before. The unrestricted prompt pilot has yet to run.

## Projection that preserves the original comparison

Use the previously frozen five unit vectors, with four independent artificial references and one natural recording. Let \(D\) be the linear span of the three differences between the other reference vectors and the first reference. Let \(P\) be the orthogonal projector onto \(D\). Every reference has the same component \(b\) outside this span. Consequently all four \(P r_i\) have length \(a = \sqrt{1-\lVert b\rVert^2}\). Keep the projected direction of *each* of the five vectors without separately subtracting a mean. After normalization, the inner product of reference \(i\) with the query is

\[
\frac{(P r_i)^\top P q}{a\lVert P q\rVert}
= \frac{r_i^\top q - b^\top q}{a\lVert P q\rVert}.
\]

All comparisons undergo the same positive affine change. Ranking under cosine is preserved exactly in real arithmetic. The origin is the center of the sphere through the four reference points in their affine span. The arithmetic implementation and the model input code check these statements independently for every item. Keep degenerate cases as abstentions. Log the numerical error, including after the word rotation. This projection does not require finding the best reference.

## Decision

Use the same unrelated-word placement and the same artificial-pilot winner as [the unrestricted test](unrestricted.md), changing the label assignments independently of any evidence. Evaluate every legal or illegal winner across the full vocabulary. Include a second binding, a random coordinate system, a deliberately incoherent query, the previously specified centered projection, and a placement of the corresponding raw log-mel evidence. Use nothing from the original question in the lookup, apart from the artificial sounds previously generated to represent each option. Glimmer saw each proposed description in isolation upstream. No real recording exemplifying a particular option is supplied. The acoustic direction has no natural sound name attached. It does contain a hand-designed representation of timing.

Primary outcome is agreement of one unrestricted rigid-placement response with the raw SongMAE acoustic choice on crows. Also report the official question accuracy, dependence on a correct query, both binding results, the strongest existing description procedure for context and whether the language pass gains or loses against the original arithmetic. Keep 289 general questions and 40 supplementary finches separate. These are follow-up measurements. No substitution into the official scorecard.
