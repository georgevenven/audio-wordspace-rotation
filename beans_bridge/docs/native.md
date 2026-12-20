# From spoken command to a single native input vector

This is a new diagnostic. The raw direction, direct map and subspace tests were specified separately. No natural speech outcome from those tests is available when defining this one. Use all 1,639 commands as before and the same four synthetic direction prototypes from eSpeak NG. Use the same self-supervised HuBERT features.

## A closed-form bridge

Take the four synthetic speech vectors, center them and remove the lengths of their three nonzero singular axes. The result is a regular tetrahedron centered at zero. Form the same tetrahedron from Glimmer's four input embeddings for the written words up, right, down and left, in matching order. Apply the partial isometry from one to the other. This is the product of the two thin polar factors, with no coefficient chosen from human data. Project a new human recording to this three-dimensional subspace just once, scale to the typical radius of the four written words, then add their centroid. Inject that one vector wherever an ordinary direction would appear. Interpreting its four coefficients as coordinates relative to the synthetic references is mathematically equivalent.

This construction uses four **explicitly paired, artificial word prototypes**. It is an alignment obtained in closed form from synthetic pairs. There is no gradient training, optimization on human speech, requirement for a paired natural recording, transcript of the test clip, or per-test search. It is a constrained four-word recognizer. It is a weaker claim than the same task solved by anonymous random vectors. Its purpose is to test a usable semantic channel from speech with a known synthetic vocabulary.

## One input, several questions

Use the *same stored vector*, byte for byte, for three distinct outputs. First ask for the original word. Then ask what cardinal direction it would point to when following a standard map. Finally ask for the object that the step lands on, under the same map assignments as the earlier compass experiment. The four object words do not participate in the alignment. Change the map while holding the vector fixed. The map and its paired change are the primary tests. Include the direct question scores, the joint correctness of all these operations and paired speaker bootstrap intervals. Score the original and remapped scenes individually. Include all rows and show results after deduplication.

Run the following comparisons.

* Send a null vector equal to the lexical centroid. Break the coordinates of the audio. Change only the pairing of sounds to words by a cyclic permutation. Keep these map controls separate from the changed object labels. Undo each permutation for the corresponding agreement diagnostic. Report both original-key and changed-key performance.
* Supply the nearest hard pronunciation from ordinary centered acoustic cosine, using the identical model prompt and response constraints. Use hard lookup in the polar coordinates too. A deterministic board rule on the recognized word establishes how much of the task the language pass solves. Also score the corresponding literal prompts on all combinations of true directions and maps, without any audio.
* Distinguish the comparison against the original five-vector map, the new one-vector answer, and the simpler word lookup. Only the five-vector condition asks Glimmer to perform its own matching. None of the custom map tests has a published BEANS-Next or NatureLM result.

