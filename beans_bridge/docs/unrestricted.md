# Can we get the model to produce a letter of its own accord?

This is a follow-up to [the original unrestricted check](free-choice.md). Even in the rigid orientation, where the model got 410/600 correct if forced to choose A–D, it returned E 591 times when unrestricted. All comparisons in this note are exploratory. Each uses the exact earlier vector inputs. The starting hypothesis is a strong alphabet continuation prior.

## A controlled prompt change

Test a two-by-two design. Use the original lookup instruction or an instruction explicitly asking to reuse one of four values. Write the reference letters in order, or change only those four token positions to a nonalphabetic order. For the latter, use four cyclic label substitutions of BDAC. Draw assignments evenly within each task, using a seeded permutation of the positions in the existing evaluation order. Reference vectors, query, and within-task order stay fixed. Invert the mapping when grading. An independent shift of all four letters provides a second binding for the same sounds. No similarity, rank, feature, species name or task label appears in the text.

## An artificial pilot for two interfaces

Choose one prompt for assistant-side pattern completion and one for a conventional user question. The latter has no prefilling after the assistant message marker. Use 96 artificial Gaussian episodes at 384 dimensions. Recenter on the four examples, project into their span, normalize and rigidly orient toward the same four words. Balance the location of the closest example. Give half a large correlated component and the others a weak one. Calculate the target with exact centered cosine. Select the wording in each family by unrestricted first-token accuracy, then probability assigned to that answer, then name. Pick the primary family by the same rule. Freeze these choices before any new animal result. Keep all pilot scores.

## Measurements

Keep the original 640 trials and report the three paper tasks together and the supplementary zebra task separately. Reuse the frozen rigid data in the factorial comparison. Evaluate the two pilot winners on the rigid inputs. Evaluate the single winning template on the projected random coordinates, the original centered coordinates, the translated inputs, a random rotation inside the word span and a query-only rotation. Also use the winning template on the same rigid inputs with all letter bindings advanced.

Count correct unrestricted first tokens with all invalid responses retained. For each prompt, the exact correct token is one of four predetermined letter tokens. Report validity, agreement with the arithmetic decision, top token counts, conditional scores and letter probabilities. For both winning templates on rigid inputs, also check whether a freely generated legal answer is immediately followed by a stop token. No chance to repair the answer. Compute paired changes and intervals by query hash. Report the joint success and the change in predicted letter on reassignment. Repeat without exact match duplicates. These are analyses of one repeatedly examined dataset and model. Do not replace any of the benchmark entries with the best prompt.
