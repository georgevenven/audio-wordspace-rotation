# Why a preference for one letter cannot explain the gain

We asked a frozen Glimmer model to match a fifth recording to one of four examples. A common rotation of the five projected signals increased the number correct from 199 to 406 out of 600. All replies in both settings were single letters followed by a model stop. A simpler explanation is that a fixed preference for a particular letter was getting in the way. Could we achieve the same result just by adjusting each letter's score?

**There is a checkable upper bound.** Remove two trials where the query audio is an exact copy of a reference. For the remaining 598, any fixed additive bias applied to the original four letter scores can produce at most 361 correct. The rotated model got 404. This holds even if the offsets are selected with access to all correct answers and can be different for every animal task and every order of the four letters. The same argument separates agreement with exact cosine even more strongly.

## A concrete contradiction

Consider these two unseen-species questions. The prompt labels the four reference recordings A, C, D and B on both trials. The numbers are first-token logits for the two letters relevant here in the random orientation. Both answers were wrong in this orientation and both were correct in the word orientation.

| Trial ID prefix | Required letter | Score of B | Score of C | B minus C |
|---|---|---:|---:|---:|
| 20ddefcc | B | 18.029 | 17.198 | 0.831 |
| e5039967 | C | 18.524 | 16.810 | 1.713 |

Write *d* for the fixed boost given to C relative to B. The first trial requires *d* ≤ 0.831 before rounding. The second requires *d* ≥ 1.713. Every choice of *d* fails on at least one trial. The other options can only make the requirements stricter. Only the display is rounded. The checker uses the exact stored machine values.

The [certificate](pairs.json) lists 237 such conflicts with **no question in more than one pair** in the main analysis. That forces at least 237 errors, so 598 − 237 = 361 is a ceiling. Each pair uses ten different recording hashes. Different pairs can share clips. The argument counts simultaneous contradictions on specified questions and requires no statistical independence. We never claim the ceiling is attainable.

## Results

| Inputs | Target | Random frame | Fixed bias ceiling | Word frame | Above ceiling |
|---|---|---:|---:|---:|---:|
| Five encoder means | Released answer | 198 | 361 | **404** | 43 |
| Five encoder means | Closest by cosine | 240 | 404 | **538** | 134 |
| Texture and timing | Released answer | 196 | 353 | **401** | 48 |
| Texture and timing | Closest by cosine | 226 | 401 | **539** | 138 |

Each cell uses the same 598 trials. A constant temperature for each task and prompt is already covered, because a common positive scale can be absorbed by the biases. This calculation even lets the bias-adjusted system always return the best of the four allowed options. Glimmer's actual answers had to win over the whole vocabulary and stop.

**Sensitivity to numerical precision.** Require the swapped pair of logits to beat the intended pair by more than 0.1. A pair will still force a mistake when each of its four original scores changes by up to 0.025. The resulting ceiling is 374 on the released labels and 434 for cosine in the first bank. The word-frame results here are the observed ones. No claim is made that those outputs would be identical on another device.

**More flexible recalibration.** Allow every answer letter to have its own strictly increasing function of one scalar score, again separately within each task and prompt. If A is correct on the first question and B on the second, find instances where A scores strictly higher on the second and B strictly higher on the first. Any such transformation preserves these inequalities. Having A win on the first then forces A to beat B on the second. The [second certificate](robust-pairs.json) tests three choices of the scalar. For the five encoder means the upper bounds on correct answers are 402 for raw logits, 400 after subtracting the four-letter mean within each trial and 397 for full-vocabulary log probability. The word orientation gave 404. For texture and timing these bounds are 401, 396 and 395, respectively. Its 401 observed successes do not exceed the first of these bounds.

## Scope and verification

The certificates concern these particular scores and the stated recalibration families. They exclude neither a more general function of all four scores nor a transformation derived from the sound itself. Direct cosine achieved 415 correct on these 598 questions with the five-encoder features. The calculation says nothing about whether a new model or a new task will show the effect. It does not establish semantic understanding or add a new BEANS-Next benchmark score.

From the directory containing the `limits` folder, run

~~~sh
python -I -B limits/stronger.py
~~~

Python 3.11 and its standard library suffice. The program verifies file digests when using the small archive, rechecks the answers from the stored first and next tokens, and tests every inequality. The [answer log](../question/outputs.jsonl), [scored rows](../question/paired.csv), [clip hashes](../proof/questions.csv), [main bound](bounds.json) and [other bounds](robust-bounds.json) are included. No optimizer or network access is needed. The producer found disjoint conflicts with a maximum-cardinality graph matching. The verifier only needs the list of pairs. A valid list proves its bound even without checking maximality.

The input questions are from the [BEANS-Next public split](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1). Logits come from local [Muse Glimmer 1.5 30B INT4 Q4_K](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) with one continuous position per sound. This analysis was designed after seeing the position bias and the trial outcomes. The checker establishes consistency of the provided records. It cannot prove how the original language model outputs were generated.
