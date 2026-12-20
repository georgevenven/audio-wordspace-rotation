# What happens when the same two recordings mean the opposite?

A speaker says “on” and then “no”. Under the usual rule this leaves the lamp dark. Under the reversed rule it leaves it lit. We gave Glimmer one continuous slot per utterance. We changed only the instruction, with no change in the input bytes for either sound. The primary test uses all eight combinations of four requests and both replies from each of 62 anonymous speaker groups, on two rules.

**The usual rule was right on 364 of 496 pairs (73.39%). Both rules were right on 250 (50.40%).** The 95% intervals resampling whole speaker groups were 67.7–78.6% and 45.2–55.4%, respectively. The stricter question asks if a request is interpreted correctly with both possible replies under both rules. That gave **74 of 248 requests (29.84%, interval 24.6–35.1%)**. Glimmer clearly uses both inputs. Reliably executing a flipped rule is harder, even with perfect words supplied.

[Full results and intervals](scores.json) · [All crossings](pairs.csv) · [Design](../docs/switch.md) · [Previous four-direction study](../native/REPORT.md)

## How much came from each recording?

All percentages in this table use the first complete set of recordings per speaker group. Each request is reused with both responses. Each reply is crossed with all four requests. Outcomes are lit, dark, moving and still. The decoder picks among four tokens after a supplied answer prefix.

| Interface or comparison | Usual rule | Reversed rule | Both rules | Both rules and both replies |
|---|---:|---:|---:|---:|
| Two continuous slots | 73.39% | 59.48% | 50.40% | 29.84% |
| Literal words, perfect input | 100% | 75% | 75% | 50% |
| Nearest of six words, then literal prompting | 76.01% | 61.09% | 54.23% | 33.87% |
| Nearest of six words, apply the rule in code | 75.00% | 75.00% | 75.00% | 73.79% |
| Nearest within the known role, apply the rule in code | 81.85% | 81.85% | 81.85% | 81.85% |

A rule with no information about the reply can achieve at most 50% on the usual rule. Replacing the reply by a constant gave 42.74%. Restoring the correct vector improved that by 30.65 points (paired interval 26.4–34.7). A constant request gave 25.00%, the limit when using only the reply. Rotating just the reply gave 43.75%. Exchanging the synthetic bindings for yes and no made 434 of 496 answers change to their exact opposite. These altered bindings produced 12.50% under the original rule and 73.19% under the opposite one.

With the original bindings, swapping the actual recording from yes to no reversed 211 of 248 answers within the right two-option family of the previous prediction. Changing just the instruction reversed only 299 of 496. Changing both preserved 88.71% of the original answers. A consistent change can still be incorrect. With **perfect words** the restricted decoder missed two of the eight combinations on the reversed rule. For “off, yes” and “stop, yes” it persisted with dark and still. This is a failure downstream of audio recognition.

Across all 189 disjoint sets from those same groups, there were 1,512 pairs and 756 requests. Usual-rule accuracy was 74.34%, reversed accuracy 59.79%, both-rule success 50.00%, and all-four success 29.23%. This is a sensitivity analysis including the primary group. The experiment checks byte identity and forbids reuse of acoustic sources across blocks within a role.

## What was supplied?

The six words are yes, no, on, off, go and stop. Their eSpeak NG pronunciations and spelling supply an explicit dictionary. Synthetic HuBERT prototype directions were mapped into the span of the native words. Natural commands were held out. Word boundaries and roles are given, and the task uses a closed set. It is a controlled test of speech transfer and composition. It differs from the [song experiment](../syllables/REPORT.md), where no type dictionary was provided.

Separately, on all 2,435 human utterances across 235 speaker codes, single-slot responses recovered 81.15% of the words, 84.15% of the three domains and 85.17% of the polarities. All three answers were right on 75.65%. This became 75.74% after removing 77 duplicate recordings. Direct acoustic lookup recovered 82.38% of the six words. The majority of this information was already available acoustically. [Single-command results](single.csv).

## Reproducibility

Glimmer finished all 22,515 scheduled forward passes. The original grading script then stopped on a missing import of `collections.defaultdict` during its balance checks. [A small launcher](grade_locked.py) supplies that symbol and checks the original file hashes before calling the identical grading functions. The [first error log](first-error.txt) and both manifests are retained. No model call, selection or metric changed. The separate [open-response design](../docs/spoken.md) eliminates the answer prefix and the fixed list of decoder tokens.
