# Giving a text model shared acoustic symbols

**Use one small alphabet per question.** A letter stands for a similar 50 ms SongMAE feature across the references and the query. The model can see recurring patterns, short fragments inside longer calls and competing matches. The letter has no fixed meaning across questions.

[Explore the 72 disagreements](explore.html) · [Numerical prompt](pilot/scores.txt) · [Same prompt with sequences](pilot/strings.txt)

The local study below tests the information available in the text on a previously inspected BEANS-Next split. A [subsequent GPT-6.3 Astra Low pilot](astra63_low/README.md) ran three prompts once each. The scores-only prompt yielded 34/72, adding the sequences yielded 33/72 and [sequences alone](pilot/sequences.txt) yielded 32/72.

## One example

Crow question C19 is a selected example in which the two methods disagree. The local 50 ms matcher picks D, which has strong individual frame matches. The query and reference B share the ordered sequence `deeef`. The string matcher picks B, the correct answer. C07 in the explorer shows a failure of the string matcher.

```text
A ababcab
B deeeeefg
C hiiijklmhjjnkkllm
D oopdof
Q ffooffoofddeeeff
```

The reader computes twice the length of the longest common subsequence divided by the combined sequence length. Matching characters can be separated by other sounds. For C19 the scores are 0, 0.417, 0 and 0.364. The string reader omits silence. The original timed form in [payloads.jsonl](payloads.jsonl) uses a dot for each quiet block.

## What survives compression

Each main matching task has 200 questions. The continuous baseline uses the original [crow](../beans_crow/README.md) and [other Tier 4](../beans_tier4/README.md) predictions. The rest of the columns use only strings.

| Task | Continuous | Ordered symbols | Counts only | Shuffle query order | Remap query symbols |
| --- | ---: | ---: | ---: | ---: | ---: |
| Crows | 70.0% | 73.0% | 72.0% | 70.6% | 24.8% |
| Giant otters | 69.5% | 70.0% | 67.5% | 68.1% | 25.9% |
| Unseen species | 60.0% | 60.0% | 60.0% | 59.3% | 24.2% |

The count control replaces the common subsequence length with multiset overlap at the same normalization. The last two columns average 256 randomizations. Shuffling preserves the query's symbol counts. Remapping keeps its repetitions and time order while randomly changing which support symbols it shares. The large remapping effect and small order effect suggest that shared acoustic identity accounts for most of the performance. Crows gained six correct answers over continuous matching, otters one, and unseen species none. These modest differences and repeated references warrant caution.

- **Construction.** Start from the same frozen layer-6 activations and adaptive loud-block mask. Cluster normalized reference blocks by average linkage with cosine distance, using up to 16 clusters. Include the supplied background as an extra support where available. Assign every active block, including the query, to its closest normalized centroid. No query labels, cross-episode dictionary or neural network training are used. Sixteen was chosen as a simple initial size. [Sensitivity to 8, 16 and 32 symbols](sensitivity.json) varies with the task.
- **Token cost.** Renaming the most common support symbols to digits and the remainder to a–f, then removing gaps, leaves every ordered match unchanged. Median sequence-only payload sizes were 49 tokens for crows, 32.5 for otters and 72 for unseen species. The previous three numeric columns used 26 per question. These are local `o200k_base` estimates, excluding shared instructions. The interactive viewer uses letters for readability.
- **Detection.** Applying the same reference-relative decision rule as before gives 0.1911 gibbon and 0.4249 DCASE macro-F1. These scores exceed the original detector, but the sequence reader correctly rejects only 11 of 109 and 8 of 90 empty queries, respectively. Omitting silence and assigning every foreground block to an existing symbol are weaknesses for detection. The supplementary plains-zebra task scores 25/40.

## A second representation for timing

For each query, form up to 12 equal-count groups of active blocks. Use one digit per group to encode the mean best match to each reference, and another to encode where the strongest match lands within that reference. Both are quantized to ten levels. The Q row gives the total and active block counts, query positions and score range. Each reference row gives its block count, reverse coverage (mean best match from the reference into the query, multiplied by 1,000), strength sequence and position sequence. For detection, subtract the strongest known negative similarity before quantizing.

A simple reader reconstructing the original bidirectional mean from this text recovered 593/600 main matching decisions. The timeline costs a median of 70–79 tokens there. The [reversal check](reversal.json) flips the order of already encoded reference blocks and rebuilds the trace. The continuous matcher stays invariant. For the correct crow reference the position trace was more forward-moving in the original orientation 173 times, less so 23 times, with four ties. That check establishes sensitivity to order. It is separate from call-type classification and from reversing a waveform before encoding.

## Language-model test

The pilot routes only the 72 of 600 questions where the continuous and sequence readers disagree. The other 528, including mistakes on which both agree, keep their original choice. The two blind runs use the same model and settings to compare [both scores alone](pilot/scores.txt) with [the same scores and the strings](pilot/strings.txt), keeping all four options available. The prompts use an estimated 1,753 and 4,707 tokens respectively. Thirteen questions have a correct answer outside the two readers' picks.

On these 72 hard questions the continuous reader gets 26 right before display rounding, the sequence reader gets 33, and an equal-weight sum of the two within-question standardized displayed scores gets **36**. That last rule gives a useful cheap baseline. The experiment should check whether adding the strings improves a fixed model's choices and whether the model beats the simple combination. The two prompts differ in length. A follow-up can hold length approximately constant by disrupting only query-symbol correspondence. A new split is needed to assess generalization.

## Reproduce locally

From this directory, with the existing sibling experiment folders, run the following. The first command is only needed to rebuild the crow feature cache. Token counting uses `tiktoken` 0.14.0 in this directory's `vendor` folder.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
py=/home/george-vengrovski/Documents/projects/songmae-song-lab/.venv/bin/python
"$py" -I -B crow.py
for script in format evaluate control sensitivity prepare_pilot check pilot_baselines
do
  "$py" -I -B "$script.py"
done
```

[Encoder](format.py) · [Text-only reader](readout.py) · [Per-question results](decisions.csv) · [Scores and token counts](results.json) · [Randomized controls](controls.json) · [Pilot baselines](pilot_baselines.json)

The independent audit reconstructs the continuous decisions and verifies the longest-common-subsequence reader using a second algorithm on all 1,040 questions. It also verifies that the two pilot prompts contain the same scores and questions. The pilot files contain no gold answers. Keep the audit outputs separate from any model inputs.
