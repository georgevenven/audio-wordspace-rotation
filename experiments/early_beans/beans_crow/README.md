# BEANS-Next crow matching pilot

On the 200 four-way carrion crow questions, frozen SongMAE with 50 ms matching got 140 right. Letting GPT-6.3 Astra choose on disagreements and ties raised that to 143. The published NatureLM-audio T4 result on this task is 71.5% in [Table 6 of BEANS-Next and ROOTS](https://arxiv.org/pdf/2610.10663#page=8). This is a comparison with the paper on one task. We did not run NatureLM or the other tiers.

## Protocol

- The [dataset](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1) uses the revision in the [reproduction guide](https://github.com/earthspecies/beans-next/blob/main/docs/reproduction.md). Each test question has four audio references A–D and one query. Exactly one reference has the query's call type. Each letter is correct 50 times. This is few-shot matching with a 25% chance baseline.
- We used the 200 unique three-second, 16 kHz clips. The frozen encoder was `georgeven/songmae-base-32x1` at `d47970abb03ad01c575bd98ed21932283d00eaa0`, layer 6 (zero-based index 5), with 5 ms frames. The local songmae-song-lab checkout was at `c71d445`. No audio–language alignment or task-specific training was performed.
- Each query–reference pair yields three cosine scores. **Whole** compares full-clip means. **Loud** compares means over selected 50 ms blocks. We keep blocks whose audio power in dB reaches the larger of peak minus 18 dB and the midpoint between the 20th percentile and peak. **Local** matches each retained block to its best counterpart in the other clip, averages the similarities, and averages both directions. It ignores block order.
- Scores were multiplied by 1,000 and rounded to integers. If the three scores had the same unique winner, we kept that choice. This settled 120 questions with 90 correct. The remaining 80 rows, including ties, went to both models in the same order. Each saw only 12 integers per question plus instructions and row numbers. No audio, paths, gold labels, or solved demonstrations appeared in the prompt.
- GPT-6.2 Sol and GPT-6.3 Astra each received one identical, numbered batch at low reasoning and returned all 80 choices. An earlier GPT-6 Sol call returned only the first 20 answers (13 correct). It was not retried. The separate `sol6_fallback` field uses the mean of displayed scores for the 60 missing answers. Three calls total.

## Results

| Method | Correct out of 200 | Accuracy | Correct on 80 routed |
| --- | ---: | ---: | ---: |
| SongMAE whole | 108 | 54% | 18 |
| SongMAE loud | 132 | 66% | 42 |
| SongMAE local | 140 | 70% | 50 |
| SongMAE local at prompt precision | 141 | 70.5% | 51 |
| Mean of displayed scores | 136 | 68% | 46 |
| Vote across displayed scores | 137 | 68.5% | 47 |
| SongMAE + GPT-6.2 Sol | 139 | 69.5% | 49 |
| SongMAE + GPT-6.3 Astra | 143 | 71.5% | 53 |

The first three rows use unrounded scores. At prompt precision, ties in the local score resolve in A–D order. Voting gives each maximum a vote per column, breaking ties by sum and then A–D order. The additional log-mel control centers each frame across frequency and uses the same pooling and matching rules. Whole, loud and local log-mel scores were 44%, 59% and 57.5%.

Selecting loud blocks accounts for 24 of the 32 additional correct answers from whole to local SongMAE. Astra changed 12 of the local method's answers, fixing seven, losing four and changing one wrong answer to another. The net gain was three at full precision (exact paired two-sided p = 0.55) and two at prompt precision (p = 0.75). Clips recur as references, and the model made all 80 choices in a single batch. These tests are descriptive. The pilot gives little evidence of a reliable language-model gain. A useful next test would freeze this scoring rule and compare it on a different task before spending more model calls.

## Reproduce with saved responses

Run from this directory with the existing SongMAE environment. These commands do not call a language model. The fetch step uses the network only for missing or invalid cached files. The encoder snapshot must already be cached.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
py=/home/george-vengrovski/Documents/projects/songmae-song-lab/.venv/bin/python
"$py" -I -B fetch.py
"$py" -I -B prepare.py
"$py" -I -B score.py
"$py" -I -B check.py
```

The saved `blind.npz` and cached metadata are enough to run `score.py` by itself. A separate rerun of feature extraction reproduced every floating-point score and the entire anonymized batch byte for byte. The checks verify prompt and response hashes, row mapping, audio hashes, and agreement between every official answer and the call types in the description task. Description labels were used only for this audit.

- `trials.json` lists four references followed by the query for each question. `blind.npz` stores IDs, full and rounded similarities, and the routing mask.
- `numbered_prompt.txt`, `sol62.txt` and `astra63.txt` preserve the paired test. `prompt.txt`, `batch.txt` and `sol.txt` preserve the earlier partial attempt.
- `predictions.csv` contains one record per question. A blank `routed_row` identifies shared consensus choices. `sol6_answer` is populated only for the partial response. The `sol62` and `astra63` columns include consensus choices.
- `results.json` includes the paired tests and `controls.json` contains the log-mel comparison. All work stays in this scratch directory.
