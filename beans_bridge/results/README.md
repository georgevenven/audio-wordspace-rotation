# Rechecking the BEANS-Next scores

The question in this package is whether a reader can reproduce every reported score directly from the frozen answers. The prediction export contains all 37,718 questions in 45 tasks of the [pinned public release](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1). The same methods sometimes appear in more than one column. The script checks those answers for equality, then verifies each distinct method and the number of scored examples. This is a local score replay. It needs no audio, GPU, language model, network connection or external repository once the Python dependencies are installed.

## Run from the extracted directory

Use Python 3.11 on an x86-64 Linux machine. In the downloadable archive first run the checksum check from the directory containing `SHA256SUMS.txt`.

```bash
sha256sum --check --strict SHA256SUMS.txt
python3.11 -m venv .venv
.venv/bin/python -m pip install -r results/requirements.txt
.venv/bin/python -I -B results/regrade.py
```

The script checks for 45 tasks and 37,718 rows, validates all 135 table entries and stops on any inconsistency. The packaged version includes the [BEANS-Next evaluator](https://github.com/earthspecies/beans-next/tree/f737a44a97abe8cf867ccc14ea4b33fed3be07d3) in `vendor/beans-next`. Its relevant file digests and the original machine's package versions are in [environment.json](environment.json). In the original study directory a sibling checkout supplies the same evaluator. Setting `BEANS_EVALUATOR` selects a different path to an identical copy.

## What to look at

* [comparison.csv](comparison.csv) has one row per task with the metric, denominator, published target if available, method names, observed values, uncertainty bounds where available and the direction of the comparison. [comparison.json](comparison.json) carries the same rows and tallies by tier. The three columns were chosen in [the comparison plan](../docs/comparison.md). Several early results were known when that plan was written. It is an exploratory comparison of procedures. It does not identify a single model that supports all of these tasks.
* [predictions.csv.gz](predictions.csv.gz) has one line per question, with task name, public item ID, the SHA-256 of the query recording, normalized reference and three predictions. Some fields contain embedded commas or newlines. Read it with a CSV parser. These are the normalized, score-ready answers. The recording hash identifies the last clip in a multi-recording prompt. It does not certify that two different files come from independent recording sessions.
* [protocol.json](protocol.json) lists the target and method choices. [input_audit.json](input_audit.json) records the release checks. The [main paper tables](https://arxiv.org/pdf/2610.10663#page=7) give 40 tier-specialist scores. Two additional official tasks have no specialist number in those tables. The two zebra tasks and the open species list are outside the official 42. A count mismatch with the paper is flagged by comparing `n` and `table_n`. Even coincident counts cannot prove item identity.
* [margins.csv](margins.csv) shows how the possible overlap between correct predictions changes a hypothetical paired test on accuracy. See [the assumptions](../docs/margins.md). The individual NatureLM outputs are unavailable. These bounds require identical items and independent questions. Neither condition is established by a table of rounded scores.
* [accessible.json](accessible.json) and [reuse.json](reuse.json) describe additional experiments on five-vector recognition and sensitivity to reuse of the same audio. See [the span intervention](../docs/span.md) and [the reuse check](../docs/reuse.md). These experiments are outside the core three columns.
* [The SNR audit](../audit/README.md) comes with its own original-source checks. The suspect rows remain in the complete comparison.

## Metrics and limitations

Accuracy and F1 use a 0–1 scale. For multi-label tasks the script checks the vocabulary and averages one F1 per label. A dash denotes an empty set where the published multiple-choice parser allows no answer labels. Corpus CIDEr is multiplied by 100. Frequency range uses the paper's sample-level band overlap calculation. Regression errors retain their natural units. The recorded `scored` field is checked independently for each metric. A missing interval is left blank.

The replay verifies arithmetic from these answers. It cannot establish the specialist's test split, pretraining exposure, prompt comparability or the absence of other sources of dependence. No grand mean mixes accuracy, F1, IoU, caption scores and error units. Published comparisons use the table's precision and direction. A numerical lead can be too small to interpret on its own.

