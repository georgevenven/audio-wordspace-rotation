# Reproduce the three-way classification experiment

## Checking the portable archive

Unzip the archive and work inside its `beans_compete` directory. The standard-library check uses Python 3.10 or later. It runs without audio, weights, API credentials or network access.

```bash
python3 -I -B verify.py
```

[The independent verifier](verify.py) checks the hash lists and all 5,670 encoder deciles against the raw distances and reference bank. It verifies each numeric prompt row, class codes, ordering, reply format and stored prediction. It recomputes first-choice accuracy, confusion counts, class recall, species macro scores, pair rankings, point differences, matched scores, cross-panel disjointness and additional controls. It trusts the packaged source metadata, dates, raw measurements and execution audit. The hashes check file consistency. They are local records of the experiment, without an external timestamp signature.

To regenerate all predictions, bootstrap intervals, follow-up summaries and the chart using the saved labels, run the following in a copy of the directory. This also runs the verifier before and after rewriting the generated files. It uses only Python, Bash and NumPy. We tested Python 3.11.14 and NumPy 2.3.4. A different numerical stack can produce small differences and fail the byte-for-byte results checks.

```bash
PYTHON_BIN=python3 bash rescore.sh
```

On the original workspace, `bash rescore.sh --official` additionally reconstructs the selection, joins against the pinned release, checks the source identifiers and reloads locally cached creation dates. This requires the sibling data directories, SciPy 1.16.3 and PyArrow 22.0.0. It scores the custom three-way objective. [Full local replay](replay.log)

## Evidence and predictions

1. [Selection](select_panel.py) reads source, species, class and prior-use flags. It chooses 90 per class from 3,114 separate recordings, with fixed constraints on prior coverage, a four-clip species cap and hash-based tie breaking. The [six cells](strata.json) and [manifest](manifest.json) preserve the exact choices. For each class, 50 clips come from species absent from the previous 608 and 40 from shared species. Of the 270 clips, 138 appeared in older cache lists and 132 were outside those lists. Those flags measure prior use imperfectly.
2. [Encoding](encode.py) uses the previous local signal processing and model loaders. The original recordings were read for up to ten seconds as mono and resampled to 16 kHz. A five-second window maximized the sum of log relative energy in 50 ms bins when possible. The 257 full windows and 13 shorter windows range from 1.6 to 5 seconds. The original excerpt hashes, offsets, sample counts, direct measurements, raw distances and digits are in [evidence.json](evidence.json). [The extraction log](encode.log) records exact replication of the first two digits across all three representations and 270 files.
3. Perch 2.0 used only the 1,536-dimensional embedding output from the local ONNX model with SHA-256 `bf0c8467a924cb074663970ca4a0ab1e143602121930209657d0dff5d5cefa1f`. SongMAE used [base 32×1](https://huggingface.co/georgeven/songmae-base-32x1/tree/d47970abb03ad01c575bd98ed21932283d00eaa0), zero-based encoder layer 5. SongMAE and log-mel used weighted means, standard deviations, and absolute changes over 20 ms and 160 ms. The corresponding weights were 0.50, 0.24, 0.13 and 0.13. Perch used a single block. Each block was centered on the unedited reference recordings and divided by its length, then the blocks were concatenated with square-root weights.
4. The edit score is one minus the cosine similarity between original and edited representations. Shuffling compares to the original in the same chunks with identical boundary fades. [Reference values](reference.json) have 128 rows per representation, with columns in `BJELMNX` order. Count the reference values no larger than the current score in the corresponding column, multiply by ten, divide by 128 and round down, capping the result at nine.
5. [Prompt builder](batches.py) and [batch order](batches.json) map the anonymous files in `inputs/` and `responses/` to conditions. Token estimates use o200k_base. [Audit](audit.json) records one successful input read per trial, with the model, reasoning setting and status. [Prediction decoding](predict.py) restores clip and class order before joining any answers. Every three-digit ranking in [blind.csv](blind.csv) now uses 1 for amphibian, 2 for insect and 3 for mammal. The first digit gives the predicted class. The [metadata join](join.py) creates [scored.csv](scored.csv).
6. [Analysis](analyze.py) draws 20,000 species bootstraps with seed 618011. Species are sampled with replacement within each class and species-coverage cell. Draws share multiplicities across methods. The two species-coverage groups contribute 5/9 and 4/9 of the overall estimate. [Summary](summary.json) includes all top choices, point estimates, intervals, auxiliary rules, two-output ceiling, pair rankings and weighted analyses at the group level. The [protocol](protocol.md) lists the four adjusted contrasts.
7. [Source metadata](source_check.csv) contains file paths, excerpt hashes and hashed iNaturalist sound and observation identifiers. One older audio path had two pairs of identifiers with the same species and class. [Source validation](source_check.py) retains both and confirms that neither reappears in the 270 test files. The expected SHA-256 of the [pinned release](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1) metadata parquet file is `1ae8b0a890b71a0dcc8cb4b96806315aeaa50f5a9c04082ecdf21cfc53c1776f`.

## Exploratory analyses

- [Error analysis](details.py) recomputes gains, losses, repeats and the joint balancing checks using only the saved decisions.
- [Frequency matching](pitch_matches.py) orders each class by median dominant frequency, resolving ties by original row order. If the first remaining clip of each class fits within one semitone, retain all three and remove them from the lists. Otherwise discard only the lowest-frequency clip. Repeat until one list is empty. The [triplet table](pitch_matches.json) numbers data rows from one and lists each group in amphibian, insect, mammal order.
- [Date analysis](date_audit.py) uses [observation dates](creation.csv) from cached iNaturalist records with matching sound IDs. The local source table came from the iNaturalist observation creation field converted to a UTC date. Observation creation and the date of the sound recording can differ.
- [Filter energy extraction](energy_extract.py) uses the exact original 398 waveforms, four sixth-order Butterworth filters applied forward and backward, and the sum of squares before normalizing the filtered waveforms. The [raw fractions](energy_input.json) allow the [energy control](energy.py) to run entirely offline. Its [plan](energy_protocol.md) was written after the classifier results were known and before energy extraction.
- [Chart generator](chart.py) embeds the portable summaries in [comparison.html](comparison.html). Opening the file in a browser requires no server.

## File integrity

[Selection](selection.sha256), [pre-inference plan and inputs](locked.sha256), [first replies](replies.sha256), [blind decisions](blind.sha256) and [primary results](results.sha256) were frozen in that order. The [energy plan](energy_plan.sha256), [measurements](energy_data.sha256) and [supplementary checks](package.sha256) cover the subsequent analyses. [Archive script](archive.py) verifies a fresh extraction. The archive omits raw audio, model weights, API credentials and the sibling experiment directories. Re-encoding from audio requires those local dependencies. No model calls are made by the replay.
