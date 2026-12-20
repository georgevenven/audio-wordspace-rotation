# Frozen SongMAE on the remaining BEANS-Next Tier 4 tasks

**The strongest result was giant otter call matching.** The frozen 50 ms matcher got 139 of 200 right. A simple vote across three SongMAE scores got 142. Both text models got 138. The [published NatureLM-audio T4 score](https://arxiv.org/pdf/2610.10663#page=8) was 64.5%. These are numerical comparisons against Table 6. We did not run NatureLM or obtain its item-level predictions.

## Locked test results

Each main task has 200 questions. Matching uses accuracy. Detection uses macro-F1 over the reference letters, with an empty answer allowed. The two model columns include all decisions that the local methods agreed on. The [evaluation guide](https://github.com/earthspecies/beans-next/blob/f737a44a97abe8cf867ccc14ea4b33fed3be07d3/docs/evaluation.md) specifies the 10-second cap per clip and separates the zebra task from the paper suite.

| Task | SongMAE 50 ms | Simple vote | + Sol 6.2 Low | + Astra 6.3 Low | NatureLM T4, published |
| --- | ---: | ---: | ---: | ---: | ---: |
| Giant otters | 69.5% | 71.0% | 69.0% | 69.0% | 64.5% |
| Unseen species | 60.0% | 57.0% | 58.0% | 55.5% | 65.0% |
| Gibbons | 0.1085 | 0.1169 | 0.0889 | 0.0949 | 0.243 |
| DCASE | 0.3715 | 0.3861 | 0.3988 | 0.3997 | 0.452 |

The earlier [crow pilot](../beans_crow/README.md) used a separate batch. Its corresponding results were 70.0%, 68.5%, 69.5%, 71.5% and 71.5%.

- **Repeated inputs.** The 200 otter questions use 144 distinct queries. Weighting queries equally yields 69.2% for the matcher and 70.0% for voting. Two unseen-species questions include the query itself among the references. Removing both yields 118/198 (59.6%) for the matcher, 114/198 (57.6%) for Sol and 109/198 (55.1%) for Astra.
- **Supplementary plains zebra.** The matcher got 28/40 (70%). The blind prompt mistakenly named zebra finches. The released metadata identifies plains zebras (*Equus quagga*). Only six zebra questions went to each text model. The raw hybrid scores are retained for auditing and excluded from the model comparison. The local predictions use audio alone.
- **DCASE.** Both hybrids improved on the preset detector, mainly by reducing false positives. Sol went from 131 to 102 false positives and from 58 to 57 true positives. Astra had 111 false positives and 59 true positives. Paired differences from the detector were +0.0273 for Sol (approximate 95% interval −0.022 to +0.076) and +0.0282 for Astra (−0.014 to +0.070).
- **Gibbons.** There are 109 empty targets and only 79, 8 and 4 positives for A, B and C. Predicting every sound on each query gives 0.2275 macro-F1 but zero exactly correct sets. The preset detector found 15 of 91 positives. Both text models missed all four C examples.

## Why DCASE needs a stronger baseline

| DCASE rule | Macro-F1 | True positives | False positives | Empty queries correctly rejected, out of 90 |
| --- | ---: | ---: | ---: | ---: |
| Original detection rule | 0.3715 | 58 | 131 | 37 |
| Sol 6.2 hybrid | 0.3988 | 57 | 102 | 46 |
| Astra 6.3 hybrid | 0.3997 | 59 | 111 | 43 |
| Always pick the closest reference | 0.4579 | 75 | 125 | 0 |
| Let the supplied background compete, exploratory | 0.4711 | 75 | 116 | 7 |
| Require mutual nearest neighbours, exploratory | 0.4496 | 54 | 62 | 47 |

The always-pick-one control was specified before scoring. It found 21 true matches the original detector missed and lost four, for a net gain of 17. The last two rules were tested **after** seeing the scores. The first treats an optional background as an extra choice that yields an empty prediction when it wins. The second keeps the nearest sound only if the query is also its closest match among the available alternatives. Both permit at most one sound. The higher macro-F1 of the background rule still comes with false alarms on 83 of 90 empty queries. All three single-choice controls miss the possibility of multiple events.

## Method and limits

1. The [pinned release](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1) supplied 1,377 unique audio files. Use the first 10 seconds at most, resample to 32 kHz, and extract layer 6 of frozen `georgeven/songmae-base-32x1` at revision `d47970abb03ad01c575bd98ed21932283d00eaa0` in five-second contexts. No use of task labels for training or threshold selection.
2. The loud-block rule follows the crow pilot. Keep 50 ms blocks whose power in dB reaches the larger of peak minus 18 and the midpoint between the 20th percentile and peak. Keep a trailing block at least half full. The local score averages each retained block's best cosine match in the other clip, then averages the two directions.
3. For matching, compare whole-clip means, loud means and local scores. Each tied maximum gets a vote. Break vote ties by summed scores and then A–D order. For detection, compare loud means, local scores and local scores after subtracting each clip's quiet-block mean. For each reference, subtract the highest similarity to a different support or optional background from the similarity to the query. A positive margin predicts presence. Each sound is judged independently.
4. Multiply by 1,000 and round to integers for display. Send matching rows without a unique unanimous choice and detection decisions where the three tests disagree on presence. Other choices stay fixed. Detection uses only the three margins for the contested sound. The text models never hear audio or see item IDs, gold answers or solved examples.
5. One identical batch per model covered 58 otter, 67 unseen-species and 6 zebra questions, 146 disputed gibbon labels across 106 questions and 222 DCASE labels across 139 questions. Both returned all 499 decisions in 52 blocks. The only tool action in each run read the same numeric prompt. Nine zero-width spaces were removed from the Astra output. No fallback or retry was needed.
6. Score with the [official implementation](https://github.com/earthspecies/beans-next/blob/f737a44a97abe8cf867ccc14ea4b33fed3be07d3/beans_next/runner/_utils.py) and cross-check by direct counting. The audit checks the official keys against task metadata, verifies every model decision, and estimates paired percentile intervals with 9,999 resamples grouped by query recording. Support clips are reused, and each model contributed just one batch. These descriptive intervals do not measure variation across model runs and do not test differences from the published models.

## Inspect and reproduce

- [Summary CSV](summary.csv), [per-question predictions](predictions.csv), [all controls](results.json), [paired effects](effects.json), [detection diagnostics](detection.json) and [exploratory predictions](exploratory.csv).
- [Frozen protocol](protocol.md), [prompt](prompt.txt), [Sol responses](sol62.txt), [Astra responses](astra63.txt), [question mapping](mapping.json) and [blind scores](blind.json). A dash in the CSV denotes no sound. A blank field denotes an inapplicable method.
- [Input hashes](inputs.sha256) and [response hashes](responses.sha256) were recorded before scoring. The original prompt is kept unchanged, including the supplementary species-name error.

Run from this folder using the existing songmae-song-lab environment at `c71d445`. The official evaluator source is cached in `official/` at `f737a44a97abe8cf867ccc14ea4b33fed3be07d3`. The sibling `beans_crow` folder supplies the pinned metadata and shared loader. No further language-model calls are needed.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
py=/home/george-vengrovski/Documents/projects/songmae-song-lab/.venv/bin/python
sha256sum -c inputs.sha256
sha256sum -c responses.sha256
"$py" -I -B score.py
"$py" -I -B audit.py
"$py" -I -B diagnose.py
```

To rebuild the inputs, run `download.py`, `features.py`, `predict.py` and `batch.py` in that order with the same Python command. The download step verifies cached hashes and only fetches missing or damaged inputs. Feature extraction skips existing feature files. A fresh rebuild in a temporary directory reproduced all 1,377 feature arrays, the blind data, model prompt, predictions and score reports exactly.
