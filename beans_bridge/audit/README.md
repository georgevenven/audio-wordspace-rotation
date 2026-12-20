# What does the decibel value measure?

**A source audit of BEANS-Next signal-to-noise targets**  
Public data snapshot `bef51eaa9cba023266505ccbd276f87e19c7fef1` · checked 19 December 2026 UTC

## Finding

In **98 of 397 regression examples (24.7%)** the published answer is −3 dB and the corresponding field note describes normalization to that level. All 98 sources explicitly link this value to normalization. None mentions a signal-to-noise ratio. Six other sources associate the answer with normalization at a different stated value. Together these account for 104 of 397 examples (26.2%). The benchmark question asks for an estimate of the recording's SNR.

A recording can be normalized to a given peak level at many different SNRs. If a gain multiplies both the signal and noise by the same nonzero factor, their power ratio stays the same. A normalization target alone cannot establish the signal-to-noise ratio. The audit identifies what the source says. It does not recover the true SNR or prove that a particular numerical answer could never occur.

| Meaning in the recording note | Regression recordings | Category questions | Example evidence |
|---|---:|---:|---|
| Explicit SNR matching the target | 288 | 573 | [XC1148263](https://api.gbif.org/v1/occurrence/6548003402), [XC1151760](https://api.gbif.org/v1/occurrence/6546497605) |
| Normalization to −3 dB | 98 | 23 | [XC1149597](https://api.gbif.org/v1/occurrence/6548088333), [XC1149414](https://api.gbif.org/v1/occurrence/6548050505) |
| Other normalization value | 6 | 4 | [XC1149062](https://api.gbif.org/v1/occurrence/6548023384), [XC557460](https://api.gbif.org/v1/occurrence/2848568767) |
| Other dB mentions needing review | 5 | 7 | [XC287878, category only](https://api.gbif.org/v1/occurrence/2432414458) |
| **Total** | **397** | **607** | **398 distinct sources** |

Read the `fieldNotes` property in each linked public record. The last row of the breakdown includes filter settings and other level descriptions. Treat those cases as unresolved. The 288 explicit values all equal the numeric targets in the public release. This checks the correspondence to a note. It does not independently validate the measurement or guarantee that the full-recording annotation is recoverable from a short prefix.

## How the review worked

The [benchmark paper, Appendix D](https://arxiv.org/pdf/2610.10663#page=22) describes mining field notes for SNR annotations. This review began after model and measurement scores were frozen. A conspicuous spike in the target histogram led to six discovery checks. The [audit plan](plan.md) then specified the narrow −3 dB rule. All six discovery examples and **all remaining 92** observations with that target met the rule. The broader breakdown was exploratory. The initial bird archive covered 390 regression sources. The remaining seven were in the corresponding bat archive. All source identifiers were checked against the [pinned release](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1/test).

The review uses the released source catalogue numbers and public occurrence records in GBIF. Each archived note was matched by dataset key, catalogue number and occurrence identifier. An independent retrieval repeated all 398 checks, including the SHA-256 digest of each note. All source records were found. No field text, source ID, regression answer or category answer from this audit entered any predictor.

* The 397 regression examples have distinct recording IDs. The 607 category questions use 315 recordings. Of these questions, 606 have a regression item on the same waveform, accounting for 314 shared recordings.
* For five of those 606 questions, the numerical target falls outside the interval selected by the official category answer. All five have explicit SNR in the note. These are additional discrepancies, separate from the normalization issue. Some custom bin sets leave numerical gaps. The diagnostic checks exact containment with signed endpoints. It does not infer the authors' intended rounding rule.
* The first numerical option reader missed the sign of two interval endpoints on one question. An independent signed-interval audit found that none of the recorded choices for that question needed changing. In 48 category prompts at least one integer lies in a gap or overlap. For measurements outside all intervals, the original meter chose the closest interval. There were no cases where a measured value fell in an offered interval and a different interval was chosen by that meter.

## Why this matters for evaluation

The fixed weighted waveform meter on the official release had **10.51 dB MAE** across all 397 examples. It averaged **24.64 dB** on the 98 flagged −3 dB targets and **5.88 dB** on the other 299. Those 98 cases account for 2,415 of the 4,172 dB of total absolute error. On the 288 cases that explicitly state a matching SNR, the same predictions had **5.50 dB MAE** (recording bootstrap 95% interval 4.94–6.10). A single recording was used for each of those questions. The same meter achieved 402/607 (66.2%) on all category questions and 392/573 (68.4%) on the explicit-SNR cases.

These are sensitivity checks on fixed predictions. Source composition and recording conditions can differ between groups. No subset score should be compared to a published score on the complete release. For a fair comparison, score **every model on the same audited subset**. A public record of each model's per-question predictions would make that possible. No NatureLM per-question predictions were used. Retain the original full-set numbers for continuity. Review the flagged sources before replacing any gold value.

## Reproduce the finding

The [recording ledger](source_review.csv) contains all 398 catalogue numbers, links to Xeno-canto and GBIF, the hash of each note, and every corresponding benchmark ID. The [question ledger](task_rows.csv) links predictions to all 1,004 questions. The [summary](summary.json) records counts, errors, accuracies and recording-grouped bootstrap intervals. The original text remains with the source archives. The scripts below read public metadata only. They need neither audio nor a language model.

From this directory, first check the archived counts and then retrieve fresh public notes with the Python standard library.

```bash
python recheck.py
python recheck.py --refresh
```

With Python 3.11 and PyArrow 22.0.0, the following command downloads the pinned 3.9 MB test metadata file, verifies its hash, checks all target values, source IDs and waveform hashes, and recalculates the main subgroup metrics. Use `--metadata /path/to/metadata.parquet` to run against a local copy instead.

```bash
python verify_release.py
```

Public field notes can be edited in the future. The fresh check stops if the current note hash or occurrence ID differs from this snapshot. Review any changed notes individually.

## Data credits

Vellinga W P, Planqué B, Vellinga W (2026). Xeno-canto Foundation for Nature Sounds. [Bird sounds from around the world](https://doi.org/10.15468/qv0ksn) and [Chiroptera sounds from around the world](https://doi.org/10.15468/hfrnn3). Occurrence datasets accessed via GBIF on 19 December 2026. See [all_sources.json](all_sources.json) for record-specific licences and provenance. The recordings remain with their respective creators. The benchmark is by the [Earth Species Project and collaborators](https://arxiv.org/abs/2610.10663).
