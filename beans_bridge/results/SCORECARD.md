# BEANS-Next scorecard

The table covers all 45 tasks and 37,718 questions in the [pinned public release](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1). The paper suite contains 42 tasks. Of those, 40 have published tier-specialist numbers. The two additional official tasks and three standalone tasks are listed separately.

## Published comparisons

Each cell counts tasks with a higher, tied or lower result, in that order, after rounding at the precision of the paper and orienting each metric in the preferred direction. The last two rows restrict the comparison to equal denominators and then to at least 95% numerical coverage on both sides. The models may have seen different recordings even when the counts match. Tasks share examples, and the differences do not represent statistical tests.

| Against NatureLM-audio | Initial | Glimmer-focused | Comparison |
|---|---:|---:|---:|
| General v1.0 | 26 / 0 / 9 | 26 / 0 / 9 | 28 / 0 / 7 |
| General v1.1 | 30 / 1 / 9 | 30 / 1 / 9 | 30 / 1 / 9 |
| Tier specialist | 14 / 1 / 25 | 14 / 2 / 24 | 21 / 0 / 19 |
| Highest performing NatureLM version on each task | 14 / 1 / 25 | 14 / 2 / 24 | 19 / 0 / 21 |
| Specialist, equal counts | 13 / 1 / 19 | 13 / 2 / 18 | 20 / 0 / 13 |
| Specialist, equal counts and high coverage | 12 / 1 / 19 | 12 / 2 / 18 | 19 / 0 / 13 |

## Reading the task rows

* The initial, Glimmer-focused and comparison columns preserve the [specified procedures](../docs/comparison.md) in each task family. They include different acoustic tools, supervised classifiers, constrained outputs and uses of Glimmer. The comparison column also uses Glimmer in some tasks. Each procedure has a name and source path in [the machine-readable comparison](comparison.csv).
* A down arrow marks an error metric. Parentheses give the fraction of parseable answers used for numerical scoring. The published v1.0 system cannot take multiple audio inputs. The specialist always corresponds to the tier shown.
* Accuracy, F1 and IoU are displayed as percentages. CIDEr is on the paper’s ×100 scale. Counts are public rows, followed by paper rows when those differ. A bold Glimmer-focused value is ahead of the tier specialist at printed precision. A tie can look unequal at the additional precision shown.
* See [the version audit](../docs/versions.md), [published error-count sensitivity](../docs/margins.md) and [per-question ledger](predictions.csv.gz). None of these comparisons is a single-model aggregate.

## Tier 1 · Acoustic perception

[Table 3 of the paper](https://arxiv.org/pdf/2610.10663#page=7) supplies the published scores.

| Task | Metric | n | v1.0 | v1.1 | Specialist | Initial | Glimmer-focused | Comparison |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Acoustic caption | CIDEr × 100 | 213 | 0.300 | 0.000 | 2.800 | 0.016 | 0.016 | 0.001 |
| General description | Accuracy | 289 / 290 | 28.40% | 28.70% | 97.90% | 45.33% | 48.10% | 47.06% |
| Crow description | Accuracy | 200 | 33.50% | 30.00% | 27.50% | 53.00% | **53.00%** | 53.00% |
| Signal-to-noise category | Accuracy | 607 | 34.60% | 26.70% | 60.80% | 66.23% | **60.96%** | 66.23% |
| Signal-to-noise estimate | dB ↓ | 397 | 22.60 (92.2%) | 19.10 (52.1%) | 10.40 (100%) | 10.51 (100%) | 10.51 (100%) | 10.51 (100%) |
| Mean pitch, seen | Hz ↓ | 2,086 | 4,086.00 (100%) | 4,334.00 (84.0%) | 253.00 (100%) | 1,126.08 (100%) | 1,186.89 (100%) | 3,980.12 (100%) |
| Mean pitch, held out | Hz ↓ | 571 | 208.00 (100%) | 360.00 (91.1%) | 125.00 (100%) | 75.88 (100%) | **74.38 (100%)** | 64.73 (100%) |

## Tier 2 · Biological categories

[Table 4 of the paper](https://arxiv.org/pdf/2610.10663#page=7) supplies the published scores.

| Task | Metric | n | v1.0 | v1.1 | Specialist | Initial | Glimmer-focused | Comparison |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Bird presence | Accuracy | 2,000 | 55.70% | 54.70% | 91.50% | 93.60% | 74.25% | 93.90% |
| Amphibian presence | Accuracy | 1,856 | 68.00% | 53.20% | 96.40% | 95.26% | 87.45% | 94.99% |
| Mammal presence | Accuracy | 448 | 63.40% | 65.20% | 87.90% | 89.29% | 73.66% | 90.40% |
| Insect presence | Accuracy | 636 | 56.00% | 59.30% | 93.40% | 93.08% | 93.40% | 94.03% |
| Alarm call | Accuracy | 974 | 50.30% | 58.80% | 69.90% | 56.88% | 56.88% | 56.37% |
| Flight call | Accuracy | 2,000 | 51.70% | 71.50% | 82.20% | 59.35% | 59.35% | 69.60% |
| Begging call | Accuracy | 586 | 50.20% | 62.50% | 74.60% | 50.00% | 50.00% | 50.00% |
| Call vocabulary | Macro F1 | 1,000 | 48.20% | 39.50% | 59.00% | 8.30% | 8.30% | 19.12% |
| Behavior | Accuracy | 1,167 / 1,169 | 39.90% | 33.70% | 87.10% | 37.36% | 37.62% | 38.73% |
| Biological caption | CIDEr × 100 | 2,999 / 3,000 | 1.700 | 1.100 | 1.200 | 2.264 | **2.264** | 0.000 |

## Tier 3 · Scene understanding

[Table 5 of the paper](https://arxiv.org/pdf/2610.10663#page=8) supplies the published scores.

| Task | Metric | n | v1.0 | v1.1 | Specialist | Initial | Glimmer-focused | Comparison |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Species count | MAE ↓ | 1,000 | 1.54 (86.1%) | 1.50 (76.7%) | 1.78 (100%) | 1.30 (100%) | **1.30 (100%)** | 1.18 (100%) |
| Total calls | MAE ↓ | 993 | 4.09 (100%) | 4.57 (93.4%) | 3.81 (100%) | 3.54 (100%) | **3.54 (100%)** | 2.88 (100%) |
| Calls per species | MAE ↓ | 866 | 1.94 (1.6%) | 1.49 (12.8%) | 1.72 (99.9%) | 1.75 (100%) | 1.75 (100%) | 1.61 (100%) |
| Temporal reference | Accuracy | 890 / 893 | 28.00% | 30.00% | 48.00% | 42.58% | 42.58% | 37.19% |
| Overlap | Accuracy | 883 | 59.00% | 47.10% | 61.70% | 52.66% | 52.66% | 52.43% |
| Frequency bands | Band IoU | 855 | 0.00% | 0.00% | 11.30% | 28.67% | **28.67%** | 35.60% |
| Ordered summary | CIDEr × 100 | 1,000 | 0.100 | 2.400 | 5.000 | 4.973 | 4.973 | 5.689 |
| Scene caption | CIDEr × 100 | 964 / 1,000 | 0.000 | 0.100 | 1.600 | 0.191 | 0.191 | 0.523 |
| Order · open | Accuracy | 942 | 34.70% | 30.60% | 41.90% | 26.54% | 26.54% | 16.24% |
| Highest · open | Accuracy | 868 | 15.90% | 33.30% | 37.00% | 33.18% | 33.18% | 39.52% |
| Lowest · open | Accuracy | 803 | 13.80% | 25.90% | 32.00% | 41.10% | **41.10%** | 42.59% |
| Longest · open | Accuracy | 829 | 14.20% | 37.30% | 33.20% | 23.16% | 23.16% | 36.43% |
| Most calls · open | Accuracy | 844 | 27.00% | 36.00% | 38.70% | 22.51% | 22.51% | 29.50% |
| Order · choice | Accuracy | 830 / 832 | 37.70% | 29.20% | 47.20% | 42.41% | 42.41% | 40.48% |
| Highest · choice | Accuracy | 782 | 43.40% | 31.60% | 61.80% | 70.08% | **70.08%** | 60.74% |
| Lowest · choice | Accuracy | 594 | 36.20% | 32.00% | 58.10% | 78.11% | **78.11%** | 67.51% |
| Longest · choice | Accuracy | 863 | 43.50% | 29.50% | 48.60% | 39.05% | 39.05% | 50.64% |
| Most calls · choice | Accuracy | 871 / 873 | 40.70% | 30.10% | 51.10% | 38.12% | 38.12% | 53.85% |

## Tier 4 · In-context matching and detection

[Table 6 of the paper](https://arxiv.org/pdf/2610.10663#page=8) supplies the published scores.

| Task | Metric | n | v1.0 | v1.1 | Specialist | Initial | Glimmer-focused | Comparison |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gibbons | Macro F1 | 200 | — | 17.60% | 24.30% | 23.62% | 21.13% | 18.78% |
| Giant otters | Accuracy | 200 | — | 20.00% | 64.50% | 76.00% | **73.00%** | 78.50% |
| DCASE | Macro F1 | 200 | — | 4.80% | 45.20% | 42.53% | **48.23%** | 48.67% |
| Crows | Accuracy | 200 | — | 24.00% | 71.50% | 70.50% | **72.50%** | 74.00% |
| Unseen species | Accuracy | 200 | — | 27.00% | 65.00% | 66.00% | **68.00%** | 68.50% |

## Additional and standalone tasks

The two flight questions belong to the official suite. The two zebra tasks and the open species list are standalone.

| Task | Metric | n | v1.0 | v1.1 | Specialist | Initial | Glimmer-focused | Comparison |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Zebra description | Accuracy | 40 | — | — | — | 27.50% | 27.50% | 27.50% |
| Open species list | Set F1 | 1,000 | — | — | — | 35.11% | 35.11% | 38.08% |
| Flight count choice | Accuracy | 970 | — | — | — | 46.39% | 46.39% | 60.93% |
| Flight presence | Accuracy | 962 | — | — | — | 77.44% | 77.44% | 77.75% |
| Zebras | Accuracy | 40 | — | — | — | 75.00% | 75.00% | 75.00% |
