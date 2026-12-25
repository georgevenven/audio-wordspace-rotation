# Asked-once scores for every saved v3 and v4 result

Mean % [95% class-level CI]. No new runs. Blank = the test had only one presentation, or no option-1 rate was defined. `nosig` = correction with the plain-placeholder prompt, not random vectors.

Mistral caveat: v3/v4 read its options one token before it actually answers (see REPORT.md).

## v3: per_trial_abx_gemma2_9b_fsd50k.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| L1_identical / word_with_mean | 50.0 | 91.12 [89.8, 92.4] | 92.48 [91.2, 93.8] | 95.50 [94.0, 96.9] | 58.9 |
| L1_identical / destroyed | 50.0 | 50.85 [49.1, 52.6] | 49.80 [47.6, 52.0] | 49.20 [46.2, 52.2] | 79.1 |
| L1_identical / word_no_mean | 50.0 | 87.90 [86.5, 89.2] | 88.98 [87.6, 90.3] | 95.35 [93.9, 96.7] | 62.1 |
| L1_identical / random_with_mean | 50.0 | 87.98 [86.5, 89.4] | 91.23 [89.8, 92.6] | 98.15 [97.4, 98.9] | 61.8 |
| L1_identical / random_no_mean | 50.0 | 86.73 [85.4, 88.1] | 88.92 [87.7, 90.1] | 97.50 [96.4, 98.5] | 63.1 |
| L1_identical / lowest_var_with_mean | 50.0 | 83.48 [81.7, 85.3] | 90.47 [89.0, 91.9] | 98.65 [97.8, 99.4] | 66.3 |
| L1_identical / lowest_var_no_mean | 50.0 | 79.00 [77.3, 80.6] | 84.27 [82.6, 85.9] | 98.40 [97.6, 99.2] | 70.8 |
| L2_noisy / word_with_mean | 50.0 | 85.45 [84.0, 86.9] | 88.53 [87.0, 90.0] | 97.20 [96.2, 98.2] | 64.5 |
| L2_noisy / destroyed | 50.0 | 48.47 [46.5, 50.5] | 48.35 [45.8, 50.8] | 47.85 [44.5, 51.2] | 78.9 |
| L3_same_class / word_with_mean | 50.0 | 63.10 [60.8, 65.3] | 67.20 [64.7, 69.5] | 72.35 [69.3, 75.3] | 77.7 |
| L3_same_class / destroyed | 50.0 | 49.72 [48.0, 51.5] | 49.93 [47.9, 51.9] | 49.60 [46.8, 52.5] | 79.5 |
| L3_same_class / real_words | 50.0 | 99.65 [99.3, 100.0] | 99.65 [99.3, 100.0] | 100.00 [100.0, 100.0] | 50.4 |
| L3_same_class / word_no_mean | 50.0 | 65.57 [63.7, 67.5] | 68.20 [66.0, 70.4] | 73.50 [70.7, 76.3] | 77.5 |
| L3_same_class / random_with_mean | 50.0 | 59.65 [57.9, 61.4] | 65.53 [63.1, 67.9] | 72.35 [69.2, 75.4] | 84.8 |
| L3_same_class / random_no_mean | 50.0 | 60.50 [58.8, 62.3] | 64.15 [62.2, 66.1] | 73.10 [70.5, 75.7] | 82.2 |
| L3_same_class / lowest_var_with_mean | 50.0 | 60.33 [58.3, 62.4] | 64.90 [62.5, 67.3] | 69.40 [66.2, 72.6] | 79.5 |
| L3_same_class / lowest_var_no_mean | 50.0 | 57.82 [56.2, 59.4] | 61.30 [59.3, 63.3] | 68.60 [65.8, 71.4] | 85.5 |
| L4_same_parent / word_with_mean | 50.0 | 55.31 [52.6, 58.0] | 56.91 [53.3, 60.4] | 59.93 [56.0, 63.8] | 78.8 |
| L4_same_parent / destroyed | 50.0 | 49.72 [47.2, 52.2] | 49.34 [46.5, 52.2] | 49.51 [46.0, 53.2] | 78.2 |
| L4_same_parent / real_words | 50.0 | 90.52 [87.5, 93.3] | 90.14 [87.0, 93.1] | 92.36 [89.4, 95.0] | 49.7 |

## v3: per_trial_abx_llama31_8b_fsd50k.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| L1_identical / word_with_mean | 50.0 | 97.17 [96.3, 98.0] | 55.47 [54.6, 56.4] | 98.65 [97.9, 99.3] | 51.7 |
| L1_identical / destroyed | 50.0 | 50.65 [48.1, 53.2] | 49.92 [49.7, 50.2] | 51.45 [48.2, 54.5] | 50.2 |
| L1_identical / word_no_mean | 50.0 | 97.08 [96.2, 97.9] | 55.47 [54.6, 56.4] | 98.10 [97.2, 98.9] | 51.3 |
| L1_identical / random_with_mean | 50.0 | 94.30 [93.2, 95.4] | 53.80 [53.0, 54.7] | 97.45 [96.5, 98.4] | 51.6 |
| L1_identical / random_no_mean | 50.0 | 89.60 [88.1, 91.0] | 52.27 [51.6, 53.0] | 92.90 [91.4, 94.4] | 51.1 |
| L1_identical / lowest_var_with_mean | 50.0 | 72.45 [70.5, 74.3] | 50.30 [50.1, 50.5] | 78.75 [76.2, 81.2] | 61.7 |
| L1_identical / lowest_var_no_mean | 50.0 | 68.55 [66.6, 70.5] | 50.40 [50.1, 50.7] | 77.00 [74.2, 79.7] | 67.0 |
| L2_noisy / word_with_mean | 50.0 | 90.60 [89.1, 92.1] | 51.60 [51.2, 52.0] | 94.30 [92.9, 95.7] | 55.2 |
| L2_noisy / destroyed | 50.0 | 49.55 [46.9, 52.2] | 49.92 [49.7, 50.2] | 49.55 [46.3, 52.7] | 51.4 |
| L3_same_class / word_with_mean | 50.0 | 67.97 [65.6, 70.3] | 50.42 [50.1, 50.7] | 69.75 [67.0, 72.4] | 55.4 |
| L3_same_class / destroyed | 50.0 | 50.60 [48.4, 52.8] | 50.08 [50.0, 50.2] | 52.05 [49.3, 54.9] | 51.6 |
| L3_same_class / real_words | 50.0 | 100.00 [100.0, 100.0] | 98.05 [97.3, 98.7] | 100.00 [100.0, 100.0] | 50.0 |
| L3_same_class / word_no_mean | 50.0 | 68.10 [65.6, 70.5] | 50.40 [50.1, 50.7] | 69.30 [66.5, 72.0] | 49.0 |
| L3_same_class / random_with_mean | 50.0 | 64.65 [62.1, 67.2] | 50.20 [50.0, 50.4] | 67.70 [64.7, 70.7] | 42.7 |
| L3_same_class / random_no_mean | 50.0 | 64.78 [62.2, 67.4] | 50.27 [50.1, 50.5] | 68.00 [64.9, 71.0] | 42.5 |
| L3_same_class / lowest_var_with_mean | 50.0 | 55.58 [53.7, 57.4] | 50.15 [50.0, 50.4] | 60.00 [57.5, 62.6] | 53.5 |
| L3_same_class / lowest_var_no_mean | 50.0 | 58.75 [56.9, 60.6] | 50.00 [50.0, 50.0] | 61.45 [58.5, 64.3] | 58.5 |
| L4_same_parent / word_with_mean | 50.0 | 56.15 [52.7, 59.7] | 49.79 [49.4, 50.2] | 58.06 [53.9, 62.2] | 52.2 |
| L4_same_parent / destroyed | 50.0 | 50.35 [47.2, 53.5] | 50.03 [49.8, 50.4] | 50.97 [46.9, 55.1] | 49.9 |
| L4_same_parent / real_words | 50.0 | 87.95 [84.9, 90.9] | 52.50 [51.0, 54.3] | 92.08 [89.2, 94.7] | 45.7 |

## v3: per_trial_abx_mistral_7b_fsd50k.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| L1_identical / word_with_mean | 50.0 | 52.33 [51.7, 53.0] | 92.95 [91.8, 94.1] | 97.65 [96.6, 98.6] | 97.6 |
| L1_identical / destroyed | 50.0 | 50.05 [49.7, 50.4] | 51.00 [49.8, 52.2] | 51.20 [48.4, 54.1] | 99.2 |
| L1_identical / word_no_mean | 50.0 | 51.92 [51.3, 52.5] | 72.00 [70.0, 74.0] | 74.80 [72.0, 77.5] | 98.0 |
| L1_identical / random_with_mean | 50.0 | 51.80 [51.2, 52.4] | 90.05 [88.8, 91.3] | 97.30 [96.3, 98.2] | 98.2 |
| L1_identical / random_no_mean | 50.0 | 50.05 [50.0, 50.2] | 51.20 [49.6, 52.8] | 50.30 [47.2, 53.4] | 100.0 |
| L1_identical / lowest_var_with_mean | 50.0 | 50.20 [50.0, 50.5] | 68.75 [67.0, 70.6] | 77.35 [74.6, 80.1] | 99.7 |
| L1_identical / lowest_var_no_mean | 50.0 | 50.00 [50.0, 50.0] | 50.30 [49.1, 51.5] | 50.55 [47.5, 53.6] | 100.0 |
| L2_noisy / word_with_mean | 50.0 | 54.27 [53.5, 55.0] | 86.40 [85.0, 87.8] | 94.40 [92.8, 95.9] | 95.7 |
| L2_noisy / destroyed | 50.0 | 49.80 [49.3, 50.4] | 49.15 [47.8, 50.4] | 48.60 [45.6, 51.6] | 98.7 |
| L3_same_class / word_with_mean | 50.0 | 50.52 [50.0, 51.0] | 59.65 [58.1, 61.3] | 66.50 [63.5, 69.4] | 98.3 |
| L3_same_class / destroyed | 50.0 | 50.10 [49.8, 50.4] | 50.60 [49.4, 51.9] | 50.90 [48.0, 53.8] | 99.4 |
| L3_same_class / real_words | 50.0 | 92.70 [90.8, 94.5] | 99.90 [99.8, 100.0] | 100.00 [100.0, 100.0] | 57.2 |
| L3_same_class / word_no_mean | 50.0 | 50.20 [50.0, 50.5] | 53.25 [51.7, 54.8] | 57.20 [54.4, 60.0] | 99.6 |
| L3_same_class / random_with_mean | 50.0 | 50.20 [50.0, 50.5] | 58.90 [57.5, 60.2] | 66.95 [64.1, 69.8] | 99.7 |
| L3_same_class / random_no_mean | 50.0 | 50.00 [50.0, 50.0] | 50.75 [49.3, 52.2] | 50.35 [47.2, 53.4] | 100.0 |
| L3_same_class / lowest_var_with_mean | 50.0 | 49.95 [49.8, 50.2] | 54.25 [52.6, 55.8] | 58.90 [55.6, 62.1] | 99.8 |
| L3_same_class / lowest_var_no_mean | 50.0 | 50.00 [50.0, 50.0] | 50.35 [49.0, 51.7] | 49.50 [46.3, 52.7] | 100.0 |
| L4_same_parent / word_with_mean | 50.0 | 49.97 [49.3, 50.6] | 52.43 [50.5, 54.3] | 57.50 [54.1, 61.0] | 98.8 |
| L4_same_parent / destroyed | 50.0 | 49.65 [49.1, 50.2] | 49.93 [48.3, 51.6] | 50.42 [47.2, 53.8] | 98.8 |
| L4_same_parent / real_words | 50.0 | 71.32 [67.4, 75.2] | 79.51 [74.4, 84.4] | 80.97 [75.4, 86.1] | 75.6 |

## v3: per_trial_abx_qwen25_7b_fsd50k.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| L1_identical / word_with_mean | 50.0 | 61.72 [59.1, 64.3] | 63.52 [60.9, 66.1] | 63.80 [60.5, 66.9] | 59.5 |
| L1_identical / destroyed | 50.0 | 49.45 [47.6, 51.4] | 49.60 [47.1, 52.1] | 50.00 [46.9, 53.1] | 75.6 |
| L1_identical / word_no_mean | 50.0 | 63.60 [61.3, 65.8] | 65.55 [63.3, 67.7] | 63.90 [61.1, 66.6] | 57.3 |
| L1_identical / random_with_mean | 50.0 | 41.50 [40.2, 42.8] | 45.32 [44.1, 46.5] | 25.10 [22.8, 27.5] | 48.3 |
| L1_identical / random_no_mean | 50.0 | 43.85 [42.6, 45.1] | 45.77 [44.8, 46.7] | 24.80 [22.2, 27.5] | 56.8 |
| L1_identical / lowest_var_with_mean | 50.0 | 50.00 [50.0, 50.0] | 50.00 [50.0, 50.0] | 48.30 [45.6, 51.0] | 100.0 |
| L1_identical / lowest_var_no_mean | 50.0 | 50.00 [50.0, 50.0] | 50.00 [50.0, 50.0] | 47.15 [44.4, 49.9] | 100.0 |
| L2_noisy / word_with_mean | 50.0 | 67.92 [65.5, 70.3] | 70.20 [67.9, 72.4] | 71.55 [68.6, 74.5] | 61.7 |
| L2_noisy / destroyed | 50.0 | 50.35 [48.4, 52.3] | 48.77 [46.4, 51.1] | 48.20 [45.4, 50.9] | 74.7 |
| L3_same_class / word_with_mean | 50.0 | 57.33 [54.9, 59.7] | 59.35 [56.8, 61.9] | 60.40 [56.9, 63.9] | 71.4 |
| L3_same_class / destroyed | 50.0 | 50.95 [49.1, 52.9] | 51.88 [49.7, 54.1] | 51.25 [47.9, 54.6] | 75.0 |
| L3_same_class / real_words | 50.0 | 99.90 [99.8, 100.0] | 99.95 [99.8, 100.0] | 100.00 [100.0, 100.0] | 50.1 |
| L3_same_class / word_no_mean | 50.0 | 56.85 [54.9, 58.8] | 58.27 [55.8, 60.8] | 59.15 [56.0, 62.3] | 72.5 |
| L3_same_class / random_with_mean | 50.0 | 47.95 [46.5, 49.4] | 48.58 [47.4, 49.8] | 45.00 [42.2, 47.9] | 56.0 |
| L3_same_class / random_no_mean | 50.0 | 49.70 [48.6, 50.8] | 49.55 [48.5, 50.6] | 49.30 [46.3, 52.3] | 66.6 |
| L3_same_class / lowest_var_with_mean | 50.0 | 50.00 [50.0, 50.0] | 50.00 [50.0, 50.0] | 50.70 [47.7, 53.8] | 100.0 |
| L3_same_class / lowest_var_no_mean | 50.0 | 50.00 [50.0, 50.0] | 50.00 [50.0, 50.0] | 49.25 [46.3, 52.2] | 100.0 |
| L4_same_parent / word_with_mean | 50.0 | 52.01 [49.4, 54.5] | 53.85 [50.9, 56.7] | 53.19 [49.2, 57.0] | 72.8 |
| L4_same_parent / destroyed | 50.0 | 51.39 [48.8, 53.9] | 48.65 [45.3, 51.9] | 49.65 [45.3, 53.9] | 74.2 |
| L4_same_parent / real_words | 50.0 | 88.09 [85.0, 91.0] | 88.82 [85.5, 91.8] | 91.81 [88.6, 94.7] | 55.5 |

## v3: per_trial_odd4_gemma2_9b_fsd50k.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| L1_identical / word_with_mean | 25.0 | 96.00 [94.5, 97.4] | 96.44 [95.0, 97.8] |  |  |
| L1_identical / destroyed | 25.0 | 23.50 [20.8, 26.1] | 22.94 [20.4, 25.6] |  |  |
| L1_identical / word_no_mean | 25.0 | 96.12 [94.6, 97.5] | 96.19 [94.6, 97.6] |  |  |
| L1_identical / random_with_mean | 25.0 | 97.00 [95.8, 98.1] | 97.50 [96.2, 98.5] |  |  |
| L1_identical / random_no_mean | 25.0 | 96.00 [94.5, 97.4] | 96.38 [94.9, 97.8] |  |  |
| L1_identical / lowest_var_with_mean | 25.0 | 97.00 [95.8, 98.1] | 97.12 [95.8, 98.2] |  |  |
| L1_identical / lowest_var_no_mean | 25.0 | 95.25 [93.6, 96.8] | 96.19 [94.8, 97.5] |  |  |
| L2_noisy / word_with_mean | 25.0 | 92.56 [90.3, 94.6] | 92.62 [90.4, 94.6] |  |  |
| L2_noisy / destroyed | 25.0 | 24.31 [21.4, 27.1] | 24.31 [21.6, 27.1] |  |  |
| L3_same_class / word_with_mean | 25.0 | 51.00 [46.9, 55.2] | 51.25 [47.1, 55.5] |  |  |
| L3_same_class / destroyed | 25.0 | 23.25 [20.1, 26.5] | 23.81 [20.6, 27.1] |  |  |
| L3_same_class / real_words | 25.0 | 100.00 [100.0, 100.0] | 100.00 [100.0, 100.0] |  |  |
| L3_same_class / word_no_mean | 25.0 | 52.69 [48.9, 56.5] | 52.50 [48.5, 56.5] |  |  |
| L3_same_class / random_with_mean | 25.0 | 49.88 [45.9, 53.9] | 49.38 [45.4, 53.4] |  |  |
| L3_same_class / random_no_mean | 25.0 | 49.44 [45.5, 53.5] | 51.00 [47.1, 55.0] |  |  |
| L3_same_class / lowest_var_with_mean | 25.0 | 47.62 [43.6, 51.7] | 47.69 [43.8, 51.7] |  |  |
| L3_same_class / lowest_var_no_mean | 25.0 | 46.62 [43.1, 50.2] | 46.44 [42.8, 50.1] |  |  |

## v3: per_trial_odd4_llama31_8b_fsd50k.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| L1_identical / word_with_mean | 25.0 | 85.38 [83.1, 87.6] | 94.75 [93.1, 96.4] |  |  |
| L1_identical / destroyed | 25.0 | 25.56 [23.4, 27.7] | 24.88 [22.3, 27.4] |  |  |
| L1_identical / word_no_mean | 25.0 | 86.62 [84.6, 88.7] | 96.31 [94.9, 97.7] |  |  |
| L1_identical / random_with_mean | 25.0 | 74.50 [71.6, 77.2] | 87.31 [84.9, 89.8] |  |  |
| L1_identical / random_no_mean | 25.0 | 73.50 [70.5, 76.5] | 84.69 [82.4, 87.0] |  |  |
| L1_identical / lowest_var_with_mean | 25.0 | 62.56 [59.4, 65.6] | 74.17 [71.1, 77.1] |  |  |
| L1_identical / lowest_var_no_mean | 25.0 | 59.13 [56.1, 62.2] | 70.25 [66.7, 73.8] |  |  |
| L2_noisy / word_with_mean | 25.0 | 62.94 [59.6, 66.2] | 76.10 [73.0, 79.1] |  |  |
| L2_noisy / destroyed | 25.0 | 24.38 [22.3, 26.3] | 23.02 [20.7, 25.3] |  |  |
| L3_same_class / word_with_mean | 25.0 | 36.42 [33.8, 39.2] | 41.65 [37.8, 45.6] |  |  |
| L3_same_class / destroyed | 25.0 | 26.60 [25.0, 28.2] | 26.50 [23.8, 29.1] |  |  |
| L3_same_class / real_words | 25.0 | 99.88 [99.6, 100.0] | 100.00 [100.0, 100.0] |  |  |
| L3_same_class / word_no_mean | 25.0 | 38.83 [35.9, 41.8] | 43.52 [39.9, 47.3] |  |  |
| L3_same_class / random_with_mean | 25.0 | 35.38 [32.7, 38.2] | 40.75 [37.4, 44.2] |  |  |
| L3_same_class / random_no_mean | 25.0 | 34.31 [31.9, 36.8] | 38.44 [35.0, 41.9] |  |  |
| L3_same_class / lowest_var_with_mean | 25.0 | 36.25 [33.5, 39.1] | 37.04 [33.9, 40.4] |  |  |
| L3_same_class / lowest_var_no_mean | 25.0 | 33.44 [30.8, 36.2] | 36.79 [33.6, 40.1] |  |  |

## v3: per_trial_odd4_mistral_7b_fsd50k.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| L1_identical / word_with_mean | 25.0 | 92.88 [91.0, 94.6] | 86.69 [84.5, 88.9] |  |  |
| L1_identical / destroyed | 25.0 | 23.69 [20.8, 26.8] | 23.19 [20.2, 26.1] |  |  |
| L1_identical / word_no_mean | 25.0 | 74.88 [72.1, 77.7] | 73.62 [71.0, 76.4] |  |  |
| L1_identical / random_with_mean | 25.0 | 73.19 [70.6, 75.8] | 73.38 [70.4, 76.4] |  |  |
| L1_identical / random_no_mean | 25.0 | 59.38 [56.1, 62.7] | 58.50 [55.4, 61.5] |  |  |
| L1_identical / lowest_var_with_mean | 25.0 | 64.50 [61.6, 67.4] | 71.31 [68.4, 74.2] |  |  |
| L1_identical / lowest_var_no_mean | 25.0 | 41.69 [38.6, 44.8] | 36.69 [34.4, 39.0] |  |  |
| L2_noisy / word_with_mean | 25.0 | 74.69 [71.6, 77.7] | 69.50 [66.5, 72.4] |  |  |
| L2_noisy / destroyed | 25.0 | 24.00 [21.1, 27.0] | 24.81 [21.8, 27.9] |  |  |
| L3_same_class / word_with_mean | 25.0 | 45.81 [42.1, 49.5] | 44.75 [41.1, 48.5] |  |  |
| L3_same_class / destroyed | 25.0 | 27.62 [24.8, 30.6] | 27.88 [25.0, 30.8] |  |  |
| L3_same_class / real_words | 25.0 | 97.50 [96.2, 98.6] | 92.75 [91.0, 94.4] |  |  |
| L3_same_class / word_no_mean | 25.0 | 33.19 [29.5, 37.0] | 32.94 [29.8, 36.2] |  |  |
| L3_same_class / random_with_mean | 25.0 | 39.06 [35.6, 42.4] | 37.06 [33.9, 40.4] |  |  |
| L3_same_class / random_no_mean | 25.0 | 33.81 [30.9, 36.8] | 32.31 [29.7, 35.1] |  |  |
| L3_same_class / lowest_var_with_mean | 25.0 | 34.81 [31.6, 38.1] | 34.44 [31.1, 37.9] |  |  |
| L3_same_class / lowest_var_no_mean | 25.0 | 27.92 [25.1, 30.7] | 26.44 [24.2, 28.7] |  |  |

## v3: per_trial_odd4_qwen25_7b_fsd50k.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| L1_identical / word_with_mean | 25.0 | 93.25 [91.4, 95.1] | 94.12 [92.4, 95.8] |  |  |
| L1_identical / destroyed | 25.0 | 25.06 [22.4, 27.8] | 23.23 [20.6, 26.0] |  |  |
| L1_identical / word_no_mean | 25.0 | 93.25 [91.4, 95.0] | 94.81 [93.1, 96.4] |  |  |
| L1_identical / random_with_mean | 25.0 | 65.81 [63.0, 68.6] | 63.69 [60.1, 67.3] |  |  |
| L1_identical / random_no_mean | 25.0 | 62.62 [59.6, 65.7] | 60.56 [57.6, 63.6] |  |  |
| L1_identical / lowest_var_with_mean | 25.0 | 25.00 [25.0, 25.0] | 24.88 [24.6, 25.0] |  |  |
| L1_identical / lowest_var_no_mean | 25.0 | 25.00 [25.0, 25.0] | 25.00 [25.0, 25.0] |  |  |
| L2_noisy / word_with_mean | 25.0 | 81.00 [78.0, 83.9] | 80.50 [77.8, 83.1] |  |  |
| L2_noisy / destroyed | 25.0 | 26.31 [23.6, 29.1] | 26.56 [23.7, 29.6] |  |  |
| L3_same_class / word_with_mean | 25.0 | 42.38 [38.6, 46.3] | 40.81 [37.2, 44.6] |  |  |
| L3_same_class / destroyed | 25.0 | 24.94 [22.1, 27.8] | 24.62 [21.7, 27.6] |  |  |
| L3_same_class / real_words | 25.0 | 99.69 [99.2, 100.0] | 100.00 [100.0, 100.0] |  |  |
| L3_same_class / word_no_mean | 25.0 | 42.19 [38.5, 45.9] | 44.31 [40.8, 47.9] |  |  |
| L3_same_class / random_with_mean | 25.0 | 37.38 [34.6, 40.2] | 36.38 [33.7, 39.2] |  |  |
| L3_same_class / random_no_mean | 25.0 | 37.88 [34.9, 41.0] | 36.50 [33.9, 39.1] |  |  |
| L3_same_class / lowest_var_with_mean | 25.0 | 25.00 [25.0, 25.0] | 25.00 [25.0, 25.0] |  |  |
| L3_same_class / lowest_var_no_mean | 25.0 | 25.00 [25.0, 25.0] | 25.00 [25.0, 25.0] |  |  |

## v3: per_trial_step6_abx_qwen.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| intact / L3_same_class | 50.0 | 57.00 [54.9, 59.0] | 59.00 [56.5, 61.5] | 60.60 [57.7, 63.5] | 72.2 |
| intact / L1_identical | 50.0 | 62.98 [60.7, 65.2] | 67.08 [64.8, 69.3] | 65.60 [62.9, 68.4] | 58.7 |
| ablate_top20 / L3_same_class | 50.0 | 50.05 [50.0, 50.2] | 50.45 [50.0, 50.9] | 57.90 [54.9, 61.0] | 100.0 |
| ablate_top20 / L1_identical | 50.0 | 50.10 [50.0, 50.2] | 52.92 [52.1, 53.8] | 80.95 [78.2, 83.6] | 99.9 |
| ablate_rand20_draw0 / L3_same_class | 50.0 | 55.35 [53.8, 56.9] | 60.55 [58.1, 62.9] | 62.25 [59.2, 65.2] | 86.8 |
| ablate_rand20_draw0 / L1_identical | 50.0 | 63.90 [62.0, 65.8] | 70.38 [68.4, 72.3] | 71.20 [68.3, 74.0] | 72.8 |
| ablate_rand20_draw1 / L3_same_class | 50.0 | 48.60 [47.8, 49.5] | 48.48 [47.0, 50.0] | 43.70 [40.7, 46.8] | 90.8 |
| ablate_rand20_draw1 / L1_identical | 50.0 | 45.65 [44.6, 46.6] | 43.60 [42.2, 45.0] | 31.95 [29.5, 34.3] | 89.8 |
| ablate_rand20_draw2 / L3_same_class | 50.0 | 50.00 [50.0, 50.0] | 49.10 [47.9, 50.3] | 49.30 [46.5, 52.1] | 100.0 |
| ablate_rand20_draw2 / L1_identical | 50.0 | 50.00 [50.0, 50.0] | 50.07 [48.6, 51.5] | 45.55 [42.6, 48.6] | 100.0 |
| ablate_rand20_draw3 / L3_same_class | 50.0 | 50.55 [48.6, 52.5] | 49.60 [48.0, 51.2] | 53.75 [50.5, 57.0] | 72.0 |
| ablate_rand20_draw3 / L1_identical | 50.0 | 40.33 [38.4, 42.2] | 40.58 [39.0, 42.1] | 41.40 [38.7, 44.1] | 72.1 |
| ablate_rand20_draw4 / L3_same_class | 50.0 | 48.02 [46.3, 49.6] | 47.75 [46.0, 49.5] | 48.05 [44.6, 51.5] | 68.2 |
| ablate_rand20_draw4 / L1_identical | 50.0 | 42.20 [40.4, 44.0] | 42.78 [41.0, 44.5] | 36.25 [33.4, 39.1] | 64.1 |
| ablate_rand20_draw5 / L3_same_class | 50.0 | 49.60 [48.1, 51.1] | 50.15 [50.0, 50.3] | 49.45 [46.4, 52.5] | 78.0 |
| ablate_rand20_draw5 / L1_identical | 50.0 | 44.82 [43.2, 46.4] | 49.95 [49.8, 50.0] | 36.75 [33.7, 39.9] | 73.2 |
| ablate_rand20_draw6 / L3_same_class | 50.0 | 51.63 [50.1, 53.2] | 49.80 [49.0, 50.6] | 53.50 [50.0, 56.9] | 86.5 |
| ablate_rand20_draw6 / L1_identical | 50.0 | 55.60 [54.4, 56.8] | 50.97 [50.2, 51.8] | 70.35 [67.7, 73.0] | 91.1 |
| ablate_rand20_draw7 / L3_same_class | 50.0 | 50.00 [50.0, 50.0] | 50.12 [48.8, 51.5] | 51.45 [49.1, 53.9] | 100.0 |
| ablate_rand20_draw7 / L1_identical | 50.0 | 50.00 [50.0, 50.0] | 51.88 [50.5, 53.2] | 52.80 [50.0, 55.4] | 100.0 |
| ablate_rand20_draw8 / L3_same_class | 50.0 | 50.00 [50.0, 50.0] | 51.23 [49.8, 52.7] | 53.20 [50.0, 56.4] | 100.0 |
| ablate_rand20_draw8 / L1_identical | 50.0 | 50.00 [50.0, 50.0] | 48.25 [46.9, 49.6] | 42.70 [39.8, 45.8] | 100.0 |
| ablate_rand20_draw9 / L3_same_class | 50.0 | 48.55 [47.9, 49.3] | 48.73 [48.1, 49.4] | 48.25 [45.4, 51.2] | 96.3 |
| ablate_rand20_draw9 / L1_identical | 50.0 | 44.12 [43.1, 45.2] | 45.30 [44.3, 46.2] | 24.15 [21.7, 26.6] | 91.3 |

## v3: per_trial_step6_odd4_qwen.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| intact / L3_same_class | 25.0 | 46.06 [42.6, 49.5] | 44.50 [41.0, 48.0] |  |  |
| ablate_top20 / L3_same_class | 25.0 | 29.69 [27.1, 32.2] | 30.00 [28.1, 32.0] |  |  |
| ablate_rand20_draw0 / L3_same_class | 25.0 | 37.67 [34.6, 40.8] | 38.69 [35.2, 42.2] |  |  |
| ablate_rand20_draw1 / L3_same_class | 25.0 | 31.19 [29.1, 33.2] | 39.62 [36.2, 43.1] |  |  |
| ablate_rand20_draw2 / L3_same_class | 25.0 | 33.02 [30.0, 36.3] | 33.06 [30.7, 35.6] |  |  |
| ablate_rand20_draw3 / L3_same_class | 25.0 | 42.44 [39.2, 45.6] | 42.75 [39.2, 46.3] |  |  |
| ablate_rand20_draw4 / L3_same_class | 25.0 | 29.62 [28.0, 31.2] | 35.44 [32.8, 38.1] |  |  |
| ablate_rand20_draw5 / L3_same_class | 25.0 | 37.25 [33.8, 40.7] | 37.06 [33.9, 40.3] |  |  |
| ablate_rand20_draw6 / L3_same_class | 25.0 | 36.25 [33.1, 39.3] | 40.25 [37.0, 43.4] |  |  |
| ablate_rand20_draw7 / L3_same_class | 25.0 | 25.12 [25.0, 25.4] | 26.50 [23.6, 29.5] |  |  |
| ablate_rand20_draw8 / L3_same_class | 25.0 | 37.00 [34.4, 39.6] | 40.85 [37.5, 44.3] |  |  |
| ablate_rand20_draw9 / L3_same_class | 25.0 | 38.38 [35.2, 41.6] | 39.50 [36.1, 42.9] |  |  |

## v3: per_trial_step6_text_mcq_qwen.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| intact | 25.0 | 100.00 [100.0, 100.0] |  |  |  |
| ablate_top20 | 25.0 | 44.00 [30.0, 58.0] |  |  |  |
| ablate_rand20_draw0 | 25.0 | 94.00 [86.0, 100.0] |  |  |  |
| ablate_rand20_draw1 | 25.0 | 80.00 [68.0, 90.0] |  |  |  |
| ablate_rand20_draw2 | 25.0 | 84.00 [74.0, 94.0] |  |  |  |
| ablate_rand20_draw3 | 25.0 | 98.00 [94.0, 100.0] |  |  |  |
| ablate_rand20_draw4 | 25.0 | 62.00 [48.0, 76.0] |  |  |  |
| ablate_rand20_draw5 | 25.0 | 90.00 [82.0, 98.0] |  |  |  |
| ablate_rand20_draw6 | 25.0 | 6.00 [0.0, 14.0] |  |  |  |
| ablate_rand20_draw7 | 25.0 | 57.00 [43.0, 70.0] |  |  |  |
| ablate_rand20_draw8 | 25.0 | 86.00 [76.0, 94.0] |  |  |  |
| ablate_rand20_draw9 | 25.0 | 98.00 [94.0, 100.0] |  |  |  |

## v3: per_trial_task5_gemma2_9b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| songmae_birdsong / L1_identical / word_with_mean | 50.0 | 73.01 [70.1, 75.9] | 76.91 [74.0, 79.8] | 92.21 [89.1, 94.9] | 76.9 |
| songmae_birdsong / L1_identical / destroyed | 50.0 | 49.85 [48.7, 51.0] | 49.34 [47.4, 51.2] | 47.79 [43.5, 52.1] | 96.9 |
| songmae_birdsong / L1_identical / lowest_var_no_mean | 50.0 | 57.21 [55.4, 59.3] | 60.81 [58.8, 62.9] | 97.21 [95.4, 98.8] | 92.5 |
| songmae_birdsong / L3_same_class / word_with_mean | 50.0 | 61.40 [59.5, 63.4] | 65.66 [63.1, 68.3] | 92.65 [90.3, 94.9] | 88.4 |
| songmae_birdsong / L3_same_class / destroyed | 50.0 | 49.85 [48.8, 50.7] | 50.37 [48.6, 52.1] | 51.47 [46.5, 56.5] | 97.8 |
| songmae_birdsong / L3_same_class / lowest_var_no_mean | 50.0 | 55.15 [53.2, 57.1] | 57.87 [55.5, 60.2] | 80.74 [76.2, 85.0] | 93.8 |
| dinov2_cifar100 / L1_identical / word_with_mean | 50.0 | 99.55 [99.1, 99.9] | 99.70 [99.3, 100.0] | 100.00 [100.0, 100.0] | 50.4 |
| dinov2_cifar100 / L1_identical / destroyed | 50.0 | 50.30 [48.0, 52.5] | 50.35 [47.1, 53.6] | 50.40 [45.7, 55.1] | 85.2 |
| dinov2_cifar100 / L1_identical / lowest_var_no_mean | 50.0 | 86.40 [84.7, 88.1] | 92.30 [90.8, 93.7] | 99.60 [99.0, 100.0] | 63.5 |
| dinov2_cifar100 / L3_same_class / word_with_mean | 50.0 | 65.00 [62.4, 67.5] | 74.70 [71.2, 78.2] | 81.30 [77.8, 84.9] | 81.6 |
| dinov2_cifar100 / L3_same_class / destroyed | 50.0 | 48.55 [46.4, 50.7] | 47.00 [44.1, 50.0] | 47.50 [43.1, 52.0] | 85.0 |
| dinov2_cifar100 / L3_same_class / lowest_var_no_mean | 50.0 | 58.80 [56.8, 61.0] | 62.70 [59.9, 65.6] | 73.30 [69.6, 77.0] | 87.0 |
| bge_text / L1_identical / word_with_mean | 50.0 | 81.30 [79.1, 83.5] | 83.95 [82.0, 86.0] | 98.20 [97.0, 99.2] | 68.7 |
| bge_text / L1_identical / destroyed | 50.0 | 50.25 [48.5, 52.0] | 50.90 [48.3, 53.3] | 48.10 [43.3, 53.0] | 92.0 |
| bge_text / L1_identical / lowest_var_no_mean | 50.0 | 65.10 [62.6, 67.5] | 70.40 [68.0, 72.7] | 97.70 [96.5, 98.8] | 84.8 |
| bge_text / L3_same_class / word_with_mean | 50.0 | 65.50 [63.5, 67.5] | 69.55 [67.4, 71.8] | 87.90 [85.2, 90.5] | 83.1 |
| bge_text / L3_same_class / destroyed | 50.0 | 50.65 [49.2, 52.1] | 51.00 [48.8, 53.2] | 51.70 [47.6, 55.9] | 94.6 |
| bge_text / L3_same_class / lowest_var_no_mean | 50.0 | 56.35 [54.6, 58.1] | 60.00 [57.7, 62.3] | 78.70 [74.8, 82.3] | 91.2 |
| untrained_dasheng_esc50 / L1_identical / word_with_mean | 50.0 | 77.40 [74.9, 79.8] | 78.45 [75.8, 81.1] | 83.40 [79.1, 87.4] | 72.6 |
| untrained_dasheng_esc50 / L1_identical / destroyed | 50.0 | 49.10 [45.8, 52.3] | 49.55 [45.8, 53.2] | 50.70 [45.2, 56.2] | 76.0 |
| untrained_dasheng_esc50 / L1_identical / lowest_var_no_mean | 50.0 | 68.75 [66.0, 71.8] | 72.80 [69.9, 75.9] | 93.20 [90.8, 95.4] | 81.1 |
| untrained_dasheng_esc50 / L3_same_class / word_with_mean | 50.0 | 61.95 [59.1, 64.8] | 63.95 [61.0, 66.9] | 66.50 [61.9, 71.1] | 79.4 |
| untrained_dasheng_esc50 / L3_same_class / destroyed | 50.0 | 52.25 [49.4, 55.2] | 51.85 [49.1, 54.7] | 51.30 [46.3, 56.4] | 78.7 |
| untrained_dasheng_esc50 / L3_same_class / lowest_var_no_mean | 50.0 | 59.50 [57.0, 62.0] | 62.15 [59.4, 64.9] | 70.00 [65.3, 74.7] | 85.0 |

## v3: per_trial_task5_llama31_8b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| songmae_birdsong / L1_identical / word_with_mean | 50.0 | 92.35 [90.4, 94.2] | 51.18 [50.5, 51.9] | 95.59 [93.5, 97.5] | 52.1 |
| songmae_birdsong / L1_identical / destroyed | 50.0 | 48.24 [43.5, 52.9] | 50.00 [50.0, 50.0] | 44.85 [39.6, 50.3] | 49.4 |
| songmae_birdsong / L1_identical / lowest_var_no_mean | 50.0 | 61.62 [58.2, 64.9] | 50.00 [50.0, 50.0] | 69.26 [63.7, 74.7] | 59.7 |
| songmae_birdsong / L3_same_class / word_with_mean | 50.0 | 80.66 [77.4, 83.8] | 50.44 [50.0, 51.0] | 84.41 [80.1, 88.1] | 49.4 |
| songmae_birdsong / L3_same_class / destroyed | 50.0 | 46.62 [43.8, 49.5] | 50.00 [50.0, 50.0] | 44.41 [38.7, 49.9] | 48.2 |
| songmae_birdsong / L3_same_class / lowest_var_no_mean | 50.0 | 60.07 [56.7, 63.5] | 50.00 [50.0, 50.0] | 62.94 [57.8, 68.1] | 54.4 |
| dinov2_cifar100 / L1_identical / word_with_mean | 50.0 | 99.40 [99.0, 99.8] | 59.50 [57.9, 61.1] | 100.00 [100.0, 100.0] | 50.5 |
| dinov2_cifar100 / L1_identical / destroyed | 50.0 | 52.70 [49.4, 56.0] | 50.00 [50.0, 50.0] | 51.90 [47.8, 56.0] | 53.6 |
| dinov2_cifar100 / L1_identical / lowest_var_no_mean | 50.0 | 73.85 [71.1, 76.6] | 50.45 [50.1, 50.9] | 83.40 [79.8, 86.8] | 62.8 |
| dinov2_cifar100 / L3_same_class / word_with_mean | 50.0 | 71.20 [68.1, 74.3] | 50.00 [50.0, 50.0] | 75.50 [71.3, 79.5] | 58.1 |
| dinov2_cifar100 / L3_same_class / destroyed | 50.0 | 49.55 [46.8, 52.2] | 50.00 [50.0, 50.0] | 47.40 [43.7, 51.1] | 52.7 |
| dinov2_cifar100 / L3_same_class / lowest_var_no_mean | 50.0 | 57.45 [54.6, 60.3] | 50.50 [50.0, 51.1] | 58.70 [54.7, 62.8] | 52.5 |
| bge_text / L1_identical / word_with_mean | 50.0 | 97.05 [96.1, 98.0] | 53.50 [52.5, 54.5] | 99.30 [98.6, 99.8] | 52.2 |
| bge_text / L1_identical / destroyed | 50.0 | 52.15 [48.6, 55.8] | 50.00 [50.0, 50.0] | 51.50 [46.7, 56.4] | 55.1 |
| bge_text / L1_identical / lowest_var_no_mean | 50.0 | 62.20 [59.5, 64.8] | 50.00 [50.0, 50.0] | 73.10 [69.6, 76.5] | 69.7 |
| bge_text / L3_same_class / word_with_mean | 50.0 | 77.05 [74.0, 80.1] | 50.35 [50.0, 50.7] | 82.30 [78.7, 85.8] | 57.6 |
| bge_text / L3_same_class / destroyed | 50.0 | 49.35 [46.3, 52.3] | 50.00 [50.0, 50.0] | 50.90 [46.5, 55.5] | 55.7 |
| bge_text / L3_same_class / lowest_var_no_mean | 50.0 | 57.90 [55.6, 60.1] | 50.00 [49.7, 50.3] | 63.70 [59.8, 67.3] | 66.4 |
| untrained_dasheng_esc50 / L1_identical / word_with_mean | 50.0 | 87.30 [84.7, 89.9] | 54.50 [53.3, 55.8] | 89.70 [86.9, 92.4] | 57.3 |
| untrained_dasheng_esc50 / L1_identical / destroyed | 50.0 | 50.25 [46.5, 53.9] | 49.65 [48.9, 50.4] | 49.20 [44.7, 53.9] | 48.3 |
| untrained_dasheng_esc50 / L1_identical / lowest_var_no_mean | 50.0 | 62.95 [60.3, 65.7] | 50.40 [50.1, 50.8] | 72.10 [67.8, 76.2] | 74.2 |
| untrained_dasheng_esc50 / L3_same_class / word_with_mean | 50.0 | 67.00 [62.8, 71.0] | 51.20 [50.5, 52.0] | 67.00 [62.2, 71.7] | 54.9 |
| untrained_dasheng_esc50 / L3_same_class / destroyed | 50.0 | 51.75 [48.2, 55.2] | 49.65 [49.0, 50.3] | 50.40 [46.1, 54.6] | 48.6 |
| untrained_dasheng_esc50 / L3_same_class / lowest_var_no_mean | 50.0 | 56.60 [53.8, 59.3] | 50.20 [49.8, 50.6] | 60.60 [55.5, 65.5] | 71.1 |

## v3: per_trial_task5_mistral_7b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| songmae_birdsong / L1_identical / word_with_mean | 50.0 | 50.29 [50.0, 50.7] | 84.85 [82.2, 87.5] | 92.21 [89.7, 94.6] | 99.7 |
| songmae_birdsong / L1_identical / destroyed | 50.0 | 50.00 [50.0, 50.0] | 45.29 [42.4, 48.2] | 44.85 [39.4, 50.1] | 100.0 |
| songmae_birdsong / L1_identical / lowest_var_no_mean | 50.0 | 50.00 [50.0, 50.0] | 51.32 [49.0, 53.7] | 52.94 [47.4, 58.5] | 100.0 |
| songmae_birdsong / L3_same_class / word_with_mean | 50.0 | 50.29 [50.0, 50.7] | 74.85 [71.6, 78.1] | 86.18 [82.4, 89.7] | 99.7 |
| songmae_birdsong / L3_same_class / destroyed | 50.0 | 50.15 [50.0, 50.4] | 52.06 [49.1, 54.9] | 52.94 [48.5, 57.6] | 99.9 |
| songmae_birdsong / L3_same_class / lowest_var_no_mean | 50.0 | 50.00 [50.0, 50.0] | 50.59 [48.5, 52.8] | 54.71 [49.1, 60.0] | 100.0 |
| dinov2_cifar100 / L1_identical / word_with_mean | 50.0 | 54.20 [53.0, 55.5] | 97.90 [97.0, 98.7] | 100.00 [100.0, 100.0] | 95.8 |
| dinov2_cifar100 / L1_identical / destroyed | 50.0 | 50.10 [49.7, 50.6] | 50.00 [49.4, 50.6] | 50.40 [45.5, 55.0] | 99.3 |
| dinov2_cifar100 / L1_identical / lowest_var_no_mean | 50.0 | 50.00 [50.0, 50.0] | 50.30 [48.2, 52.3] | 49.20 [44.4, 53.8] | 100.0 |
| dinov2_cifar100 / L3_same_class / word_with_mean | 50.0 | 50.20 [49.8, 50.6] | 53.40 [52.3, 54.5] | 71.10 [66.6, 75.4] | 99.3 |
| dinov2_cifar100 / L3_same_class / destroyed | 50.0 | 49.90 [49.7, 50.0] | 50.20 [49.7, 50.7] | 51.10 [47.0, 55.3] | 99.9 |
| dinov2_cifar100 / L3_same_class / lowest_var_no_mean | 50.0 | 50.00 [50.0, 50.0] | 49.50 [47.5, 51.5] | 50.20 [46.2, 54.0] | 100.0 |
| bge_text / L1_identical / word_with_mean | 50.0 | 50.60 [50.2, 51.1] | 89.50 [87.8, 91.2] | 97.50 [96.2, 98.7] | 99.4 |
| bge_text / L1_identical / destroyed | 50.0 | 50.10 [49.8, 50.5] | 51.30 [49.3, 53.4] | 51.90 [47.9, 56.0] | 99.7 |
| bge_text / L1_identical / lowest_var_no_mean | 50.0 | 50.00 [50.0, 50.0] | 49.90 [48.2, 51.6] | 48.30 [43.6, 53.0] | 100.0 |
| bge_text / L3_same_class / word_with_mean | 50.0 | 50.60 [50.2, 51.1] | 73.40 [71.0, 75.7] | 86.30 [83.2, 89.2] | 99.4 |
| bge_text / L3_same_class / destroyed | 50.0 | 49.90 [49.5, 50.2] | 47.40 [45.2, 49.4] | 43.50 [39.3, 47.8] | 99.3 |
| bge_text / L3_same_class / lowest_var_no_mean | 50.0 | 50.00 [50.0, 50.0] | 50.30 [48.7, 52.0] | 52.90 [49.1, 56.8] | 100.0 |
| untrained_dasheng_esc50 / L1_identical / word_with_mean | 50.0 | 53.20 [52.2, 54.3] | 79.50 [77.0, 82.0] | 87.40 [84.3, 90.5] | 96.8 |
| untrained_dasheng_esc50 / L1_identical / destroyed | 50.0 | 48.95 [48.1, 49.7] | 48.80 [46.0, 51.6] | 50.00 [45.1, 54.8] | 97.6 |
| untrained_dasheng_esc50 / L1_identical / lowest_var_no_mean | 50.0 | 50.00 [50.0, 50.0] | 50.50 [48.6, 52.4] | 44.30 [39.9, 48.7] | 100.0 |
| untrained_dasheng_esc50 / L3_same_class / word_with_mean | 50.0 | 51.55 [50.8, 52.3] | 61.60 [58.3, 64.8] | 68.10 [63.7, 72.5] | 98.0 |
| untrained_dasheng_esc50 / L3_same_class / destroyed | 50.0 | 50.20 [49.3, 51.0] | 51.30 [48.9, 53.6] | 51.30 [46.9, 55.6] | 98.2 |
| untrained_dasheng_esc50 / L3_same_class / lowest_var_no_mean | 50.0 | 50.00 [50.0, 50.0] | 51.10 [49.3, 52.9] | 52.00 [48.3, 55.7] | 100.0 |

## v3: per_trial_task5_qwen25_7b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| songmae_birdsong / L1_identical / word_with_mean | 50.0 | 44.12 [41.9, 46.2] | 45.51 [42.8, 48.1] | 37.94 [33.4, 42.4] | 61.5 |
| songmae_birdsong / L1_identical / destroyed | 50.0 | 51.32 [48.4, 54.3] | 49.04 [46.2, 51.9] | 48.82 [44.3, 53.2] | 70.7 |
| songmae_birdsong / L1_identical / lowest_var_no_mean | 50.0 | 50.00 [50.0, 50.0] | 50.00 [50.0, 50.0] | 50.29 [45.4, 55.1] | 100.0 |
| songmae_birdsong / L3_same_class / word_with_mean | 50.0 | 46.69 [44.3, 49.2] | 50.37 [47.9, 52.9] | 46.32 [41.3, 51.5] | 65.6 |
| songmae_birdsong / L3_same_class / destroyed | 50.0 | 51.03 [47.6, 54.3] | 50.07 [47.0, 53.0] | 54.26 [48.7, 59.4] | 71.0 |
| songmae_birdsong / L3_same_class / lowest_var_no_mean | 50.0 | 50.00 [50.0, 50.0] | 50.00 [50.0, 50.0] | 51.03 [45.9, 55.9] | 100.0 |
| dinov2_cifar100 / L1_identical / word_with_mean | 50.0 | 68.45 [65.2, 71.6] | 71.30 [68.0, 74.5] | 71.30 [67.7, 74.8] | 54.5 |
| dinov2_cifar100 / L1_identical / destroyed | 50.0 | 50.10 [47.5, 52.8] | 49.80 [46.0, 53.5] | 49.20 [45.1, 53.3] | 82.2 |
| dinov2_cifar100 / L1_identical / lowest_var_no_mean | 50.0 | 50.00 [50.0, 50.0] | 50.00 [50.0, 50.0] | 50.40 [46.5, 54.2] | 100.0 |
| dinov2_cifar100 / L3_same_class / word_with_mean | 50.0 | 56.25 [53.6, 59.0] | 57.75 [54.2, 61.1] | 55.50 [51.5, 59.4] | 80.9 |
| dinov2_cifar100 / L3_same_class / destroyed | 50.0 | 50.00 [47.6, 52.2] | 48.90 [45.5, 52.3] | 49.80 [45.3, 54.1] | 81.2 |
| dinov2_cifar100 / L3_same_class / lowest_var_no_mean | 50.0 | 50.00 [50.0, 50.0] | 50.00 [50.0, 50.0] | 48.00 [43.9, 52.3] | 100.0 |
| bge_text / L1_identical / word_with_mean | 50.0 | 59.00 [56.2, 61.8] | 61.45 [58.2, 64.7] | 62.70 [59.2, 66.2] | 65.4 |
| bge_text / L1_identical / destroyed | 50.0 | 50.05 [47.2, 52.9] | 48.95 [45.7, 52.0] | 49.90 [45.3, 54.4] | 71.6 |
| bge_text / L1_identical / lowest_var_no_mean | 50.0 | 50.00 [50.0, 50.0] | 50.00 [50.0, 50.0] | 45.40 [41.5, 49.3] | 100.0 |
| bge_text / L3_same_class / word_with_mean | 50.0 | 59.45 [56.1, 62.8] | 59.15 [55.9, 62.6] | 60.80 [56.2, 65.5] | 68.3 |
| bge_text / L3_same_class / destroyed | 50.0 | 47.65 [44.9, 50.4] | 48.20 [45.2, 51.1] | 47.20 [42.9, 51.4] | 74.7 |
| bge_text / L3_same_class / lowest_var_no_mean | 50.0 | 50.00 [50.0, 50.0] | 50.00 [50.0, 50.0] | 51.70 [47.3, 55.9] | 100.0 |
| untrained_dasheng_esc50 / L1_identical / word_with_mean | 50.0 | 57.80 [55.3, 60.5] | 60.05 [57.2, 63.0] | 58.90 [54.6, 63.3] | 73.8 |
| untrained_dasheng_esc50 / L1_identical / destroyed | 50.0 | 50.65 [48.2, 53.1] | 52.50 [49.7, 55.4] | 51.40 [47.4, 55.3] | 71.3 |
| untrained_dasheng_esc50 / L1_identical / lowest_var_no_mean | 50.0 | 50.00 [50.0, 50.0] | 50.00 [50.0, 50.0] | 45.60 [41.5, 49.5] | 100.0 |
| untrained_dasheng_esc50 / L3_same_class / word_with_mean | 50.0 | 56.30 [53.4, 59.0] | 58.45 [55.4, 61.4] | 56.70 [52.3, 60.9] | 70.6 |
| untrained_dasheng_esc50 / L3_same_class / destroyed | 50.0 | 51.45 [48.2, 54.8] | 49.10 [46.0, 52.2] | 52.60 [48.5, 56.4] | 72.6 |
| untrained_dasheng_esc50 / L3_same_class / lowest_var_no_mean | 50.0 | 50.00 [50.0, 50.0] | 50.00 [50.0, 50.0] | 48.50 [44.2, 52.7] | 100.0 |

## v3: per_trial_task7a_sort6_gemma2_9b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| L1_identical / word_with_mean | 10.0 | 65.00 [59.0, 71.0] | 76.75 [70.8, 82.5] |  |  |
| L1_identical / destroyed | 10.0 | 6.75 [3.5, 10.2] | 10.50 [6.5, 14.5] |  |  |
| L1_identical / lowest_var_no_mean | 10.0 | 20.00 [14.0, 26.5] | 32.50 [26.0, 39.5] |  |  |
| L3_same_class / word_with_mean | 10.0 | 20.50 [14.8, 26.8] | 20.00 [14.8, 25.2] |  |  |
| L3_same_class / destroyed | 10.0 | 10.00 [6.0, 14.5] | 8.25 [4.8, 12.0] |  |  |
| L3_same_class / lowest_var_no_mean | 10.0 | 12.50 [8.0, 17.5] | 16.00 [11.0, 21.0] |  |  |
| L3_same_class / real_words | 10.0 | 87.50 [81.5, 93.0] | 86.50 [79.5, 92.5] |  |  |

## v3: per_trial_task7a_sort6_llama31_8b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| L1_identical / word_with_mean | 10.0 | 11.00 [7.2, 15.2] | 15.67 [11.3, 20.3] |  |  |
| L1_identical / destroyed | 10.0 | 9.25 [5.8, 13.2] | 9.25 [5.8, 13.2] |  |  |
| L1_identical / lowest_var_no_mean | 10.0 | 10.75 [7.0, 14.8] | 7.50 [4.2, 11.2] |  |  |
| L3_same_class / word_with_mean | 10.0 | 9.00 [5.5, 12.8] | 11.75 [7.8, 16.0] |  |  |
| L3_same_class / destroyed | 10.0 | 11.00 [7.0, 15.5] | 9.12 [5.5, 13.0] |  |  |
| L3_same_class / lowest_var_no_mean | 10.0 | 11.50 [7.5, 15.5] | 10.50 [6.5, 14.5] |  |  |
| L3_same_class / real_words | 10.0 | 10.75 [7.0, 14.8] | 25.00 [18.5, 31.8] |  |  |

## v3: per_trial_task7a_sort6_qwen25_7b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| L1_identical / word_with_mean | 10.0 | 28.25 [21.0, 35.5] | 27.50 [20.0, 35.5] |  |  |
| L1_identical / destroyed | 10.0 | 9.58 [5.8, 13.8] | 9.75 [5.5, 14.5] |  |  |
| L1_identical / lowest_var_no_mean | 10.0 | 9.75 [6.0, 13.8] | 9.25 [5.8, 13.2] |  |  |
| L3_same_class / word_with_mean | 10.0 | 11.00 [6.0, 16.5] | 17.00 [11.2, 23.0] |  |  |
| L3_same_class / destroyed | 10.0 | 8.33 [4.1, 13.2] | 10.25 [6.2, 14.5] |  |  |
| L3_same_class / lowest_var_no_mean | 10.0 | 10.00 [6.2, 14.0] | 9.25 [5.5, 13.2] |  |  |
| L3_same_class / real_words | 10.0 | 50.75 [42.0, 59.5] | 47.00 [38.0, 55.5] |  |  |

## v3: per_trial_task7b_match3_gemma2_9b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| task7b_zero_anchor / L1_identical / word_with_mean | 16.7 | 15.50 [11.0, 20.0] | 14.67 [10.3, 19.2] |  |  |
| task7b_zero_anchor / L1_identical / destroyed | 16.7 | 16.25 [11.8, 20.8] | 14.00 [9.5, 19.0] |  |  |
| task7b_zero_anchor / L1_identical / lowest_var_no_mean | 16.7 | 16.00 [11.5, 20.5] | 15.25 [10.5, 20.2] |  |  |
| task7b_zero_anchor / L3_same_class / word_with_mean | 16.7 | 18.50 [13.5, 23.5] | 18.00 [13.5, 23.0] |  |  |
| task7b_zero_anchor / L3_same_class / destroyed | 16.7 | 16.25 [11.8, 20.8] | 16.25 [11.5, 21.0] |  |  |
| task7b_zero_anchor / L3_same_class / lowest_var_no_mean | 16.7 | 18.75 [14.2, 23.5] | 17.75 [12.8, 22.8] |  |  |
| task7b_zero_anchor / L3_same_class / real_words | 16.7 | 100.00 [100.0, 100.0] | 100.00 [100.0, 100.0] |  |  |
| task7b_relational / L1_identical / word_with_mean | 16.7 | 48.00 [42.2, 53.8] | 51.50 [45.2, 57.8] |  |  |
| task7b_relational / L1_identical / destroyed | 16.7 | 21.00 [15.8, 26.2] | 20.25 [15.0, 25.5] |  |  |
| task7b_relational / L1_identical / lowest_var_no_mean | 16.7 | 41.50 [34.5, 48.5] | 42.00 [35.0, 49.0] |  |  |
| task7b_relational / L3_same_class / word_with_mean | 16.7 | 26.50 [21.0, 32.2] | 26.75 [20.8, 33.0] |  |  |
| task7b_relational / L3_same_class / destroyed | 16.7 | 18.50 [13.5, 24.0] | 19.00 [14.0, 24.5] |  |  |
| task7b_relational / L3_same_class / lowest_var_no_mean | 16.7 | 21.00 [16.0, 26.0] | 23.50 [17.8, 29.5] |  |  |
| task7b_relational / L3_same_class / real_words | 16.7 | 99.00 [97.5, 100.0] | 99.00 [97.5, 100.0] |  |  |

## v3: per_trial_task7b_match3_llama31_8b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| task7b_zero_anchor / L1_identical / word_with_mean | 16.7 | 16.08 [11.9, 20.3] | 16.00 [11.7, 20.5] |  |  |
| task7b_zero_anchor / L1_identical / destroyed | 16.7 | 17.62 [13.1, 22.4] | 16.60 [12.2, 21.2] |  |  |
| task7b_zero_anchor / L1_identical / lowest_var_no_mean | 16.7 | 16.33 [11.7, 21.1] | 23.00 [17.0, 29.2] |  |  |
| task7b_zero_anchor / L3_same_class / word_with_mean | 16.7 | 14.92 [10.6, 19.2] | 23.46 [18.3, 28.9] |  |  |
| task7b_zero_anchor / L3_same_class / destroyed | 16.7 | 15.92 [11.5, 20.4] | 17.75 [13.2, 22.5] |  |  |
| task7b_zero_anchor / L3_same_class / lowest_var_no_mean | 16.7 | 17.17 [12.4, 22.0] | 18.96 [13.2, 25.1] |  |  |
| task7b_zero_anchor / L3_same_class / real_words | 16.7 | 67.50 [61.5, 73.2] | 92.67 [89.4, 95.5] |  |  |
| task7b_relational / L1_identical / word_with_mean | 16.7 | 22.75 [17.4, 28.2] | 19.79 [14.0, 26.0] |  |  |
| task7b_relational / L1_identical / destroyed | 16.7 | 17.00 [12.2, 22.0] | 12.92 [8.7, 17.6] |  |  |
| task7b_relational / L1_identical / lowest_var_no_mean | 16.7 | 22.75 [17.5, 28.0] | 16.04 [11.4, 21.1] |  |  |
| task7b_relational / L3_same_class / word_with_mean | 16.7 | 16.75 [12.0, 21.8] | 16.33 [11.6, 21.4] |  |  |
| task7b_relational / L3_same_class / destroyed | 16.7 | 15.50 [10.8, 20.3] | 16.88 [11.8, 22.4] |  |  |
| task7b_relational / L3_same_class / lowest_var_no_mean | 16.7 | 14.58 [10.3, 19.1] | 10.83 [7.1, 14.8] |  |  |
| task7b_relational / L3_same_class / real_words | 16.7 | 59.50 [51.0, 67.8] | 92.00 [88.5, 95.2] |  |  |

## v3: per_trial_task7b_match3_qwen25_7b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| task7b_zero_anchor / L1_identical / word_with_mean | 16.7 | 15.50 [10.8, 20.8] | 18.00 [13.5, 22.8] |  |  |
| task7b_zero_anchor / L1_identical / destroyed | 16.7 | 15.75 [11.0, 21.0] | 15.92 [11.5, 20.5] |  |  |
| task7b_zero_anchor / L1_identical / lowest_var_no_mean | 16.7 | 12.67 [8.1, 17.9] | 16.92 [12.1, 22.1] |  |  |
| task7b_zero_anchor / L3_same_class / word_with_mean | 16.7 | 16.92 [11.5, 22.7] | 19.50 [14.5, 24.8] |  |  |
| task7b_zero_anchor / L3_same_class / destroyed | 16.7 | 13.42 [8.8, 18.3] | 21.67 [16.6, 26.9] |  |  |
| task7b_zero_anchor / L3_same_class / lowest_var_no_mean | 16.7 | 14.67 [9.9, 19.8] | 18.00 [13.5, 22.8] |  |  |
| task7b_zero_anchor / L3_same_class / real_words | 16.7 | 96.25 [93.5, 98.5] | 96.50 [94.0, 99.0] |  |  |
| task7b_relational / L1_identical / word_with_mean | 16.7 | 34.00 [27.0, 41.5] | 40.50 [33.5, 47.5] |  |  |
| task7b_relational / L1_identical / destroyed | 16.7 | 19.50 [13.2, 26.2] | 17.75 [13.0, 22.8] |  |  |
| task7b_relational / L1_identical / lowest_var_no_mean | 16.7 | 17.25 [12.0, 23.0] | 19.25 [14.2, 24.5] |  |  |
| task7b_relational / L3_same_class / word_with_mean | 16.7 | 20.25 [14.2, 26.5] | 21.75 [16.5, 27.3] |  |  |
| task7b_relational / L3_same_class / destroyed | 16.7 | 16.17 [11.0, 21.8] | 18.25 [13.2, 23.5] |  |  |
| task7b_relational / L3_same_class / lowest_var_no_mean | 16.7 | 14.50 [9.5, 19.8] | 20.50 [15.5, 25.8] |  |  |
| task7b_relational / L3_same_class / real_words | 16.7 | 94.25 [91.0, 97.0] | 96.75 [94.2, 99.0] |  |  |

## v4: per_trial_test1_gemma2_9b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| L3_same_class / more_like | 50.0 | 64.00 [61.7, 66.2] | 66.80 [64.1, 69.5] | 70.55 [67.0, 74.0] | 77.0 |
| L3_same_class / less_like | 50.0 | 43.38 [41.2, 45.5] | 40.18 [37.7, 42.7] | 36.15 [33.1, 39.1] | 76.7 |
| L3_same_class / less_similar | 50.0 | 55.57 [54.1, 57.1] | 55.90 [54.4, 57.5] | 69.35 [66.0, 72.6] | 12.5 |
| L3_same_class / irrelevant | 50.0 | 47.60 [46.0, 49.2] | 48.80 [48.2, 49.4] | 44.75 [41.9, 47.6] | 86.9 |
| L1_identical / more_like | 50.0 | 96.30 [95.4, 97.2] | 96.40 [95.5, 97.2] | 97.70 [96.8, 98.6] | 53.7 |
| L1_identical / less_like | 50.0 | 35.58 [33.9, 37.1] | 32.85 [31.2, 34.4] | 12.25 [10.3, 14.2] | 83.7 |
| L1_identical / less_similar | 50.0 | 81.22 [79.6, 82.9] | 81.72 [80.1, 83.4] | 97.55 [96.5, 98.6] | 35.9 |
| L1_identical / irrelevant | 50.0 | 45.08 [43.6, 46.6] | 43.00 [42.0, 44.0] | 24.55 [21.7, 27.5] | 85.3 |

## v4: per_trial_test1_llama31_8b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| L3_same_class / more_like | 50.0 | 52.08 [51.3, 52.9] | 50.00 [50.0, 50.0] | 64.25 [60.8, 67.6] | 2.9 |
| L3_same_class / less_like | 50.0 | 49.90 [49.7, 50.1] | 50.00 [50.0, 50.0] | 41.30 [38.0, 44.5] | 0.7 |
| L3_same_class / less_similar | 50.0 | 49.95 [49.8, 50.1] | 50.00 [50.0, 50.0] | 53.65 [51.0, 56.4] | 0.1 |
| L3_same_class / irrelevant | 50.0 | 50.70 [49.9, 51.5] | 50.70 [49.9, 51.5] | 51.40 [48.6, 54.3] | 4.7 |
| L1_identical / more_like | 50.0 | 67.80 [66.4, 69.3] | 50.00 [50.0, 50.0] | 97.20 [96.2, 98.2] | 17.4 |
| L1_identical / less_like | 50.0 | 49.67 [49.4, 50.0] | 50.00 [50.0, 50.0] | 19.70 [17.3, 22.2] | 1.1 |
| L1_identical / less_similar | 50.0 | 50.10 [50.0, 50.3] | 50.00 [50.0, 50.0] | 78.35 [76.0, 80.7] | 0.3 |
| L1_identical / irrelevant | 50.0 | 53.90 [52.8, 55.0] | 53.90 [52.8, 55.0] | 66.75 [63.9, 69.5] | 7.6 |

## v4: per_trial_test1_mistral_7b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| L3_same_class / more_like | 50.0 | 51.40 [50.7, 52.1] | 58.40 [56.3, 60.4] | 66.40 [63.3, 69.5] | 98.0 |
| L3_same_class / less_like | 50.0 | 49.75 [49.5, 50.0] | 46.05 [44.6, 47.5] | 35.15 [32.4, 38.0] | 99.6 |
| L3_same_class / less_similar | 50.0 | 53.52 [52.1, 55.0] | 50.25 [49.8, 50.8] | 60.35 [57.0, 63.6] | 83.9 |
| L3_same_class / irrelevant | 50.0 | 52.97 [51.7, 54.3] | 56.65 [54.9, 58.4] | 63.00 [59.9, 66.1] | 13.6 |
| L1_identical / more_like | 50.0 | 59.40 [58.2, 60.7] | 82.45 [80.9, 84.0] | 98.10 [97.1, 98.9] | 90.5 |
| L1_identical / less_like | 50.0 | 48.95 [48.5, 49.4] | 24.95 [23.4, 26.5] | 6.75 [5.2, 8.3] | 99.0 |
| L1_identical / less_similar | 50.0 | 63.78 [62.3, 65.3] | 56.30 [55.2, 57.4] | 91.35 [89.7, 93.0] | 83.7 |
| L1_identical / irrelevant | 50.0 | 55.50 [54.1, 56.8] | 67.35 [65.6, 69.1] | 74.15 [71.6, 76.7] | 18.6 |

## v4: per_trial_test1_qwen25_7b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| L3_same_class / more_like | 50.0 | 60.68 [58.4, 63.0] | 54.85 [53.7, 56.0] | 62.75 [59.7, 65.9] | 55.6 |
| L3_same_class / less_like | 50.0 | 49.98 [49.7, 50.2] | 50.05 [50.0, 50.2] | 41.15 [38.4, 44.0] | 99.3 |
| L3_same_class / less_similar | 50.0 | 55.32 [53.3, 57.4] | 51.55 [50.6, 52.6] | 60.35 [56.8, 63.9] | 22.7 |
| L3_same_class / irrelevant | 50.0 | 50.00 [49.8, 50.2] | 54.15 [52.2, 56.0] | 57.10 [54.0, 60.2] | 99.9 |
| L1_identical / more_like | 50.0 | 82.28 [80.6, 83.9] | 72.58 [71.2, 74.0] | 86.05 [84.0, 88.1] | 50.6 |
| L1_identical / less_like | 50.0 | 50.00 [49.8, 50.2] | 49.95 [49.8, 50.2] | 43.55 [40.9, 46.3] | 99.9 |
| L1_identical / less_similar | 50.0 | 75.47 [73.7, 77.2] | 60.98 [59.5, 62.4] | 88.50 [86.7, 90.2] | 41.1 |
| L1_identical / irrelevant | 50.0 | 49.95 [49.8, 50.0] | 66.57 [64.9, 68.3] | 75.75 [73.4, 78.1] | 100.0 |

## v4: per_trial_test2_paraphrases_gemma2_9b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| P01_more_like | 50.0 | 64.00 [61.7, 66.2] | 66.80 [64.1, 69.5] | 70.55 [67.0, 74.0] | 77.0 |
| P02_closer_to | 50.0 | 66.40 [63.8, 69.0] | 67.15 [64.4, 69.9] | 69.50 [66.0, 73.0] | 70.5 |
| P03_more_similar | 50.0 | 68.90 [65.7, 72.0] | 68.55 [65.6, 71.5] | 70.00 [66.5, 73.5] | 48.3 |
| P04_better_match | 50.0 | 63.48 [61.1, 65.9] | 65.10 [62.5, 67.7] | 69.50 [66.3, 72.7] | 79.3 |
| P05_same_group | 50.0 | 59.62 [57.7, 61.6] | 66.10 [63.5, 68.7] | 70.05 [66.7, 73.3] | 84.3 |
| P06_resembles | 50.0 | 62.82 [60.6, 65.0] | 64.48 [62.1, 66.8] | 69.25 [65.8, 72.7] | 77.8 |
| P07_pair_with | 50.0 | 66.75 [64.0, 69.5] | 68.72 [65.8, 71.6] | 69.35 [65.8, 72.8] | 62.3 |
| P08_shares_more | 50.0 | 67.35 [64.6, 70.1] | 68.92 [65.9, 71.9] | 70.15 [66.7, 73.7] | 65.1 |
| P09_same_kind | 50.0 | 67.78 [65.0, 70.5] | 66.65 [64.0, 69.4] | 70.10 [66.5, 73.5] | 47.8 |
| P10_nearest_neighbor | 50.0 | 67.28 [64.4, 70.1] | 66.47 [63.9, 69.1] | 68.90 [65.5, 72.4] | 38.2 |

## v4: per_trial_test2_paraphrases_llama31_8b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| P01_more_like | 50.0 | 52.08 [51.3, 52.9] | 50.00 [50.0, 50.0] | 64.25 [60.8, 67.6] | 2.9 |
| P02_closer_to | 50.0 | 50.52 [50.2, 50.9] | 50.00 [50.0, 50.0] | 61.75 [58.8, 64.8] | 0.9 |
| P03_more_similar | 50.0 | 50.67 [50.3, 51.1] | 50.00 [50.0, 50.0] | 67.50 [63.9, 71.1] | 1.2 |
| P04_better_match | 50.0 | 53.83 [52.7, 55.0] | 50.00 [50.0, 50.0] | 66.20 [62.8, 69.6] | 6.5 |
| P05_same_group | 50.0 | 53.17 [52.1, 54.2] | 50.00 [50.0, 50.0] | 66.10 [63.1, 69.1] | 5.5 |
| P06_resembles | 50.0 | 51.80 [51.1, 52.5] | 50.00 [50.0, 50.0] | 65.40 [62.0, 68.7] | 2.0 |
| P07_pair_with | 50.0 | 55.70 [54.0, 57.4] | 50.00 [50.0, 50.0] | 65.45 [62.2, 68.7] | 11.7 |
| P08_shares_more | 50.0 | 54.40 [53.3, 55.6] | 50.02 [50.0, 50.1] | 66.35 [63.0, 69.7] | 5.6 |
| P09_same_kind | 50.0 | 51.03 [50.5, 51.6] | 50.00 [50.0, 50.0] | 62.50 [59.2, 65.8] | 1.8 |
| P10_nearest_neighbor | 50.0 | 55.62 [53.9, 57.4] | 50.00 [50.0, 50.0] | 64.35 [61.0, 67.7] | 20.8 |

## v4: per_trial_test2_paraphrases_mistral_7b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| P01_more_like | 50.0 | 51.40 [50.7, 52.1] | 58.40 [56.3, 60.4] | 66.40 [63.3, 69.5] | 98.0 |
| P02_closer_to | 50.0 | 58.88 [57.0, 60.8] | 52.35 [51.4, 53.4] | 67.40 [64.1, 70.5] | 79.8 |
| P03_more_similar | 50.0 | 50.15 [49.8, 50.5] | 54.25 [52.6, 56.0] | 61.00 [57.4, 64.5] | 99.3 |
| P04_better_match | 50.0 | 62.62 [60.4, 64.9] | 55.85 [54.6, 57.1] | 67.00 [63.9, 70.2] | 40.2 |
| P05_same_group | 50.0 | 58.10 [56.1, 60.1] | 53.48 [52.5, 54.5] | 67.20 [64.3, 70.2] | 19.6 |
| P06_resembles | 50.0 | 50.00 [50.0, 50.0] | 51.45 [50.3, 52.5] | 64.60 [61.4, 67.8] | 100.0 |
| P07_pair_with | 50.0 | 52.12 [51.1, 53.1] | 58.95 [57.3, 60.6] | 64.30 [61.3, 67.3] | 94.0 |
| P08_shares_more | 50.0 | 52.65 [51.6, 53.7] | 57.95 [56.0, 60.0] | 63.05 [59.9, 66.2] | 93.8 |
| P09_same_kind | 50.0 | 61.55 [59.3, 63.8] | 57.30 [55.6, 59.0] | 65.80 [62.3, 69.2] | 55.0 |
| P10_nearest_neighbor | 50.0 | 54.43 [53.1, 55.8] | 56.25 [54.8, 57.7] | 63.15 [60.2, 66.1] | 86.5 |

## v4: per_trial_test2_paraphrases_qwen25_7b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| P01_more_like | 50.0 | 60.68 [58.4, 63.0] | 54.85 [53.7, 56.0] | 62.75 [59.7, 65.9] | 55.6 |
| P02_closer_to | 50.0 | 61.40 [59.0, 63.9] | 58.78 [56.9, 60.8] | 65.50 [62.4, 68.7] | 57.2 |
| P03_more_similar | 50.0 | 58.98 [56.9, 61.1] | 53.75 [52.4, 55.1] | 62.05 [59.1, 65.1] | 71.5 |
| P04_better_match | 50.0 | 59.67 [57.4, 62.0] | 53.83 [52.8, 54.8] | 63.25 [60.3, 66.4] | 34.3 |
| P05_same_group | 50.0 | 53.07 [51.9, 54.3] | 55.25 [53.3, 57.2] | 56.10 [53.0, 59.3] | 91.6 |
| P06_resembles | 50.0 | 57.12 [55.4, 58.9] | 52.35 [51.4, 53.3] | 63.95 [61.0, 67.0] | 83.9 |
| P07_pair_with | 50.0 | 61.38 [59.1, 63.7] | 52.07 [51.2, 53.0] | 62.80 [59.7, 66.0] | 54.2 |
| P08_shares_more | 50.0 | 60.45 [58.4, 62.5] | 55.75 [54.4, 57.1] | 63.80 [60.8, 66.9] | 66.5 |
| P09_same_kind | 50.0 | 58.17 [56.4, 60.0] | 53.83 [52.7, 55.0] | 64.70 [61.5, 68.0] | 81.1 |
| P10_nearest_neighbor | 50.0 | 52.33 [51.5, 53.2] | 54.02 [52.8, 55.3] | 62.15 [59.1, 65.2] | 95.2 |

## v4: per_trial_test3_analogy_gemma2_9b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| analogy_orth / word_with_mean | 50.0 | 57.50 [52.1, 62.7] | 54.87 [49.6, 60.1] | 57.75 [50.7, 64.5] | 55.5 |
| analogy_orth / destroyed | 50.0 | 48.50 [43.6, 53.5] | 48.50 [45.1, 51.9] | 47.25 [40.5, 54.0] | 32.0 |
| analogy_signed / word_with_mean | 50.0 | 58.13 [52.8, 63.2] | 60.12 [54.8, 65.2] | 61.25 [54.5, 67.8] | 47.2 |
| analogy_signed / destroyed | 50.0 | 50.50 [45.9, 55.2] | 51.50 [48.2, 54.8] | 54.00 [47.2, 60.8] | 34.2 |

## v4: per_trial_test3_analogy_llama31_8b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| analogy_orth / word_with_mean | 50.0 | 51.12 [49.8, 52.6] | 55.38 [51.7, 59.1] | 63.25 [56.8, 69.5] | 97.2 |
| analogy_orth / destroyed | 50.0 | 50.12 [50.0, 50.4] | 50.88 [48.1, 53.6] | 53.75 [47.5, 60.2] | 99.8 |
| analogy_signed / word_with_mean | 50.0 | 49.75 [48.8, 50.5] | 46.25 [42.6, 49.9] | 43.25 [36.5, 50.0] | 99.2 |
| analogy_signed / destroyed | 50.0 | 50.00 [50.0, 50.0] | 50.12 [47.2, 52.9] | 47.25 [40.5, 54.0] | 100.0 |

## v4: per_trial_test3_analogy_mistral_7b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| analogy_orth / word_with_mean | 50.0 | 50.25 [50.0, 50.7] | 51.62 [47.5, 55.6] | 61.25 [54.5, 67.8] | 99.8 |
| analogy_orth / destroyed | 50.0 | 50.00 [50.0, 50.0] | 51.12 [48.6, 53.6] | 49.75 [42.8, 56.8] | 100.0 |
| analogy_signed / word_with_mean | 50.0 | 50.00 [50.0, 50.0] | 43.12 [38.9, 47.4] | 41.50 [34.8, 48.5] | 100.0 |
| analogy_signed / destroyed | 50.0 | 50.00 [50.0, 50.0] | 47.50 [44.5, 50.4] | 50.00 [43.2, 57.0] | 100.0 |

## v4: per_trial_test3_analogy_qwen25_7b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| analogy_orth / word_with_mean | 50.0 | 44.25 [40.9, 47.6] | 45.75 [42.0, 49.5] | 43.75 [37.2, 50.3] | 33.0 |
| analogy_orth / destroyed | 50.0 | 51.25 [47.8, 54.8] | 51.75 [48.2, 55.2] | 47.25 [40.8, 53.5] | 28.5 |
| analogy_signed / word_with_mean | 50.0 | 50.12 [47.9, 52.5] | 49.50 [45.2, 53.5] | 55.00 [48.2, 61.8] | 6.8 |
| analogy_signed / destroyed | 50.0 | 51.75 [47.8, 55.8] | 49.25 [45.8, 52.8] | 52.25 [45.5, 58.8] | 29.0 |

## v4: per_trial_test3_between_gemma2_9b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| between_orth_c0 / word_with_mean | 33.3 | 55.00 [48.3, 61.7] | 56.43 [49.8, 63.1] |  |  |
| between_orth_c0 / destroyed | 33.3 | 33.57 [27.4, 40.0] | 30.48 [24.3, 36.7] |  |  |
| between_geod_c03 / word_with_mean | 33.3 | 42.86 [36.4, 49.5] | 49.05 [42.4, 55.7] |  |  |
| between_geod_c03 / destroyed | 33.3 | 35.24 [29.0, 41.9] | 31.19 [25.0, 37.6] |  |  |

## v4: per_trial_test3_between_llama31_8b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| between_orth_c0 / word_with_mean | 33.3 | 33.33 [27.1, 39.5] | 25.95 [20.2, 31.9] |  |  |
| between_orth_c0 / destroyed | 33.3 | 32.14 [26.0, 38.6] | 35.24 [29.0, 41.7] |  |  |
| between_geod_c03 / word_with_mean | 33.3 | 33.57 [27.1, 40.0] | 27.86 [22.1, 33.8] |  |  |
| between_geod_c03 / destroyed | 33.3 | 34.05 [27.6, 40.5] | 37.62 [31.4, 44.0] |  |  |

## v4: per_trial_test3_between_mistral_7b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| between_orth_c0 / word_with_mean | 33.3 | 42.86 [36.4, 49.5] | 46.67 [40.0, 53.6] |  |  |
| between_orth_c0 / destroyed | 33.3 | 38.57 [32.1, 45.2] | 34.29 [28.1, 40.7] |  |  |
| between_geod_c03 / word_with_mean | 33.3 | 40.00 [33.6, 46.7] | 40.95 [34.3, 47.6] |  |  |
| between_geod_c03 / destroyed | 33.3 | 32.38 [26.2, 38.6] | 33.33 [26.9, 39.8] |  |  |

## v4: per_trial_test3_between_qwen25_7b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| between_orth_c0 / word_with_mean | 33.3 | 41.43 [35.0, 48.1] | 36.90 [30.5, 43.6] |  |  |
| between_orth_c0 / destroyed | 33.3 | 31.90 [25.7, 38.3] | 32.38 [26.4, 38.8] |  |  |
| between_geod_c03 / word_with_mean | 33.3 | 38.10 [31.4, 44.8] | 36.67 [30.2, 43.1] |  |  |
| between_geod_c03 / destroyed | 33.3 | 33.10 [26.9, 39.5] | 33.57 [27.1, 40.0] |  |  |

## v4: per_trial_test3_rank3_gemma2_9b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| word_with_mean | 16.7 | 34.26 [28.2, 40.3] | 30.09 [24.1, 36.1] |  |  |
| destroyed | 16.7 | 20.37 [15.3, 25.7] | 15.51 [10.9, 20.6] |  |  |

## v4: per_trial_test3_rank3_llama31_8b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| word_with_mean | 16.7 | 34.03 [28.0, 40.4] | 35.76 [29.6, 42.1] |  |  |
| destroyed | 16.7 | 17.26 [13.1, 21.7] | 15.20 [10.6, 20.1] |  |  |

## v4: per_trial_test3_rank3_mistral_7b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| word_with_mean | 16.7 | 16.67 [12.0, 21.8] | 18.98 [13.9, 24.1] |  |  |
| destroyed | 16.7 | 16.67 [12.0, 21.8] | 18.29 [13.4, 23.6] |  |  |

## v4: per_trial_test3_rank3_qwen25_7b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| word_with_mean | 16.7 | 29.40 [23.4, 35.6] | 30.32 [24.5, 36.6] |  |  |
| destroyed | 16.7 | 16.67 [11.8, 22.0] | 16.20 [11.6, 21.3] |  |  |

## v4: per_trial_test4_birdsong_gemma2_9b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| L1_identical / word_with_mean | 50.0 | 80.45 [76.7, 84.2] | 81.97 [78.3, 85.5] | 91.82 [88.0, 95.2] | 69.5 |
| L1_identical / destroyed | 50.0 | 50.15 [48.5, 51.8] | 48.26 [45.5, 51.1] | 49.70 [44.4, 54.8] | 91.1 |
| same_bird_diff_rec / word_with_mean | 50.0 | 66.97 [64.1, 70.0] | 71.36 [68.0, 75.0] | 88.33 [84.7, 91.8] | 82.7 |
| same_bird_diff_rec / destroyed | 50.0 | 51.89 [50.2, 53.6] | 50.45 [47.5, 53.5] | 50.91 [45.0, 56.8] | 92.3 |
| same_bird_same_rec / word_with_mean | 50.0 | 64.85 [61.8, 68.2] | 69.24 [65.8, 72.8] | 89.85 [85.5, 93.6] | 84.8 |
| same_bird_same_rec / destroyed | 50.0 | 51.06 [48.5, 53.6] | 49.70 [46.2, 53.0] | 51.82 [46.4, 56.8] | 89.5 |

## v4: per_trial_test4_birdsong_llama31_8b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| L1_identical / word_with_mean | 50.0 | 52.42 [51.3, 53.7] | 50.00 [50.0, 50.0] | 91.52 [88.3, 94.2] | 2.4 |
| L1_identical / destroyed | 50.0 | 50.08 [49.8, 50.5] | 50.00 [50.0, 50.0] | 51.21 [46.2, 56.4] | 0.2 |
| same_bird_diff_rec / word_with_mean | 50.0 | 50.91 [50.2, 51.7] | 50.00 [50.0, 50.0] | 76.36 [72.1, 80.8] | 1.7 |
| same_bird_diff_rec / destroyed | 50.0 | 50.08 [49.8, 50.5] | 50.00 [50.0, 50.0] | 48.18 [43.3, 53.0] | 0.2 |
| same_bird_same_rec / word_with_mean | 50.0 | 50.68 [50.2, 51.2] | 50.00 [50.0, 50.0] | 78.33 [72.9, 83.3] | 0.5 |
| same_bird_same_rec / destroyed | 50.0 | 50.30 [50.0, 50.7] | 50.00 [50.0, 50.0] | 55.61 [51.1, 60.2] | 0.2 |

## v4: per_trial_test4_birdsong_mistral_7b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| L1_identical / word_with_mean | 50.0 | 52.58 [51.4, 53.8] | 66.06 [63.2, 68.9] | 88.94 [85.5, 92.1] | 97.1 |
| L1_identical / destroyed | 50.0 | 50.00 [49.4, 50.6] | 50.00 [47.1, 52.7] | 50.61 [45.6, 55.6] | 99.1 |
| same_bird_diff_rec / word_with_mean | 50.0 | 51.59 [50.6, 52.9] | 61.97 [59.4, 64.7] | 80.91 [77.0, 84.7] | 98.0 |
| same_bird_diff_rec / destroyed | 50.0 | 49.92 [49.4, 50.5] | 48.48 [45.5, 51.5] | 50.15 [45.8, 54.5] | 99.4 |
| same_bird_same_rec / word_with_mean | 50.0 | 50.61 [50.2, 51.2] | 60.45 [57.3, 63.8] | 75.45 [70.3, 80.3] | 99.4 |
| same_bird_same_rec / destroyed | 50.0 | 49.55 [48.9, 50.0] | 50.76 [48.3, 53.2] | 52.27 [46.5, 58.2] | 99.2 |

## v4: per_trial_test4_birdsong_qwen25_7b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| L1_identical / word_with_mean | 50.0 | 59.02 [56.7, 61.6] | 59.70 [57.5, 61.9] | 69.55 [65.9, 73.3] | 83.8 |
| L1_identical / destroyed | 50.0 | 50.23 [48.0, 52.5] | 48.33 [46.7, 49.9] | 53.03 [48.0, 57.9] | 84.2 |
| same_bird_diff_rec / word_with_mean | 50.0 | 59.47 [56.6, 62.1] | 54.02 [52.0, 56.0] | 61.67 [56.1, 67.1] | 85.3 |
| same_bird_diff_rec / destroyed | 50.0 | 50.00 [47.3, 52.7] | 50.23 [48.8, 51.7] | 50.45 [44.4, 56.8] | 81.4 |
| same_bird_same_rec / word_with_mean | 50.0 | 57.42 [54.5, 60.4] | 53.48 [51.7, 55.3] | 62.88 [58.2, 67.4] | 85.6 |
| same_bird_same_rec / destroyed | 50.0 | 50.83 [48.8, 53.1] | 50.91 [49.5, 52.3] | 52.88 [48.2, 57.7] | 86.2 |

## v4: per_trial_test5_scrambled_gemma2_9b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
|  | 50.0 | 63.62 [62.2, 65.0] | 69.40 [67.5, 71.3] | 77.30 [74.7, 79.9] | 81.0 |

## v4: per_trial_test5_scrambled_llama31_8b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
|  | 50.0 | 50.85 [50.4, 51.3] | 50.00 [50.0, 50.0] | 68.70 [65.9, 71.5] | 1.2 |

## v4: per_trial_test5_scrambled_mistral_7b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
|  | 50.0 | 50.80 [50.4, 51.2] | 60.40 [58.6, 62.2] | 68.50 [65.7, 71.3] | 99.2 |

## v4: per_trial_test5_scrambled_qwen25_7b.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
|  | 50.0 | 62.18 [60.1, 64.3] | 53.90 [52.9, 54.9] | 64.90 [62.3, 67.5] | 56.2 |

## v4: per_trial_test6_heldout_ablate_abx_gemma.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| intact / L3_same_class | 50.0 | 62.25 [59.1, 65.4] | 66.15 [62.2, 70.0] | 70.10 [64.8, 75.1] | 78.5 |
| intact / L1_identical | 50.0 | 95.90 [94.4, 97.3] | 96.10 [94.6, 97.4] | 97.40 [96.1, 98.6] | 54.1 |
| top20_discovery / L3_same_class | 50.0 | 55.80 [53.1, 58.5] | 56.85 [54.3, 59.5] | 63.30 [58.2, 68.1] | 81.8 |
| top20_discovery / L1_identical | 50.0 | 79.55 [77.8, 81.3] | 91.90 [90.1, 93.6] | 98.50 [97.5, 99.4] | 69.5 |
| rand20_draw0 / L3_same_class | 50.0 | 62.60 [59.2, 66.1] | 66.20 [61.8, 70.4] | 69.20 [64.0, 74.2] | 75.9 |
| rand20_draw0 / L1_identical | 50.0 | 95.60 [94.1, 97.0] | 95.80 [94.3, 97.2] | 97.30 [96.0, 98.6] | 54.4 |
| rand20_draw1 / L3_same_class | 50.0 | 60.45 [57.5, 63.4] | 67.30 [63.3, 71.1] | 70.40 [65.6, 75.0] | 83.8 |
| rand20_draw1 / L1_identical | 50.0 | 93.55 [91.8, 95.3] | 94.65 [92.8, 96.4] | 96.00 [93.9, 97.8] | 56.4 |
| rand20_draw2 / L3_same_class | 50.0 | 62.05 [59.0, 65.1] | 67.20 [63.3, 71.0] | 68.80 [64.0, 73.4] | 79.1 |
| rand20_draw2 / L1_identical | 50.0 | 95.20 [93.5, 96.8] | 96.05 [94.5, 97.5] | 96.70 [95.4, 98.0] | 54.8 |
| rand20_draw3 / L3_same_class | 50.0 | 61.60 [59.1, 64.1] | 62.70 [59.5, 65.8] | 68.50 [63.3, 73.6] | 84.2 |
| rand20_draw3 / L1_identical | 50.0 | 94.40 [92.6, 96.2] | 94.55 [92.7, 96.3] | 97.00 [95.6, 98.3] | 55.6 |
| rand20_draw4 / L3_same_class | 50.0 | 61.90 [59.0, 64.8] | 65.50 [62.0, 68.9] | 69.20 [63.9, 74.2] | 78.5 |
| rand20_draw4 / L1_identical | 50.0 | 96.10 [94.5, 97.6] | 96.20 [94.6, 97.6] | 97.00 [95.5, 98.4] | 53.9 |
| rand20_draw5 / L3_same_class | 50.0 | 66.40 [62.6, 70.1] | 66.40 [62.9, 69.8] | 70.20 [65.2, 75.0] | 66.8 |
| rand20_draw5 / L1_identical | 50.0 | 96.00 [94.5, 97.4] | 96.30 [94.8, 97.7] | 96.50 [95.0, 97.9] | 53.8 |
| rand20_draw6 / L3_same_class | 50.0 | 64.30 [60.8, 67.7] | 67.80 [63.6, 71.8] | 69.70 [64.1, 75.1] | 76.1 |
| rand20_draw6 / L1_identical | 50.0 | 95.70 [94.2, 97.1] | 95.70 [94.1, 97.2] | 96.10 [94.4, 97.7] | 54.3 |
| rand20_draw7 / L3_same_class | 50.0 | 63.15 [59.8, 66.5] | 67.45 [63.3, 71.5] | 69.50 [64.5, 74.5] | 75.2 |
| rand20_draw7 / L1_identical | 50.0 | 95.80 [94.2, 97.3] | 95.90 [94.4, 97.4] | 96.70 [95.2, 98.0] | 54.2 |
| rand20_draw8 / L3_same_class | 50.0 | 64.45 [60.8, 67.9] | 68.05 [63.6, 72.4] | 71.10 [66.4, 75.7] | 72.4 |
| rand20_draw8 / L1_identical | 50.0 | 96.00 [94.5, 97.4] | 96.50 [95.1, 97.8] | 97.20 [95.9, 98.5] | 54.0 |
| rand20_draw9 / L3_same_class | 50.0 | 61.75 [58.7, 64.8] | 65.90 [61.9, 69.9] | 69.40 [64.1, 74.5] | 81.2 |
| rand20_draw9 / L1_identical | 50.0 | 95.50 [94.0, 97.0] | 96.10 [94.7, 97.5] | 96.70 [95.4, 97.9] | 54.5 |

## v4: per_trial_test6_heldout_patch_gemma.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| intact | 50.0 | 65.00 [59.5, 70.5] |  |  |  |
| top20_discovery | 50.0 | 40.00 [35.0, 45.0] |  |  |  |
| rand20_draw0 | 50.0 | 64.00 [58.5, 69.5] |  |  |  |
| rand20_draw1 | 50.0 | 62.50 [57.0, 68.0] |  |  |  |
| rand20_draw2 | 50.0 | 63.25 [58.5, 68.2] |  |  |  |
| rand20_draw3 | 50.0 | 64.25 [59.0, 69.5] |  |  |  |
| rand20_draw4 | 50.0 | 66.00 [60.5, 71.5] |  |  |  |
| rand20_draw5 | 50.0 | 64.00 [59.0, 69.0] |  |  |  |
| rand20_draw6 | 50.0 | 66.00 [60.5, 71.5] |  |  |  |
| rand20_draw7 | 50.0 | 63.75 [58.0, 69.2] |  |  |  |
| rand20_draw8 | 50.0 | 66.00 [60.5, 71.5] |  |  |  |
| rand20_draw9 | 50.0 | 64.75 [59.2, 70.5] |  |  |  |

## v4: per_trial_test6_text_mcq_gemma.csv

| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |
|---|---|---|---|---|---|
| intact | 25.0 | 94.00 [86.0, 100.0] |  |  |  |
| top20_discovery | 25.0 | 96.00 [90.0, 100.0] |  |  |  |
| rand20_draw0 | 25.0 | 96.00 [90.0, 100.0] |  |  |  |
| rand20_draw1 | 25.0 | 90.00 [82.0, 98.0] |  |  |  |
| rand20_draw2 | 25.0 | 96.00 [90.0, 100.0] |  |  |  |
| rand20_draw3 | 25.0 | 96.00 [90.0, 100.0] |  |  |  |
| rand20_draw4 | 25.0 | 94.00 [86.0, 100.0] |  |  |  |
| rand20_draw5 | 25.0 | 96.00 [90.0, 100.0] |  |  |  |
| rand20_draw6 | 25.0 | 94.00 [86.0, 100.0] |  |  |  |
| rand20_draw7 | 25.0 | 94.00 [86.0, 100.0] |  |  |  |
| rand20_draw8 | 25.0 | 94.00 [86.0, 100.0] |  |  |  |
| rand20_draw9 | 25.0 | 94.00 [86.0, 100.0] |  |  |  |
