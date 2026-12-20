# Does the language pass retain relative evidence for call types?

The fixed yes/no comparison gave very low recall, including zero positive guesses about some call types. This diagnostic follows that observation. It uses the recorded Yes and No logits alone. Keep every original score. No selection of thresholds, text revisions or additional model inference.

For each of the three binary tasks and each of five call labels, measure the area under the ROC curve for the difference between Yes and No logits. Count ties as half. Check the answer by ranks as well as a direct comparison of all positive-negative pairs. Include label prevalence, predicted positive frequency, and median differences on each class. Tabulate the extra fraction of vocabulary probability outside the two specified answers before conditioning.

For the five-label task only, compare three fixed within-recording decisions. The first reproduces the threshold of zero. The second chooses only the largest margin, and the third takes the two largest. Break equal margins by the published order. Multiple signals can co-occur. There is no basis for assuming each recording has exactly one or two. Compare with always choosing all five. Use the original macro F1 formula. These local comparisons describe missing information and calibration issues. They never replace the frozen suite results.
