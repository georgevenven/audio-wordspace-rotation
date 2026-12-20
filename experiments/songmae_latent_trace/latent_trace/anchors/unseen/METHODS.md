# How to read and reproduce the ablation

[Results](README.md) · [Original plan](protocol.md) · [Timing follow-up](timing/plan.md) · [Neighbor follow-up](neighbors/plan.md)

## What was held out

The [selection manifest](selection.json) identifies the recordings and codebook fits. The first two recordings came from the two canaries outside the demonstration bird. Each batch of six contained two clips per species. One bird, llb3, appears twice among the four canary recordings. Each first-five-second window came from a recording at least five seconds long with a coarse annotation event intersecting it. This is song annotation on curated recordings. It does not evaluate the ability to reject empty field recordings.

Eligible recordings were ranked by a deterministic hash before scoring. We excluded the original demonstrations, earlier cached multi-window and segmentation studies, the known codebook fits and the earlier Bengalese vocabulary bird. The encoder's pretraining exposure is unknown. “Unseen” here means outside the previous annotation experiments and the codebook fits. For the [independent timing sample](timing/sample.json), we excluded the 12 model clips as well, then cycled over birds in hash-ranked order. The timing sample includes recordings of some of the same individuals. One canary annotation in that sample had zero duration. It was removed and all 300 clips were retained.

## What changed across the 60 trials

The local checkout of songmae-song-lab was at `c71d445`. We used the frozen `georgeven/songmae-base-32x1` checkpoint at revision `d47970abb03ad01c575bd98ed21932283d00eaa0`. We concatenated frequency patches at layer six to form a 1,536-dimensional vector per 5 ms frame. The codebook for each species used 20 disjoint windows, whitened PCA to 64 components and k-means clustering with 16 centroids with seed 0. A mode filter with radius five frames preceded run-length encoding. Spans shorter than six frames were dropped, with gaps closed at midpoints.

For each clip, frame features were centered in time and L2-normalized. Each matrix entry was the average cosine across all pairs of frames from the two spans. The full text used a lower triangle, including the within-span diagonal, rounded to hundredths. The eight columns came from pivoted Cholesky selection using the rounded matrix. The [shuffled control](manifest.json) has a saved permutation with no fixed points. It preserves the matrix as a whole while moving its associations away from their original spans. Its potential to introduce misleading information is why the no-matrix control matters too.

Each trial ran in a fresh model context with GPT-6.3 Astra, low reasoning, default service tier. The task wrapper allowed one command to read the assigned text, then asked for the prediction only. The 48 original answers returned start, end and letter. The 12 exploratory answers returned event ID and letter. Each run was checked against its command transcript, model settings and final answer. There were no model retries or altered predictions. Seven of 48 span runs used endpoints inside a printed span. Estimated token counts use `o200k_base` on the trial text, totaling 156,728 tokens across both experiments. These are estimates of data and instruction length, excluding tool and system messages, reasoning and output. They do not measure billed usage.

The [trial table](trials.csv) links to the exact inputs and outputs. Check [raw scores](metrics.csv), [fixed-frame scores](fixed_frames.csv), [timing transfer](timing/metrics.csv), [neighbor scores](neighbors/metrics.csv), [local checks](timing/local.csv) and [graph sensitivity](neighbors/sensitivity.csv).

## Scoring

- **Joint F1** uses temporal IoU strictly above 0.5. With nonoverlapping human and predicted intervals this gives unique pairs. Maximum-weight one-to-one matching aligns arbitrary predicted labels to human IDs within each recording using those pairs. Correct pairs count toward F1. The aligned colors in the viewer instead maximize total time overlap, so a color match alone does not count as a correct event.
- **Timing F1** uses the maximum number of one-to-one matches with both endpoints within 20 ms or 50 ms. The grid diagnostic uses dynamic programming to find the maximum feasible count M when all predicted endpoints must use the printed edges. With N references, the best possible F1 in that restricted setting is 2M / (N + M). The model could invent times and sometimes did.
- **Type agreement** uses adjusted Rand index and normalized mutual information at the centers of 5 ms frames. The ordinary score conditions on both sources marking song. Common-frame ARI fixes the mask to human song covered by every one of the four original prompts. A second check uses all human vocal frames with missed frames given one extra symbol. On this latter check, codes, full, anchors and shuffled respectively scored 0.573, 0.656, 0.649 and 0.567.
- **Robustness** is descriptive. The [summary](summary.json) reports per-clip means, pooled event scores, paired wins and leave-one-bird-out ranges. It also enumerates all 2,048 within-bird sign flips of paired differences, with both llb3 clips flipped together. The two-sided fractions for joint F1 are 0.020 for full versus codes, 0.421 for full versus shuffled and 0.281 for neighbors versus Ward. These checks assume exchangeability, have no adjustment for multiple comparisons and cannot measure variation across repeated model runs.

## Timing and graph checks

The [energy rule](timing/note_events.py) drops mel bins 0–14, sums power in linear units across the other bins and converts back to dB. A frame is active above the midpoint of the 5th and 95th percentiles in the clip. We retain runs of at least two frames. No human event times enter the detector. On the first six clips we looked at several smoothing choices before freezing the unsmoothed rule. The six reserved recordings and 300 independent windows were checked afterward.

For timing transfer, a proposed interval inherits the original Astra prediction covering its midpoint. A proposal whose midpoint falls in a predicted gap is dropped. For the neighbor experiment and Ward comparison, every interval is retained. The four-neighbor vectors are computed by averaging the original layer-six features per event, centering across events within the clip and L2-normalizing. The printed cosines are integer percentages. All note IDs are in chronological order, which can reveal repeated runs.

Ward clustering uses centered event vectors and the cluster count maximizing cosine silhouette over 2 through 12 where feasible. For connected components, either directed edge can form an undirected link. The initial fixed cutoff was 0.50. The exploratory calibrated cutoff maximized mean joint F1 over 0 to 1 in increments of 0.05 on the separate 300 clips. Greedy modularity and Louvain with seed 0 use the undirected positive edges and scored 0.657 and 0.646 joint F1. None of these baselines were given the human type count.

## Reproduction

The interactive viewer works offline. The following check runs from this folder using just Python, NumPy and NetworkX. It needs neither model access nor the original audio corpus.

```bash
python -I -B verify.py
sha256sum --check results.sha256
```

Rebuilding from the recordings requires the original workspace with the sibling experiment helpers, local spectrograms, annotations, cached tokenizer and SongMAE weights. The scripts reuse saved Astra answers. They do not launch inference through a language model.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
py=/home/george-vengrovski/Documents/projects/songmae-song-lab/.venv/bin/python
"$py" -I -B prepare.py select
"$py" -I -B prepare.py extract
"$py" -I -B prompts.py
"$py" -I -B score.py
"$py" -I -B timing/sample.py
"$py" -I -B timing/local.py
"$py" -I -B timing/compare.py
"$py" -I -B neighbors/make.py
"$py" -I -B neighbors/analyze.py
"$py" -I -B neighbors/baselines.py --calibrate
"$py" -I -B summarize.py
"$py" -I -B trials.py
"$py" -I -B build_view.py
"$py" -I -B figure.py
"$py" -I -B verify.py
sha256sum --check results.sha256
```

The extraction and scoring rerun was performed on the same machine in a separate folder. The 13 outputs listed in the results manifest were byte-identical. The local environment used Python 3.11.14, NumPy 2.3.4, scikit-learn 1.7.2, SciPy 1.16.3, NetworkX 3.5, PyTorch 2.6.0+cu124, Transformers 4.57.6 and Matplotlib 3.10.6.
