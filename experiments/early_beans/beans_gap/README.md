# Closing the gap on BEANS-Next animal presence

**Frozen Perch 2.0 with a fixed decision rule averaged 92.07% on the four full taxon-presence tasks.** The published NatureLM-audio T2 mean is 92.30%. This is close numerically. We have no paired T2 predictions to establish parity or superiority. This experiment covers four of the ten Tier 2 tasks. It does not establish a new audio–language alignment method.

The [benchmark paper, §4.2 and Table 4](https://arxiv.org/pdf/2610.10663#page=7) reports T2 after fine-tuning with ROOTS. We made no weight updates, fitted no classifier, and sent no new LLM requests. Perch already has [supervised species recognition](https://arxiv.org/pdf/2508.04665#page=3). The strongest rule uses this information directly and requires no LLM. [Interactive comparison](comparison.html) · [All decisions](four/scored.csv) · [Run on a recording](presence.py)

## Predict each recording independently

1. Take the first ten seconds or less in mono. Use the same 16 kHz audio as in our prior Astra pilot. Resample to 32 kHz and split into five-second windows. Zero-pad the final window, remove its mean, and scale its absolute peak to 0.25.
2. Run the frozen model. Apply softmax to 14,795 logits in each window and sum scores for all labels in the requested animal group. Average the window sums. Mark digital silence absent.
3. Answer Yes if this mass exceeds the animal group's fraction of Perch training recordings in [Table 1](https://arxiv.org/pdf/2508.04665#page=3). For example, 3.57% of training recordings were amphibians. A clip assigning them 20% of its total score is substantial evidence even when a bird label ranks first.

This rule asks whether the audio increases support for the group relative to its nominal training frequency. It approximates a likelihood-ratio test under matched class-conditionals, calibrated scores and equal decision odds. The training counts are a proxy, given sampling, mixup, multi-label audio and taxonomic mapping. The scores are not calibrated wildlife occupancy probabilities. The rule does not read other test clips. Field prevalence, operating costs and multi-species annotations can change the right decision.

| Full task | Questions | Training share | Perch correct | Perch accuracy | T2 published | Difference | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Birds | 2,000 | 88.642% | 1,845 | 92.25% | 91.5% | +0.75 pp | 91.60% | 92.90% |
| Amphibians | 1,856 | 3.568% | 1,767 | 95.20% | 96.4% | −1.20 pp | 97.52% | 92.89% |
| Insects | 636 | 4.107% | 578 | 90.88% | 93.4% | −2.52 pp | 89.94% | 91.82% |
| Mammals | 448 | 0.997% | 403 | 89.96% | 87.9% | +2.06 pp | 93.30% | 86.61% |
| Equal task mean | 4,940 total | | | **92.07%** | **92.30%** | **−0.23 pp** | | |

The training-share rule came from examining the bird and amphibian score distributions. We [fixed it](four/protocol.md) before checking insect and mammal performance. The other two tasks share some recordings with the original two. The 592 additional files were newly scored. On just these extra files, there were 336/365 correct insect decisions and 212/239 correct mammal decisions. The full tasks are balanced. These subsets have different class proportions.

Choosing the group of the top individual label gave 80.51% across tasks. The training-share rule raised that mean by 11.56 points. A descriptive 10,000-replicate bootstrap resampling 1,212 focal species across all tasks gave a 95% interval of 90.81–93.20% for our mean and +9.05 to +14.12 points for the paired gain over the top label. These intervals omit method-selection uncertainty. T2 has only rounded aggregate scores.

Two other decisions used more information about the test distribution. Marking the top half in each task as positive reached 92.10% on birds, 95.58% on amphibians, 91.51% on insects and 89.29% on mammals. This requires a balanced batch. Thresholding at the median of the original 200 unlabeled pilot scores per task gave 91.95% on birds and 95.42% on amphibians. Those pilots were selected for balance and are part of the full splits. [All four tasks](four/summary.json) · [Earlier two-task checks](full/summary.json)

## How much can the LLM contribute with species predictions hidden?

Our prior [Astra pilot](../beans_presence/README.md) used two named synthetic sound matches per recording from frozen SongMAE. Even a hindsight selector picking the correct answer whenever either that run or the direct measurements run got it right would reach only 79% on birds and 81% on amphibians. This bounds choosing between those two binary answers. Richer evidence could still improve both. Frozen [CLAP](https://huggingface.co/laion/clap-htsat-unfused) with five groups of text descriptions got 83.5% and 80.5% on those same clips, recovering 30/42 and 23/38 shared errors. CLAP has prior audio–text training.

We then reused Astra's original 200 imperfect guesses per task to divide reference recordings into predicted Yes and No groups. For every new clip, we took its average cosine similarity to the Yes group minus its average to the No group. The Perch version uses only the 1,536-dimensional embeddings. It never reads species scores. Three rounds of averaging each query's score over its 32 closest other queries let similar recordings share evidence. We removed the reference recordings for that task and deduplicated waveforms before building the graph.

The table below scores only rows whose audio was outside both initial panels. The balanced rules use the median of the complete non-bank query pool for each task, including recordings beyond the reported subset. Every row below uses the same evaluation subset. This is a batch experiment. It cannot be compared directly with T2's full-split results.

| Evidence and decision | Birds, n = 1,434 | Amphibians, n = 1,370 |
|---|---:|---:|
| SongMAE similarities and Astra, independent zero cutoff | 65.34% | 66.72% |
| Perch similarities and Astra, independent zero cutoff | 73.43% | 80.36% |
| Perch similarities and Astra, balanced ranks | 80.13% | 85.84% |
| Perch neighbors and Astra, balanced ranks | **85.84%** | **90.80%** |
| Same neighbor method using a 2 kHz rule for references | 68.62% | 83.87% |
| Same neighbor method using swapped Astra guesses | 45.61% | 54.01% |
| Same neighbor method using CLAP guesses | 88.08% | 90.95% |
| Single spectral partition, oriented by pitch | 84.24% | 89.64% |
| Perch species outputs with training shares | 93.44% | 95.99% |

Scoring the smoothed Astra values against zero gave only 64.71% and 72.63%. The balanced ranks matter. On the original species-disjoint, one-recording-per-species transfer panel, the balanced neighbor method reached only 71.0% and 84.5%. The broader subset can contain species represented in the bank. Perch's embedding itself reflects earlier supervised training.

The [shuffle check](graph/verification.json) preserved the number of Yes guesses per reference source and task. Of 10,000 random assignments, 54 matched or exceeded the real bird result and 3 matched or exceeded the amphibian result. The 95th percentiles under randomization were already 81.1% and 86.1%. One random assignment can be misleading. These are exploratory checks across multiple approaches.

In a further [geometry control](graph/axis.json), we took the first nonconstant eigenvector of the normalized, symmetrized neighbor graph. Only the sign of this ordering depends on the reference evidence. Astra, the simple pitch rule and even the single swapped bank picked the same sign for both tasks. The strength of this control suggests much of the work is in the encoder geometry. The 1.60 and 1.17 point margins of the Astra neighbor method over this simple control also include algorithm differences. They cannot be attributed to Astra alone.

**Next experiment for zero-shot alignment.** Freeze the comparison method. Sample a handful of representative clips from each acoustic group plus its most similar competing group. Supply Astra with their spectrograms, named acoustic attributes and relative similarities. Ask which group contains the target and which evidence distinguishes it. Compare against the identical grouping with a pitch rule, shuffled prompts and blinded class names. Use new species and sources. Keep species outputs hidden and include an entirely self-supervised encoder. A reliable improvement over the same grouping without language evidence would support the alignment hypothesis.

## Exposure and label checks

All 4,940 answers agree with the group of the focal species in the metadata. Background calls do not have independent ground truth here. A mixed-scene detector should be tested on recordings with separately annotated foreground and background sources.

Perch used Xeno-canto and iNaturalist downloads from March 2025. We checked [iNaturalist](https://api.inaturalist.org/v2/docs/) observation creation time and verified the relevant sound ID for 2,590 of 2,593 unique observation/sound pairs. Of those, 2,161 observations were created on or after April 1, 2025 UTC. Some recordings are reused by multiple tasks. This check cannot rule out copies, earlier uploads under other IDs or pretraining elsewhere. Xeno-canto is excluded from this particular check.

| Later iNaturalist subset | Rows | Positive | Per-clip accuracy | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|
| Birds | 1,229 | 453 | 92.11% | 88.74% | 94.07% |
| Amphibians | 1,201 | 766 | 96.17% | 97.78% | 93.33% |
| Insects | 359 | 206 | 90.25% | 90.78% | 89.54% |
| Mammals | 254 | 141 | 88.58% | 93.62% | 82.30% |

## Reproduce locally

Run from this folder using the SongMAE project environment. The existing ONNX Runtime 1.21.0 installation in the tweetybert environment is also on the inference script's import path. The detector takes one or more audio files, producing JSON lines. The rescore script uses local caches and no network or LLM.

```bash
py=/home/george-vengrovski/Documents/projects/songmae-song-lab/.venv/bin/python
"$py" -I -B presence.py example.wav
bash rescore.sh
```

- The [official reproduction guide](https://github.com/earthspecies/beans-next/blob/main/docs/reproduction.md) pins [BEANS-Next](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1). The four tasks allow ten seconds. The local evaluator checked binary top-1 answers against its official scoring function. [Prediction audit](four/audit.json) covers 3,733 distinct recordings, 7,185 windows, file hashes, exact label order, and rank-boundary separation. All 3,856 original two-task results for rank and top-label choices reproduced with an independent implementation. A stand-alone detector check matched all 42 selected decisions across 24 clips, including silence and scores near the cutoffs.
- [Perch ONNX conversion](https://huggingface.co/Calotriton/perch-v2-onnx/tree/bb0f724ee99fa4e0dc3637d8bbdc6a0e26660480) and [Hoplite taxonomy](https://github.com/google-research/perch-hoplite/tree/75fd8a4a3cd4c33c4ccd34ddbf748d8c0027184e/perch_hoplite/taxonomy) are cached in the perch folder. [Taxonomy code](taxonomy.py) maps named species, eBird codes and unambiguous genera, resolves aliases and assigns three coarse sounds. It reads no evaluation answers.
- [Per-clip comparison](four/predict.py), [scoring](four/evaluate_four.py), [date and bootstrap diagnostics](four/diagnostics.json), [embedding experiment](graph/predict_graph.py), [all graph results](graph/summary.json) and [test script](test_presence.py) preserve individual decisions, protocols, controls and verification outputs. The final analysis is exploratory. No T2 checkpoint was run locally.
