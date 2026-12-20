# Replay notes

For an offline check, extract the archive and run `python3 -I -B review.py` in the extracted folder. It uses only the standard library. Use [comparison.html](comparison.html) directly in a browser. All metrics and JavaScript are embedded.

## Files in the archive

- The eight files under `inputs/` contain what the model saw. Files under `responses/` contain its first answers. [Batch mapping](batches.json) links the anonymous tags to conditions. The prompt token estimate from o200k_base totals 106,715 across the eight input files. It excludes tool overhead, prompts supplied by the host, reasoning and response tokens. It is not a billing estimate.
- [Manifest](manifest.json) fixes the question order. [Facts](facts.json) contains the 480 excerpts followed by the 128 reference recordings. Each digest hashes the selected float32 signal. The file path stem is the original audio file hash. The reference labels played no role in centering or scoring.
- For each of `song`, `perch` and `mel`, the numeric state archive contains the centering mean, unit directions, held-out synthetic differences, the original representations, raw projections and edit sensitivities for the 608 recordings, and the two 480 × 8 matrices of input deciles. Matrix A holds directions and B holds edit sensitivities. [Prompt builder](batches.py) defines their order. They are ordinary unpickled NumPy arrays.
- [Blind decisions](blind.csv) contain each rating and its binary answer. In [scored rows](scored.csv) the last four columns give the benchmark label, focal species, higher taxon and source. Label 1 means Yes. The `_d` suffix means directions and `_c` means edits. The `pitch` column is blank where the baseline does not apply.
- [Summary](summary.json) includes pooled and per-task AUROC. Use `mean_auc` for the reported average of four task AUROCs. The pooled `auc` also compares examples across different tasks. Only the first is used for reported model comparisons.
- [Exploratory results](diagnostics.json), [band rule](band_rule.json), [embedding checks](embedding_checks.json), [pitch shift](pitch_shift.csv) and [synthetic scores](synthetic_scores.json) were computed from the locked features and saved replies after scoring. Each synthetic scores array has 8 axes × 16 pairs × 2 members. The pitch-shift table uses one-based row numbers matching the manifest.

## Original local workflow

The offline checker replays the predictions against the archived label join. To redo the selection and join from scratch, the original workspace uses the following external resources outside the archive.

1. The [dataset snapshot](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1) and earlier local selection manifests, exclusions and cached waveforms. [choose.py](choose.py) reads metadata from the sibling beans_crow cache, source dates under beans_gap/four and the path map under beans_groups. [Source integrity hashes](dependencies.sha256) include those files and the official scoring implementation.
2. [Frozen SongMAE](https://huggingface.co/georgeven/songmae-base-32x1/tree/d47970abb03ad01c575bd98ed21932283d00eaa0) at revision d47970abb03ad01c575bd98ed21932283d00eaa0, local songmae-song-lab commit c71d4454e2e5e8c28210a30baf8d365b0631d3ee, Perch v2 ONNX with the hash checked in [perch.py](perch.py), and the existing sibling encoder helpers. Only Perch's embedding output is requested.
3. Python 3.11.14 with NumPy 2.3.4, SciPy 1.16.3, PyArrow 22.0.0, SoundFile 0.13.1, librosa 0.11.0, soxr 1.0.0, torch 2.6.0+cu124, ONNX Runtime 1.21.0, tiktoken 0.14.0 and the local [BEANS-Next evaluator](https://github.com/earthspecies/beans-next) 0.1.0. The prompt builder reads the local tiktoken cache in latent_trace/vendor.

The original feature order was selection, generation of paired synthetic audio, preparation of edited clips, extraction of SongMAE and log-mel features, extraction of Perch embeddings, projection and prompt generation. The corresponding entry points are `choose.py`, `pairs.py`, `prepare.py`, `song.py`, `perch.py`, `project.py` and `batches.py`. Generate new features in a separate scratch copy with empty audio, outputs, state and inputs folders. The feature writers reuse earlier outputs in a nonempty folder. The hashes in this bundle apply to the original files.

The data join and rescore can be run locally using `bash rescore.sh`. The script rewrites only derived files and checks them against the saved checksums. It verifies the exact prompt text, scores with the official evaluator, and replays the statistical diagnostics. It will stop if it cannot reproduce a saved result. The archive does not include the sibling resources required by this script.

In the original workspace, `check_embeddings.py` also checks the full saved intermediate encoder outputs and runs the pitch-shift diagnostic. It independently compares squared Euclidean distance divided by two with cosine distance for unit vectors and reconstructs every decile. The maximum absolute discrepancy was below 10⁻¹⁴. The standalone checker uses the packaged scores and does not re-encode the original recordings.
