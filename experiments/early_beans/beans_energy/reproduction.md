# Replaying the analysis

The results directory is self-contained from the stored evidence onward. It includes the numeric stimuli and letter sequences, the exact model input text, all ten first replies, the anonymized predictions, the recording keys and scores. No model calls, audio downloads or credentials are needed for either command below. Use the directory named `beans_energy` inside the archive.

```bash
python3 -I -B verify.py
PYTHON_BIN=python3 bash rescore.sh
```

The [independent check](verify.py) uses Python 3.10 or newer and the standard library. It checks the files against their hashes, both assignments for each band code, all stimulus rows, the 24-way label permutations, the nine possible complete renumberings, case-level correlations, scores and validity flags. It accepts the archived metadata, execution logs, waveforms' identifiers and encoder outputs as inputs. Hash files track local consistency. They cannot certify when the analysis plan was written.

[Full numerical replay](rescore.sh) also requires NumPy. The original stack used Python 3.11.14 and NumPy 2.3.4. The script rewrites generated outputs and verifies them again. Use a copy when testing a different stack as tiny numerical changes can fail the byte-level checks. On the original workstation, `bash rescore.sh --official` also checks the selection and answer mapping against the cached release via PyArrow. The [recorded replay](replay.log) covers both original and supplementary results.

## What was fixed and when

- [Selection](selection.sha256) records the files, audio preprocessing and groups. [Locked inputs](locked.sha256) cover the original eight calls, analysis plan, stimulus construction and response decoder. [Assignments](assignments.json) specify the representation used for each row in each call. [First reply hashes](replies.sha256) and [execution audit](audit.json) document the received text, requested settings and CLI read. Token estimates use o200k_base.
- [Decoded predictions](blind.sha256) were hashed before the [answer join](joined.sha256). [Language assignments](language.csv) list four letters in recording order. [Animal decisions](bands.csv) use A for amphibian, I for insect, M for mammal and ? for a rejected slot.
- After seeing the first scores we specified [two follow-up checks](relabel_plan.sha256). Their [replies](extra_replies.sha256) and [audit](extra_audit.json) stay separate. [Follow-up decisions](followup.csv) include the raw numbered assignment, the assignment restored to original order and the six ratings from text alone. The [neighborhood diagnostic](neighborhood_plan.sha256) was exploratory and used no extra model requests.
- During replay, iterating over an unordered set of species caused approximately 10⁻¹⁶ rounding differences in a secondary macro average. We now iterate over sorted species. [First summary](first_summary.json) and [deterministic summary](summary.json) differ only at that precision in three macro averages. The counts, paired intervals, hypotheses and conclusions are identical.

## Analysis files

- [Panel builder](panel.py) uses the test metadata of the [pinned BEANS-Next dataset](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1). The metadata parquet file has SHA-256 `1ae8b0a890b71a0dcc8cb4b96806315aeaa50f5a9c04082ecdf21cfc53c1776f`. We retained the previous 288 unique description recordings and grouped by source and hash. [Description text](descriptions.json) contains the four actual targets per case, without the original distractors. The animal test combines the previous 270 with a source-balanced extension of 180 additional files. Predictions played no part in the selection.
- [Feature extraction](audio_features.py) takes a high-activity excerpt of up to five seconds in the first ten seconds of mono audio resampled to 16 kHz. For longer recordings it maximizes the sum of log relative power over 50 ms bins. The direct features and six cosine similarities per group are in [relations.json](relations.json). Before primary inference, [symbol extraction](symbols.py) replaced the initial reference centering with per-clip centering for letters only. See [symbol counts before and after](diagnostic.json). The actual sequence prompts use [symbols.json](symbols.json). The shuffled control preserves each row's histogram exactly.
- For SongMAE, the sixth layer comes from [the pinned 32×1 checkpoint](https://huggingface.co/georgeven/songmae-base-32x1/tree/d47970abb03ad01c575bd98ed21932283d00eaa0). The four summary blocks are weighted by 0.50, 0.24, 0.13 and 0.13. Matched log-mel inputs have the same activity weights and temporal scales. Perch uses only the embedding output of the local ONNX model with SHA-256 `bf0c8467a924cb074663970ca4a0ab1e143602121930209657d0dff5d5cefa1f`. [Band measurements](bands.json) include the raw changes, four deciles and reference values for both representations. We re-encoded 12 earlier examples to check agreement.
- [Prompts](prompts.py), [decoder](decode.py) and [join](join.py) separate inference from scoring. [Primary analysis](analyze.py) uses 20,000 paired bootstrap draws, resampling entire groups within source for language, and entire species within class for classification. The latter keeps classes equally weighted and retains all files belonging to the same sampled species. Intervals hold the model replies and comparison bank fixed. [Sensitivity analysis](sensitivity.py) repeats band scoring when only the single unusable character in block 21 of [t91](responses/t91.txt) is rejected.
- [Follow-up assignment solver](align_extra.py) tries all 24 ways of matching the descriptions to the similarity matrix. It splits ties equally. [Behavioral checks](diagnose.py) measure consistency, correspondence to the original key and the independent text-only similarity ratings. Agreement under renumbering conditions on the observed answer strings and enumerates all nine derangements per group. The exact null distributions are combined across independent groups. Those agreement checks were developed after the primary experiment.
- [Neighborhood extraction](neighbor_audio.py) recomputes the pairwise similarities on all 288 clips and verifies the original 864 within-group values. The two matrices are in [neighborhood.npz](neighborhood.npz). The [diagnostic results](diagnostic_results.json) include 20,000 within-source permutations. Text similarity here only measures overlap in three-character sequences.

## Listening to the examples

The two listening pages and the smaller examples page are provided separately from the score archive. Each is a self-contained local HTML file. The full pages contain 144 excerpts each. The [source catalog](sources.json) identifies every excerpt, source link, license, start offset and waveform hash. Local copies are peak-normalized, 16 kHz mono, encoded as 16-bit FLAC. The encoder saw the floating-point audio before conversion. All 288 decoded copies matched the source sample counts and were within one 16-bit quantization step. The language model never received any waveform. Respect each source recording's license and contributor attribution.

The [audio-copy generator](clips.py) and [chart builder](chart.py) create those pages on the original workspace with `python -I -B clips.py` followed by `python -I -B chart.py --listen`. Then run `python -I -B verify.py --listen`. The optional [playback test](test_player.cjs) uses a muted Chromium instance with a temporary profile. [Playback results](test_player.log) cover the two sources and the selected cases. Re-encoding or rebuilding listening assets requires the previous sibling experiment folders, local audio, model loaders and weights. The ordinary scoring replay omits these dependencies.

## Exploratory recurrence tests

The [recurrence report](recurrence.md) distinguishes analysis of the saved model replies from the subsequent fixed-rule tests. The replay runs [word associations](read_patterns.py), [controlled orders](motif_score.py), [same-recording repeats](local_repeat_score.py) and [transfer to natural captions](natural_score.py). It reuses [original trial displays](motif_displays.json), [within-recording displays](local_repeat_displays.json) and [unmodified recording displays](natural_displays.json). The standard-library verifier reconstructs point estimates from the prompt text and these compact displays. Bootstrap intervals require the numerical replay. The four analysis plans are hashed separately.

To rebuild from waveforms on the original workstation, use the same environment as the earlier audio step. Run these after the first audio and symbol extractions and before the final chart build.

```bash
python -I -B motif_audio.py
python -I -B local_repeat_audio.py
python -I -B natural_audio.py
python -I -B motif_clips.py
bash rescore.sh
python -I -B chart.py --listen
python -I -B verify.py --listen
```

The two source-specific pages each include one constructed example in three versions. The smaller page uses the first iNaturalist example. These derive from two of the original recordings per example. The Blocks tab links their sources. The separate example audio is excluded from the portable scoring archive.
