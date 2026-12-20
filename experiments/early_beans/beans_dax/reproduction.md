# Reproduce the Dax and Mip study

The portable archive starts with the exact text inputs, unedited model replies, per-scene metadata and compact acoustic evidence. Unpack it and enter the `beans_dax` directory. None of these commands requires a language-model request or an external service.

```bash
python3 -I -B verify.py
PYTHON_BIN=python3 bash rescore.sh
python3 -I -B geometry.py
```

1. The [independent audit](verify.py) uses only Python 3.10+ standard library modules. It verifies the file manifests, first two labels, after-pause sets, durations, trial balance, all four presentation formats, model response text, points for each metric, both string baselines, swap counts and the exact null distributions. It accepts the source metadata and saved encoder outputs as data inputs.
2. [Numerical replay](rescore.sh) also needs NumPy. It recreates predictions, summaries, untrained comparisons, bootstrap intervals, diagnostics and the [results browser](comparison.html). This overwrites generated files, so use a copy if using another package version. The included [workstation replay](replay.log) also checked the pinned metadata via `--official`. That flag requires PyArrow, the local metadata file and neighboring experiment files.
3. The optional [geometry check](geometry.py) needs NumPy and SciPy. [Frame distances](frame_distances.npz) contain cosine dissimilarity for every pair of centered 50 ms features within a case, in SciPy condensed order. Keys have the form `song01` or `mel01`. Frame order follows the two references and four events. Use eight frames per excerpt and twelve for the stretched one, if present. The check independently recreates all 768 symbol assignments and all 1,536 continuous similarity values. The saved distances derive from single-precision copies of the features. The largest difference from the original continuous scores was below 0.0000001. [Check log](geometry.log)

Original numerical environment used Python 3.11.14, NumPy 2.3.4 and SciPy 1.16.3. Audio generation used PyTorch 2.6.0+cu124, PyArrow 22.0.0, librosa 0.11.0, SoundFile 0.13.1 and SoX 14.4.2. The score archive excludes the original recordings, raw feature arrays, local dependencies and the two listening editions.

## Study records

- [Initial protocol](design.md) and [change before inference](before_inference.md). The first provisional design had 12 letters. The [selection script](select_alphabet.py) used the overlap of exclusive reference symbols with either opening event and never computed a correct-match score. We retained all four cuts and the original provisional size estimates. No provisional prompt was sent.
- [Case manifest](cases.json), [waveform provenance and timing](audio.json), [stimulus builder](make_cases.py), [audio and neural extraction](audio_codes.py), [final symbols](codes.json) and [numeric comparisons](continuous.json). Original call assignments come from the metadata field for each option and correct call type. Different source files can still share an individual or recording context.
- [Prompt builder](prompts.py) and [input manifest](locked.sha256). The four mixed batches are [j47](inputs/j47.txt), [r12](inputs/r12.txt), [h68](inputs/h68.txt) and [p31](inputs/p31.txt). The corresponding replies are [j47](responses/j47.txt), [r12](responses/r12.txt), [h68](responses/h68.txt) and [p31](responses/p31.txt). Each request used an independent GPT-6.3 Astra Low context with default service tier. The only tool action in each was reading its own file. The [audit](audit.json) records completed model settings and checks against the prompt and returned text. [Token counts](sizes.json) use o200k_base and exclude tool and conversation overhead.
- [Reply hashes](replies.sha256) and [decoded results](decoded.csv) preceded scoring. The [decoder](decode.py) ignores whitespace and invisible characters, and keeps invalid positions as question marks. The duration field in h68 scene 02 was B, which was outside the permitted D/M/N set. It counts as a miss. No model reply was retried. The [scored table](scored.csv) maps the second assignment back to the original names before scoring. The listening view instead swaps the key and predictions together so the visible names match.
- [Scoring code](evaluate.py), [item-level numerical data](joined.json) and [full summary](summary.json). Ordered SongMAE is the mean of two presentations of each scene. The two controls have a single presentation per scene. The exact test preserves two left-first and two right-first assignments among the four cases in each block with a given physical naming order. The 64 new-recording cases give 16 strata, each with six allocations. There are 313,916,148 allocations scoring at least 91 out of 2,821,109,907,456 total. The one-sided test conditions on the observed predictions. Intervals use 20,000 resamples of intact scenes within taxon and panel. The bootstrap interval degenerates at 100% when all replay cases succeed. This does not imply perfection on future scenes.
- [Further diagnostics](diagnose.py) follow the [post-response plan](followup.md). [Complementary pairing check](binding.py) was added after inspecting scene 09. This analysis examines whether the visible second event could help by elimination. The observed replies alone do not establish the internal strategy. The analysis and its choice of example are exploratory.

## Rebuilding the original audio evidence locally

The foreground cache comes from the [BEANS-Next test snapshot](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1). The encoder was frozen [SongMAE base 32×1](https://huggingface.co/georgeven/songmae-base-32x1/tree/d47970abb03ad01c575bd98ed21932283d00eaa0), with layer index 5. We read the local crows from the sibling beans_crow directory, otters from beans_tier4, backgrounds from beans_energy, the model loader and mel frontend from beans_probes, and tokenizer files from latent_trace. The original virtual environment supplies songmae_lab. The extra rebuild steps below require these local inputs, model weights and audio tools. Use a separate copy beside those directories because scripts regenerate evidence in place.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 USE_TF=0 USE_FLAX=0
python -I -B make_cases.py
python -I -B audio_codes.py
python -I -B select_alphabet.py
python -I -B prompts.py
python -I -B geometry.py --from-features
bash rescore.sh --official
python -I -B presentation.py --audio
python -I -B verify.py --audio
node test_player.cjs
```

The initial 12-symbol strings remain in codes12.json. The first extraction temporarily writes twelve-letter codes to codes.json. The subsequent selection script checks them and regenerates the four-letter codes for inference. Hashes detect content changes in this local record. They cannot independently certify a timestamp or rule out prior model exposure.

Listening files are self-contained. The full edition covers every scene. The inline edition uses the first 16 in the original randomized prompt order. Each reference and scene is a 16 kHz mono FLAC, checked within one signed 16-bit quantization step of the encoder input. The local [browser test](test_player.cjs) uses muted Chromium with a temporary profile. [Playback log](playback.log) covers controls, slower audio, symbol highlights, name swaps and stopping playback on navigation. Source filenames, links where available, and the dataset licenses are recorded per scene. The local study does not grant separate rights to distribute those recordings.
