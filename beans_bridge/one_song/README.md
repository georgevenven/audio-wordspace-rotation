# Annotate five seconds of song

Run these commands from the **beans_bridge** directory in the local research workspace. The runner is offline. It uses the installed SongMAE environment, the original energy detector and the local Muse Glimmer 1.5 30B Q4_K model. It reads no reference syllables. This is an experiment. Check timing against the audio before using any output as an annotation.

## Replay a zebra finch without using the GPU

```bash
bash tools/python.sh one_song/annotate.py --example Z1 --mode replay \
    --out cache/zebra-replay --views bare clock random group
```

The example uses the original unlabelled frame vectors. The program rebuilds every input position from the 24 reference words and those vectors, hashes the **entire input tensor** and reads the recorded response only on an exact match. Any of Z1–Z4, B1–B4 or C1–C4 can be used. The third-based prompt is also available after the trajectory study finishes.

## Try new audio

```bash
bash tools/python.sh one_song/annotate.py --input /absolute/path/song.wav \
    --start-ms 0 --mode live --out cache/first-window \
    --views bare clock random group thirds
```

Use a different output directory on each run. A new recording needs five full seconds at the selected offset. Choose a nonnegative multiple of 5 ms. You can also supply a floating-point decibel spectrogram in a NumPy file with 128 mel bins in either axis. Int8 inputs require time first and the SongMAE affine text file alongside. Use the same audio configuration as the checkpoint. The standard waveform converter computes the dB reference over the entire file before cropping, so it should be given the full source file.

Choose `--mode prepare` to verify all model inputs without a GPU generation. Live mode requires room for one Glimmer process on the GPU and loads the model once. It checks a fixed text response, runs each requested view once with a fresh context and writes each reply immediately. Do not launch live mode while a different experiment occupies the GPU. Replay and prepare use the model's vocabulary and weights on disk without running the transformer.

| View | What Glimmer receives | Where timing comes from |
|---|---|---|
| `bare` | 1,000 uninterrupted continuous positions | The answer |
| `clock` | Same vectors, a frame index every 100 ms | The answer |
| `random` | Same clocks and centered vectors, before the rotation toward words | The answer |
| `group` | A randomly ordered list with one continuous average per event | Energy |
| `thirds` | A randomly ordered list with three successive averages per event | Energy |

All frame placement uses the same 24 unlabeled frames, assigned by hash to a fixed word bank, with a single gain and orthogonal placement. The model never receives human examples, comparisons, waveform samples, or a spectrogram image. On new audio, the two group questions explicitly say that rows are randomized. Replaying the original group condition requires its original misleading order instruction. All outputs are restored to the correct timeline. If there are no energy events the group views are skipped.

## Inspect the output

* `experiment.json` gives the 24 selected frame indices, prompt text, input hashes, checks on pairwise cosines and reconstruction, actual generated text and token IDs, valid rows, rejected rows and any explicit motif. Every @ placeholder in the template is replaced by a continuous input before the forward pass. Times in `units` are millisecond offsets from the start of the **window**.
* Each `.txt` file contains a label track with start, end and type, separated by tabs. Import it alongside the **original recording** in Audacity. The times in those tracks include the window offset, in seconds. No overlaps or erroneous lines are silently repaired.
* When energy views are requested, `acoustic-ward.txt` supplies a separate reference method, using three means and Ward clustering on the SongMAE features. It is independent of Glimmer. All letter and cluster names are local to one recording.

To audit all twelve examples against the saved inputs and replies, run `bash tools/python.sh one_song/test_runner.py`. The test also round-trips the timing file with a nonzero offset. The demo depends on the private project's installed environment and local cache. The [score checker](../release/check-songs.zip) needs no audio, model or Python packages.

[Full request and controls](../docs/syllables.md) · [Development scores](../syllables/REPORT.md) · [Listen and compare](../song_view/songs.html)
