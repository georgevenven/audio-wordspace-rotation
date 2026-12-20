# Five sounds, five slots

Try the direct vector interface on the four frozen examples, on another encoder, or on five WAV files. Start in the study directory. The first four rows in each example always mean A, B, C and D in that order. The fifth row is the unknown recording. Glimmer is asked to complete a noisy lookup. It sees one vector per sound, four letters and a constant prompt. No acoustic scores, filenames or species names enter the prompt.

## Offline examples

Replay requires only NumPy and SciPy. The archive contains the first question in the pre-existing shuffled order of each task and records the original model responses, including mistakes. It omits the answer key. In a fresh Python 3.11 environment, install the versions used for this replay with `python -m pip install numpy==2.3.4 scipy==1.16.3`.

```bash
python demo/test_lookup.py
python demo/raw_lookup.py --example otter --passes 3
python demo/raw_lookup.py --example unseen --mode centered --save-slots slots.npz
```

For each input format, the program rebuilds the five vectors on CPU and verifies their hashes before returning the **recorded** four legal logits as probabilities. It prints a separately calculated cosine answer for comparison. SHA checks use the study's NumPy and SciPy versions in [environment.json](../results/environment.json). Different numerical libraries can change the last bits of a DCT or SVD. The NPZ export has shape (passes, 5, 6656) for each requested mode. An existing file is never overwritten.

* **Independent** keeps each normalized audio code separate. A common random signed permutation and orthonormal cosine transform place it in 6,656 dimensions.
* **Centered** subtracts the mean of the four references from every row, then normalizes the result. This uses a shared origin.
* **Span** additionally removes the part of the query perpendicular to the reference directions, then normalizes it. The direct cosine ranking of the centered query is preserved in exact arithmetic for nonzero projections. The operation depends on the reference subspace.

A request for one pass uses the fixed random seed 100. Three passes average the legal conditional probabilities for seeds 100–102. All computations use a scale of five times the median native word norm. The unconditioned model can also put mass outside these four tokens. The reported probabilities are conditional on a legal response and should not be interpreted as calibrated confidence.

## New vectors

Save any encoder's output in an ordinary floating-point NumPy file. The matrix has five rows and up to 6,656 columns, in a common coordinate system. Each row must have nonzero length. The centered and projected variations require a nondegenerate reference set and a query with a nonzero projection. Input is normalized for you. This example exports the actual five-slot arrays without running any model.

```bash
python demo/raw_lookup.py --vectors five.npy --save-slots my-slots.npz
```

## Fresh inference

The original research checkout has the model weights and native libraries. For a new installation follow the setup instructions below. Add `--live` to run Glimmer locally. This uses the official 30B Q4_K weights and the continuous-input API of the pinned llama.cpp build. Run one copy on a 24 GB card at a time. Without that flag the custom vector and audio modes report geometry only.

```bash
bash tools/python.sh demo/test_lookup.py --live
bash tools/python.sh demo/raw_lookup.py --vectors five.npy --mode span --live
bash tools/python.sh demo/raw_lookup.py --audio a.wav b.wav c.wav d.wav query.wav --live
```

The last command uses the installed SongMAE lab and cached checkpoint. It reads at most ten seconds from the start of each file. It converts the last SongMAE layer to 25 ms block averages and then averages each recording. This is the single-encoder path. The bundled examples use five frozen encoders in equal-length-normalized blocks, including a species-supervised encoder. Neither path fits parameters to the five recordings.


## Setting up Glimmer elsewhere

These instructions target Linux and an NVIDIA GPU. The clean build used CMake 3.31.10, Ninja 1.10.2, GNU C++ 9.4 and the CUDA 12.3 compiler. Make sure these tools are on your path. The commands below download a pinned llama.cpp source archive and the [official Meta checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), about 15.7 GB. Both downloads are checked by SHA-256. The build defaults to the compute capability of an RTX 4090. Set the environment variable `ARCH` to the appropriate CUDA architecture number for another GPU.

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r demo/live-requirements.txt
bash tools/build_demo.sh
python tools/get_model.py
export BRIDGE_PYTHON="$PWD/.venv/bin/python"
bash tools/python.sh demo/raw_lookup.py --example crow --live
```

Use previously cached model weights where available. The compiled libraries live under `tools/build/bin`. The live regression test compares input hashes, selected logits and final decisions on the original system. Numerical variation on a different accelerator or backend can cause that strict test to fail. The two offline example files contain all 36 readings and require neither the checkpoint nor a compiler. The included excerpt of the Glimmer input template is covered by the licence in `sources/LICENSE`.

For the optional WAV input, install [songmae-song-lab](https://github.com/georgevenven/songmae-song-lab) at commit `c71d4454e2e5e8c28210a30baf8d365b0631d3ee` in this same environment, including its Torch and Transformers dependencies. This repository may require access. Cache [the SongMAE checkpoint](https://huggingface.co/georgeven/songmae-base-32x1/tree/d47970abb03ad01c575bd98ed21932283d00eaa0) at that revision under the default Hugging Face cache directory. The `--vectors` and `--example` modes have no dependency on the SongMAE repository.
