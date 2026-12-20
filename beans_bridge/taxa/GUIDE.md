# Check the two-prompt presence score

Use a CPU and Python 3.11. The test uses no network, model or audio files after dependencies are installed. Run from the extracted archive or from the original study root.

~~~sh
python -m pip install numpy==2.3.4 scipy==1.16.3
python -I -B taxa/replay.py
~~~

In the extracted archive you can first run `sha256sum --check --strict --quiet SHA256SUMS.txt`. The [full report](REPORT.md) describes the experimental setting, accuracy and caveats.

The verifier performs these steps.

1. Reconstruct a 3,754-genus dictionary for 14,592 two-part names using the archived Glimmer scores on Perch's vocabulary. Other labels receive zero weight. Every group uses the same dictionary.
2. Validate all 14,932 group masses against lower and upper bounds from Perch's compressed output probabilities. Those intervals alone imply 14,863 binary decisions. An additional 69 high-precision rows settle the remaining cases. Reconstructing every floating-point mass exactly from the compressed classifier would require more data. The precise group masses used by Glimmer are included.
3. Check prompt selection from the 3,072 held-out artificial choices. Regenerate all 17,114 sets of audio-dependent vectors, including intentionally mismatched identities and two letter assignments on 1,147 extra trials. Compare the SHA-256 digests of the actual float32 vectors. Prompt-independent numerical identity is an important control. The strict floating-point check was tested with NumPy 2.3.4 and SciPy 1.16.3 on x86-64 Linux. A different math library or CPU can change the last bit of some coordinates.
4. Check every stored first token and the stop required for the primary condition. Recover the direct arithmetic test, ordinary four-slot answer, one-slot first token, displaced tags, mean of uncorrected margins and the two changed instructions. The simple mean gives 4,653 of 4,940 correct and 93.37% with the four tasks weighted equally.

This checks internal consistency from precomputed acoustic probabilities, tag embeddings and stored language model outputs. It cannot independently establish that the correct models produced these tables. Reconstructing acoustic features or the full transformer computation requires the separate checkpoints and inputs. All labels were used only for scoring these reads. Several earlier experiments on these recordings influenced the design. The two-prompt mean is a follow-up. The study uses supervised Perch predictions, known training frequencies and a vocabulary interpreted by Glimmer.

[Source data](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1) · [NatureLM-audio T2 figures](https://arxiv.org/pdf/2610.10663#page=7) · [Glimmer checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)
