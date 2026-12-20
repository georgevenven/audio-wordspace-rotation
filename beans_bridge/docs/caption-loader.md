# Correction to the caption runner

The original caption runner tried to call `as_posix()` after converting the Glimmer weights path to a string. This raised an exception before loading weights or writing any model output. The version used for all generated captions passes the encoded path string directly to the local library. The original file remains in the input manifests for verification. The corrected launcher is checked byte for byte against the original, allowing exactly that substitution. Neither prompts, tokenization, stopping conditions, model settings nor scores changed.

Run `bash tools/python.sh results/caption_loader.py` for all completed sets. The local runner checks 21 simple copy tasks in forward, reverse and single-item arrangements at startup. The checks use distinct sequences within the same batch.
