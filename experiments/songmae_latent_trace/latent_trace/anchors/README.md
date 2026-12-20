# Self-similarity and anchor compression

The compression checks below used local arithmetic. A [subsequent GPT-6.3 Astra Low pilot](astra63_low/README.md) tested the two text prompts on the original canary clip. Both recovered the full 20-syllable sequence, with differences in timing. The original song annotations and the BEANS-Next matching questions measure different skills.

A [12-recording ablation](unseen/README.md) compared codes, full similarities, eight anchors and a shuffled matrix using GPT-6.3 Astra Low. It includes a [recording explorer](unseen/explorer.html), a separate 300-clip timing check and an exploratory four-neighbor representation.

## Why revisit self-similarity?

The original five-second annotation input paired discrete latent codes with timing, loudness, peak mel bin and within-song similarities. Our later four-way experiments summarized each comparison or used one shared symbol per loud block. Those formats made it cheaper to compare many clips. The original canary corruption control changed 43 of 58 codes along with the similarity matrix. That comparison cannot isolate the benefit of the matrix.

The key distinction is which spans supply the reference points. A within-song matrix compares every span with all spans of the same song. Using a subset of its columns compares every span with selected anchors. For cross-recording comparison, choose the anchors once from the references and reuse them in the same order for every clip, including the query. This is the [relative representation idea](https://arxiv.org/abs/2209.15430). A single anchor gives one number per span. Several distinguish sounds that are equally similar to one reference.

## Within a song

[probe.py](probe.py) uses the saved, rounded span matrices. Of 352 cached windows, four were shorter than five seconds and 37 had fewer than 24 spans. The check uses 311 windows with enough spans to evaluate at least eight non-anchor spans after selecting 16 anchors.

| Matrix encoding | Median estimated tokens | Median correlation on untransmitted pairs | Median agreement on best nonadjacent match |
| --- | ---: | ---: | ---: |
| Original dense decimal JSON | 17,407 | Exact | Exact |
| Lower triangle, integers scaled by 100 | 3,576 | Exact | Exact |
| 8 columns | 997 | 0.965 | 46.2% |
| 16 columns | 1,957 | 0.988 | 67.5% |

The triangular representation reproduced every rounded value in all 311 windows and the three original demos. Approximate token counts use o200k_base and exclude metadata and task instructions. The dense and triangular versions contain the same matrix information.

Pivoted Cholesky selects spans by their remaining unexplained norm. The decoder reads the printed columns C, takes the rows for the anchors to get their Gram matrix W, and computes C W⁺ Cᵀ, retaining eigenvalues above 0.02. The two sizes use the same test pairs, excluding the union of all 16 selected anchors. The full matrix is available during compression, so this measures reconstruction, not prediction on unseen audio. The repeat check asks whether the reconstructed best nonadjacent match among those remaining spans is also maximal in the original, crediting ties. It does not test human syllable labels.

The [exact canary input](canary_exact.txt) has 4,566 tokens including instructions. The [eight-anchor canary input](canary_example.txt) has 2,418. The latter explicitly stores each immediate preceding similarity and one best nonadjacent match across all spans, so those links survive by construction. Both include the original codes and span descriptors. The original JSON and original text instructions total 19,875 tokens. The new instructions are shorter. To isolate the effect of self-similarity, keep all descriptors and instructions fixed and compare against removing just the similarity fields.

[Per-window data](windows.csv) · [Summary](results.json)

## Across recordings

[shared.py](shared.py) selects up to 8 or 16 anchors from the four reference clips alone, using the prior loud 50 ms SongMAE blocks. Every clip is compared to the same anchors. We rounded those similarities to hundredths. The original local matcher was then applied to either the reconstructed Gram matrix or the cosine similarity between the profiles directly.

| Method | Crows | Otters | Unseen species | Total |
| --- | ---: | ---: | ---: | ---: |
| Original full features | 140 | 139 | 120 | 399/600 |
| Reconstruct from 8 anchors | 111 | 125 | 123 | 359/600 |
| Reconstruct from 16 anchors | 139 | 135 | 122 | 396/600 |
| Direct cosine of 16-anchor profiles | 125 | 137 | 113 | 375/600 |

The 16-anchor reconstruction matched 554 of the 600 original choices. Two otter questions had fewer than 16 available independent reference blocks. The median 16-column payload cost was 2,689 tokens per question before metadata. The implementation supplies clip boundaries to the decoder separately. Reconstructing the matrix in code and directly presenting the columns to a language model are distinct tests.

[Per-question predictions](shared.csv) · [Totals](shared.json)

To reproduce from this directory, use the existing SongMAE Python environment to run `probe.py` and `shared.py` with `-I -B`. Both use the cached data in the shared scratch workspace.
