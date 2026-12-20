# From 24 anchors to 102,000 continuous frames

The closest native token to **every one of the 102,000 frame vectors** belonged to the set of 24 words used to orient that song. The same was true of all 3,315 means computed within automatic energy intervals. Before applying the word rotation, only 35 frame vectors and zero means had this property. This is an observation about the geometry of the inputs. The original Glimmer experiment never computed or supplied a nearest-token ID.

[Listen and inspect individual frames](words.html) · [Portable example](../release/one-song-rotation.zip) · [Procedure](../docs/song-vocabulary.md) · [Results](geometry.json) · [All recordings](table.csv)

## What the word analogy gets right

The first 24 positions of zebra finch Z1 have these nearest names when measured against every input embedding.

> stone tree card card gate gate gate gate gate gate gate gate moon moon moon moon moon moon moon foot page page page page

A name means something local to a particular recording. Every song had a newly chosen set of 24 unlabeled anchor frames and a newly computed rotation. Even when two birds have similar syllables, “gate” in one song has no intended correspondence to “gate” in any other. The placement uses one origin and one scale within a song. It does not receive the word associated with any human type.

| Check | Original 12 | New 90 | All 102 |
|---|---:|---:|---:|
| Frames nearest to one of the 24 words | 12,000 / 12,000 | 90,000 / 90,000 | 102,000 / 102,000 |
| Same frames in the random orientation | 4 | 31 | 35 |
| Anchors nearest their assigned word | 288 / 288 | 2,160 / 2,160 | 2,448 / 2,448 |
| Mean cosine to closest token | .4574 | .4556 | .4558 |
| Same cosine in the random orientation | .0551 | .0552 | .0551 |
| Mean fraction of squared length in the 23 centered word directions | .5304 | .5171 | .5187 |
| Adjacent pairs with the same nearest token | 8,420 | 62,590 | 71,010 |
| Such pairs with the same actual vector | 0 | 0 | 0 |
| Directional variation lost using one constant per name | 50.7% | 51.9% | 51.8% |

All 99,552 frames outside the anchors also have a nearest name from this set. The median run is two frames, or 10 ms. The average is 3.29 frames. A single human syllable may traverse many such regions. Neither a token change nor a run of identical nearest tokens is by itself a syllable boundary.

## What a word leaves out

For each song separately, normalize each frame to unit norm, group these directions by the closest name and compute the average direction in each group, without renormalizing it. That average minimizes the squared reconstruction error among all possible constant vectors for that name. Divide the total remaining squared error by the original sum of squares about the song's mean. Equally weighting the songs gives **.518**. Even the best constant look-up table per song loses about half the directional variation. Some of that variation can be noise, silence or recording conditions. The percentage is a geometric quantity, independent of the model's use of the residual and independent of the human labels.

The two “gate” frames at zero-based indices 6 and 199 of Z1 have cosines .385 and .221 to their closest token. The frame directions themselves have cosine .256. The [frame explorer](words.html) lets you play short excerpts and inspect the variation in other repeated nearest names. The original experiment amplified the inputs. The median ratio of frame norm to closest-token norm was 4.98.

## Numeric checks

* Compare all positive-norm rows of Glimmer's actual dequantized Q4_K input table, including special tokens. The [streaming scan](scan.py) tested 202,048 choices per frame and per event mean in each orientation. Repeat [1,063 checks in double precision](statistics_bank.py), including small margins and fixed sentinel positions. No top token or bank assignment changed.
* For all **50,949,000** distinct within-recording frame pairs, compare the centered input cosine before and after placement in each orientation. The maximum absolute cosine discrepancy was below 1.57 × 10⁻⁸. The maximum distance discrepancy after undoing the common scale was below 2.22 × 10⁻⁸ of the median centered frame length.
* Rebuild both sets of streams from a [standalone implementation](../isometry/song_frames.py). The independent run reproduced all 204 float32 sequences byte for byte in this environment. The maximum absolute coordinate error on inversion was below 8.50 × 10⁻⁸. [Run the example](../one_song/ROTATION.md).

The full-vocabulary calculation is retrospective. Its high coverage is plausible in this high-dimensional space because the word orientation deliberately brings 23 informative acoustic directions close to a small set of word directions. Nothing in the isometry guarantees which native token is nearest to an arbitrary new frame. Whether the transformer can take advantage of this geometry is a separate empirical question. See the [within-word test](../docs/song-within-word.md) and [free-response comparison](../syllables/REPORT.md).
