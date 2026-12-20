# One continuous sound, four uses

Glimmer got **1,498 of 1,639 spoken commands right on all four questions** (91.40%, 95% interval by speaker group 89.13–93.50%). Every question about a sound used the exact same continuous input vector. The recording-to-word correspondence came from synthetic pronunciations of four known words. There was no natural speech paired with a transcript during construction. The requested outputs were restricted to four legal next tokens, supplied with an assistant prefix. These choices make this an easier task than generating a reply from scratch.

[Method](../docs/native.md) · [Input geometry](calculation.json) · [Scores](scores.json) · [Per-recording decisions](scored.csv) · [Different five-vector task](../compass/REPORT.md)

## How the signal moves

1. Make synthetic eSpeak NG prototypes for up, right, down and left, using the same HuBERT representation for the prototypes and 1,639 real recordings. Center the four prototypes and retain the orthogonal part of their singular value decomposition. Do the same for Glimmer's four written word embeddings.
2. Take the three independent coordinates of each new recording in this frame. Normalize the projected direction, rotate into the written-word frame, restore the typical word radius and translate to the word centroid. The median length of the projected component was 34.8% of the original length. This is a low-dimensional, explicitly paired dictionary. It discards most of the input.
3. Place the resulting vector after the instruction in a single user question. The words that make up this dictionary are absent from the input text. The four possible objects are apple, bell, hat and key. They never enter the acoustic transformation. Reassign the objects on the board with a cyclic shift and independently ask again.

| Question or intervention | Accuracy |
|---|---:|
| Repeat the direction word | 91.76% |
| Name the corresponding compass direction | 91.52% |
| Choose the destination on a map | 91.70% |
| Choose it after moving every object | 91.70% |
| Get both maps and both word questions right | 91.40% |
| Same map with the acoustic coordinates scrambled | 28.07% |
| Same map with the lexical centroid alone | 25.14% |
| Shift each synthetic pairing one word, use original grade | 2.50% |
| Same shifted pairing, grade according to new dictionary | 91.03% |
| Nearest synthetic pronunciation, apply the map by rule | 91.58% |

On 1,595 distinct recordings, map accuracy was 91.79%. With ordinary text in the direction slot, the model answered all 96 possible direction and map combinations correctly. On the audio trials its choice followed the change in the board on 99.94%, including instances where it consistently chose the wrong direction. Changing the paired word changed the chosen object as expected on 98.47%.

## How much did the language model add?

On the original map, the continuous input recovered eight answers missed by nearest-pronunciation lookup and lost six. The difference was +0.12 percentage points with a paired speaker-group interval of −0.36 to +0.59 points. Nothing here establishes better recognition than the lookup rule. The positive result is that a single frozen message can participate in several operations in context. In the earlier [five-input experiment](../compass/REPORT.md) the model had to derive the reference correspondence from the question. Those assumptions and scores differ.

This is a closed four-command demonstration. The spoken-word bridge uses paired synthetic pronunciations to bring meaning. The animal study uses arbitrary words with no corresponding meaning, and the songs demand unknown type discovery. These represent different kinds of supervision.
