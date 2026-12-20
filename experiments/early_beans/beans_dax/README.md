# Can Astra use a name it has just learned for a sound?

**Yes, under a useful constraint.** Given one example each of Dax and Mip, and told that the first two events contained one of each, GPT-6.3 Astra Low identified the first sound in **91 of 128 presentations** of new recordings. This is 71.1% across 64 scenes. The same scores were 70.3% after shuffling time within each string and 70.3% with untrained log-mel features. Counting shared letters matched Astra's 71.1%. The experiment shows that arbitrary names can be used with acoustic symbols. It leaves little evidence for a special ability to interpret the temporal structure learned by SongMAE.

**Recognition weakened when an answer could fall outside the vocabulary.** In 16 scenes neither named call returned after a pause. With two assignments of names per scene, Astra answered “neither” correctly just **once in 32 presentations**. Its four answers agreed with its own event labels in 127 of the 128 new-recording presentations. The errors mainly arose in assigning sounds to names.

[Interactive results](comparison.html) · [Original design](design.md) · [Alphabet change before inference](before_inference.md) · [Every scored answer](scored.csv) · [Reproduction](reproduction.md)

## What Astra saw

We used the call-type labels in the locally cached [BEANS-Next test release](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1) to assemble new scenes from carrion crows and giant otters. Each row has two reference recordings, followed by two calls, a pause and two more calls. Four anonymous symbols stand for acoustic states in 50 ms time bins. A new symbol assignment is made in each scene. The text model received the strings, their boundaries and instructions. We withheld audio, species, call types, file IDs, scores and worked examples.

Here is scene 09, a selected success on different recordings. In the second presentation, only the names on the two references changed in this row.

```text
09 Dax cccrrrrr Mip bbbbbbbb : kkkkkkkk cccrrrrrrccc | cccrrrrr ccrrrrrr
09 Mip cccrrrrr Dax bbbbbbbb : kkkkkkkk cccrrrrrrccc | cccrrrrr ccrrrrrr
```

Astra transcribed the first version as `MDDD` and the second as `DMMM`. All eight answers were correct. The first event shares no symbol with either reference. The second event looks like the first reference. Since each name occurs once before the pause, **elimination could explain the correct first choice**. In an exploratory check, there were 12 new-recording scenes where letter counts tied on the first sound and favored the correct name on the second. Astra gave the right first name 22 times in 24 presentations. A count rule limited to the first event scored 62.5%. With the second event available it scored 71.1%. This is compatible with elimination and does not reveal the model's internal reasoning. [Details](binding.json)

Two other cases are informative. In scene 04 the named examples became identical strings, even though they were different otter call types. In scene 06 the two named sounds were replays, followed by two unfamiliar calls. Astra correctly recognized that neither returned, in both naming orders.

## Four questions about the same representation

Every response contained a four-event transcript and answers to four questions. The first two events always contained one call of each named type. After the pause either, both or neither could recur. An unfamiliar event could appear too. All clips lasted 400 ms except for at most one 600 ms event. Duration refers to this manipulation of the excerpt. We supplied the event boundaries.

| Question | New recordings, 64 scenes × 2 | Replays, 32 scenes × 2 |
|---|---:|---:|
| Which call came first? | **91/128 · 71.1%** | 64/64 · 100% |
| Which names returned after the pause? | 40/128 · 31.3% | 47/64 · 73.4% |
| Which named event lasted longer, if any? | 90/128 · 70.3% | 61/64 · 95.3% |
| Was any event unfamiliar? | 74/128 · 57.8% | 54/64 · 84.4% |
| All four answers correct | 26/128 · 20.3% | 47/64 · 73.4% |

The primary result was the first question on new recordings. The 95% interval was **60.9–80.5%**. We held the two predictions for a scene together and enumerated the balanced order assignments within each design group and physical naming order. The one-sided probability of at least 91 successes under independence from the randomized first call was **0.000111**. That test addresses chance performance on this question. It does not compare encoders. There were 24 crow scenes (70.8%) and 40 otter scenes (71.3%). When omitting all scenes featuring any one named call type in turn, first-name scores ranged from 68.4% to 75.5%.

When the names swapped, the first answer followed the same physical reference in 53 of 64 scenes. Both answers were right in 40 scenes, wrong in 13, and split in 11. Always choosing the left reference would also change the answer word every time and would score 50%. The physical reference order stayed fixed. Just 11 of 64 scenes had all four answers right in both naming orders.

Guessing gives 50% for the first sound, 25% for the returning set and 50% for any unfamiliar call in the balanced presentations. The duration question has a shortcut. When nothing was longer, all 32 answers on new recordings were right. When a named event was longer the score was 52/78. When only an unfamiliar event was longer the score was 6/18. One invalid duration answer was counted wrong. These four questions share one scene and one transcript.

## What helped?

| First call on the 64 new scenes | Score | 95% interval |
|---|---:|---:|
| Astra, ordered SongMAE, both name assignments | 71.1% | 60.9–80.5% |
| Astra, independently shuffled SongMAE strings | 70.3% | 59.4–81.3% |
| Astra, ordered log-mel strings | 70.3% | 59.4–81.3% |
| Fixed rule, SongMAE letter counts | 71.1% | 61.7–79.7% |
| Fixed rule, shared subsequences | 74.2% | 64.8–82.8% |
| Fixed rule, continuous SongMAE | 82.8% | 73.4–90.6% |
| Fixed rule, continuous log-mel | 85.9% | 76.6–93.8% |

The ordered SongMAE result exceeded the shuffled score by 0.8 percentage points [−7.8, +10.2] and log-mel by 0.8 [−10.9, +12.5]. These intervals allow effects in either direction. Where letter counting gave a unique first choice, Astra agreed with it in 86 of 94 presentations. All fixed rules used the same two-call constraint and split ties. Matching the continuous vectors before assigning letters gave 53/64 correct for SongMAE, 11.7 points higher than Astra's average [2.3, 21.1]. The decoder and representation both changed. The comparison motivates improving how geometry is conveyed.

The initial 12-symbol design often separated examples of even potentially similar calls. Before inference, we compared four sizes using a label-free overlap criterion on the stimuli and selected four symbols for every arm. This made seven SongMAE prototype pairs identical. They are included in the primary analysis. Removing them gives 87/114 (76.3%), a descriptive subset. In a later local calculation, averaging letter-count similarities over 4, 6, 8 and 12 symbols reduced tied first choices from 17 to 10 and gave 75.0%. No language model received those combined views. [Coverage](coverage.json) · [Control results](diagnostics.json)

## Why unfamiliar sounds matter

After the pause, Astra correctly labeled 109 of 256 individual events on new recordings. It flagged only 24 of 96 unfamiliar events and falsely flagged 28 of 160 familiar ones. Of the 64 presentations containing at least one new type, it reported novelty 27 times. The 57.8% scene score partly reflects correctly saying “no” when every event was familiar.

As an exploratory check, we asked how often a genuinely unfamiliar event ranked as less familiar than a known one. Counting ties as half, Astra's two X judgments gave 54.8% [46.7, 63.0], letter overlap gave 58.2% [47.5, 68.6], and the nearest continuous SongMAE reference gave 62.4% [51.6, 72.6]. On the 16 scenes containing exactly one unfamiliar event after the pause, continuous similarity alone picked the unfamiliar one in only 7. A bias toward familiar names and weak separation in the evidence can both contribute. [Exploratory plan](followup.md)

## Interpretation and next test

The transferable result is **one-shot naming in context with no learned bridge**. Each name came with a reference, so the experiment cannot demonstrate zero-example recognition of a call type or knowledge of the meaning of a raw embedding coordinate. There was no measured advantage over untrained log-mel here. These constructed questions are separate from official BEANS-Next scoring.

The cleanest follow-up is to withhold the second opening event. Keep a single query and allow Dax, Mip or neither. Give each name two independent examples so the display conveys how much that type varies. Pair those against a one-example version on the same clips. Swap the names and score rejection separately. This removes the elimination shortcut while testing whether additional examples help the model recognize a category.

Four GPT-6.3 Astra Low requests used approximately 14,116 input-file tokens in total, excluding system, tool and generation overhead. No responses were retried. Each call was a mixed batch, so case-level intervals cannot capture variation across model runs. All 472 foreground files and 96 added backgrounds were disjoint across scenes. Repeated call types, possible shared individuals or source sessions, prior benchmark exposure, the 400 ms crop and the choice of alphabet all limit generalization. A dataset call label need not describe every moment inside its selected excerpt.
