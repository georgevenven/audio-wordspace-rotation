# Training-Free Geometric Alignment of Frozen Audio Encoders Into Frozen Text LLMs: Complete Findings & Prior-Art Audit

**Date:** December 20, 2026  
**Local Model:** Meta Muse Glimmer 1.5 30B (INT4 `Q4_K`, completely frozen; local RTX 4090)  
**Frozen Audio Encoders:** SongMAE, AVES, BirdAVES, Dasheng, Perch 2.0, EAT-Bio, HuBERT  
**Training / Adapters:** Zero gradient updates, zero fine-tuning, zero learned cross-modal projectors  

---

## Executive Summary

A completely frozen 30B text-only LLM can read, match, bind, and reason over raw continuous audio vectors with **zero multimodal training** — provided those vectors are **rigidly rotated** (orthogonal Procrustes isometry, preserving all pairwise angles/cosines to `< 10⁻⁷`) into the directions of native English word embeddings in the LLM's input table.

| Experiment | Input Representation | Random / Control | Word-Space Rotated | Acoustic / Oracle Ceiling | Key Takeaway |
|---|---|---:|---:|---:|---|
| **5-Sound 4-Way Matching** (BEANS-Next, $n=600$) | 5-encoder pooled vectors (1 slot/clip) | 33.2% (199/600) | **67.7%** (406/600) | 69.5% (417/600 cosine) | **+34.5 pp** from rigid rotation alone (identical pairwise cosines); recovers **97.4%** of ceiling |
| **5-Sound Matching — SongMAE Only** ($n=600$) | SongMAE alone (1 slot/clip) | 26.8% (query rotated) | **58.2%** (349/600) | 59.0% (354/600 cosine) | **90.8%** exact decision agreement with direct cosine (545/600) |
| **Additive-Bias Impossibility Bound** ($n=598$) | Fixed additive logit shifts on random frame | $\le$ 361/598 (60.4%) | **404/598** (67.6%) | — | Certified by 237 disjoint contradictory pairs; rules out letter/position bias |
| **Spilled Silent Anchor Words** (pattern completion) | Rotated toward `lake, salt, rope, tank` | — | **560 / 560** (100%) | — | LLM spontaneously emits the absent orientation words on continuation |
| **Text-Selected Induction Heads** ($16/1{,}664$ heads) | Pure-text-selected copying heads patched on audio | +0.363 logit contrast | **+0.419** logit contrast | — | Text-copying heads causally steer audio answers (**79.7%** on closest-sound swaps) |
| **Birdsong 1,000-Frame Rotation Geometry** (102 songs) | 24 unlabeled anchors $\to$ 24 unrelated words | 35 / 102,000 nearest | **102,000 / 102,000** | Lossless (`<8.5e-8` inv.) | 100% Voronoi capture while keeping **51.8%** within-word directional variance |
| **Birdsong Unsupervised Free Parsing** (12 songs) | 1,000 continuous 5 ms frames | 0.136 (wrong bird) | **0.025** bare / **0.150** clocked | 0.540–0.743 prior | **Failure mode:** free generation collapses to boilerplate / clock ticks |
| **Birdsong Internal Attention Recurrence** (12 songs) | Same bare 1,000-frame stream | 0.497 AUC (shuffled) | **0.626 AUC** (fixed lag) | 0.664 SongMAE cosine | Internal attention tracks repeats (**46/58** non-adjacent repeat jumps) |
| **Birdsong Scrambled-Order Grouping** (12 songs) | 1 vector per auto-detected segment, scrambled | 0.324 F1 (list order) | **0.547 F1** (mapped to sound) | 0.689 Ward / 0.752 thirds | Letters follow sounds, not positions (beats 9,999/9,999 permutations) |
| **Synthetic-TTS Speech Bridge** (1,639 human clips) | 4 eSpeak clips $\to$ HuBERT $\to$ Procrustes | 28.1% (scrambled) | **91.40%** all 4 tasks right | 91.58% nearest-proto | Single rotated vector drives word repeat, compass, and 2 map-reasoning tasks |
| **2-Slot Compositional Rule Switch** (496 pairs) | 6 eSpeak clips (`on/off/go/stop`, `yes/no`) | 42.7% (const reply) | **73.39%** usual / **50.4%** both | 100% / 75% literal text | Spoken `yes`$\to$`no` flips answer **211/248** times; reversed rule harder even in text |
| **BEANS-Next Tier 2 Taxon Presence** ($n=4{,}940$) | Perch 14.8k species $\to$ LLM taxonomy $\to$ 4 slots | 40.3% (shifted tags) | **93.37%** (2-prompt) | 93.18% arithmetic (T2: 92.30%) | Same frozen 4-slot vector answers multiple questions; parity with arithmetic |

---

# Part I — Complete Experimental Findings

## 1. Five-Sound Isometric Rotation Into Arbitrary Word Space

**Setup** (`beans_bridge/METHOD.md`, `beans_bridge/question/REPORT.md`):
- Four labeled reference recordings (`A, B, C, D`, randomly permuted) and one query recording are each represented by **one continuous embedding slot** inside a normal chat prompt (`[clip 1] A ... [query] -> Output exactly one of A, B, C, D`). No species names, spectrograms, similarity scores, or decoding constraints are provided; answers must be a single valid letter immediately followed by EOS.
- Vectors are centered on the 4-reference mean; the query is projected onto the 3D span of the 4 references and renormalized (preserving the exact ranking of centered cosines).
- **Word orientation:** Pair the 4 references *by hash* to 4 arbitrary, semantically unrelated native input embeddings (**`lake`, `salt`, `rope`, `tank`** — absent from the prompt). Compute the closed-form orthogonal Procrustes map $Q^\star = UW^\top$ ($X^\top Y = U\Sigma W^\top$) and apply that *exact same rigid isometry* to all 5 vectors, scaled to $5\times$ the median native token norm.
- **Random-orientation control:** Apply an orthogonal discrete cosine transform with random sign/permutation and identical norm. Every one of the 10 pairwise cosines is preserved to `< 2.4 × 10⁻⁸`.

**Results ($n=600$ BEANS-Next 4-way tasks: Crow, Giant Otter, Unseen Species; +40 supplementary Zebra Finch):**
- **5-encoder ensemble (SongMAE, AVES, BirdAVES, Dasheng, Perch):**
  - Random coordinates: **199 / 600 (33.2%)**
  - Arbitrary-word coordinates: **406 / 600 (67.7%)** — **+34.5 pp** (95% query-clustered CI: `+29.8` to `+39.3 pp`; 244 errors fixed, 37 spoiled)
  - Turn only the query (breaking query–reference geometry while keeping norm intact): **157 / 600 (26.2%)**
  - Exact cosine ceiling: **417 / 600 (69.5%)** — word-rotated Glimmer agrees with exact cosine on **540 / 600 (90.0%)**, and **415 / 427 (97.2%)** when the top two cosines differ by $\ge 0.10$.
- **SongMAE alone (purely self-supervised, no Perch supervision):**
  - Arbitrary-word coordinates: **349 / 600 (58.2%)** vs exact cosine **354 / 600 (59.0%)** (**545 / 600 = 90.8%** agreement), dropping to **161 / 600 (26.8%)** when turning only the query.
- **Per-task breakdown (5-encoder word orientation vs NatureLM T4 published):**
  - Crow: `66.5%` (NatureLM T4: `71.5%`; cosine: `67.5%`)
  - Giant otter: `71.0%` (NatureLM T4: `64.5%`; cosine: `75.5%`)
  - Unseen species: `65.5%` (NatureLM T4: `65.0%`; cosine: `65.5%`)
  - Supplementary zebra ($n=40$): `72.5%` (cosine: `75.0%`)
- **Stability checks:**
  - Permuting all four answer letters yielded **405 / 600** (keeping the same chosen recording on 534/600, with 66 individual flips logged).
  - Across **1,000 disjoint-file subsamples** (zero waveform reuse across any role), **1,000 / 1,000** favored word orientation (median gain `+31.6 pp`, range `+15.2` to `+48.0 pp`).
  - **Invertibility check:** On an invertible full-coordinate mapping preserving all original audio dimensions (no 3D projection loss), original 32-bit audio features were recovered across 2,919 trials with max coordinate error `< 2 × 10⁻⁹`.

---

## 2. Deterministic Additive-Bias Impossibility Bound

In random coordinates, Glimmer showed heavy position bias (picking slot 1 on 305/600 trials and slot 2 on just 31/600; word orientation balanced these to 163 and 125). To test whether the rotation merely fixed a letter/position bias (`beans_bridge/limits/README.md`, `beans_bridge/proof/`):

- **Disjoint contradiction-pair certificate:** On the 598 trials without an internal duplicate audio file, we extracted **237 non-overlapping pairs of trials** where any fixed additive logit shift $(c_a, c_b)$ sufficient to correct one trial necessarily breaks the other.
- **Exact bound:** Any fixed additive calibration (even allowed to vary separately by animal task, prompt template, and answer letter, chosen with oracle hindsight) achieves at most **361 / 598 (60.37%)** in random coordinates — versus **404 / 598 (67.56%)** observed after rigid word rotation (**+43 questions / +7.19 pp** beyond the theoretical ceiling of the entire calibration family).
- **Rounding stress test:** Allowing every original letter logit to perturb by $\pm 0.025$ still caps fixed corrections at **374 / 598** (< 404).
- **Two-alternative exchange diagnostic** (canceling fixed letter/position preferences across pairs of trials): random coordinates already carry latent relative signal (**72.4%** on ground truth, **82.3%** on nearest cosine), which rises to **87.0%** / **99.1%** after word rotation and collapses to **52.2%** / **52.5%** (chance = 50%) when only the query is turned.

---

## 3. Mechanistic Interpretability: Spilled Anchor Words & Text-Selected Induction Heads

### 3.1 Spilled Silent Anchor Words
- On the earlier pattern-completion prompt, whenever Glimmer continued generating past a newline after its answer letter, in **560 out of 560 continuations (100%)** its very next word was one of the four silent orientation words: **`lake`, `salt`, `rope`, or `tank`** — despite none of those four words ever appearing in the text prompt.

### 3.2 Pure-Text-Selected Induction Heads (`beans_bridge/heads/REPORT.md`)
- Using **256 pure-text artificial prompts** (zero audio), we ranked all 1,664 attention heads by how strongly the final position attended to the label following a repeated token, selecting the top **16 text-copying heads** (capped at 4/layer), alongside location-matched, random, and high-letter-mass control groups.
- **Counterfactual activation patching on 600 animal-audio trials (28,328 forward passes):**
  - Cyclically permuting the 4 labels in a donor run and patching just those 16 pre-gate head outputs shifted the new-minus-old label logit contrast by **+0.363** (95% CI: `+0.325` to `+0.401`), beating location-matched heads (`+0.229`, difference `+0.134` `[+0.091, +0.178]`), random heads (`-0.042`), and high-mass unselective heads (`-0.319`).
  - Across all **3,600 pairwise label swaps**, patching those 16 heads moved the logit in the predicted direction on **79.7%** of swaps involving the closest acoustic match (mean `+0.425` logits) vs **55.1%** for non-closest swaps (`+0.023`; difference `+0.402` `[+0.361, +0.442]`).
  - **Isometric rotation boosts head binding:** Rigidly rotating the same 5 audio vectors into word space increased the mean binding contrast carried by the 16 selected heads from **+0.363 to +0.419** (`+0.056`, 95% CI `[+0.028, +0.084]`), outpacing the location-matched control shift by `+0.061` (`[+0.028, +0.094]`). Transferring just those 16 word-rotated head activations into a fixed random-coordinate receiver increased cosine agreement by `+19` and animal accuracy by `+17` (`+2.83 pp`).
  - **Qualification:** On synthetic Gaussian vectors, the selected-vs-location advantage reversed (`-0.060`), and simply summing attention across heads already gave strong accuracy even for location-matched controls (`502/600` vs `529/600`), so the 16 heads are a real causal contributor rather than a sole bottleneck.

---

## 4. Zero-Example Birdsong Frame-Stream Injection (`SongMAE`)

Testing whether a frozen text LLM can parse continuous birdsong directly with **zero labeled examples**, we extracted 1,000 layer-6 `SongMAE` frame vectors (5 ms resolution, 5s clips) for **12 development songs** (4 zebra finch, 4 Bengalese finch, 4 canary) and **90 held-out songs** (102 total = 102,000 frames). Per song, we selected 24 diverse unlabeled anchor frames, hashed them to 24 unrelated LLM words, and fit a single shared invertible Procrustes isometry (`beans_bridge/syllables/REPORT.md`, `beans_bridge/song_vocabulary/GEOMETRY.md`, `beans_bridge/one_song/ROTATION.md`).

### 4.1 Geometry: 100% Nearest-Token Capture Without Discretization
- Across all **102,000 / 102,000 frames** (and all **3,315 / 3,315** energy-segment means), the nearest of Glimmer's 202,048 vocabulary embeddings was one of the **24 anchor words** — versus only **35 / 102,000** frames (and 0 means) under random rotation.
- Mean cosine to closest token: **0.4558** (aligned) vs **0.0551** (random). All **2,448 / 2,448** anchors landed nearest their assigned word.
- Example opening of zebra finch Z1: `stone tree card card gate gate gate gate gate gate gate gate moon moon moon moon moon moon moon foot page page page page`.
- **Completely lossless:** Reversing the map recovers every original 1,536-D SongMAE coordinate within **`< 8.5 × 10⁻⁸`**, and all **50,949,000** within-song pairwise cosines are preserved to `< 1.57 × 10⁻⁸`.
- **Continuous detail retained:** Replacing each frame by the optimal constant vector for its nearest word discards **51.8%** of directional variance (e.g., Z1 frames 6 and 199 both map closest to `gate` yet have cosine similarity only `0.256`).

### 4.2 Overt Free-Generation Failure
- **Direct unmarked 1,000-frame stream:** **0.025 joint F1** on the 12 dev songs. Glimmer produced only two template answers across 12 clips (9/12 got ten identical half-second chunks A–J; 3/12 got 100 equal chunks). On the 90 new songs (before opening labels), **71 / 90** — including **28 / 30** zebra finches — received the exact same boilerplate 10-chunk A–J output.
- **With 100 ms clock markers:** **0.150 joint F1** (vs `0.136` reusing another bird's answer; `0.540` earlier discrete codes; `0.593` + full SSM; `0.689` energy+Ward; `0.743` energy+Astra). **630 of 632** accepted endpoints landed directly on printed 100 ms ticks. No motifs were supported.
- **Frame-by-frame vocabulary readout:** **0.137 joint F1** (with 70/70 fixed-size causal checks verified).

### 4.3 Where Acoustic Structure *Did* Survive Inside the Model
- **Internal attention tracks recurring syllables (`beans_bridge/song_attention/REPORT.md`):**
  - On the exact bare 1,000-frame stream where written outputs were useless boilerplate, the 16 text-copying heads distinguished repeated syllable types at **equal time lags** (0.2–3.5s) with **0.626 AUC** (vs `0.497` shuffled, dropping on 12/12 clips; clocked `0.623`; raw SongMAE cosine `0.664`).
  - **Non-adjacent repeat jumps:** When the immediately preceding syllable was a *different* type, Glimmer's attention jumped back to an earlier matching syllable type in **46 / 58** cases (raw SongMAE cosine: **57 / 58**).
  - **Conditioned on matched instantaneous input cosine (within 0.01):** Attention still scored **0.554–0.587 AUC** (vs `0.504` instantaneous cosine, falling to `0.500` when shuffled), though a simple 200 ms causal SongMAE average reached `0.708` (beating attention on 11/12 songs) — proving structure survives and integrates context, without exceeding encoder smoothing.
  - Attention-derived activity + clustering reached `0.517` timing F1 / `0.377` joint F1 (vs SongMAE-only `0.721` / `0.593`).
- **Scrambled-order automatic-segment grouping (`beans_bridge/song_groups/REPORT.md`):**
  - Given one rotated SongMAE mean vector per automatically detected interval in **random scrambled order** (no labels, no similarities), scoring Glimmer's letters in printed list order gave **0.324 joint F1**; mapping those exact same letters back to their actual sounds jumped to **0.547 joint F1** (10 songs improved, 2 tied; max across 9,999 random reassignments was `0.380`, bird sign test $p = 0.0039$).
  - *Caveat:* On multi-frame per-segment inputs, random orientation (`0.506`) nearly matched word orientation (`0.498`), so a matched random-orientation control for the scrambled-mean test is queued in the 90-song validation.
- **Bonus acoustic baseline discovery:** Simply splitting each automatically detected segment into **thirds** (beginning / middle / end) raised plain SongMAE Ward clustering from **0.689 → 0.752 joint F1** on the 12 dev songs (above Astra's `0.743` without any LLM).

---

## 5. Training-Free Synthetic-TTS Speech-to-LLM Bridge (`HuBERT`)

### 5.1 Four-Word Multi-Task Reasoning (`beans_bridge/native/REPORT.md`)
- Synthesized just **4 robotic words** via `eSpeak NG` (`up`, `right`, `down`, `left`), extracted frozen `HuBERT` prototypes, and fit a closed-form orthogonal Procrustes map into Glimmer's 4 written input word embeddings (**zero real human speech used in construction**).
- Injecting a **single continuous rotated real-human spoken vector** into Glimmer and asking 4 different questions (repeat the direction word, name its compass direction, and pick the target object on two shifted 4-object boards):
  - **All 4 tasks simultaneously correct:** **1,498 / 1,639 (91.40%)** (speaker-clustered 95% CI: `89.13–93.50%`), matching the nearest-synthetic-prototype rule ceiling (**91.58%**).
  - Controls: scrambled coordinates **28.07%**; lexical centroid alone **25.14%**; cyclically shifting the synthetic pairing by 1 word dropped original-key accuracy to **2.50%** while hitting **91.03%** under the shifted dictionary; changing the board layout updated Glimmer's choice on **99.94%** of trials.

### 5.2 Two-Slot Compositional Rule-Switching (`beans_bridge/switch/REPORT.md`)
- Built a 6-word synthetic eSpeak dictionary (`yes, no, on, off, go, stop`) and injected **two continuous spoken vectors** (request + reply) under either a **usual rule** or a **reversed rule** (e.g., `"on" + "no"` $\to$ dark under usual, lit under reversed; 496 pairs across 62 speaker groups):
  - Usual rule: **73.39%** (vs `42.74%` constant reply, `25.00%` constant request, `75.00%` nearest-6-word code rule).
  - Both rules correct: **50.40%**; all 4 combinations (`yes`/`no` $\times$ usual/reversed): **29.84%** (even with **perfect literal text words**, Glimmer missed 2/8 reversed cases, scoring `75%` reversed / `50%` all-4 — separating downstream reasoning errors from audio reading).
  - Swapping only the spoken `yes` to `no` reversed Glimmer's answer on **211 / 248** requests; swapping the synthetic `yes`/`no` bindings reversed **434 / 496** answers.

---

## 6. Perch Taxon Presence & Full 45-Task BEANS-Next Scorecard

- **Tier 2 Taxon Presence (`beans_bridge/taxa/REPORT.md`):** Glimmer mapped Perch 2.0's 14,795 species names into 4 taxonomic groups (birds, amphibians, mammals, insects), encoded prior-adjusted probabilities into 4 continuous word-tagged embeddings (`eagle, frog, dog, bee` vs `none`), and answered 4,940 Yes/No questions from the *same byte-identical vector* per recording:
  - 4-slot complete Yes/No+EOS: **91.56%** equal-task mean.
  - Averaging 1-slot + 4-slot Yes/No logits: **93.37%** (vs published NatureLM T2 **92.30%**, direct arithmetic **93.18%**, paired 95% CI vs arithmetic `[-0.44, +0.84]` pp).
  - Shifting tag identities dropped accuracy to **40.25%** (98.3% agreement with the substituted channel). A novel 2-group 4-way question scored **87.62%** (though only 1 recording had both groups present).
- **Full 45-task BEANS-Next Scorecard (`beans_bridge/results/SCORECARD.md`, 37,718 questions):**
  - Glimmer-focused column vs published **NatureLM-audio v1.1**: **30 higher / 1 tie / 9 lower**.
  - vs published **Tier specialists**: **14 higher / 2 ties / 24 lower** (strongest on **Tier 4**: 4/5 leads — Crow `72.5%`, Giant Otter `73.0%`, Unseen Species `68.0%`, DCASE `48.23%`; direct arithmetic also won those 4).
- **Important negative/control findings retained honestly:**
  - **Call-type limits:** Flight calls dropped from `69.6%` (species names alone) to `59.35%` after adding acoustic notes; 5-label call vocabulary scored `8.30%` macro F1.
  - **Caption control (`beans_bridge/results/CAPTIONS.md`):** Biological captions beat NatureLM's published `1.2` CIDEr×100 (`2.264`), *but* outputting Perch's top species name alone scored `4.89`, and swapping captions between recordings of the same predicted species left the score unchanged — showing the metric did not verify call-specific captioning.

---

## 7. Completed Dec 20 Extensions (All Sealed & Verified)

### 7.1 Implicit Discretization Refuted (`vocabControl` + `vocabWithin`, 90 Held-Out Birdsongs)
- **Within-nearest-token permutation (`beans_bridge/song_vocabulary/within-final.json`, 9,999 draws, 90 songs):** Holding nearest token AND norm fixed (`direction` arm), Glimmer beats within-token permutation at **$p = 0.0001$** (`0.5730` vs `0.5590`, $\Delta = +0.0139$ `[+0.0071, +0.0212]`, 36W/3L/51T, positive in all 3 species). Hard-snapped `token`/`scaled` are pure null ($p = 0.4097$).
- **Snapping & subspace controls (`beans_bridge/song_vocabulary/summary.json`, 816 GPU turns):** Continuous **23D anchor-word subspace (`span`)** achieves the best score overall (**0.5850 F1 / 0.5340 ARI** on 90 validation songs; **0.6062 F1 / 0.5056 ARI** on dev-12), beating hard 1-NN snapping (`token` = `scaled` = `bank` = **0.5394 F1 / 0.4151 ARI**; `primary - scaled` = `+0.0328 F1`, $p_{\text{flip}} = 0.0187$, `+0.0991 ARI`, $p_{\text{flip}} = 0.0087$), while the 6,633-D orthogonal complement (`remainder`) collapses to **0.2651 F1 / 0.0450 ARI** (`span - remainder` = `+0.3199`, $p_{\text{flip}} = 0.00001$).

### 7.2 90 Held-Out Birdsongs Full Confirmation (`beans_bridge/new_songs/summary.json`, `song_internal/`, `angles.json`)
- **Word vs. random orientation (2,766 human syllables, 90 songs):** Frame 1 (`primary` vs `control`) **0.5722 vs 0.3984** (`+0.1738`, $p=0.00001$); Frame 2 disjoint 24-word bank (`alternative` vs `baseline`) **0.5964 vs 0.3211** (`+0.2753`, $p=0.00001$); two-frame average **+0.2245** `[+0.1924, +0.2558]` (79W/3T/8L); chronological **0.6073**; Ward ceiling **0.6565**; raw 1,000-frame free generation stays near zero (`bare` 0.0132, `full` 0.0841).
- **Attention recurrence (`N = 82` eligible clips):** Equal-lag AUC `full/selected` **0.6817** vs `permuted` **0.4970** (`+0.1847`, 81W/1L, $p=0.00001$) and vs `random` **0.6258** (`+0.0560`, 63W/19L, $p=0.00003$).
- **Non-adjacent repeat retrieval (`song_internal/`, 413 separated queries):** `full/selected/thirds` **81.60%** (337/413) vs `random/selected/thirds` **58.84%** vs `permuted` **2.18%** vs `recent` **0.00%**.

### 7.3 Sub-Voronoi Counterfactuals, Top-20 Double Dissociation, $\alpha$ Phase Transition & 16-Head Patching
- **Same Nearest Word, Different Reference (`beans_bridge/same_word_diff_answer/REPORT.md`, 4,000 GPU turns, 100% verified `#1 == ' lake'` across all 202,048 tokens):**
  - **Arm 1 (`word_axes`, $\alpha=0.85$, `r_a, r_b, q_1, q_2` all in `' lake'`):** **147/200 (73.5%)** pairwise both-right vs **0/200** flipped ($p = 1.12 \times 10^{-44}$; single-query `86.5%`, $\Delta = +2.623$, `98.0% > 0`), while exact isometric `random_axes` (`<2.5e-9` cosine diff) collapses to **0/200 (0.0%)** (`+73.5 pp`, 147W/0L). Letter swap: **64.5%** both-right, $\Delta = +2.901$ (`98.5% > 0`).
  - **Arm 2 (ALL 6 slots — all 4 refs + both queries — inside `' lake'`, $\alpha=0.85$):** **26/200 (13.0%)** both-right vs `0/200` flipped ($p=2.98 \times 10^{-8}$), $\Delta = +0.949$ (`95.0% > 0`; swap `17.0%`, $\Delta = +1.018$, `97.5% > 0`) vs `random_axes` **0.0%** ($\Delta = -0.006$).
- **Top-20 + Score-Matched Double Dissociation & $\alpha \in [0.1, 0.9]$ Sweep (`beans_bridge/sub_voronoi_ladder/REPORT.md`, 41,326 GPU passes):**
  - **`vocab_manifold_axes`** (3 orthonormal axes in $U_{256} \cap B_{256}^\perp$) satisfies **ALL 4 RUNGS SIMULTANEOUSLY at $\alpha=0.85$**: 100% Identical Top-1, 100% Ordered Top-5, 100% Ordered Top-20, AND exact matched Top-20 scores (`max |cos(q1,t_m) - cos(q2,t_m)| <= 2.98e-7` Arm 1 / `3.58e-7` Arm 2). Yet Glimmer still distinguishes $q_1$ vs $q_2$: **Arm 1: 20/100 (20.0%) BR vs 1/100 flipped** ($p=2.10\times 10^{-5}$, $\Delta = +0.793$, 88/100 > 0, $p=1.91\times 10^{-15}$) vs `random_axes` **0/100** ($\Delta=+0.015$); **Arm 2 (all 600/600 slots Top-20 score-matched): 7/100 vs 0/100**, $\Delta = +0.307$ (79/100 > 0, $p=4.34\times 10^{-9}$).
  - **Double dissociation:** `word_bundle_axes` breaks Top-20 on 100% and Top-5 on 83% of Arm 1 pairs (2.3× stronger outside-token intrusion) yet collapses to **2/100 BR, $\Delta = +0.036$** (`vocab_manifold - word_bundle` = `+0.757`, $p=1.81\times 10^{-7}$). Proves **Top-K token intrusion is neither necessary nor sufficient**; the LLM reads continuous geometry inside the low-rank native vocabulary manifold ($U_{256}$).
  - **Phase-transition curves ($\alpha \in [0.1, 0.9]$):** `vocab_pca_axes` ignites earliest at $\alpha=0.40$ (reaching `48/100` BR, $\Delta=+1.485$ at `0.90`); `word_axes` stays flat through `0.60` then jumps sharply to `76/100` BR ($\Delta=+2.796$) at `0.90`; `random_axes` stays **0/100 BR ($|\Delta|\le 0.015$)** everywhere.
  - **16 Pure-Text Induction-Head Patching (21,726 GPU passes, `0.00e+00` self-patch & full-donor parity):** Even on 100% Ordered Top-20 + `<3e-7` score-matched `arm1/vocab_manifold_axes/0.85`, patching ONLY the 16 pure-text-selected heads at pos 203 shifts **+0.103 logits** (82% > 0, $p=6.15\times 10^{-11}$) on Query-Swap ($q_1 \leftrightarrow q_2$) and **+0.140 logits** (86% > 0, $p=8.28\times 10^{-14}$) on Label-Swap ($L_a \leftrightarrow L_b$) vs `matched` (`+0.008`/`+0.006`) and `random` (`+0.001`/`-0.000`). On `arm1/word_axes/0.85`: Query-Swap **+0.309** (96% > 0) and Label-Swap **+0.376** (98% > 0). Negative controls (`random_axes/0.85`, `word_axes/0.50`) are dead zero (`+0.000`/`+0.002`).

### 7.4 Generalization Across Domains, Widths, Encoders & Vision
- **Same-Span (`spun`) & Disjoint Words (`other` = `pen/wood/soap/moon`) (`beans_bridge/direct/beans-scores.json`):** Pooled 5-enc `other` **67.33%** (92.7% cosine agree); `spun` **57.00%** (`rigid - spun` = **+10.67 pp** `[+7.0, +14.5]`); SongMAE-only `random` **32.83%** → `rigid` **58.17%** (**+25.33 pp**).
- **4/8/16-Way Scaling (`beans_bridge/direct/species-scores.json`, 1,046 episodes × 3 widths, SongMAE):** 4-way **51.72%** (`+19.5 pp` vs random, `+5.6 pp` vs spun); 8-way **39.39%** (beats cosine `38.15%`, `+8.8 pp` vs spun); 16-way **29.73%** (4.8× chance, cosine `30.40%`, **`+10.8 pp`** vs spun).
- **ESC-50 General Environmental Audio (`beans_bridge/direct/esc-scores.json`, 1,600 episodes × 2 encoders):** SongMAE `38.6% → 51.8% (spun) → 62.1% (rigid)` vs `63.4%` cosine; Dasheng `30.9% → 50.7% (spun) → 60.9% (rigid)` vs `61.8%` cosine. Both beat additive-bias ceilings on every test.
- **Vision — DINOv2-small on CIFAR-10 (`beans_bridge/vision_rotation/scores.json`, 200 disjoint 4-way episodes):** `random` **36.5%** → `spun` **77.0%** → `rigid` **83.0%** (**+46.5 pp** `[+38.5, +54.5]`, 92.5% agree vs `85.5%` cosine ceiling; `other` **83.0%**; `broken` **24.0%**).
- **Zero-Human-Speech Spoken Digits `0–9` (`beans_bridge/spoken_digits/REPORT.md`, 1,300 unconstrained turns, 100% valid + EOS):** Single-slot 10-way **73.60%** (vs `76.0%` polar ceiling, `8.2%` scrambled); **2-slot spoken addition (`A + B`, sums `0–18`)** **60.25%** (matching `60.50%` acoustic-code ceiling, `10.25%` scrambled, `7.0%`/`59.5%` shifted); **2-slot spoken comparison** (byte-identical vectors) **67.75%** (vs `69.25%` nearest→literal).
- **Zero-Semantics Human Paralinguistic Matching (`beans_bridge/paralinguistic/REPORT.md`, 2,880 turns, `<3.7e-9` cosine diff):** Cross-word Speaker (AST) `37.2% → 73.4%` (**+36.3 pp**, `93.1%` agree vs `76.3%` cosine, +42 over truth bias bound); Speaker (HuBERT) `35.9% → 60.9%` (**+25.0 pp**, +22 over truth bound); Cross-speaker Emotion (RAVDESS, HuBERT) `31.3% → 51.3%` (**+20.0 pp**, `89.7%` agree vs `52.2%` cosine, +82 over cosine bound).

### 7.5 Multi-Model & Unquantized (`bf16`) Replication Across 5 Distinct LLM Families (`beans_bridge/multimodel/REPORT.md`)
All 4 classic unquantized `torch.bfloat16` open-weight families (**Qwen2.5-7B-Instruct**, **Llama-3.1-8B-Instruct**, **Mistral-7B-Instruct-v0.3**, **Gemma-2-9B-IT**) passed **`0.00e+00`** exact `input_ids`/`inputs_embeds` and `o_proj` self-patch parity and **replicated every single core finding (5/5 families total with Glimmer 1.5 30B Q4_K)**:
- **BEANS-Next 5-Enc (`n=600`, `cos=69.50%`):** Qwen2.5 `27.0%→66.3%` (+85 over truth bias bound), Llama-3.1 `26.5%→63.5%` (+60), Mistral-7B `26.7%→66.3%` at `1×` (**68.83%** at `3×`, +88 over bound), Gemma-2-9B `53.8%→68.2%` (**92.0%** cosine agree, +30 over nearest bound). SongMAE-only `55.0%–55.7%` across all 4 `bf16` models.
- **Norm-scale law:** **`1×` native median norm ALREADY works in unquantized `bf16`** (`63.5%–68.2%`), and `5×` collapses Gemma-2-9B (`6.33%` vs `68.17%` at `1×`) — proving high-norm amplification is **not** required for unquantized models.
- **Vision CIFAR-10 DINOv2 (`n=200`, `cos=85.50%`):** Mistral-7B `22.5%→85.5%` (**100% of exact cosine ceiling!**), Qwen2.5 `24.0%→83.5%` (`other` `84.5%`), Gemma-2-9B `70.0%→83.5%` (93.0% agree), Llama-3.1 `25.0%→75.0%`.
- **Spilled silent anchor words (`lake/salt/rope/tank`):** Positive on 5/5 models under `rigid` (`37/200` Qwen2.5; `30/200` = **100% of non-EOS continuations** on Llama-3.1; `9/200` Gemma-2; `2/200` Mistral-7B; `560/600` Glimmer) and **`0/200`** under `random` on all 5 models.
- **Strict 100% Ordered Top-20 + `<4e-7` score-matched `vocab_manifold_axes` vs isometric `random_axes`:** Replicates on **5/5 families** ($p \le 2.4\times 10^{-3}$ on all four `bf16` models), peaking on **Gemma-2-9B at 43/100 both-right vs 0 flipped ($p = 2.27\times 10^{-13}$)**, paired $\Delta = +6.749$ (`95% > 0`, `manifold − random = +5.196`, $p = 3.64\times 10^{-17}$).
- **16 Pure-Text Induction Heads carry 61%–85% of full causal shift in `bf16`:** Label-swap `o_proj` patching beats layer/KV-matched controls on BOTH BEANS-Next `rigid` (**84.2%** Qwen2.5, **85.4%** Gemma-2, **74.0%** Mistral-7B, **61.4%** Llama-3.1; all $p \le 2.3\times 10^{-37}$) AND 100%-Top-20-matched `vocab_manifold_axes` (**76.7%** Gemma-2 `+5.085` vs `+0.304`, $p=5.1\times 10^{-25}$; **79.7%** Qwen2.5 $p=6.3\times 10^{-6}$; **76.4%** Mistral-7B $p=4.8\times 10^{-7}$; **60.6%** Llama-3.1 $p=5.0\times 10^{-9}$).
### 7.6 Overnight Suite: ICRL Head-to-Head, Scaling/Base-vs-Instruct, $U_k$ Rank Cliff, TTS 34-Word Capacity & Sealed Glimmer Controls (`beans_bridge/overnight_bf16/REPORT.md`)
All 9 sequential unquantized `bf16` models passed **`0.00e+00`** exact `input_ids`/`inputs_embeds` parity, `_hf_cache` cleaned (`64G` free):
- **Direct Head-to-Head vs. ICRL (`arXiv:2509.17552`, NeurIPS 2025 — `icrl_zeropad`, `icrl_randproj`, `icrl_ot_embed`, `icrl_ot_pca`):** Our **`rigid`** beats the best ICRL baseline by **+22.3 to +58.0 pp on ALL 16 model × dataset cells**:
  - **BEANS-Next (`cos=69.5%`):** best ICRL `27.8%–41.5%` vs **`rigid` `63.2%–68.2%`** (`+26.7` to `+37.7 pp`).
  - **ESC-50 SongMAE (`62.5%`) & Dasheng (`61.2%`):** best ICRL `25.8%–37.8%` vs **`rigid` `56.8%–60.5%`** (`+22.3` to `+32.5 pp`).
  - **CIFAR-10 DINOv2 (`85.5%`):** best ICRL `26.5%–34.5%` vs **`rigid` `80.5%–84.5%`** (**+50.0 to +58.0 pp**).
- **Scaling Law (`0.5B → 7B`, Qwen2.5-Instruct) & Base vs. Instruct (`bf16`):**
  - Sharp emergence from `0.5B` (BEANS `22.2%`, Vision `26.5%`, yet silent anchors **already spill `135/200` vs `0/200`**!) → `1.5B` (`54.7%` BEANS, `68.0%` Vision) → `3B` (`62.7%` / `80.0%`) → `7B` (`66.3%` / `83.5%`).
  - **Not an RLHF/chat-template artifact:** **Qwen2.5-7B Base** (plain completion, zero chat tags) hits **64.33%** BEANS (`48.5%` rand), **74.0%** Vision, **`80/200`** spill; **Llama-3.1-8B Base** hits **45.17%** vs `10.67%` rand (**+34.5 pp**), **53.5%** vs `13.5%` Vision, **`190/200` vs `0/200`** spill.
- **Readable Lexical Manifold Rank ($U_k$ Cliff) & Layerwise Attention Anatomy (`uk_and_layers.json`):**
  - Sub-Voronoi readability peaks at **$U_{64}$–$U_{256}$** (`Gemma-2`: **62/0 BR, $\Delta=+9.38$**, 100% T20; `Mistral`: **51/0 BR, $\Delta=+9.17$**; `Qwen2.5`: **44 BR, $\Delta=+10.95$**; `Llama-3.1`: **29 BR, $\Delta=+1.11$**) and **drops off a cliff above $k = 512\text{–}1024$** (`Qwen2.5` `+5.02→+0.17`, `Llama-3.1` `+0.48→+0.056`).
  - Layerwise peak attention contrast in the 16 pure-text heads (`rigid` vs `random`): **72.1×** on Llama-3.1 (L16), **59.6×** on Qwen2.5 (L22), **17.3×** on Mistral-7B (L19), **2.6×** on Gemma-2 (L28).
- **Multi-Model Spoken Digits Arithmetic (`0–9`) & 4→34-Word Synthetic-TTS Capacity Curve (`speech_multimodel_capacity.json`):**
  - All 4 `bf16` models replicate zero-human-speech spoken arithmetic (`Qwen2.5` **74.2%** single / **58.25%** add / **80.25%** compare; `Llama-3.1` `72.0 / 55.5 / 79.3%`; `Mistral-7B` `72.2 / 51.8 / 79.3%`; `Gemma-2` `70.6 / 49.3 / 78.8%`; scrambled `5.8%–10.3%`).
  - Scaling closed-form rank-$(V-1)$ polar Procrustes from **4 → 10 → 20 → 34 Speech Commands v2 words** tracks the acoustic polar ceiling (`90.0% → 77.5% → 72.0% → 65.9%`) all the way to **34 words** (**62.50%** Llama-3.1, **62.35%** Qwen2.5, **62.34%** Mistral-7B, **56.47%** Gemma-2 vs `0.6%–2.7%` scrambled).
- **Sealed Glimmer Controls (`spoken.md`, `heldReplay`, `clockTest`):**
  - `spoken.md` (35,762 open-response zero-prefix replies, 100% valid + EOS): **91.34%** all-4, **91.15%** all-6 (adding `opposite` & `clock`; 99.0% coherence), and open-response boosts 2-slot rule-switching from `29.8%` → **50.81%** (`+21.0 pp`).
  - `heldReplay` (`song_context`, 450 passes, `0.0` replay error): permuting context drops recurrence AUC by **−0.127** (`−0.173` isolated, $p=10^{-5}$).
  - `clockTest` (`song_counting`, 180 synthetic exact-repeat songs): bare streams collapse (`0.13–0.23`), while clock marks jump to **0.64–0.72** (`0.883` blocks).

### 7.7 Dec 22 Extensions: Zero-Example Unseen-Class Audio Alignment, Canonical 5-Split Maps, Leakage-Free TTA Audit & 50-Way ESC-50
- **Zero-Example Unseen-Class Alignment into Frozen Qwen2.5-7B-Instruct (`beans_bridge/zero_example_align/RESULTS.md` — COMPLETE; Nested Per-Split & 5-Way/2-Way Pair-Alone Follow-Up Running):**
  - **Setup:** Canonical 5 rotating stratified 40/10 ESC-50 splits (`c % 5 == split_id`, 2 unseen classes per coarse category, 2,000 unseen clips, **$n = 50$ classes** statistical unit). Fit closed-form Ridge/Procrustes strictly on the 40 seen classes (real audio), inject **one** unseen-class audio vector into frozen Qwen2.5-7B-Instruct with **zero prompt examples**, and ask which of the 10 unseen classes it is (chance = `10.0%`). All hyperparameters (layer $L^*$, Ridge $\lambda^*$, prompt format, radial scale) chosen strictly on held-out seen classes.
  - **29-Layer Causal Read-Out Window (`phase1_oracle.json`, `0.00e+00` hook parity across `inputs_embeds` and `layers[0..27]`):** Oracle text-vector injection holds at **99–100%** across `L0–L11` and **97% cal** at `L14`, then **plunges to `33%` at `L15` and `9–16%` at `L17–L27`** (MCQ attention routing from `<AUDIO>` completes by layer 15).
  - **Dasheng (`768-D`, Primary — Seen-Selected $L^* = \text{L8}$):**
    - Null/Zero-Audio `10.00%`; Shuffled controls (`5×`): `9.59%–10.43%`.
    - **(a/b) Input Injection (`embed_tokens`):** Qwen Ridge **22.25% raw / 21.35% cal** (`[15.8, 27.3]`, $p = 6.55\times 10^{-6}$ vs shuffled); Procrustes **19.65% raw / 18.20% cal** ($p = 0.0061$).
    - **(c) Mid-Layer Injection (`Ridge → L8`, $L^*$):** **28.60% raw / 30.15% cal** (`[23.2, 37.2]`, Top-3 `59.7%`, `10.0/10` unique classes predicted; **`+20.56 pp`** vs shuffled $p = 1.87\times 10^{-7}$; **`+8.80 pp`** over input Ridge $p = 0.0024$). `Procrustes → L8` hits **20.05% raw / 23.70% cal**. `Ridge → L14` hits **31.50% cal** (`19.70%` raw).
    - **(e) CPU Nearest-Word Lookup (`n=50`):** `Embed` **29.55 ± 4.04%**, `L8` **37.15 ± 4.78%** (per-split nested all-29 CV: `33.40 ± 4.31%`), `L14` **35.90 ± 4.69%**. Frozen Qwen recovers **81%–88%** of CPU lookup (`p = 0.095` at `L8`, `p = 0.44` at `L14`) without surpassing it.
  - **SongMAE (`1536-D`, Replication — Seen-Selected $L^* = \text{L10}$):**
    - Shuffled controls (`5×`): `9.74%–10.31%`; Input Ridge `19.25% raw / 18.25% cal`; Input Procrustes `22.15% raw / 20.70% cal`.
    - **`Ridge → L10` ($L^*$):** **23.85% raw / 26.50% cal** (`[20.9, 32.3]`; **`+16.76 pp`** vs shuffled $p = 7.65\times 10^{-7}$; **`+8.25 pp`** over input Ridge $p = 0.0030$; recovers **87%** of CPU `L10` `30.45%`, $p = 0.49$).
  - **100-Shuffle Null Diagnosis:** 100 unrestricted random permutations average exact **`9.96–10.37% ± 2.0–2.5%`** (95% interval `[6.1, 15.3]%`). Strict derangements (`perm[i] != i`, used in earlier 1-shuffle runs) shift down to **`9.26–9.64%`** due to exact $-\frac{1}{39}$ anti-correlation over 40 seen classes, explaining why a single derangement draw landed at 5–6%.
  - **Per-Split Nested Headline & Hierarchical 10-Way → 5-Way → 2-Way Decomposition (`RESULTS_NESTED_DECOMP.md`, `nested_and_decomp_results.json`, per-clip CSVs saved for all 2,000 clips):**
    - Selecting `(L*(s), λ*(s), scale*(s))` strictly inside each split's 40 seen classes (seen-class Oracle ≥ 80% verified identical `Emb..L14` readable pool on all 5 splits) holds up and improves Dasheng:
    - **Dasheng `nested_qwen_ridge` (headline):** **10-way `32.15 ± 3.28%` cal** (`26.25%` raw; `+21.93 pp` vs shuffled `10.22%`, $p=3.78\times 10^{-8}$; `+8.75 pp` vs per-split `embed` `23.40%`, $p=0.0014$; **92–96% of CPU nested** `34.9%` readable / `33.4%` all-29, $p\ge 0.74$), **5-way category `46.3%`** (`52.6%–55.2%` CPU vs `20.7%` shuffled), **2-way within-category sliced `61.4 ± 2.7%`** ($p=9.79\times 10^{-4}$ vs `50%`), and **dedicated 2-way Qwen on each of the 25 same-category pairs alone: `64.97 ± 3.05%` cal / `61.87 ± 2.65%` raw-bal** ($n=25$ pairs, $p=1.74\times 10^{-4}$ vs `50%`, $p=2.21\times 10^{-5}$ vs shuffled `50.2%`, **+10.62 pp over input `embed` `54.35%`**, $p=9.19\times 10^{-4}$!).
    - **SongMAE `nested_qwen_ridge` (replication):** **10-way `25.75 ± 2.96%` cal** (`22.75%` raw; `91%` of CPU `28.4–28.5%`, vs `9.26%` shuffled $p=7.87\times 10^{-7}$), **5-way `40.8%`** (`43.4–44.1%` CPU), **2-way sliced `60.4 ± 3.0%`** ($p=0.0028$), **2-way pair-alone `60.68 ± 3.17%` raw-bal / `58.60 ± 2.82%` cal** ($p=0.0047 / 0.0093$ vs `50%`, vs `50.1%` shuffled).
    - **2-way controls:** Oracle = `100.0%` cal / `98.0%` raw-bal; Shuffled = `50.1–50.2%`; Null = `50.0%`. Strong within-category acoustic-semantic contrasts (`mouse click vs vacuum cleaner` 100%, `chirping birds vs thunderstorm` 90.6%, `sea waves vs wind` 83.1%, `sneezing vs laughing` 83.1%, `rain vs water drops` 74.4%) are sharply separated while tightly co-occurring twins (`dog vs cat` 50.0%, `breathing vs snoring` 51.2%) remain near chance.
- **Concept-Count Scaling Law & Zero-Real-Audio 300-Concept AudioLDM2 Alignment (`beans_bridge/concept_scaling_tta/RESULTS.md` — ALL 4 STAGES COMPLETE):**
  - **Stage 1 (CPU Real-Audio Concept Scaling at Fixed `N = 400` Clips, 25 subsets × 5 splits):** Holding total clips strictly fixed at `N = 400` (`10×40`, `20×20`, `40×10`), scaling seen concepts `4×` drives **+10.62 pp** on Dasheng (`21.90% → 28.81% → 32.53%`, $p=5.29\times 10^{-4}$; 2w `56.9% → 60.8% → 60.5%`) and **+8.14 pp** on SongMAE (`18.49% → 23.86% → 26.62%`, $p=5.68\times 10^{-3}$; 2w `55.2% → 58.5% → 60.2%`), whereas `4×` more clips at fixed `M = 40` (`400 → 1,600`) adds only `+2.37 pp` ($p=0.142$) / `+1.73 pp` ($p=0.421$). Concept diversity — not clip volume — is the bottleneck.
  - **Stage 2 (True `cvssp/audioldm2` vs AudioLDM1 Audit, Leakage-Free Separate Centering):** True `AudioLDM2Pipeline` nearly doubles 50-way synthetic→real ZS over AudioLDM1: **Dasheng `25.40%`** vs `14.45%` (`+10.95 pp`, $p=8.6\times 10^{-4}$, Top-5 `49.0%`); **SongMAE `25.75%`** vs `15.35%` (`+10.40 pp`, $p=0.0106$, Top-5 `55.4%`). On canonical 40/10 unseen CPU lookup (0 real audio): Dasheng `31.05%` 10w / `64.95%` 2w ($p=0.0014$); SongMAE `23.50%` 10w / `64.85%` 2w ($p=0.0028$).
  - **Stage 3 (300 Strictly Audited Non-ESC-50 AudioLDM2 Concepts, Scaling `M = 40 → 100 → 200 → 300`):** Two-layer exclusion (`391` candidates → lexical blocklist `-17` → Qwen `L8`/`Emb` cosine filter `-74`) leaves **exact 300 non-ESC-50 concepts** (`max cos ≤ 0.3335`, median nearest-ESC-50 `0.193` < ESC-50 internal median `0.236`). On real unseen ESC-50 (leakage-free separate centering, 0 real audio, 0 ESC-50 concepts), Dasheng Procrustes scales monotonically **`20.23% → 27.59% → 31.47% → 34.60 ± 4.39%`** (**`+14.37 pp`**, $p=5.07\times 10^{-6}$; 5w `48.8%`, 2w **`68.30%`** $p=8.15\times 10^{-5}$, 50w `14.05%` vs `1.91%` shuffled) — matching real-audio 40-class Dasheng CPU (`34.90%`). SongMAE scales `17.38% → 19.14% → 21.14% → 23.30%` Procrustes (`23.40%` Ridge, 2w **`68.05%`** $p=2.0\times 10^{-4}$).
  - **Stage 4 (Single Frozen Qwen2.5-7B-Instruct Run at Best Strictly Synthetic-CV Operating Point: `dasheng`, `M=300`, `L11`, `λ=0.1`, `radial_s1.5`, ZERO ESC-50 Peeking, ZERO Real Audio, ZERO Prompt Examples):**
    - **10-Way Unseen:** **`32.50 ± 2.92%` cal** (`[26.9, 38.2]%`, `24.05%` raw) vs `10.02%` 5-shuffle synthetic control (**`+22.48 pp`**, $p=1.87\times 10^{-8}$) — matches real-audio 40-class Qwen (`32.15%`, $\Delta = +0.35$ pp, $p=1.000$).
    - **5-Way Category:** **`47.10 ± 3.17%`** vs `19.87%` shuffled ($p=2.08\times 10^{-8}$; real Qwen `46.25%`).
    - **2-Way Sliced:** **`65.80 ± 2.95%` cal** (`62.57%` raw) vs `50.21%` shuffled ($p=2.4\times 10^{-5}$).
    - **2-Way Pair-Alone (`n=25` pairs, `AB+BA`):** **`66.15 ± 3.42%` cal-bal** (`[59.8, 72.8]%`, $p=1.8\times 10^{-4}$ vs `50%`, $p=1.2\times 10^{-4}$ vs shuffled `50.14%`) and **`65.12 ± 2.95%` raw-bal** ($p=5.1\times 10^{-5}$) — matches/edges real-audio 40-class Qwen (`64.97%` cal / `61.87%` raw).
- **50-Way $K$-Shot ESC-50 Matched-Episode Benchmark (`beans_bridge/esc50_fewshot/`, STOPPED/ARCHIVED, $K \in \{1,2,4,8,16\}$, 15 episodes/$K$):**
  - **Acoustic baselines (`baselines.json`):** Dasheng `1-NN` `26.1% → 55.7%`, `Nearest Centroid` `26.1% → 50.6%`, `LogReg` `30.0% → 74.4%`; SongMAE `1-NN` `24.6% → 52.9%` (`27.7% → 56.6%` centered), `Nearest Centroid` `24.6% → 49.5%` (`27.7% → 51.7%` centered), `LogReg` `29.1% → 68.2%`.
  - **Qwen2.5-7B-Instruct (`bf16`, `1×`, `qwen25_7b_results.json`):** `our_diverse_anchors` scales `3.32% → 15.77%` (Dasheng) / `3.38% → 17.58%` (SongMAE), beating `random_rotation` (`2.1% → 6.0%`), `icrl_ot_embed` (`2.1% → 7.1%`), and `scrambled_extra_labels` (`~2.1%`), while sitting far below encoder `Nearest Centroid` (`~51%`) at 50-way scale. Partial Glimmer-30B (`5×`, `K=1,2,4`: `6.4% → 13.9% → 18.9%`) stopped per user decision (also noting `icrl_ot_embed` was pinned at `1×` under Glimmer's `5×`).
- **Leakage-Free Separate-Centering Synthetic-to-Real Audio Audit (`beans_bridge/tta_alignment/`, AudioLDM1 `cvssp/audioldm-s-full-v2`, 300 synth clips = 6/class):**
  - Separate-centering (each test fold centered strictly by unlabeled real clips from the 4 non-test folds) yields 50-way ZS **14.45%** (Dasheng, `36.4%` Top-5, `35.1%` 5-way macro) and **15.35%** (SongMAE) vs `~51.5%` real 5-fold centroid ceiling.
- **Canonical 5 Rotating 40/10 CPU Fitted Maps (`beans_bridge/icl_alignment/fitted_maps.json`):**
  - `embed_tokens` (`N=1600`): Dasheng Ridge `29.50%` / Procrustes `22.70%`; SongMAE `24.05%` / `23.10%`. `hidden_l14`: Dasheng Ridge `35.75%` Top-1 / `75.35%` Top-3 / `90.90%` Top-5; SongMAE `28.75%`.

---

# Part II — Prior-Art & Novelty Deep Search (Through December 2026)

Conducted independently by **6 deep-search agents** across two model families (**3× Astra `gpt-6.3-astra`** + **3× Neon `gemini-4-neon`**) covering three angles:
- **Angle A:** Training-free geometric rotation into arbitrary LLM word embeddings & orientation sensitivity (including source-code inspection of `ICRL`).
- **Angle B:** Mechanistic interpretability, pure-text-selected induction heads, spilled silent anchor words, and additive-bias contradiction bounds.
- **Angle C:** Audio, bioacoustics, dense birdsong frame injection, and synthetic-TTS speech-to-LLM Procrustes alignment.

## 1. Master Verdict: **NO EXACT MATCH** (Substantial Late-2025 / 2026 Component Neighbors)

All 6 agents independently converged on the same conclusion: **no published paper or preprint through December 2026 reproduces our complete protocols or core geometric discovery**, but **several 2025–2026 papers establish individual building blocks** and sharply narrow which broad claims are defensible.

### What Is ALREADY Taken vs. What Is Genuinely Unclaimed

| Claim | Status | Closest Precedent(s) |
|---|---|---|
| Training-free continuous audio embedding injection into a frozen text LLM | **ALREADY TAKEN** | **ICRL** (Zhang et al., NeurIPS 2025, `arXiv:2509.17552`, App. F.4 Table 11) |
| Closed-form orthogonal Procrustes into a frozen LLM's embedding/hidden space (+ random-rotation control) | **ALREADY TAKEN** | **StateBridge** (COLM 2026, `2608.13317`), **Plato's Key** (Nov 2026), **Kielian et al.** (Nov 2026, `2611.36942`), **Catalan** (Dec 2026, `2612.22508`), **Rotate2Think** (Jun 2026, `2606.09873`) |
| Frozen text-LLM induction heads reading continuous injected speech / multimodal embeddings | **ALREADY TAKEN** | **Fedorchenko & Alumäe** (Nov 2026, `2611.24721`, SLAM-ASR), **Huang et al.** (ICML 2026, `2601.20796`), **Pouw et al.** (2026, `2604.06356`) |
| Mapping non-text inputs onto semantically unrelated LLM words for frozen-LLM ICL | **PARTIAL** (trained + discrete) | **LQAE** (Liu et al., NeurIPS 2023, `2302.00902`), **SPAE** (NeurIPS 2023, `2306.17842`) |
| High-norm continuous vectors natively decoded by frozen LLMs | **ALREADY TAKEN** | **Zeng & Tan** (ACL 2026, `2026.acl-long.1717`) |
| Continuous weighted mixtures of frozen LLM token embeddings for audio | **PARTIAL** (trained) | **C-Gate / ConvexLLM** (2026, `2606.09366`, `2610.23539`), **LPR** (`2610.11159`) |
| **Semantic-free, arbitrary-word Procrustes (`lake/salt/rope/tank`) holding ALL pairwise cosines strictly constant (`<1e-7`) $\to$ +34.5 pp jump** | **UNCLAIMED (NOVEL)** | All prior Procrustes papers require semantically paired anchors; ICRL uses non-isometric affine moment matching (`s_j x_j + b_j`) |
| **Deterministic contradiction-pair impossibility certificate against fixed additive logit calibration (`<=361/598` vs `404/598`)** | **UNCLAIMED (NOVEL)** | Prior calibration work (PriDe `2309.03882`, contextual calibration) estimates shifts rather than proving family-wide infeasibility |
| **Spontaneous "spilled silent anchor words" (`560/560`) + lossless 100% Voronoi capture (`102,000/102,000` frames, 51.8% intra-word variance retained)** | **UNCLAIMED (NOVEL)** | Trained projectors stay in non-lexical cones (Shukor & Cord 2024; Schwettmann 2023); LQAE discretizes via trained VQ-VAE |
| **Pure-text-selected induction heads causally modulated by isometric rigid rotation on continuous audio (zero multimodal training)** | **UNCLAIMED (NOVEL)** | SLAM-ASR uses a trained ASR projector; Huang et al. use trained VLMs; neither isolates isometric orientation as the causal gate |
| **4–6 word synthetic-TTS $\to$ HuBERT $\to$ Procrustes $\to$ frozen LLM word embeddings for multi-task human speech reasoning & 2-slot rule switching** | **UNCLAIMED (NOVEL)** | Direct constructive counterpoint to **Kielian et al.** (Nov 2026, `2611.36942`), which reported 0.00% success for closed-form speech bridges without real audio |
| **Dense, lossless, arbitrarily anchored unlabeled birdsong frame-stream injection (`1,000 × 5 ms`) + internal attention recurrence vs overt timestamp dissociation** | **UNCLAIMED (NOVEL)** | FinchGPT (`2502.00344`) trains on discrete syllable text; Teng et al. (`2509.18412`) / TweetyBERT / SongMAE use no LLM |

---

## 2. Dissection of the Closest Prior-Art Papers

### Critical Tier (Must Cite Prominently)

1. **ICRL — *Can LLMs Reason Over Non-Text Modalities in a Training-Free Manner?*** (Tianle Zhang et al., NeurIPS 2025, [arXiv:2509.17552](https://arxiv.org/abs/2509.17552), repo `ztlmememe/LLMxFM_ICRL`)
   - *Code-level audit (all 100 Python files inspected):* Injects frozen `wav2vec2` (App. F.4 Table 11: ESC-50, VGGSound), ViT, and molecular embeddings into frozen LLaMA-3-70B without training. **Crucial finding:** ICRL does **not** use orthogonal Procrustes, Sinkhorn, or SVD alignment. Its `OT-Embed` / `OT-PCA` implementation (`chemistry/utils/utils.py`, `AU_trainer_pca_OT_icl.py`) is **coordinatewise affine moment matching** ($T(x)_j = s_j x_j + b_j$) against marginal statistics of domain/PCA token IDs. This alters pairwise cosines and cannot isolate pure rigid orientation from scaling, translation, or geometry distortion.
2. **Are All Models Multimodal? Linear Bridges Connect Frozen Models Within, Not Outside, Their Training Subspaces** (Gregory Kielian et al., Nov 27, 2026, [arXiv:2611.36942](https://arxiv.org/abs/2611.36942))
   - Compares closed-form least-squares, orthogonal Procrustes (+ radius scalar), and Haar-random orthogonal maps for cross-LLM vocabulary transplantation using tens of thousands of *semantically shared* tokens, and evaluates speech-to-LLM linear bridges. Crucially finds closed-form bridges fit without real audio fail (`0.00%` utterances `<50%` WER). Our arbitrary-word ICL control and synthetic-TTS 4–6 word speech bridge provide a sharp refinement/counterexample in the relational and closed-vocabulary regimes.
3. **Borrowing Another Model's Eyes: Zero-Shot Cross-Modal Transfer to Text-Only LLMs** (Adrian Catalan, Dec 14, 2026, [arXiv:2612.22508](https://arxiv.org/abs/2612.22508))
   - Fits centered orthogonal Procrustes + global scale on 825 *semantically matched* factual text pairs between a frozen VLM donor and a frozen text-only LLM recipient (injecting at an intermediate hidden layer), explicitly comparing against a random orthogonal control (`39.0%` vs `<7%`). Eliminates broad claims of being the "first fitted-vs-random rotation control," but requires semantic factual pairs and a multimodal donor — no arbitrary unrelated words and no fixed within-episode cosine matrix.
4. **StateBridge: Training-Free Hidden-State Alignment for Latent Communication in LLM Multi-Agent Systems** (Yanwen Peng et al., COLM 2026, [arXiv:2608.13317](https://arxiv.org/abs/2608.13317))
   - Uses closed-form orthogonal Procrustes + norm calibration + vocabulary anchoring to inject one LLM's final hidden states into another frozen LLM's input embeddings. Establishes the abstract Procrustes-to-input-embedding pipeline for LLM-to-LLM text transfer, but relies on linguistic correspondence rather than arbitrary acoustic anchors or sensory streams.
5. **Induction Head Origins of SLAM-ASR Speech Recognition Models** (Artem Fedorchenko & Tanel Alumäe, Nov 2026, [arXiv:2611.24721](https://arxiv.org/abs/2611.24721))
   - Mechanistically proves that a frozen LLM's pre-existing text induction heads are causally repurposed to read continuous injected speech embeddings in SLAM-ASR. **Key delta:** SLAM-ASR uses a *supervised trained* ASR projector for transcription; no zero-training arbitrary-word Procrustes, no few-shot label-binding swap patching, and no isometric orientation control gating those heads.
6. **Dissecting Multimodal In-Context Learning** (Yiran Huang et al., ICML 2026 Spotlight, [arXiv:2601.20796](https://arxiv.org/abs/2601.20796)) & **In-Context Learning in Speech Language Models** (Charlotte Pouw et al., Apr 2026, [arXiv:2604.06356](https://arxiv.org/abs/2604.06356))
   - Huang et al. show VLM multimodal ICL inherits induction-style circuits from text pretraining (via trained VLMs / synthetic transformers and head knockout). Pouw et al. show causal induction heads in SpiritLM (discrete speech tokens). Neither tests pure-text-selected heads patched counterfactually onto continuous audio inside a frozen text-only LLM with an isometric orientation control.

### Secondary Important Neighbors

- **Plato's Key** (Vivien Cheng et al., Stanford Hazy Research, Nov 25, 2026, [blog](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)) — LLM-to-LLM mid-layer factual Procrustes + scale.
- **Platonic Reasoning** (Randall Balestriero & Yann LeCun, Nov 30, 2026, [arXiv:2611.41696](https://arxiv.org/abs/2611.41696)) — Trains a text-only Platonic JEPA and aligns frozen encoders via ~10 *semantically paired* examples; frozen LLM ICL reader consumes retrieved text descriptions.
- **Rotate2Think** (Aditya Sharma et al., Jun 2026, [arXiv:2606.09873](https://arxiv.org/abs/2606.09873)) — Training-free intra-LLM orthogonal Procrustes rotating prompt embeddings into the reasoning cone and injecting directly into the token stream.
- **PORTAL** (Fabian Gröger et al., NeurIPS 2026, [arXiv:2610.18598](https://arxiv.org/abs/2610.18598)) — Closed-form Gaussian OT Stage-1 VLM projector initialization (still followed by full Stage-2 SFT).
- **Frozen LLMs are Native Decoders for High-Norm Semantic Vectors** (Yunsheng Zeng & Yongmei Tan, ACL 2026, [ACL Anthology](https://aclanthology.org/2026.acl-long.1717/)) — Proves elevated $L_2$ norm is causally necessary for frozen LLMs to decode injected continuous vectors (contextualizes our 5× norm multiplier).
- **C-Gate / ConvexLLM** (Ming-Hao Hsu et al., NeurIPS 2026 `2606.09366` & Oct 2026 `2610.23539`) & **LPR** (`2610.11159`) — Trained routers mapping speech frames to convex combinations of frozen LLM token embeddings.
- **DirectSpeech2LLM** (Oct 2026, `2610.08085`), **TASU** (Nov 2025, `2511.03310`), **Wav2Prompt** (ACL 2024, `2406.00522`), **Tiny-Align** (2024, `2411.13766`), **Chung et al.** (NeurIPS 2018, `1805.07467`) — Prior learned/static speech-to-token-embedding alignment methods.
- **LQAE** (NeurIPS 2023, `2302.00902`), **SPAE** (NeurIPS 2023, `2306.17842`), **Latent Space Translation** (Maiorca et al., NeurIPS 2023, `2311.00664`), **Relative Representations** (ICLR 2023, `2209.15430`), **ASIF** (NeurIPS 2023, `2210.01738`), **Vector-ICL** (ICLR 2025, `2410.05629`), **vec2vec** (`2505.12540`), **GeoWarP** (Schnaus & Isola et al., Oct 2026, `2610.09411`), **Shukor & Cord** (NeurIPS 2024, `2405.16700`), **Schwettmann et al.** (ICCV 2023, `2308.01544`), **Song et al.** (2025, `2408.09503`), **LatentLens** (ICML 2026, `2602.00462`), **InSPEcT** (ACL 2025 Findings), **PriDe** (ICLR 2024, `2309.03882`), **Yin & Steinhardt** (ICML 2025, `2502.14010`).
- **Bioacoustics:** **BEANS-Next & ROOTS** (Oct 2026, `2610.10663`), **NatureLM-audio** (`2411.07186`), **Perch 2.0** (`2508.04665`), **FinchGPT** (`2502.00344`), **Teng et al.** (`2509.18412`), **TweetyBERT** (2025), **SongMAE** (Vengrovski & Gardner, 2025/2026), **Training-Free Omni** (`2609.04242`), **PAT** (NAACL 2025, `2410.15062`).

---

## 3. Top Reviewer Red Flags & Recommended Paper Positioning

1. **"This is just ICRL + StateBridge / Catalan / Kielian."**
   - *Counter:* Emphasize **semantic-free arbitrary anchors** (`lake/salt/rope/tank`) + **strict pairwise-cosine isometry** (`< 10⁻⁷`). Every prior Procrustes paper uses semantically paired correspondences; ICRL uses non-isometric affine moment matching on domain tokens.
2. **"SLAM-ASR (`2611.24721`) and Huang et al. (`2601.20796`) already showed text induction heads read audio/multimodal vectors."**
   - *Counter:* Both use **trained** multimodal projectors/models. We show **isometric rigid orientation** into arbitrary word space causally modulates pure-text-selected copying heads in a **frozen text-only LLM** with zero multimodal training.
3. **"Implicit Discretization" (Highest-priority remaining control to run):**
   - Because 100% of rotated frames land inside the 24 anchor Voronoi cells and Glimmer spills `lake`/`salt`/`rope`/`tank`, reviewers will ask whether the LLM actually uses the ~52% continuous intra-word variance or simply snaps each vector to its nearest discrete anchor word. Running `vocabControl` / `vocabWithin` directly resolves this.
4. **"Why route through a 30B LLM when exact cosine gets 69.5%?"**
   - *Counter:* Frame the 5-sound task as a **controlled mechanistic probe**, not a nearest-neighbor replacement. The 69.5% exact cosine ceiling is a *feature*: it certifies that rigid orientation lets a frozen text-only LLM recover **97.4% of the available encoder fidelity** (`33.2% → 67.7%`) with zero training, which then enables multi-task and compositional reasoning (e.g., the 4-task speech map and 2-slot rule-switching tests) that argmax cosine cannot perform.
