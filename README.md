# Audio Word-Space Rotation (`audio-wordspace-rotation`)

**Private Research Repository — Do Not Share Publicly**

Training-free geometric alignment of frozen audio encoder representations (`SongMAE`, `AVES`, `BirdAVES`, `Dasheng`, `Perch 2.0`, `HuBERT`) directly into the input embedding space of a frozen 30B text-only LLM (`Meta Muse Glimmer 1.5 30B`), with **zero training, zero fine-tuning, and zero learned adapters**.

👉 **Start here:** Read [FINDINGS.md](FINDINGS.md) for the complete experimental findings, headline numbers, and our cross-verified 6-agent prior-art & novelty audit (through December 2026).

---

## Key Results at a Glance

| Study | Core Result | Detailed Report |
|---|---|---|
| **5-Sound Isometric Rotation** | Rotating 5 audio vectors from random coordinates toward 4 arbitrary unrelated words (`lake, salt, rope, tank`) — holding **all 10 pairwise cosines strictly identical (`< 1e-7`)** — raises frozen-LLM 4-way accuracy from **33.2% → 67.7%** (97.4% of the 69.5% exact cosine ceiling; SongMAE alone **58.2%** vs 59.0% ceiling). | [`beans_bridge/question/REPORT.md`](beans_bridge/question/REPORT.md) |
| **Additive-Bias Impossibility Proof** | 237 disjoint contradictory trial pairs certify that **no fixed additive letter/position logit shift** can push random coordinates past **361/598**, vs **404/598** observed after rotation. | [`beans_bridge/limits/README.md`](beans_bridge/limits/README.md) · [`beans_bridge/proof/README.md`](beans_bridge/proof/README.md) |
| **Spilled Anchor Words & Induction Heads** | On continuations, Glimmer spontaneously outputs `lake/salt/rope/tank` **560/560** times. Patching **16 pure-text-selected copying heads** causally steers audio answers (**79.7%** on closest-sound swaps), and word-space rotation strengthens their binding contrast. | [`beans_bridge/heads/REPORT.md`](beans_bridge/heads/REPORT.md) |
| **Unlabeled Birdsong Frame Injection** | Rotating 1,000 `SongMAE` frames/song onto 24 arbitrary words via a lossless (`< 8.5e-8` invertible) isometry places **102,000 / 102,000** frames nearest one of the 24 words (keeping 51.8% intra-word variance). Free timestamping fails (`0.025–0.150` F1), yet internal attention tracks repeats (**0.626 AUC**, **46/58** non-adjacent repeat jumps) and scrambled segment grouping hits **0.547 vs 0.324 F1**. | [`beans_bridge/syllables/REPORT.md`](beans_bridge/syllables/REPORT.md) · [`beans_bridge/song_vocabulary/GEOMETRY.md`](beans_bridge/song_vocabulary/GEOMETRY.md) · [`beans_bridge/song_attention/REPORT.md`](beans_bridge/song_attention/REPORT.md) · [`beans_bridge/song_groups/REPORT.md`](beans_bridge/song_groups/REPORT.md) |
| **Synthetic-TTS Speech Bridge** | Fitting Procrustes on just **4 robotic eSpeak NG clips** (`up/right/down/left`) in `HuBERT` space generalizes to **1,639 real human speakers**, getting all 4 downstream tasks right on **91.40%** (vs 91.58% nearest-prototype ceiling). Two-slot 6-word rule-switching hits **73.39%** usual rule (`211/248` reversals on spoken `yes`→`no`). | [`beans_bridge/native/REPORT.md`](beans_bridge/native/REPORT.md) · [`beans_bridge/switch/REPORT.md`](beans_bridge/switch/REPORT.md) |
| **BEANS-Next 45-Task Scorecard & Presence** | Two-prompt Perch taxon presence reaches **93.37%** (vs NatureLM T2 `92.30%`, arithmetic `93.18%`); full 37,718-question scorecard beats NatureLM v1.1 on **30/40** tasks (+1 tie). | [`beans_bridge/taxa/REPORT.md`](beans_bridge/taxa/REPORT.md) · [`beans_bridge/results/SCORECARD.md`](beans_bridge/results/SCORECARD.md) |

---

## Repository Organization

```text
.
├── README.md                          # This overview and directory guide
├── FINDINGS.md                        # Full experimental synthesis + 6-agent prior-art & novelty audit
├── .gitignore                         # Excludes model weights, audio corpora, caches, and build outputs
├── beans_bridge/                      # Main frozen-LLM geometric alignment codebase & protocols
│   ├── README.md                      # Study overview & local runner guide
│   ├── METHOD.md                      # Mathematical derivation of projection + Procrustes rotation
│   ├── STATUS.md                      # Chronological lab log & queued follow-up experiments
│   ├── isometry/ & one_song/ & kit/   # Standalone NumPy/SciPy rotation & one-song verification code
│   ├── question/ & orient/ & span/    # 5-sound 4-way controlled rotation experiments
│   ├── proof/ & limits/               # Offline replay & deterministic additive-bias contradiction bound
│   ├── heads/ & rotor/                # Pure-text induction head selection & activation patching
│   ├── syllables/ & song_*/           # 1,000-frame SongMAE birdsong injection, attention, & vocabulary geometry
│   ├── native/ & switch/ & compass/   # Synthetic-TTS HuBERT speech bridge & compositional rule switching
│   ├── taxa/ & sparse/ & results/     # Perch species-vocabulary presence & 45-task BEANS-Next scorecard
│   ├── docs/                          # Frozen pre-registration protocols & position notes
│   └── tools/                         # Custom C++ llama.cpp continuous-embedding hooks & Python launchers
└── experiments/
    ├── early_beans/                   # Earlier BEANS probing, gap, presence, tier4, and energy studies
    └── songmae_latent_trace/          # Earlier SongMAE latent-trace studies & exploratory scripts
```

## Notes on Large Artifacts (Excluded from Git)

Model checkpoints (`.gguf`, `.pth`, `.onnx`), raw audio corpora (`.wav`, `.flac`), large intermediate embedding caches (`.npz`, `.npy`, `beans_bridge/cache/`), compiled shared libraries (`.so`, `tools/build/`), and vendor checkouts (`llama.cpp`, `onnxruntime`) are intentionally excluded via `.gitignore`. All `.sha256` verification manifests, scripts, C++ hook sources, and compact result tables are tracked for full provenance.
