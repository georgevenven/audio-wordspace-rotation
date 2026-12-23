# Overnight Experimental Protocol — `overnight_dec23` (Pre-Registered Lock)

- **Locked at:** `2026-12-23 01:52 PST` (committed and pushed **before** any new test or evaluation)
- **Hard schedule:** Stop starting new jobs at `08:51 PST` (Hour 7) and proceed directly to Job 8 (`MORNING.md`). Hard completion by `09:51 PST` (Hour 8).
- **Output directory:** `beans_bridge/overnight_dec23/` (earlier results untouched; mirrored cleanly to `audio-wordspace-rotation/beans_bridge/overnight_dec23/`).

---

## 1. Locked Primary Recipe (Do Not Alter After Viewing Real Test Results)

| Component | Locked Primary Choice | Secondary / Reference Comparators |
|---|---|---|
| **Audio Encoder** | Frozen **Dasheng** (`768-D`, temporal mean-pool, L2-normalized) | Frozen **SongMAE** (`1536-D`, if time allows) |
| **Alignment Map** | **Centered Orthogonal Procrustes** (+ target-layer mean & radial scale) | Ridge regression (CPU scaling/comparison only; never substituted as primary) |
| **Training Concepts** | **Job 1 Cleaned ~300 AudioLDM2 synthetic concepts** (zero real audio, zero test-class synonyms or acoustic lookalikes) | Old 300 concepts, same-size random removals, Job 6 scaled 600–1,000 concepts |
| **Layer & Scale Selection** | Selected **independently per LLM strictly on held-out synthetic concepts** (5-fold synthetic CV within the LLM's synthetic-Oracle readable layer window `Oracle >= 80%`) | Input-layer (`embed_tokens`) injection, CPU nearest-word lookup |
| **Centering (Primary)** | **Mode (b) — Cross-dataset unlabeled real centering:** center test clips using ONLY the mean of unlabeled real clips from the **OTHER** dataset (zero test-dataset clips) | Mode (a) same-dataset other-classes unlabeled mean; Mode (c) **synthetic mean only** (the **only** mode labeled *"zero real audio"*) |
| **Primary Metric** | **Null-prior-calibrated 10-way Top-1 accuracy** on real unseen classes excluded from the fit (10-way MCQ with balanced cyclic option orders; null bias estimated strictly from empty/no-audio prompt) | Raw uncalibrated 10-way Top-1, 5-way coarse category, 2-way within-category (sliced & pair-alone where defined), Top-3, Mean Rank |

---

## 2. Hard Methodological & Reporting Rules

1. **Zero real-data tuning:** Never tune layer, scale, recipe, or filter cutoffs on real test audio or real test labels. All choices use synthetic concepts only.
2. **Statistical unit is classes (not clips):** Every accuracy estimate reports mean across classes (`n = 50` on ESC-50; `n = K` classes on Dataset 2; `n = 25` pairs for ESC-50 2-way), **class-level 95% bootstrap CI** (10,000 resamples of classes/pairs), **both raw and calibrated scores**, exact **chance**, and **$n$**.
3. **No misleading equivalence claims:** Report every arm, including failed arms. Never call `p > 0.05` a "match" — always report the point difference $\Delta$ and its 95% CI.
4. **Full auditability:** Save per-clip prediction CSVs for every condition and verify every number in `MORNING.md` directly against per-clip CSVs.
5. **Resource & git hygiene:** Single GPU lock (`/tmp/beans_bridge_gpu.lock`); verify free disk before every download (`>= 20 GB` free maintained; wipe temporary HF model caches & raw WAVs immediately after encoding); commit and push after **every** job; never commit audio, weights, caches, or large `.npz` files.
6. **Stuck-job safeguard:** If any job stalls for 30 minutes, log the cause, execute the pre-registered fallback, or advance to the next job.

---

## 3. Pre-Registered Specifications Per Job

### Job 1 — Clean the 300 Synthetic Concepts (CPU)
Starting from `beans_bridge/concept_scaling_tta/concepts_300_audited.json` (300 concepts, 1,200 AudioLDM2 clips already encoded in `audioldm2_300concepts_feats.npz`) and synthetic ESC-50 prototypes (`audioldm2_esc50_feats.npz` — **never** real ESC-50 audio):
1. **(a) Explicit named removals:** `wild boar grunting`, `throat clearing`, `blowing nose`, `metronome beat`, `pendulum swinging`, `telephone ringing`, `oven timer dinging`, `whimpering`, `magpie chattering`, `creek babbling`, `coyote yipping`.
2. **(b) Conservative synonym / close-relative / sound-alike manual + lexical audit:** Remove every additional concept that shares a clear acoustic mechanism, close biological/physical relative, or obvious sound-alike relationship with any of the 50 ESC-50 classes (logged with exact matched ESC-50 class and reason).
3. **(c) Pre-registered synthetic-acoustic filter (locked BEFORE evaluating accuracy):** Compute centered Dasheng cosine similarity between each surviving synthetic concept prototype and all 50 **synthetic** ESC-50 prototypes (`audioldm2_esc50_feats.npz`, centered strictly by synthetic means — zero real ESC-50 audio). *Pre-evaluation calibration amendment (logged before computing any accuracy):* inspecting the synthetic-only distribution revealed that even unrelated ESC-50 synthetic prototypes have internal nearest-neighbor median cosine `0.636` (75th pct `0.738`), so `0.50` would remove 70% of unrelated concepts (`n=63`). We therefore lock the primary Step (c) cutoff at **`max_synth_dasheng_cos > 0.70` OR top 15% closest surviving concepts** (above the synthetic ESC-50 internal median `0.636`), and also report the extreme `cos <= 0.50` (`n=63`) subset as a secondary sensitivity row.
4. **CPU evaluation & random-removal control:** Refit centered orthogonal Procrustes (and Ridge as secondary) on CPU and compare: (i) old 300 concepts, (ii) Job 1 cleaned concepts, and (iii) **25 random removals of the exact same count** removed in (a)+(b)+(c).

### Job 2 — Second Dataset (`FSD50K` eval; Fallback `UrbanSound8K`)
- **Primary target:** **FSD50K eval set** (Zenodo/HF). Filter to single clear leaf-label clips (clips whose ground-truth AudioSet ontology labels have exactly one leaf label / unambiguous single label), keep classes with **at least 20 clips** (cap or use all eval clips per class, log exact counts).
- Partition eligible classes into fixed disjoint **10-way test groups** using `seed = 20261223` (push exact group list & class counts **before** any scoring!).
- For each 10-way group independently, apply the exact Job 1 exclusion rule: drop any synthetic training concept that matches, is a synonym/relative of, or sounds acoustically close (in synthetic Dasheng space, if synthetic group prototypes are generated, plus strict lexical/Qwen-cosine filter) to any of that group's 10 classes, then refit.
- **Fallback (if FSD50K download/extraction stalls > 30 min or disk/bandwidth blocks it):** **UrbanSound8K** (explicitly documenting that it has only 10 classes = 1 group, `n = 10` classes).

### Job 3 — Real-Audio Centering Audit (CPU)
Compare all three centering modes on ESC-50 and Dataset 2 under the Job 1 cleaned Procrustes map:
- **(a) Current/same-dataset:** unlabeled real clips from other classes in the same dataset (e.g., other 40 classes on ESC-50; other groups on Dataset 2).
- **(b) Primary (`cross_dataset_unlabeled`):** mean of unlabeled real clips from the **OTHER** dataset (Dataset 2 mean for ESC-50; ESC-50 mean for Dataset 2).
- **(c) Strict zero-real-audio (`synth_only`):** subtract synthetic training mean `mu_synth` only (zero real audio used anywhere). **Only (c) is labeled "zero real audio".**

### Job 4 — Main GPU Test (`Qwen2.5-7B-Instruct` & `Llama-3.1-8B-Instruct`; Fallback `Mistral-7B-Instruct-v0.3`)
- Run the locked primary recipe (Dasheng, orthogonal Procrustes, cleaned concepts, per-LLM synthetic-CV selected layer $L^*$ and scale, Mode (b) primary centering + Mode (c) zero-real-audio reported alongside) **once** on **ESC-50** and **Dataset 2**.
- Required arms per `(LLM, Dataset)`:
  1. Primary mid-layer Procrustes (Mode (b) primary + Mode (c) zero-real-audio)
  2. Same-category pairs (2-way sliced & pair-alone where defined, e.g., ESC-50 25 pairs and any same-parent FSD50K pairs)
  3. 5 independent name-shuffle controls
  4. No-audio (null) control
  5. Text Oracle at $L^*$ and `embed_tokens`
  6. CPU nearest-word lookup at $L^*$ and `embed_tokens`
  7. Input-layer (`embed_tokens`) injection
- Repeat with **SongMAE** if time allows within the 7-hour budget. Do not alter the recipe after seeing results.

### Job 5 — References
On the **exact same questions** (ESC-50 5 rotating 10-way splits + 25 pairs; Dataset 2 fixed 10-way groups):
1. **CLAP zero-shot** (`laion/larger_clap_general` via HuggingFace `transformers`).
2. **Real-labeled-audio fitted Procrustes map** (fit on held-out real classes of the same dataset — 40 seen classes on ESC-50, other groups on Dataset 2 — evaluated via CPU lookup and/or Qwen).

### Job 6 — Scale Synthetic Concepts to ~1,000 (Stop at 600 if Time Is Short)
- Curate and generate enough new AudioLDM2 concepts (4 clips/concept, across varied acoustic domains) so ~1,000 survive the strict Job 1 filters against ESC-50 (and audited per Dataset 2 group).
- On CPU, compute scaling curves at `M ∈ {40, 100, 200, 300, 600, 1000}` (20 random subsets each for `< max`, full set at `max`) for **Dasheng & SongMAE**, **Procrustes & Ridge** (under Mode (b) primary & Mode (c) zero-real-audio).
- Run **one frozen Qwen2.5-7B evaluation at the max** using the locked primary recipe. (If remaining time before Hour 7 is tight, cap at `600` and log cleanly.)

### Job 7 — Exploratory Semantic Meaning Probes (Qwen2.5-7B)
On unseen real ESC-50 clips (single injected audio vector, zero examples, locked primary recipe):
- Ask 4 implied-meaning yes/no questions:
  1. *"Is this sound made by a living thing?"*
  2. *"Is this sound made by a machine?"*
  3. *"Would you usually hear this sound indoors?"*
  4. *"Is this sound usually dangerous or a warning of danger?"*
- **Answer key:** Qwen2.5-7B's own text-only answer when given the true class name as text.
- **Comparators:** (a) CPU nearest-word lookup → feed predicted word as text to Qwen, (b) 5-shuffle synthetic map, (c) no-audio baseline.
- Also elicit a **free-form open-ended name** for every clip and save every raw response to CSV.

### Job 8 — Morning Report (`MORNING.md`)
Write a strict 1-page `MORNING.md` answering all 5 required questions, with every number programmatically cross-checked against per-clip CSVs, push to `origin/main`, and stop.
