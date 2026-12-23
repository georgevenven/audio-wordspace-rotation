# ICML Research Roadmap & TODO

Prioritized checklist to turn the current findings ([FINDINGS.md](FINDINGS.md)) into a bulletproof ICML paper. Ordered from lowest-friction / highest-leverage controls first to multi-model replication last.

---

## Priority 1 — Completed Glimmer 1.5 30B Runs (ALL DONE!)

- [x] **Grade the 90 held-out birdsongs (SEALED):** Word orientation beats random by `+0.174` to `+0.275` F1 (`primary` 0.5722, `alternative` 0.5964, `chronological` 0.6073 vs `control` 0.3984 / `baseline` 0.3211 / `printed` 0.3375; `ward` 0.6565); equal-lag attention AUC `0.6817` vs `0.4970` shuffled (81W/1L); separated repeat retrieval `81.60%` vs `58.84%` random.
- [x] **`vocabWithin` + `vocabControl` (SEALED, 816 GPU turns + 9,999 perms):** Refutes implicit discretization at **$p = 0.0001$**; continuous 23D `span` (**0.5850 F1 / 0.5340 ARI**) beats hard 1-NN snapping (**0.5394 / 0.4151**) while orthogonal `remainder` collapses (**0.2651 / 0.0450**).
- [x] **Same-Word Different-Answer Counterfactuals (`same_word_diff_answer/`, 4,000 turns):** Arm 1 `73.5%` both-right vs `0.0%` isometric random/snapped ($p=1.12\times 10^{-44}$); Arm 2 (all 6 slots in `' lake'`) `13.0%` both-right, $\Delta=+0.949$ (`95% > 0`).
- [x] **Top-20 Equivalence Ladder, $\alpha \in [0.1, 0.9]$ Sweep & 16-Head Patching (`sub_voronoi_ladder/`, 41,326 passes):** Refutes even **100% Ordered Top-20 + `<3.6e-7` score-matched** decoding via `vocab_manifold_axes` (Arm 1: `20% BR`, $\Delta=+0.793$, $p=1.91\times 10^{-15}$; double dissociation vs `word_bundle_axes` `2% BR`, $\Delta=+0.036$); 16 pure-text heads causally shift `+0.103` (Query-Swap) & `+0.140` (Label-Swap) even on Top-20-matched pairs (`0.00e+00` C++ parity).
- [x] **`direct.md` Generalization Sweeps (SEALED):** Same-span `spun` vs `rigid` (`+10.7 pp` BEANS, `+10.3 pp` ESC-50 SongMAE, `+10.2 pp` ESC-50 Dasheng); disjoint words `other` (`67.3%`); 4/8/16-way scaling (`rigid - spun` grows `+5.6 → +8.8 → +10.8 pp`; 16-way `29.7%` = 4.8× chance).
- [x] **Non-Bioacoustic Audio & Speech Benchmarks (DONE):** Spoken Digits `0–9` via synthetic eSpeak TTS (`73.6%` 10-way, **60.25%** 2-slot spoken addition matching `60.50%` ceiling, `67.75%` comparison); Paralinguistic 4-way Speaker (AST `37.2%→73.4%`, HuBERT `35.9%→60.9%`) & Emotion (RAVDESS `31.3%→51.3%`).
- [x] **Vision Sanity Check (`vision_rotation/`, DONE):** Frozen `DINOv2-small` on CIFAR-10 (`n=200`): `36.5%` random → `77.0%` spun → **83.0%** rigid (**+46.5 pp**, 92.5% agree vs `85.5%` cosine ceiling; `other` `83.0%`).
- [x] **Sealed Glimmer Controls (`heldReplay`, `clockTest`, `spoken.md` — ALL DONE):** `spoken.md` (35,762 open-response replies) hits **91.34%** all-4 / **91.15%** all-6 and boosts 2-slot rule-switching `29.8%→50.8%`; `heldReplay` confirms sequence-context integration (`−0.127` AUC, $p=10^{-5}$); `clockTest` cleanly separates counting collapse (`0.13–0.23`) from clocked exact-repeat parsing (`0.64–0.72`, `0.883` blocks).
- [x] **Overnight `bf16` Extensions (`overnight_bf16/` — ALL 4 RUNS DONE across 9 `bf16` models):**
  - **ICRL Head-to-Head:** Beats best ICRL baseline (`OT-Embed`/`OT-PCA`/`Zero-Pad`/`RandProj`) by **+22.3 to +58.0 pp** on all 16 model × dataset cells (BEANS, ESC-50 SongMAE/Dasheng, CIFAR-10).
  - **Scaling Law (`0.5B→7B`) + Base vs. Instruct:** Emerges sharply at `1.5B` (`22.2%→54.7%→62.7%→66.3%` BEANS; silent anchors already spill `135/200` at `0.5B`); **Base models** replicate cleanly (`Qwen2.5-7B Base` `64.3%`, `Llama-3.1-8B Base` `45.2%` vs `10.7%`, `190/200` spill).
  - **$U_k$ Lexical-Manifold Cliff & Layerwise Anatomy:** Peaks at **$U_{64}$–$U_{256}$** (`Gemma-2` 62/0 BR $\Delta=+9.38$; `Mistral` 51/0 BR $\Delta=+9.17$) and drops sharply above $k=512\text{–}1024$; 16-head peak attention contrast is **59.6×** (Qwen L22) / **72.1×** (Llama L16) / **17.3×** (Mistral L19).
  - **Multi-Model Spoken Digits & `4→34`-Word TTS Capacity Curve:** All 4 `bf16` models replicate 2-slot spoken addition (`49.3%–58.3%`) & comparison (`78.8%–80.3%`), and track the acoustic ceiling all the way to **34 Speech Commands words** (`62.5%` Llama / `62.4%` Qwen / `62.3%` Mistral vs `~2%` scrambled).
- [x] **Dec 22 Extensions (`esc50_fewshot/`, `tta_alignment/`, `icl_alignment/` — DONE; `zero_example_align/` — IN PROGRESS):**
  - **50-Way $K$-Shot ESC-50 (`esc50_fewshot/`):** Matched-episode baselines (Dasheng 1-NN `26.1%→55.7%`, Centroid `26.1%→50.6%`, LogReg `30.0%→74.4%`; SongMAE 1-NN `24.6%→52.9%`, LogReg `29.1%→68.2%`) vs Qwen2.5-7B `1×` (`our_diverse_anchors` `3.32%→15.77%` Dasheng / `3.38%→17.58%` SongMAE vs `random_rotation` `2.1%→6.0%` & `icrl_ot_embed` `2.1%→7.1%`) and partial Glimmer-30B `5×` (`K=1,2,4`: `6.4%→13.9%→18.9%`); documented `scale_mult` fairness finding (`icrl_ot_embed` pinned at `1×`).
  - **Leakage-Free TTA Synthetic-to-Real Audit (`tta_alignment/`):** Separate-centering `AudioLDM1` (`cvssp/audioldm-s-full-v2`) 50-way ZS hits `14.45%` (Dasheng) / `15.35%` (SongMAE) vs `~51.5%` real 5-fold centroid ceiling.
  - **Canonical 5 Rotating 40/10 ESC-50 Splits & CPU Fitted Maps (`icl_alignment/`):** `c % 5 == split_id` covering all 50 classes; unseen 10-way `embed_tokens` Dasheng Ridge `29.5%` / Procrustes `22.7%` (SongMAE `23.1%`), jumping at `hidden_l14` to Dasheng Ridge **`35.8%` Top-1 / `75.4%` Top-3 / `90.9%` Top-5** and SongMAE `28.7%` Top-1.
- [x] **Zero-Example Unseen-Class Audio Alignment into Frozen Qwen2.5-7B (`zero_example_align/` — CORE COMPLETE):** 5 canonical rotating 40/10 splits ($n=50$ classes, 2,000 clips, 0 prompt examples, `0.00e+00` hook parity). Discovered sharp `L14→L15` causal MCQ read-out cliff (Oracle `99–100%` `L0–L11`, `97%` `L14` → `33%` `L15`). Seen-selected mid-layer Ridge beats input injection by `+8.3`–`+8.8 pp` ($p\le 0.003$) and shuffled controls by `+16.8`–`+20.6 pp` ($p<10^{-6}$): **Dasheng `L8` `30.15% cal / 28.60% raw`** (`L14` `31.50% cal`, 81–88% of CPU lookup); **SongMAE `L10` `26.50% cal / 23.85% raw`** (87% of CPU lookup). 100-shuffle null confirmed exact `10.0%` unrestricted vs `9.3–9.6%` derangement.
- [x] **Per-Split Nested Headline + Per-Clip 5-Way Category & 2-Way Pair-Alone Qwen Decomposition (`zero_example_align/`, COMPLETE):** Per-clip CSVs saved (`predictions_10way_per_clip.csv`, `predictions_2way_pair_alone_per_clip.csv`). Per-split nested Qwen Ridge hits **Dasheng `32.15%` 10-way (`92–96%` of CPU) / `46.3%` 5-way / `61.4%` 2-way sliced / `65.0%` cal (`61.9%` raw-bal) 2-way pair-alone** ($p=1.74\times 10^{-4}$ vs `50%`, `+10.6 pp` over input `embed` `54.4%`); **SongMAE `25.75%` 10-way / `40.8%` 5-way / `60.4%` 2-way sliced / `60.7%` raw-bal (`58.6%` cal) 2-way pair-alone** ($p=0.0047$).
- [x] **Concept-Count Scaling & 300-Concept Zero-Real-Audio AudioLDM2 Pipeline (`concept_scaling_tta/`, ALL 4 STAGES COMPLETE):** Stage 1 fixed-clip (`N=400`) scaling proves concept diversity drives alignment (`10→20→40` adds `+10.6 pp` Dasheng / `+8.1 pp` SongMAE vs `+2.4`/`+1.7 pp` for `4×` clips). Stage 2 true `cvssp/audioldm2` doubles 50-way ZS over AudioLDM1 (`25.4%`/`25.8%` vs `14.5%`/`15.4%`). Stage 3 300 strictly audited non-ESC-50 concepts scale Dasheng Procrustes `20.2%→27.6%→31.5%→34.6%` (2w `68.3%`), matching real 40-class CPU (`34.9%`). Stage 4 single zero-peeking frozen Qwen2.5-7B run (`L11`, `M=300`, 0 real audio, 0 ESC-50 concepts, 0 prompt examples) hits **`32.50%` cal 10-way / `47.1%` 5-way / `66.15%` cal-bal (`65.12%` raw-bal) 2-way pair-alone** — matching real-audio 40-class Qwen (`32.15%` / `64.97%`)!
- [x] **50-Way ESC-50 Run (`esc50_fewshot/` — STOPPED/ARCHIVED per user decision):** Qwen2.5-7B `1×` (`15.8%` Dasheng / `17.6%` SongMAE at $K=16$) sits far below encoder `Nearest Centroid` (`50.6%` / `51.7%`); Glimmer 50-way halted permanently.

---

## Priority 2 — Targeted Reviewer-Proofing Controls

- [ ] **Vocabulary-covariance random subspace baseline**
  - Sample a random 3D subspace from the native vocabulary covariance (without Procrustes pairing to specific words) to separate general lexical-manifold anisotropy from specific word-anchor geometry.
- [ ] **Orthogonal-complement resampling ablation (for full invertible maps)**
  - Because 4 anchors (or 24 birdsong anchors) only fix a 3D (or 23D) subspace in 6,656-D space, resample the unanchored orthogonal complement to verify stability and measure whether unanchored dimensions carry signal.
- [ ] **Separate norm scaling from orientation**
  - Sweep norm multipliers (e.g., `1×`, `2×`, `5×` median native norm) in both random and word-oriented frames (contextualizing against Zeng & Tan, ACL 2026 on high-norm decoding).
- [ ] **Speech & Perch text-prompt baselines**
  - Ensure side-by-side comparison of continuous rotated speech vectors vs. `nearest synthetic prototype -> literal word -> LLM` (already partly done in `switch/REPORT.md`, mirror cleanly for `native/REPORT.md`).
  - Include a plain-text Perch probabilities prompt baseline alongside the 4-slot continuous Perch tag vectors.

---

## Priority 3 — Optional Cross-Modal Generality Check

- [ ] **One non-audio modality (e.g., frozen `DINOv2` or `CLIP` vision on 4-way CIFAR/ImageNet)**
  - Run the exact 5-vector arbitrary-word Procrustes vs. random rotation control (`lake, salt, rope, tank`) to demonstrate that isometric word-space orientation generalizes beyond audio.

---

## Priority 4 — Multi-Model & Unquantized (`bf16`) Replication (COMPLETE — 5 / 5 FAMILIES!)

- [x] **Replicated full 6-battery suite in unquantized `torch.bfloat16` across 4 classic open-weight families** (`beans_bridge/multimodel/REPORT.md`, **`0.00e+00`** `input_ids`/`inputs_embeds` & `o_proj` self-patch parity):
  - **`Qwen/Qwen2.5-7B-Instruct` (`bf16`)**: BEANS `27.0%→66.3%` (+85 over truth bound), Vision `24.0%→83.5%`, Spill `37/200` vs `0/200`, Top-20 `vocab_manifold` $p=3.7\times 10^{-5}$, 16 text heads = **84.2%** of causal shift ($p=2.3\times 10^{-37}$), Speech `91.2%` copy / `90.7%` cardinal.
  - **`NousResearch/Meta-Llama-3.1-8B-Instruct` (`bf16`)**: BEANS `26.5%→63.5%` (+60), Vision `25.0%→75.0%`, Spill `30/200` (**100% of non-EOS**), Top-20 `vocab_manifold` $p=2.4\times 10^{-3}$, 16 text heads = **61.4%** of shift ($p=5.4\times 10^{-41}$), Speech `91.0%` copy / `90.9%` cardinal.
  - **`mistralai/Mistral-7B-Instruct-v0.3` (`bf16`)**: BEANS `26.7%→66.3%` at `1×` (**68.83%** at `3×`, +88), Vision `22.5%→85.5%` (**100% of cosine ceiling!**), Spill `2/200` vs `0/200`, Top-20 `vocab_manifold` $p=4.3\times 10^{-4}$, 16 text heads = **74.0%** of shift ($p=5.1\times 10^{-43}$), Speech `91.4%` copy / `91.6%` cardinal.
  - **`unsloth/gemma-2-9b-it` (`bf16`)**: BEANS `53.8%→68.2%` at `1×` (`92.0%` agree; `5×` collapses to `6.3%`), Vision `70.0%→83.5%`, Spill `9/200` vs `0/200`, Top-20 `vocab_manifold` **43/100 BR vs 0 flipped** ($\Delta=+6.749$, $p=3.6\times 10^{-17}$!), 16 text heads = **85.4%** BEANS / **76.7%** Top-20 manifold ($p=5.1\times 10^{-25}$!), Speech `91.5%` copy / `91.2%` cardinal.

---

## Paper Writing & Framing Checklist

- [ ] Position clearly around **semantic-free arbitrary-word Procrustes + strict pairwise-cosine isometry (`<1e-7`) + causal text-selected induction-head gating + spilled silent anchors + synthetic-TTS 4-word speech bridge**.
- [ ] Cite and clearly differentiate all critical 2025–2026 prior art upfront: **ICRL** (NeurIPS 2025, `2509.17552`), **StateBridge** (COLM 2026, `2608.13317`), **Kielian et al.** (Nov 2026, `2611.36942`), **Catalan** (Dec 2026, `2612.22508`), **Plato's Key** (Nov 2026), **Platonic Reasoning** (Nov 2026, `2611.41696`), **Fedorchenko & Alumäe** (Nov 2026, `2611.24721`), **Huang et al.** (ICML 2026, `2601.20796`), **Pouw et al.** (2026, `2604.06356`), **Rotate2Think** (Jun 2026, `2606.09873`), and **Zeng & Tan** (ACL 2026).
- [ ] Keep the exact-cosine ceiling (`69.5%`) framed as a **fidelity benchmark** (showing the frozen text LLM recovers ~97% of available encoder geometry with zero training).
- [ ] Keep supervised vs. unsupervised claims strictly separated (Perch species-head presence vs. SongMAE anonymous matching vs. synthetic-TTS speech vs. zero-example birdsong).
