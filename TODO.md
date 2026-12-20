# ICML Research Roadmap & TODO

Prioritized checklist to turn the current findings ([FINDINGS.md](FINDINGS.md)) into a bulletproof ICML paper. Ordered from lowest-friction / highest-leverage controls first to multi-model replication last.

---

## Priority 1 — Finish Already-Prepped & Queued Glimmer 1.5 30B Runs

- [ ] **Grade the 90 held-out birdsongs (CPU-only — all 1,350 outputs & 270 attention traces already saved)**
  - Run `freshUnits`, `axisPredict`, `freshLabels`, `freshAngles`, `motifGrade`, `axisGrade` against the unopened human annotations (`beans_bridge/docs/song-validation.md`).
  - Confirm whether scrambled-order segment grouping (`0.547` vs `0.324` on dev) and word-vs-random orientation hold on the 90 fresh songs.
- [ ] **Close the #1 reviewer objection: Implicit Discretization (`vocabControl` & `vocabWithin`)**
  - Test whether Glimmer actually uses the ~52% continuous intra-word directional variance, or whether snapping each rotated vector to its nearest discrete anchor word embedding gives the same performance.
  - Run same-anchor counterfactual swaps / within-word residual shuffling (`beans_bridge/docs/song-within-word.md`).
- [ ] **Run `heldReplay` (context attention control) & `clockTest` (synthetic easy-mode timing)**
  - `heldReplay`: keep the two compared frames fixed while shuffling 75% of surrounding song (`beans_bridge/docs/song-context.md`).
  - `clockTest`: 180 synthetic exact-repeat songs with on-grid boundaries (`beans_bridge/docs/song-counting.md`) to cleanly separate timing-output failure from real-song recognition.
- [ ] **Finish the `direct.md` generalization & orientation controls**
  - **ESC-50 (1,600 episodes)** separately for `SongMAE` and `Dasheng`.
  - **Wider-K scaling (1,046 song episodes)** across **4-way, 8-way, and 16-way** in-context examples.
  - **Same-word-span random rotation control** (rotate randomly *inside* the exact 3D word subspace to separate subspace effects from individual word-direction alignment) + disjoint 4-word bank.
- [ ] **Open-response speech generation (`docs/spoken.md`)**
  - Re-run the synthetic-TTS HuBERT speech tasks without the assistant answer prefix or 4-token logit restriction.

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

## Priority 4 (Do Last) — Multi-Model & Unquantized Replication

*Even on one model (`Muse Glimmer 1.5 30B Q4_K`), the orientation-controlled + mechanistic result is already a strong scientific finding — doing this last locks in generality across transformer families and rules out INT4 quantization artifacts.*

- [ ] **Replicate core experiments on at least 2 additional open-weight LLM families in `bf16`/`fp16` (and optionally quantized vs. unquantized):**
  - Suggested targets: **Qwen-2.5-7B / 14B** and **Llama-3.1-8B-Instruct** (or Gemma-2-9B-IT).
  - Core replication battery per model:
    1. **5-sound 4-way rotation** (random vs. arbitrary-word Procrustes vs. same-span turn vs. query-only turn vs. exact cosine ceiling).
    2. **Additive-bias contradiction-pair bound** (verify the orientation gain still beats the certified fixed-bias ceiling).
    3. **Spilled silent anchor words check** (check whether unconstrained continuations emit `lake/salt/rope/tank`).
    4. **Pure-text-selected induction-head activation patching** (verify text-copying heads causally steer audio binding and strengthen under rotation).
    5. **4-word synthetic-TTS HuBERT speech bridge** (`up/right/down/left` multi-task reasoning on Speech Commands v2).

---

## Paper Writing & Framing Checklist

- [ ] Position clearly around **semantic-free arbitrary-word Procrustes + strict pairwise-cosine isometry (`<1e-7`) + causal text-selected induction-head gating + spilled silent anchors + synthetic-TTS 4-word speech bridge**.
- [ ] Cite and clearly differentiate all critical 2025–2026 prior art upfront: **ICRL** (NeurIPS 2025, `2509.17552`), **StateBridge** (COLM 2026, `2608.13317`), **Kielian et al.** (Nov 2026, `2611.36942`), **Catalan** (Dec 2026, `2612.22508`), **Plato's Key** (Nov 2026), **Platonic Reasoning** (Nov 2026, `2611.41696`), **Fedorchenko & Alumäe** (Nov 2026, `2611.24721`), **Huang et al.** (ICML 2026, `2601.20796`), **Pouw et al.** (2026, `2604.06356`), **Rotate2Think** (Jun 2026, `2606.09873`), and **Zeng & Tan** (ACL 2026).
- [ ] Keep the exact-cosine ceiling (`69.5%`) framed as a **fidelity benchmark** (showing the frozen text LLM recovers ~97% of available encoder geometry with zero training).
- [ ] Keep supervised vs. unsupervised claims strictly separated (Perch species-head presence vs. SongMAE anonymous matching vs. synthetic-TTS speech vs. zero-example birdsong).
