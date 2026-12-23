# Morning Report — `overnight_dec23`

**Completed:** `2026-12-23 05:30 PST` (Jobs 0–8 all completed; every number below programmatically verified against per-clip CSVs via `verify_all_per_clip.py`).

## 1. Did the Main Test Hold?
- **Second LLM (`Llama-3.1-8B-Instruct`, Dasheng, locked Procrustes `L8 + dev_match_norm`):** **YES** — stronger than Qwen2.5-7B on both datasets: ESC-50 **`22.40%`** cal `[17.1, 28.2]` vs `9.73%` shuffled (`Δ = +12.67 pp [+8.5, +17.1]`; strict zero-real-audio Mode (c) **`22.90%`** `[17.3, 29.0]`), FSD50K **`20.50%`** cal `[16.4, 24.9]` vs `10.74%` shuffled (`Δ = +9.76 pp [+6.2, +13.3]`; Mode (c) **`20.79%`** `[16.5, 25.3]`).
- **Second Dataset (`FSD50K` eval, `n = 90` true single-leaf classes, 9 fixed 10-way groups, 4,014 clips):** **YES** on **both** LLMs (`Qwen2.5-7B` **`18.17%`** cal `[15.0, 21.6]` vs `10.50%` shuffled, `Δ = +7.67 pp [+4.8, +10.7]`; `Llama-3.1-8B` **`20.50%`** cal `[16.4, 24.9]` vs `10.74%`). *(FSD50K 2-way same-parent pairs `n = 16` are **UNCLEAR**: CIs cross 50% on both LLMs.)*

## 2. Master Results Table (All Conditions, Per-Clip CSV Verified)
*(Primary centering = **Mode (b)** cross-dataset unlabeled mean; **only Mode (c)** is labeled "zero real audio".)*

| Job / Condition | Raw | **Calibrated (`95% CI`)** | Chance | `n` |
|---|---:|---:|---:|---:|
| **Job 1 (CPU, ESC-50, `other40`, Procrustes):** Old `300` (`L9`) / Clean `163` (`L7`) / Rand `25×163` | — | `34.00% [26.3,42.1]` / **`25.45% [18.2,33.2]`** / `26.90%` (`Δ = −1.45 [−5.4,+2.8]`) | 10% | 50 cls |
| Job 1 Extreme `cos≤0.50` (`n=63` concepts, `other40` / `synth_only`) | — | `18.25% [12.7,24.3]` / `16.20% [10.5,22.8]` | 10% | 50 cls |
| **Job 3 (CPU, Dasheng `L7`):** ESC-50 (a) Same / **(b) Cross-DS** / **(c) Zero-Real** | — | `25.45% [18.2,33.2]` / **`23.55% [16.7,31.1]`** / **`23.80% [16.6,31.7]`** | 10% | 50 cls |
| Job 3 (CPU, Dasheng `L7`): FSD50K (a) Same / **(b) Cross-DS** / **(c) Zero-Real** | — | `21.44% [17.2,26.1]` / **`20.52% [16.4,24.8]`** / **`19.56% [15.4,24.0]`** | 10% | 90 cls |
| **Job 4 — Qwen2.5-7B · Dasheng · ESC-50 (`L8+radial_s3.0_norm`):** Mid Mode (b) / Mode (c) Zero-Real | `14.20%` / `13.55%` | **`16.60% [12.5,21.1]`** / **`16.25% [13.0,19.9]`** | 10% | 50 cls |
| ↳ Qwen Dasheng ESC-50: Embed (b) / CPU (b) / Shuf5 / Null / Oracle | `12.60%` / `25.95%` | `11.80% [8.0,16.1]` / `25.95% [18.2,34.5]` / `9.73% [7.7,11.9]` / `10.00%` / `99.95%` | 10% | 50 cls |
| ↳ Qwen Dasheng ESC-50 2-Way Pair-Alone: Mode (b) / Mode (c) Zero-Real | `53.00%` | **`56.50% [51.8,61.3]`** / **`58.10% [52.8,63.8]`** | 50% | 25 prs |
| **Job 4 — Qwen2.5-7B · Dasheng · FSD50K (`L8+radial_s3.0_norm`):** Mid Mode (b) / Mode (c) Zero-Real | `15.81%` / `15.55%` | **`18.17% [15.0,21.6]`** / **`17.53% [14.1,21.4]`** | 10% | 90 cls |
| ↳ Qwen Dasheng FSD50K: Embed (b) / CPU (b) / Shuf5 / Oracle / 2w Mode (b) | `14.48%` / `22.97%` | `14.01% [10.2,18.3]` / `22.97% [18.2,28.0]` / `10.50% [8.7,12.6]` / `96.15%` / `53.69% [47.7,60.9]` | 10% / 50% | 90 / 16 |
| **Job 4 — Llama-3.1-8B · Dasheng · ESC-50 (`L8+dev_match_norm`):** Mid Mode (b) / Mode (c) Zero-Real | `19.10%` / `19.45%` | **`22.40% [17.1,28.2]`** / **`22.90% [17.3,29.0]`** | 10% | 50 cls |
| ↳ Llama Dasheng ESC-50: Embed (b) / CPU (b) / Shuf5 / Null / Oracle | `19.90%` / `26.95%` | `21.50% [16.1,27.1]` / `26.95% [19.6,34.8]` / `9.73% [7.6,12.0]` / `10.00%` / `99.45%` | 10% | 50 cls |
| ↳ Llama Dasheng ESC-50 2-Way Pair-Alone: Mode (b) / Mode (c) Zero-Real | `61.75%` | **`62.50% [56.4,68.8]`** / **`62.25% [57.3,67.7]`** | 50% | 25 prs |
| **Job 4 — Llama-3.1-8B · Dasheng · FSD50K (`L8+dev_match_norm`):** Mid Mode (b) / Mode (c) Zero-Real | `16.62%` / `15.90%` | **`20.50% [16.4,24.9]`** / **`20.79% [16.5,25.3]`** | 10% | 90 cls |
| ↳ Llama Dasheng FSD50K: Embed (b) / CPU (b) / Shuf5 / Oracle / 2w Mode (b) | `16.03%` / `23.99%` | `18.41% [14.5,22.5]` / `23.99% [19.3,29.0]` / `10.74% [8.7,13.0]` / `98.02%` / `55.10% [48.5,62.3]` | 10% / 50% | 90 / 16 |
| **Job 4 — SongMAE (Failed/Weak Mid-Layer):** Qwen ESC (`L14`) / Qwen FSD / Llama ESC (`L8`) / Llama FSD | `10.5`/`11.2`/`12.9`/`12.3%` | `11.95% [9.2,15.0]` / `14.33% [12.5,16.3]` / `12.60% [9.8,15.7]` / `16.13% [13.1,19.4]` | 10% | 50 / 90 |
| **Job 5 References — CLAP Zero-Shot (`laion/larger_clap_general`):** ESC-50 (10w / 2w) · FSD50K (10w / 2w) | — | **`95.50% [91.2,98.7]`** / `97.10%` · **`92.85% [90.2,95.1]`** / `97.08%` | 10% / 50% | 50 / 90 |
| **Job 5 References — Real-Audio Procrustes (Dasheng `L8`, Qwen):** ESC-50 (CPU / Qwen cal) · FSD50K (CPU / Qwen cal) | `15.05%` / `20.44%` | `27.15% [19.2,35.4]` / `18.75% [14.6,23.1]` · `33.01% [27.5,39.0]` / `23.96% [20.1,28.2]` | 10% | 50 / 90 |
| **Job 6 — Qwen2.5-7B at `M=873` Clean Concepts (Dasheng `L9`):** Mode (b) / Mode (c) Zero-Real / Embed / CPU (b) / 2w (b) | `15.95%` / `16.85%` | **`18.60% [14.1,23.4]`** / `17.80% [13.1,23.1]` / `18.05% [13.0,23.7]` / `29.95% [22.1,38.3]` / `58.75% [53.1,64.3]` | 10% / 50% | 50 / 25 |
| **Job 7 — Qwen Semantic Yes/No (`bal_acc`, `n=50`):** `indoors` / `machine` / `living` / `dangerous` (Shuf5 `bal` `48–50%`) | `bal 50.0–50.2%` | cal `bal`: `59.3%` / `55.3%` / `53.9%` / `45.7%` (vs `CPU10→txt` `62.8` / `59.5` / `59.3` / `76.9%`) | 50% bal | 50 cls |
| Job 7 — Free-Form Open-Ended Naming (`2,000` clips): Mode (b) / Mode (c) Zero-Real / Shuf0 token overlap | — | `1.70%` / `2.80%` / `0.60%` | — | 50 cls |

## 3. Concept Scaling Figure (`40 → 873` Strictly Cleaned Non-ESC-50 AudioLDM2 Concepts)
![Job 6 Concept Scaling Figure](job6_scale_1000/fig_job6_scaling_1000.png)

CPU Dasheng Procrustes (`b_cross`, `L8`, 20 subsets/point) climbs monotonically: `16.75%` (`M=40`) → `21.48%` (`100`) → `24.75%` (`200`) → `26.03%` (`300`) → `28.27%` (`600`) → **`29.35% [21.6, 37.6]`** (`873`; `L9: 29.95%`; Ridge `30.40%`). SongMAE scales `15.07% → 20.60%`.

## 4. What Failed, What Was Skipped, and Departures from `PROTOCOL.md`
- **Failed / Weak Arms:** (1) **SongMAE mid-layer injection on ESC-50** failed on both LLMs (`11.95%` Qwen, `12.60%` Llama; CIs vs shuffled cross 0) because synthetic CV picked over-amplified `radial_s3.0_norm` (and `L14` at Qwen's `L14→L15` cliff); Llama input `embed_tokens` (`16.95%`) beat mid-layer. (2) **FSD50K 2-way same-parent pairs (`n=16`)** crossed 50% on both LLMs. (3) **Job 7 meaning probes & free-form naming:** uncalibrated yes/no collapsed to majority class (`bal = 50%`), calibrated probes failed on `living`/`dangerous` and trailed `CPU10→text` on all 4 questions, and free-form naming yielded `1.7–2.8%` lexical overlap. (4) **Audit catch:** `bf16` logits produced exact `0.0` ties in 2-way `cal_bal`; JSON's strict `>0/<0` penalized ties by `0.3–7.2 pp` relative to per-clip CSV unbiased tie-breaking (all table entries above use the audited per-clip CSVs).
- **Skipped:** None — all Jobs 0–8 completed. Job 6 yielded **`M = 873`** clean concepts (`163` Job 1 + `710/928` newly generated surviving `cos ≤ 0.70`) rather than 1,000 due to strict acoustic filtering.
- **Departures from `PROTOCOL.md`:** (1) Job 1 Step (c) acoustic cutoff calibrated pre-evaluation (`0.50 → 0.70 / top-15%`, logged before viewing accuracy) because synthetic ESC-50 internal NN median cosine was `0.636` (`cos ≤ 0.50` still reported above). (2) `Llama-3.1-8B-Instruct` used its native Instruct chat template (plain prompt broke even literal-text Oracle; chat template restored `100%` synthetic Oracle across `L0–L9`). (3) FSD50K eval WAVs fetched via HF `Fhrozen/FSD50k` (identical Freesound IDs & Zenodo labels) after Zenodo throttled.

## 5. Strongest Argument AGAINST the Result
1. **Huge gap to contrastive audio-text models and no gain over CPU lookup:** On the exact same questions, `CLAP` scores **`95.5%`** (ESC-50) and **`92.9%`** (FSD50K), versus **`16.6%–22.9%`** for our frozen LLMs (**70–79 pp gap**). Worse, passing the mapped vector into the frozen LLM consistently **loses `3.5–9.4 pp`** relative to direct CPU nearest-word cosine lookup on the exact same Procrustes map (`Qwen − CPU`: `−9.35 pp` ESC-50, `−4.80 pp` FSD50K; `Llama − CPU`: `−4.55 pp`, `−3.49 pp`), and fails free-form naming (`1.7%`) and uncalibrated semantic QA (`bal = 50%`).
2. **Upstream supervision in `AudioLDM2`:** Although our alignment pipeline uses zero real paired audio, `AudioLDM2` itself was trained on large real audio-text datasets (AudioCaps/AudioSet). Thus cross-modal alignment enters through the frozen generator rather than emerging unsupervised — positioning this as a **mechanistic demonstration that a frozen text LLM can read out a training-free mid-layer linear map at ~2× chance**, not a practical zero-shot audio classifier.
