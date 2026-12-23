# Job 1 Summary — Cleaning the 300 Synthetic Concepts (CPU, Zero Real ESC-50 in Filter)

## Filter Breakdown (Zero Real ESC-50 Audio Used)
- **Start:** `300` AudioLDM2 synthetic concepts (`audioldm2_300concepts_feats.npz`)
- **(a) Explicit named sound-alikes removed:** `11` (`wild boar grunting`, `throat clearing`, `blowing nose`, `metronome beat`, `pendulum swinging`, `telephone ringing`, `oven timer dinging`, `whimpering`, `magpie chattering`, `creek babbling`, `coyote yipping`)
- **(b) Conservative manual audit of synonyms, biological/physical relatives & sound-alikes:** `77` removed (including all 13 remaining birds, felines, ungulates, grunting relatives, flowing/bubbling water, fire/rumble, mechanical clicks/knocks/alarms/power tools/motors)
- **(c) Pre-registered synthetic-acoustic filter (`cos > 0.70` OR top-15% closest in centered synthetic Dasheng space against synthetic ESC-50 prototypes):** `49` removed (`cos > 0.70`: 49, `top15%`: 32, union: 49; max remaining synthetic Dasheng cosine = `0.6913`)
- **Final cleaned set (`clean_163`):** **`163` concepts kept** (`137` removed = `45.7%` of starting set). Extreme `cos <= 0.50` sensitivity subset = **`63` concepts**.

Full audit log: `cleaned_concepts_manifest.json`.

## CPU Refit Results on Real ESC-50 (5 Rotating Splits, `n = 50` Classes for 10w/5w, `n = 25` Pairs for 2w)
Layer chosen strictly via 5-fold CV over synthetic concepts (`Emb..L14`).

| Encoder | Centering | Subset | Layer | Procrustes 10w (`95% CI`) | Procrustes 2w (`n=25`) | Ridge 10w |
|---|---|---|---|---:|---:|---:|
| **Dasheng** | `other40` | `old_300` | `L9` | `34.00%` `[26.3, 42.1]` | `69.60%` | `32.20%` (`L9`) |
| **Dasheng** | `other40` | **`clean_163` (primary)** | `L7` | **`25.45%` `[18.2, 33.2]`** | **`64.65%`** | `22.70%` (`L8`) |
| **Dasheng** | `other40` | `clean_163 @ L9` | `L9` | `29.20%` | — | — |
| **Dasheng** | `other40` | `rand_25 × 163` | `L7` | `26.90% ± 1.75%` | `64.86%` | `25.27%` |
| **Dasheng** | `other40` | `clean_163 @ Embed` | `Emb` | `16.05%` | — | — |
| **Dasheng** | `other40` | `extreme_cos<=0.50 (n=63)` | `L7` | `18.25%` `[12.7, 24.3]` | `58.75%` | — |
| **Dasheng** | `synth_only` *(zero real audio)* | `old_300` | `L9` | `26.65%` `[19.2, 34.6]` | `67.30%` | `27.95%` (`L9`) |
| **Dasheng** | `synth_only` *(zero real audio)* | **`clean_163` (primary)** | `L7` | **`23.80%` `[16.6, 31.7]`** | **`64.40%`** | `19.50%` (`L8`) |
| **Dasheng** | `synth_only` *(zero real audio)* | `rand_25 × 163` | `L7` | `22.94% ± 1.95%` | `63.70%` | `22.84%` |
| **Dasheng** | `synth_only` *(zero real audio)* | `extreme_cos<=0.50 (n=63)` | `L7` | `16.20%` `[10.5, 22.8]` | `58.30%` | — |
| **SongMAE** | `other40` | `old_300` | `L9` | `19.90%` `[13.4, 26.9]` | `64.65%` | `22.50%` (`L13`) |
| **SongMAE** | `other40` | **`clean_163`** | `L9` | **`16.70%` `[10.6, 23.5]`** | **`60.35%`** | `17.90%` (`L12`) |
| **SongMAE** | `other40` | `rand_25 × 163` | `L9` | `20.25% ± 2.04%` | `63.67%` | `22.01%` |
| **SongMAE** | `synth_only` *(zero real audio)* | `clean_163` | `L9` | `15.50%` `[9.3, 22.7]` | `60.90%` | `17.75%` (`L12`) |

### Key Paired Contrasts (`n = 50` classes, Procrustes 10-way)
- **Dasheng `other40`:** `clean_163 − old_300` = **`−8.55 pp`**, 95% CI `[-12.95, -3.80]` ($p = 0.0001$); `clean_163 − rand25_163` = **`−1.45 pp`**, 95% CI `[-5.44, +2.82]` ($p = 0.1208$).
- **Dasheng `synth_only`:** `clean_163 − old_300` = **`−2.85 pp`**, 95% CI `[-9.10, +3.75]` ($p = 0.1521$); `clean_163 − rand25_163` = **`+0.86 pp`**, 95% CI `[-4.52, +6.59]` ($p = 0.3956$).
- **SongMAE `other40`:** `clean_163 − rand25_163` = **`−3.55 pp`**, 95% CI `[-7.96, +1.40]` ($p = 0.0021$).
- **Takeaway:** Removing 137 concepts (`45.7%`) lowers Dasheng accuracy primarily via reduced concept count (the remaining targeted-cleaning effect relative to equal-size random removal has point estimate `−1.45 pp`, 95% CI `[-5.44, +2.82]` under `other40` and `+0.86 pp`, 95% CI `[-4.52, +6.59]` under `synth_only`). On SongMAE, targeted cleaning drops `3.55 pp` more than random removal (`p = 0.0021`).
