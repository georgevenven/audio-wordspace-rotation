# Job 3 Summary — Real-Audio Centering Audit (CPU, Centered Orthogonal Procrustes)

Comparing three test-clip centering modes:
- **(a) `same_dataset_other`**: unlabeled real clips from other classes in the same dataset.
- **(b) `cross_dataset_primary` (PRIMARY)**: unlabeled real clips from the **OTHER** dataset (FSD50K mean for ESC-50; ESC-50 mean for FSD50K; zero target-dataset audio).
- **(c) `synth_only_zero_real` (STRICT ZERO REAL AUDIO)**: synthetic training mean only — the **only** mode labeled *zero real audio*.

| Dataset | Encoder | Layer | (a) Same-DS (`95% CI`) | **(b) Cross-DS Primary (`95% CI`)** | **(c) Zero Real Audio (`95% CI`)** | `b − a` (`95% CI`) | `c − b` (`95% CI`) |
|---|---|---|---:|---:|---:|---:|---:|
| ESC-50 (`n=50`) | dasheng | `L7` | 25.45% `[18.2,33.2]` | **23.55%** `[16.7,31.1]` | **23.80%** `[16.6,31.7]` | -1.90 `[-5.4,+1.3]` | +0.25 `[-5.0,+5.9]` |
| FSD50K (`n=90`) | dasheng | `L7` | 21.44% `[17.2,26.1]` | **20.52%** `[16.4,24.8]` | **19.56%** `[15.4,24.0]` | -0.92 `[-2.9,+1.1]` | -0.96 `[-3.7,+1.7]` |
| ESC-50 (`n=50`) | dasheng | `embed_tokens` | 16.05% `[11.5,21.0]` | **15.45%** `[10.4,21.0]` | **14.65%** `[9.7,20.4]` | -0.60 `[-2.8,+1.6]` | -0.80 `[-3.5,+2.0]` |
| FSD50K (`n=90`) | dasheng | `embed_tokens` | 17.03% `[13.3,20.9]` | **16.79%** `[13.0,20.8]` | **15.33%** `[11.3,19.8]` | -0.24 `[-1.5,+1.0]` | -1.46 `[-4.6,+1.6]` |
| ESC-50 (`n=50`) | songmae | `L9` | 16.70% `[10.6,23.5]` | **18.35%** `[11.8,25.5]` | **15.50%** `[9.3,22.7]` | +1.65 `[-1.5,+5.0]` | -2.85 `[-8.4,+2.8]` |
| FSD50K (`n=90`) | songmae | `L9` | 24.03% `[19.0,29.3]` | **23.60%** `[18.3,29.2]` | **22.38%** `[17.1,28.1]` | -0.43 `[-3.1,+2.3]` | -1.22 `[-5.0,+2.8]` |
| ESC-50 (`n=50`) | songmae | `embed_tokens` | 13.00% `[8.9,17.8]` | **14.95%** `[9.1,21.8]` | **12.20%** `[6.3,19.0]` | +1.95 `[-3.3,+8.0]` | -2.75 `[-7.3,+1.5]` |
| FSD50K (`n=90`) | songmae | `embed_tokens` | 17.78% `[13.6,22.3]` | **17.21%** `[12.4,22.4]` | **16.21%** `[11.7,21.3]` | -0.57 `[-4.3,+3.0]` | -1.00 `[-6.5,+4.6]` |
