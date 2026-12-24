# PROJECT: First Contact — Report (`beans_bridge/first_contact/`)

**Pre-registration commit (pushed BEFORE any ESC-50 test):** `f44c27e` | **CSV verification:** `43/43 PASSED` (`max_abs_diff = 2e-8`, `verification_summary.json`).  
**Locked synthetic-dev settings (`tau = 0.70`, `descriptive`, `unspaced`, `quiet_db = -25 dB`):** zero fitted audio-text maps, zero pairs, zero solved examples. All ESC-50 evaluations scored under **all 10 answer rotations** (`n = 50` classes, `2,000` clips, `420/2000` digital-silence trimmed `< 5.0 s`).

---

## 1. Verdict
- **Can the LLM use the pattern as letters?** **NO — Gate 1 failed as registered** on Qwen2.5-7B (`a - c = -0.04 pp [-0.85, +0.80]`), Llama-3.1-8B (`-0.14 pp [-0.43, +0.15]`), and the optional 4-bit Qwen2.5-32B check (`+0.67 pp [-1.13, +2.49]`). **Crucially, the Reading Check also failed** (`33.3%` chance: Qwen 7B `42.8%` cal / `33.3%` raw; Llama 8B `37.6%` cal / `47.5%` raw; Qwen 32B `62.5%` cal / `64.4%` raw — all weak on `one-off` and `steady`), while the within-clip self-similarity **Ceiling reached `43.10%`** on letters-only (`+10.70 pp` above shuffled bag-of-letters `32.40%`) and **`60.35%`** on the continuous `T × T` SSM. Thus, the pattern contains substantial class and order information, **but because the reading check failed, this letter test cannot separate "cannot read the letter-string format" from "cannot reason about rhythm."**
- **As raw rotated vectors?** **Not tested (skipped per Gate 1)**; addressed cleanly via direct relational tests in `beans_bridge/first_contact_v2/`.

---

## 2. All Arms & Reference Controls (`n = 50` classes, chance = `10.0%` [Reading Check = `33.3%`, `n = 60` strings])

| Arm / Control | Qwen2.5-7B Raw `[95% CI]` | Qwen2.5-7B Cal `[95% CI]` | Llama-3.1-8B Raw `[95% CI]` | Llama-3.1-8B Cal `[95% CI]` | Qwen2.5-32B (4-bit, opt.) Cal `[95% CI]` |
|---|---|---|---|---|---|
| **`a.` Letters only (PRIMARY)** | `9.95% [6.8, 13.4]` | `11.27% [9.2, 13.5]` | `10.15% [7.9, 12.5]` | `9.26% [7.8, 10.7]` | `12.98% [10.2, 15.9]` *(raw `12.26%`)* |
| **`b.` Letters + quiet `.` *(extra loudness)*** | `9.98% [7.0, 13.3]` | `10.98% [9.0, 13.1]` | `10.16% [7.8, 12.6]` | `9.79% [8.8, 10.7]` | `14.46% [11.3, 17.8]` *(raw `13.07%`)* |
| **`c.` Shuffled same letters** | `10.22% [6.6, 14.3]` | `11.31% [9.4, 13.4]` | `9.86% [8.3, 11.5]` | `9.41% [8.0, 10.8]` | `12.32% [9.5, 15.4]` *(raw `11.67%`)* |
| **`d.` Other-class string** | `9.35% [6.2, 12.9]` | `9.62% [7.9, 11.4]` | `9.92% [7.9, 12.0]` | `9.89% [8.4, 11.3]` | `10.21% [7.8, 12.9]` *(raw `9.71%`)* |
| **`e.` No pattern (null baseline)** | `10.00% [5.9, 14.9]` | `10.00% [10.0, 10.0]` | `10.00% [10.0, 10.0]` | `10.00% [10.0, 10.0]` | `10.00% [10.0, 10.0]` *(raw `10.00%`)* |
| **GATE 1: `(a) - (c)` cal** | `−0.27 pp` *(raw)* | **`−0.04 pp [−0.85, +0.80]`** (`p=0.82`) | `+0.29 pp` *(raw)* | **`−0.14 pp [−0.43, +0.15]`** (`p=0.49`) | **`+0.67 pp [−1.13, +2.49]`** (`p=0.49`) |
| **Reading Check (`33.3%` chance, `n=60`)** | `33.33% [21.7, 45.0]` | `42.78% [34.3, 51.2]` | `47.50% [36.1, 58.6]` | `37.64% [27.1, 48.6]` | `62.50% [53.9, 70.8]` *(raw `64.44%`)* |

- **Supervised Within-Clip Self-Similarity Ceiling (5-fold ESC-50 CV, LogReg, reference only):** Bag-of-letters `c` = `32.40% [25.5, 39.6]`; Letters-only `a` = **`43.10% [37.3, 49.0]`** (`a - c = +10.70 pp [+5.3, +16.4]`); Letters+`.` `b` = `46.35% [40.3, 52.5]`; Continuous `T × T` SSM = **`60.35% [55.0, 65.7]`**.
- **KV-Cache & Unpadded Audit (`rescore_200_uncached_audit.json`):** Because the KV-cache parity check logged `0.25–0.27` logits (`> 0.15` threshold), **all full Stage 1 ESC-50 runs automatically ran with `use_cache = False` (zero KV cache)**. Rescoring 200 clips (`4/class`) strictly uncached and unpadded (`bs=1`) gave `a_cal = 10.82%`, `c_cal = 10.48%`, `a - c = +0.34 pp [-0.95, +1.62]` (`max_diff` vs saved CSV = `0.0014`), confirming zero caching or padding artifact.

---

## 3. Five Best & Five Worst Classes (Qwen2.5-7B Primary Arm `a` Calibrated, with Median-Length Example String)

| Rank | Class | `a` Cal (`c` Shuf) | Len | Example Arm `a` String (`0.1 s` per char) |
|---|---|---:|---:|---|
| Best 1 | `engine` | `42.5%` (`39.2%`) | 50 | `AAABBBBBBBCCCCCCDDDDDBBBBBBBBBEEEEFFFFFFFFFGGEFFFF` |
| Best 2 | `hand saw` | `23.2%` (`22.3%`) | 50 | `ABCCDCAACCCCAACCCEAAFCCCAAECCGAABCCDCABCCDCABCCDCA` |
| Best 3 | `insects` | `20.4%` (`20.9%`) | 50 | `AAAAAAAAABAAAAACCCCCCCCCCCCCCCCCDDDDDDDDDDDDAAAEEE` |
| Best 4 | `footsteps` | `20.0%` (`18.0%`) | 50 | `AAAAAAAAAAAAAAABAAAAAAABAAAAAAAABAAAAAAAAAAAAAAAAA` |
| Best 5 | `washing machine` | `19.7%` (`19.4%`) | 50 | `AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA` |
| Worst 1 | `clock tick` | `0.0%` (`0.1%`) | 50 | `AAAABCDDDDDAAABCDDDDDDAABCDDDDDDAABCDDDDDDDABCDDDD` |
| Worst 2 | `rain` | `1.4%` (`2.2%`) | 50 | `AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA` |
| Worst 3 | `frog` | `2.2%` (`9.2%`) | 50 | `AAABCCCCDDDEAAABCCCDDDDAAAABBCCDDDEEAABBCCDDDDABBC` |
| Worst 4 | `crackling fire` | `2.4%` (`1.6%`) | 50 | `AAAAAAAAABAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAA` |
| Worst 5 | `pig` | `2.4%` (`3.5%`) | 50 | `ABBCCCDEFFGGGGGGGHIJCKLMMMNCCODPQQRCCSTTTUVWCCXYZa` |

*(Notice that even on the top classes `a ≈ c`: Qwen relies on string length/diversity rather than temporal order, while missing blatantly periodic 1 Hz strings like `clock tick` at `0.0%`!)*

---

## 4. What Failed, What Was Skipped, & Deviations From `PROTOCOL.md`
- **Failed:** Stage 1 Gate 1 (`a - c` CI crossed zero for all three LLMs) AND the 60-string Reading Check (`37.6%–62.5%` cal vs `33.3%` chance).
- **Skipped:** Stages 2 and 3 were skipped as pre-registered upon Gate 1 failure.
- **Deviation from `PROTOCOL.md`:** None on protocol/settings; added one VRAM-only engineering edit in `fc_core.py` (computing `lm_head` only on the final token to avoid full-sequence 3.15 GiB logit OOM) and the requested 200-clip `bs=1` uncached audit (`rescore_200_uncached.py`).

## 5. Strongest Argument AGAINST This Negative Result
BPE tokenization merges contiguous runs of identical uppercase letters (`"AAAA"`, `"DDDDDD"`) into variable-length chunks, stripping explicit step-count/period visibility in a single forward pass with no chain-of-thought — corroborated by the failed Reading Check (`37.6%–62.5%`). Even Qwen2.5-32B scored `12.98%` vs `10.21%` other-class (`+2.77 pp [+0.52, +5.29]`) from string length/diversity alone. Testing plain-English rhythm descriptions (where the reading check passes cleanly) and direct raw-vector relational tasks (`first_contact_v2/`) directly addresses this limitation.
