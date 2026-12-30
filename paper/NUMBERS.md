# Numbers sheet for the draft (frozen 2026-12-20; no runs after 2026-12-11)

Every number the prose needs, in paper order. ± is the standard error over seeds. "Minus ticker" > 0 means worse
than the ticker (losses) or, for accuracy, "ticker minus X" > 0 means the ticker is ahead.
Tables and figures already carry the full detail (Overleaf pack: `paper/icml/out/figures-pack.zip`); the prose only
needs the bold numbers. Source files are in brackets.

Method names, one per method: **ticker**, **fp32 copy**, **bf16 copy**, **FP8 copy**, **16-bit RL**,
**16-bit RL then GPTQ**, **standard QAT**, **ECO-AdamW**, **ECO-Muon**.

---

## Abstract / introduction (the four claims)

1. **ECO under Muon:** at the size ECO's rule produces, **about 5%** (0.046 ± 0.002) of the fed-back error reaches
   Muon's update. In training, tuned ECO-Muon ends at **3.3204**, level with a control whose 4-bit matrices never
   train (**3.3232**), and **0.032** behind the ticker. [runs/paper/M_ns_survival.json; runs/s2/W1e/RESULT.md]
2. **A carry beats a cheap master copy** (GPT-2, one format): the 4-bit carry beats the FP8 copy at the same
   **2.09 bytes** (by **0.025**); the 8-bit carry (**2.59 bytes**) beats the bf16 copy (**3.03 bytes**) by
   **0.003**. The fp32 copy (**8.00 bytes**) is **0.0010 ± 0.0002** lower than the ticker. [runs/s2/W3a, W1d]
3. **RL:** at 0.8B the ticker ties 16-bit RL then GPTQ (**+1.31 ± 1.23** points) and the fp32 copy
   (**+1.69 ± 2.03**). At 4B it is **1.47 ± 0.85** points behind 16-bit RL then GPTQ. [runs/s2/W2d, runs/s3/W3g]
4. **Memory:** **2.59** vs **8.00** bytes per weight (**3.1×**; 8.56 and 3.3× in RL). The carry alone gives
   **1.94×** (5.03 ÷ 2.59), 8-bit momentum the rest. Peak memory **0.32×** the standard setup, **0.87×** bf16 with
   random rounding. At 4B the fp32 copy did not fit on a 96 GB GPU; the ticker did. [runs/paper/P6_memory.json]

## Section 3: mechanism (why ECO breaks under Muon)

GPT-2 small, 48 block matrices, real gradients; share of an injected error that arrives (1 = all):
- SGD-momentum and Adam with ECO's rule: **1.00** at every size; cosine with the error **1.00**.
- Muon: **7.6** at error/momentum 0.01, **5.1** at 0.1, **0.90** at 1, **0.093** at 10, **0.046** at ECO's size
  (about 22× the momentum at learning rate 1e-3). Cosine **0.77** falling to **0.65**.
- Why: orthogonalisation sets the momentum's singular values to about 1. About **22%** of the error's energy only
  changes singular values; scaling the momentum by 1,000 changes Muon's update by **under 0.02%**.
[runs/paper/M_RESULT.md, M_ns_survival.json] → Figure 2.

## Section 4: method (bytes)

| per weight | 4-bit + FP8 scale | carry or copy | momentum | total | stored 4-bit too (RL) |
|---|---|---|---|---|---|
| ticker | 0.5625 | 1 | 1.03 | **2.59** | 2.59 |
| bf16 copy | – | 2 | 1.03 | 3.03 | 3.59 |
| fp32 copy, 8-bit momentum | – | 4 | 1.03 | 5.03 | 5.59 |
| fp32 copy | – | 4 | 4 | **8.00** | **8.56** |

Carry k ∈ [−127, 127] = k/254 of the gap on its side; scales recomputed every step, carry re-encoded against them.
→ `tables/tab_bytes.tex`.

## Section 5: results

### 5.1 GPT-2 small, 100M tokens, final format (FP8 scales), same A100 type → Figure 1, Table 2
| method | bytes | final loss | minus ticker |
|---|---|---|---|
| **ticker** | 2.59 | **3.2903 ± 0.0005** | — |
| fp32 copy (2 seeds) | 8.00 | 3.2891 ± 0.0006 | −0.0010 ± 0.0002 |
| fp32 copy, 8-bit momentum (2 seeds) | 5.03 | 3.2892 ± 0.0012 | −0.0010 ± 0.0004 |
| bf16 copy, random rounding | 3.03 | 3.2934 ± 0.0008 | +0.0031 ± 0.0005 |
| bf16 copy, round to nearest | 3.03 | 3.3004 ± 0.0002 | +0.0100 ± 0.0003 |
| 6-bit carry | 2.34 | 3.2959 ± 0.0010 | +0.0055 ± 0.0006 |
| 4-bit carry | 2.09 | 3.3082 ± 0.0005 | +0.0178 ± 0.0001 |
| FP8 copy, random rounding | 2.09 | 3.3330 ± 0.0005 | +0.0427 ± 0.0001 |

### 5.2 GPT-2 small, first format (fp32 scales, ticker 2.78 bytes) → Table 2, upper block
- ticker **3.2888 ± 0.0002**; fp32 copy −0.0013 ± 0.0005; fp32 copy with AdamW −0.0040 ± 0.0003;
  exact fp32 carry (Kahan) −0.0012 (1 seed).
- ECO-AdamW **+0.0210 ± 0.0003** (round to nearest), +0.0798 ± 0.0002 (random rounding).
- ECO-Muon, tuned: **+0.0320 ± 0.0001** (round to nearest), +0.0346 ± 0.0001 (random rounding).
- Naive random rounding, no carry: +0.1599 (1 seed).
- bf16 with random rounding, then rounded to nearest: +0.0463 ± 0.0018; then GPTQ: +0.0122 (1 seed).
- fp32 Muon then rounded to nearest +0.0419; then GPTQ +0.0091 (1 seed each).
- ECO-AdamW vs the fp32 copy with AdamW: **0.025** behind.

### 5.3 Over training → `figures/gap_over_training.pdf`
- 8-bit carry: gap to the fp32 copy stays below about **0.003** for all 100M tokens (0.001 in the same format).
- 4-bit carry: **+0.005** at 10M tokens → **+0.021** at 100M; 6-bit **+0.002** → **+0.008**.
- From scratch (45M model, 0.9B tokens): the 8-bit gap shrinks from about **0.02** to about **0.009**.
  Final: ticker **3.9195 ± 0.0039**, fp32 copy 3.9102 ± 0.0016 (−0.0093 ± 0.0023).
  bf16 with random rounding then GPTQ: +0.0028 (1 seed); then rounded to nearest: +1.1388 (1 seed).

### 5.4 RL, Qwen3.5-0.8B, GSM8K, GPTQ start, 3 seeds, 200 steps → Figure 4
| method | accuracy (%) | ticker minus it |
|---|---|---|
| **ticker** (start 51.71) | **71.92 ± 1.02** | — |
| fp32 copy (DeepSeek-V4 recipe) | 70.23 ± 1.75 | +1.69 ± 2.03 |
| 16-bit RL then GPTQ | 70.61 ± 0.69 | +1.31 ± 1.23 |
| 16-bit RL, scored in 16 bits (6 seeds) | 72.68 ± 0.35 | −0.76 ± 1.08 |
| standard QAT (round-to-nearest start) | 64.06 ± 1.56 | **+7.86 ± 1.86** |

Earlier round-to-nearest start: ticker 48.14 → 68.59 ± 0.58 (gain **+20.4**, 95% interval +18.0 to +22.9).
LoRA in 16 bits then rounded: 48.1 → 47.7 (no 4-bit value changed). Learning rate 4e-5 for every method.

### 5.5 RL, Qwen3.5-4B, MATH-500, 3 seeds, 200 steps, one 96 GB GPU → Figure 5
| method | start | accuracy (%) |
|---|---|---|
| **ticker, GPTQ start** | 70.2–70.4 | **83.20 ± 0.95** |
| ticker, round-to-nearest start | 68.8 | 81.67 ± 0.74 |
| fp32 copy, round-to-nearest start | 68.8 | 83.87 ± 0.73 |
| 16-bit RL then GPTQ | — | 84.67 ± 0.48 |
| 16-bit RL, scored in 16 bits | 72.1 | 84.73 ± 0.47 |

Ticker (GPTQ start) minus 16-bit RL then GPTQ **−1.47 ± 0.85**; minus 16-bit RL −1.53 ± 0.79. Same start (round to
nearest), ticker minus fp32 copy **−2.20 ± 1.33**. The fp32 copy was not rerun from GPTQ (unmatched, −0.67 ± 1.31).
Exam curve, steps 0/50/100/150/200: ticker (GPTQ) 70.3 / 81.7 / 81.9 / 83.5 / 83.2; fp32 copy 68.8 / 81.4 / 82.1 /
82.1 / 83.9. Learning rate carried over from 0.8B, not re-tuned.
Memory at 4B: the fp32 copy ran out of memory at every setting tried and ran with its copy and momentum in main memory
(about **29 GB** of state; 58 GB was the whole run's main-memory peak); the ticker ran entirely on the GPU; 16-bit RL fit only at the smallest setting. Seconds per step:
ticker 51–60, fp32 copy 53–69, 16-bit 51–53.

### 5.6 Memory and speed, Qwen3.5-0.8B, one T4, 2 × 1,024 tokens
| setup | peak (GiB) | × standard | seconds per step |
|---|---|---|---|
| standard: bf16 + fp32 copy + fp32 AdamW | 11.74 | 1.00 | 6.3 |
| fp32 Muon | 10.33 | 0.88 | 7.3 |
| bf16 with random rounding, 8-bit momentum | 4.31 | 0.37 | 11.5 |
| **ticker** | **3.74** | **0.32** | 13.5 |
Ticker ÷ bf16 with random rounding: **0.87** at the peak, 0.91 between steps. No fused kernel.

## Section 6: discussion / limits
- 4B: 1.5 to 2.2 points behind on average; pass lines W3-A/B/C and W3g-A not met.
- Noise model predicted a 12-bit carry for RL; 8 bits worked (P3b, P3c not met).
- Step about **2×** slower than standard (13.5 vs 6.3 s), no fused kernel.
- Single-seed rows: the GPTQ rows on GPT-2 and the from-scratch bf16 rows.
- Not tested: above 4B, pre-training at scale, AdamW with the ticker in RL.

## Appendix
Pass/fail table: **41 lines, 17 not met** fully or in part → `tables/tab_criteria.tex`.
Pre-registration: stage 1 lines are in git from 2026-10-29 to 10-31; stage 2 lines were committed only on 2026-12-10,
so say "written before each run", not "verifiable in git", for stage 2.
