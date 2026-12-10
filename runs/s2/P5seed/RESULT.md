# P5 re-analysed with seed-to-seed spread (2026-12-04, no new runs)

Script `report/p5_seedlevel.py` → `P5_seedlevel.json`. P5's 95% intervals pooled the seeds for each question and
paired the arms question by question, so they count the spread over exam questions only. Wave 2 showed that a rerun
moves 1–3 points between seeds, so here each difference of arm means over seeds 1–3 gets a seed-level standard error:
unpaired, SE = sqrt(sd_X²/3 + sd_Y²/3), and paired by seed number. "Mean − 2 SE" is the form Wave 2b's lines use.
This is an analysis, not a pass line; P5's registered lines and verdicts stand as reported.

| arm (GSM8K exam after 200 steps, %) | seed 1 | seed 2 | seed 3 | mean | sd |
|---|---|---|---|---|---|
| (a) 16-bit RL (P5) | 72.93 | 71.11 | 72.86 | 72.30 | 1.03 |
| (b) LoRA: 4-bit + 16-bit add-on (P5) | 70.58 | 70.20 | 72.78 | 71.19 | 1.39 |
| (c) ticker, round-to-nearest start (P5) | 69.67 | 67.70 | 68.38 | 68.59 | 1.00 |
| (d) fp32 master copy, round-to-nearest start (P5) | 68.08 | 67.32 | 64.29 | 66.57 | 2.01 |
| 16-bit RL rerun, flash-linear-attention 0.6.1 (W2) | 68.38 | 69.98 | 71.72 | 70.03 | 1.67 |
| 16-bit RL rerun, pinned to P5's 0.6.0 (W2b) | 73.69 | 72.63 | 72.86 | 73.06 | 0.56 |

| difference | mean ± SE (unpaired) | per seed | paired SE | mean − 2 SE (paired) |
|---|---|---|---|---|
| (c) − (a): ticker vs 16-bit | −3.71 ± 0.83 | −3.26, −3.41, −4.47 | 0.38 | −4.48 |
| (c) − (d): ticker vs fp32 master copy | +2.02 ± 1.29 | +1.59, +0.38, +4.09 | 1.09 | −0.17 |
| (b) − (c): LoRA (with its 16-bit add-on) vs ticker | +2.60 ± 0.99 | +0.91, +2.50, +4.40 | 1.01 | +0.59 |
| W2 (0.6.1) − (a) | −2.27 ± 1.13 | −4.55, −1.14, −1.14 | 1.14 | −4.55 |
| W2b (0.6.0) − (a) | +0.76 ± 0.68 | +0.76, +1.52, 0.00 | 0.44 | −0.12 |
| W2b (0.6.0) − W2 (0.6.1) | +3.03 ± 1.02 | +5.31, +2.65, +1.14 | 1.22 | +0.60 |

What changes for the paper:
- **Ticker vs 16-bit RL** stays clear: 3.7 ± 0.8 points behind, with every seed 3.3–4.5 behind.
- **Ticker vs the fp32 master copy** is no longer a win: +2.0 ± 1.3. P5d's line (lower end above −3) would still pass
  with seed-level errors, but the honest wording is "comparable", not "ahead".
- **LoRA with its 16-bit add-on** is ahead of the ticker by 2.6 ± 1.0. As before, it is not a 4-bit model; rounded to
  4 bits it scores its start.
- **Reproducibility:** with every package pinned to P5's, 16-bit RL reproduces P5 (+0.8 ± 0.7). The one unpinned run
  set (flash-linear-attention 0.6.1, otherwise identical) scored 3.0 ± 1.0 lower. Three seeds per side, so this
  suggests the kernel library version moves RL results by points, but does not prove it. Pin every package in the
  released code.

Not tested: more seeds; whether 0.6.1 differs from 0.6.0 in the training forward/backward numerics.
