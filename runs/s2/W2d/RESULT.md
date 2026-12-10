# Wave 2d result (2026-12-07): the ticker from the GPTQ start passes W2d-A, B, C and D; W2d-A+ fails

Plan: `STAGE2_PLAN.md`, section "Wave 2d" (pre-registered 2026-12-05, cap 115 units). One A100-SXM4-40GB, packages
pinned as Wave 2b. Analysis: `report/w2d_analysis.py` writes `w2d_summary.json`. Exam: GSM8K test, 1,319 questions,
greedy, accuracy in %. Means are ± the standard error over seeds. A line "above T" passes if mean difference − 2·SE > T.

## Gate W2d-G: PASS

| check | result |
|---|---|
| versions and GPU as Wave 2b | ok (`gate_versions.json`, `pip_freeze.txt`) |
| GPTQ start exam | 682 / 1,319 (51.71%), as Wave 2b |
| 4-bit values at step 0 that differ from the GPTQ start | 0 of 497,614,848, in both arms |
| (c2d) share of 4-bit values changed per step, steps 1–10 | 0.172% at step 1 down to 0.112%; steps 6–10 mean 0.117% (P5 (c): 0.137%; band 0.046–0.41%) |
| (d2d) same | 0.028% to 0.030%; steps 6–10 mean 0.0295% (P5 (d): 0.034%; band 0.011–0.10%) |
| step-5 tripwire | not tripped, in the smoke test or in any of the 6 full runs that carry it |

## Pass lines

| line | difference | SE | diff − 2·SE | threshold | verdict | P5-style paired 95% |
|---|---|---|---|---|---|---|
| **W2d-A** (c2d) − (a2b-GPTQ) | +1.31 | 1.23 | −1.15 | above −2 | **PASS** | [−0.05, +2.68] |
| W2d-A+ (stretch) | +1.31 | 1.23 | −1.15 | above 0 | **FAIL** | same |
| **W2d-B** (c2d) − (d2d) | +1.69 | 2.03 | −2.37 | above −3 | **PASS** | [+0.27, +3.12] |
| **W2d-C** (c2d) − 16-bit RL (6 seeds) | −0.76 | 1.08 | −2.92 | above −4 | **PASS** | [−1.98, +0.46] |
| **W2d-D** (c2d) − (e2d) | +7.86 | 1.86 | +4.14 | above 0 | **PASS** | [+6.27, +9.45] |
| Prediction: (c2d) gains about +20 over its start, ends near 70 | +20.22 [+17.75, +22.69], ends 71.92 | | | | **right** | |
| Prediction: (c2d) and (d2d) end within 2 points | 1.69 apart | | | | **right** | |

## Arms

| arm | start | after 200 steps (seeds 1, 2, 3) | mean ± SE | gain over start (paired 95%) |
|---|---|---|---|---|
| (c2d) ticker, GPTQ start, carry = corrected − GPTQ value | 51.71 | 70.36, 71.57, 73.84 | **71.92 ± 1.02** | +20.22 [+17.75, +22.69] |
| (d2d) fp32 master copy = GPTQ's corrected values | 51.71 | 70.81, 72.93, 66.94 | **70.23 ± 1.75** | +18.52 [+16.03, +21.02] |
| (e2d) standard QAT: fp32 master copy = the original weights, round-to-nearest start | 46.32 | 67.10, 61.94, 63.15 | **64.06 ± 1.56** | +17.74 [+15.27, +20.21] |
| (a2b-GPTQ) 16-bit RL, then GPTQ to the final format (Wave 2b) | — | 71.95, 69.67, 70.20 | 70.61 ± 0.69 | — |
| 16-bit RL, P5 (a) + (a2b) | 54.66 | 6 seeds | 72.68 ± 0.35 | — |
| P5 (c) ticker, round-to-nearest start, fp32 scales | 48.14 | 69.67, 67.70, 68.39 | 68.59 ± 0.58 | +20.45 |
| P5 (d) fp32 master copy, same start | 48.14 | 68.08, 67.32, 64.29 | 66.57 ± 1.16 | +18.42 |

## Measured, no line

- **What the start is worth.** From the same start, the ticker and the master copy gain about the same (+20.2 and
  +18.5). Standard QAT gains about as much (+17.7) but starts 5.4 points lower, and ends 7.9 points under the ticker.
  (d2d) − (e2d) = +6.17 ± 2.34. So most of the lead over standard QAT comes from starting at GPTQ with its leftover
  kept, and the ticker keeps that leftover in 8 bits.
- **Against Wave 2b's frozen arms:** (c2d) − (c2b) +16.35, (d2d) − (d2b) +15.57 (one Wave 2b seed each).
- **Against P5** (other scales, so not the same format): (c2d) − P5 (c) +3.34 ± 1.17; (d2d) − P5 (d) +3.66 ± 2.10.
- **Share of 4-bit values changed per step** (mean over 200 steps): (c2d) 0.102–0.103%, (d2d) 0.030%, (e2d) 0.040%.
  P5: 0.112% and 0.033%.
- **Memory:** peak 29.89 GB for the ticker, 31.28 GB for both master-copy arms. Optimizer-plus-weight state per
  trained weight: 2.59 bytes (ticker) against 8.56 bytes (fp32 master copy). The carry broke its range 0 times.
- **Seconds per step:** 15.6–16.7 (c2d), 15.6–16.4 (d2d), 16.8–20.3 (e2d).
- **(e2d) seed 3 drifted into very long answers.** The share of training answers cut off at the length limit went from
  27% (first 20 steps) to 75% (last 20), and 99% of its final exam answers hit the 1,024-token exam limit. It still
  scored 63.15, between its other two seeds. It is kept and scored as registered. The other 8 runs ended with 2.6–10%
  of exam answers cut off.

## Spend

Balance 199.17 → 95.08 compute units, **104.1 units** of the 115 cap. The A100 was up 18:06 to 03:30 UTC (about
9.4 h). No run was skipped by the budget guard. `colab-job watch` downloaded the results and stopped the runtime
(exit 0); `colab sessions` showed none afterwards.

## Not tested

- A larger model, or a task other than GSM8K.
- Whether (e2d) seed 3's long answers are a property of standard QAT or seed chance: one run in three.
- GPTQ-start runs with fp32 scales (P5's format), so the +3.3 over P5 mixes the start and the format.
- Whether runs repeat bit-for-bit: they do not on this GPU (Wave 2b), so seeds include GPU noise.
