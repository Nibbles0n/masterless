# Wave 2b result (2026-12-04): 16-bit reproduced; ticker from the GPTQ start fails W2b-A and W2b-C as run

Plan: `STAGE2_PLAN.md`, section "Wave 2b". Every package was pinned to P5's versions. Two A100-SXM4-40GB runtimes were
used: A for the gate, the checks, (a2b) and its roundings; B for the GPTQ start, (c2b) and (d2b). Analysis:
`report/w2b_analysis.py` writes `w2b_summary.json`. Why the 4-bit arms froze, and the proposed fix: `POSTMORTEM.md`.
Exam: GSM8K test, 1,319 questions, greedy, accuracy in %. Means are ± the standard error over seeds.

**Stopped early.** At about 20:30 UTC the owner said "stop what is useless". Runtime B ran (d2b) seed 1 to the end.
Then a helper script on the runtime (`w2b_stopper.py`, put there by another session) ended the job. So (c2b) and
(d2b) have **one seed each**, and seeds 2–3 were not run. (c2b) seed 2 was killed during its setup, before any step.
Its log is kept.

## Gate W2b-G (setup): PASS on both runtimes

| runtime | versions vs pinned list | GPU | 16-bit starting exam |
|---|---|---|---|
| A | equal (torch 2.13.0+cu130, vllm 0.32.0, transformers 5.19.0, flash-linear-attention 0.6.0, fla-core 0.6.0) | A100-SXM4-40GB | 721 / 1,319 |
| B | equal | A100-SXM4-40GB | 721 / 1,319 (the GPTQ script's `float` score) |

`pip freeze` from each runtime: `pip_freeze_A.txt`, `pip_freeze_B.txt`.

## Pass lines

The registered rule needs at least 2 seeds in each arm to measure seed spread. With one seed of (c2b), the standard
error (SE) below comes only from the arms that have 3 seeds. One-seed arms add spread of their own, so the full SE
could only be larger, and (difference − 2·SE) only lower. A line is therefore called **FAIL as run** when even this
upper bound is at or below its threshold. More seeds could still move the (c2b) mean. For W2b-A to pass, seeds 2–3
would have to average about 78%, above every 16-bit run made so far. P5's question-paired 95% interval is reported
beside each line; it does not decide.

| line | difference | SE (known arms) | diff − 2·SE (at most) | threshold | verdict | P5-style paired 95% |
|---|---|---|---|---|---|---|
| **W2b-A** (c2b) − (a2b-GPTQ) | −15.04 | 0.69 | −16.41 | above −2 | **FAIL as run** | [−17.34, −12.74] |
| W2b-A+ (stretch) | −15.04 | 0.69 | −16.41 | above 0 | **FAIL as run** | same |
| **W2b-B** (c2b) − (d2b) | +0.91 | — | — | above −3 | **not decided** (one seed each; both arms froze) | [−1.35, +3.17] |
| **W2b-C** (c2b) − 16-bit RL (6 seeds) | −17.11 | 0.35 | −17.80 | above −4 | **FAIL as run** | [−19.34, −14.88] |
| Prediction: gap to 16-bit about −2 (P5: −3.72) | −17.11 | | | | **wrong**: the gap grew about 4.6× | |

## Arms

| arm | seeds | start | after 200 steps (per seed) | mean ± SE | gain over start (paired 95%) |
|---|---|---|---|---|---|
| (a2b) 16-bit RL | 3 | 54.66 | 73.69, 72.63, 72.86 | **73.06 ± 0.32** | +18.40 [+15.96, +20.84] |
| (a2b-RTN): (a2b) rounded to nearest, final format | 3 | — | 63.46, 62.02, 65.50 | 63.66 ± 1.01 | — |
| (a2b-GPTQ): (a2b) rounded with GPTQ, final format | 3 | — | 71.95, 69.67, 70.20 | **70.61 ± 0.69** | — |
| (c2b) ticker, GPTQ start, carry 0 | 1 | 51.71 | 55.57 | 55.57 | +3.87 [+1.25, +6.49] |
| (d2b) fp32 master copy, GPTQ start | 1 | 51.71 | 54.66 | 54.66 | +2.96 [+0.42, +5.50] |
| P5 (a) 16-bit RL, for reference | 3 | 54.66 | 72.93, 71.11, 72.86 | 72.30 ± 0.59 | |
| P5 (c) ticker, round-to-nearest start | 3 | 48.14 | 69.67, 67.70, 68.39 | 68.59 ± 0.58 | |
| P5 (d) fp32 master copy, round-to-nearest start | 3 | 48.14 | 68.08, 67.32, 64.29 | 66.57 ± 1.16 | |
| 16-bit RL reference (P5 (a) + (a2b)) | 6 | | | 72.68 ± 0.35 | |

## Measured, no line

- **(a2b) vs P5's (a): +0.76 ± 0.68** (paired [−0.71, +2.22]). With the packages pinned, 16-bit RL lands on P5's
  result. Wave 2's (a2) was −2.27 with the same seeds and settings, with flash-linear-attention 0.6.1 instead of
  0.6.0. That is consistent with the package version causing Wave 2's gap, though not proof: it is one environment
  difference, and runs on the GPU do not repeat exactly (below).
- **Rounding a 16-bit RL model:** nearest is 6.95 ± 1.22 points below GPTQ. GPTQ costs 2.45 points against the
  unrounded model (73.06 → 70.61), and sits 2.07 ± 0.77 under the 6-seed 16-bit reference.
- **GPTQ start (before any RL), final format:** 51.71% (682 / 1,319). Unrounded: 54.66; nearest, fp32 scales: 48.14;
  nearest, final format: 46.32. GPTQ took 254 s. Projecting onto the format's own rule changed 410 codes out of
  497.6M (0.00008%).
- **How far GPTQ moved each weight**, in 4-bit grid gaps on GPTQ's own scales (`gptq_leftover.json`, measured on
  runtime B):
  - 77.1% of values are the 16-bit weight's nearest grid value;
  - 3.8% are more than one gap away;
  - the mean distance is 0.35 of a gap.
- **Share of 4-bit values changing per step** (mean over 200 steps):

  | run | share changing per step |
  |---|---|
  | (c2b) | 0.0000586% |
  | (d2b) | 0.0000497% |
  | P5 (c) seed 1 | 0.112% |
  | P5 (d) seed 1 | 0.033% |

  That is about 700–1,900 times fewer. The training reward over the last 50 steps was 0.487 for (c2b) and 0.485 for
  (d2b), against 0.67 / 0.71 for P5 (c) / (d) and 0.73 for (a2b). See `POSTMORTEM.md`.
- **Peak memory and seconds per step:**

  | arm | peak memory | seconds per step |
  |---|---|---|
  | (a2b) | 29.31 GB | 15.12 / 15.21 / 15.53 |
  | (c2b) | 29.89 GB | 20.09 |
  | (d2b) | 31.28 GB | 18.97 |

- **Does a run repeat itself on the GPU?** This was Wave 2's skipped check: 3 steps, 4 questions × 4 answers, fake
  reward, saved weights, on runtime A.
  - `p5_rl.py` run twice: **not bit-for-bit**. The logged rows differ, and all 320 of 320 weight tensors differ.
  - `p5_rl.py` vs `s2_rl.py --scales fp32`: also not bit-for-bit, 320 of 320 differ.

  So two runs with the same seed drift apart on this GPU. That makes the second comparison uninformative about code
  differences: `check/gpu_p5_vs_p5.json`, `check/gpu_p5_vs_s2.json`, `check/exit_codes.txt` (exit 1 = not equal).
  Earlier CPU checks are the evidence that the two scripts match.

## Spend

Balance 291.15 → 234.77 compute units, **56.4 units** of the 110 cap.

| runtime | up | time |
|---|---|---|
| A | 14:33 to 17:59 UTC | about 3.4 h |
| B | 18:13 to about 21:00 UTC | about 2.8 h |

Runtime B waited about 3.5 hours for an A100: Colab refused a second A100 while A was up, 39 times. Ending the job
from inside the runtime left `colab-job` with no exit code (`colab-job watch` exit 4), so it neither downloaded nor
stopped the runtime. It was downloaded and stopped by hand about 8 minutes later (about 1.3 units idle).

## Not tested

- (c2b) and (d2b) seeds 2–3. W2b-B is undecided.
- Whether a GPTQ start with a seeded carry (GPTQ's own rounding leftover, proposed in `POSTMORTEM.md`) trains like
  P5's round-to-nearest start.
- Whether the small exam gains of (c2b) and (d2b) come from the parts trained in float (embedding, norms, small
  vectors) rather than from the 4-bit matrices.
- Which package caused Wave 2's lower 16-bit result: only flash-linear-attention was compared, with no run of 0.6.1
  inside the pinned environment.
- The run JSONs record `study: "W2"` (unchanged `s2_rl.py`). Their folder `runs/s2/W2b/` marks them as Wave 2b.
