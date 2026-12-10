# Wave 2c result (2026-12-05): gate W2c-G FAIL at the smoke test, no full run made

Plan: `STAGE2_PLAN.md`, section "Wave 2c", and the change-log entry of 2026-12-05 ~00:10 UTC (leftover trimmed, owner:
"Yes, with trim"). One A100-SXM4-40GB runtime, 02:28 to 03:03 UTC. The job stopped itself at the gate, as written, and
`colab-job` downloaded the files and stopped the runtime. Files: `gate_start.txt`, `gate_smoke.txt`, `gptq_start.json`,
`smoke/`, `job.log`, `launch.log`.

## Gate W2c-G

| part | check | measured | wanted | verdict |
|---|---|---|---|---|
| start | package versions and GPU as Wave 2b | equal; A100-SXM4-40GB | equal | ok |
| start | GPTQ start exam | 682 / 1,319 | 682 | ok |
| smoke | (c2c) step 0: 4-bit values moved from the GPTQ start | 0 of 497,614,848 | 0 | ok |
| smoke | (d2c) step 0: 4-bit values moved from the GPTQ start | 0 of 497,614,848 | 0 | ok |
| smoke | (c2c) step 1: share of 4-bit values changed | 0.00035% | 0.075% to 0.678% | **FAIL** (too few) |
| smoke | (c2c) step 2 | 0.032% | 0.056% to 0.507% | **FAIL** (too few) |
| smoke | (c2c) step 3 | 0.043% | 0.055% to 0.492% | **FAIL** (too few) |
| smoke | (d2c) step 1 | 0.028% | 0.053% to 0.480% | **FAIL** (too few) |
| smoke | (d2c) step 2 | 0.030% | 0.021% to 0.192% | ok |
| smoke | (d2c) step 3 | 0.030% | 0.016% to 0.144% | ok |

**W2c-G: FAIL.** As registered, nothing else ran, so lines W2c-A, A+, B, C and D are not decided.

## Measured, no line

- **The GPTQ start on the whole model** (`gptq_start.json`, `gptq_info.leftover`), over 497.6 M decoder-matrix weights:
  - 3.46% of GPTQ's corrected values lie beyond ±6 of their block;
  - re-rounding the untrimmed corrected values would change 3.19% of 4-bit values (1.26% if first clipped to ±6);
  - the trim changes 11.6% of leftovers for the ticker and 10.9% for the fp32 copy;
  - the trimmed start re-rounds 0 values in the GPTQ step's own check. In the RL script on the GPU, (c2c) logged a
    re-rounding share of 4·10⁻⁹ (about 2 values) and (d2c) 0.
  - GPTQ leftovers average 0.238 of a gap (an even spread would give 0.25); 377 values lie outside half a gap.
- **The step size is the same as P5's.** The update's root-mean-square was 1.073·10⁻⁶ in both smoke runs and in P5's
  seed-1 runs. What differs is how many values are close to a rounding boundary.
- **Share changed per step, seed 1:**

  | run | step 1 | step 2 | step 3 | later |
  |---|---|---|---|---|
  | (c2c) ticker, trimmed GPTQ start | 0.00035% | 0.032% | 0.043% | not run |
  | P5 (c) ticker, round-to-nearest start | 0.226% | 0.169% | 0.164% | 0.126% at step 12; mean over 200 steps 0.112% |
  | (d2c) fp32 copy, trimmed GPTQ start | 0.028% | 0.030% | 0.030% | not run |
  | P5 (d) fp32 copy, round-to-nearest start | 0.160% | 0.064% | 0.048% | 0.033% from step 9; mean 0.033% |
  | Wave 2b (c2b), GPTQ start, carry 0 | | | | mean 0.0000586% |

  (d2c) runs from its first step at about the rate P5 (d) settles to. P5's higher first steps look like a feature of
  its own start, and the gate's step-1 band was copied from them. (c2c) starts near zero and climbs (0.032% → 0.043%).
  It is about 700 times faster than Wave 2b's frozen ticker by step 3, but still about 4 times below P5 (c) at the same
  step. Whether it reaches P5's rate later was not measured.
- Seconds per step in the smoke test (32 questions): 40.5 for (c2c), 40.3 for (d2c).

## Spend

The runtime was up about 35 minutes (02:28:23 to 03:03:26 UTC): about 5.6 units at 9.59 units an hour. The balance
after the stop was 199.17. The balance just before the start was not read: Wave 3a used the same account in between.

## Not tested

- Any full run: (c2c), (d2c) and (e2c) seeds 1–3.
- How (c2c)'s change rate develops after step 3.
- The untrimmed GPTQ leftover on the GPU (the CPU tests predicted a 3–4% jump at step 1).
- `jobW2c.sh` printed `tail: option used in invalid context -- 2` when it showed the smoke logs after the failure.
  The smoke logs themselves are complete in `smoke/`.
