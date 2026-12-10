# Wave 3g: the ticker at 4B from a GPTQ start, 3 seeds (2026-12-10)

**W3g-C passes; W3g-A and W3g-S fail. The decision rule says report 4B as it is: the ticker's mean is 83.2, under
83.7, so the fp32 copy is not rerun from a GPTQ start.** Starting from GPTQ raised the ticker from 81.7 (Wave 3) to
83.2 on average and halved its gap to 16-bit RL then GPTQ (−3.00 → −1.47 points), but with three seeds the gap is
not small enough for the strict line, and the gain over Wave 3's ticker is not clear of chance.

Setup: as Wave 3's ticker runs (Qwen3.5-4B, 200 RL steps on MATH training problems, seeds 1–3 with Wave 3's question
order, Wave 3's final settings, one RTX PRO 6000 Blackwell Workstation Edition per run, on-demand on Vast.ai), except
the start: 4-bit weights = GPTQ of the pretrained model (128 MATH calibration examples, seed 1234), ticker carry =
GPTQ's corrected value minus the 4-bit value, trimmed (`--leftover trim`). Each machine built the start itself
(`s3f_gptq_start.py`); the three start hashes are equal (`d54bba61…`). Every run is scored as its final 4-bit model on
MATH-500 with vLLM's 4-bit kernel, greedy, 500 problems. Mean ± standard error over 3 seeds (sample std / √3).

## Final 4-bit exam, MATH-500 accuracy (%)

| | Seed 1 | Seed 2 | Seed 3 | Mean ± SE |
|---|---|---|---|---|
| **ticker, GPTQ start (Wave 3g)** | 81.4 | 83.6 | 84.6 | **83.20 ± 0.95** |
| ticker, round-to-nearest start (Wave 3) | 82.2 | 82.6 | 80.2 | 81.67 ± 0.74 |
| fp32 copy, round-to-nearest start (Wave 3) | 84.6 | 82.4 | 84.6 | 83.87 ± 0.73 |
| 16-bit RL then GPTQ (Wave 3) | 84.0 | 85.6 | 84.4 | 84.67 ± 0.48 |
| 16-bit RL, unrounded (Wave 3) | 84.0 | 85.6 | 84.6 | 84.73 ± 0.47 |

Step-0 exam of the GPTQ start: 70.2, 70.4, 70.4 (round-to-nearest start: 68.8). **Prediction (start above 68.8): held.**
Exams during training (steps 0/50/100/150/200): seed 1 70.2/81.2/79.8/82.6/81.4; seed 2 70.4/82.0/82.8/84.2/83.6;
seed 3 70.4/81.8/83.0/83.8/84.6.

## Pass lines (fixed before the runs; paired by seed; passes if mean − 2·SE > threshold)

| Line | Per-seed difference (points) | Mean ± SE | Mean − 2·SE | Threshold | Result |
|---|---|---|---|---|---|
| W3g-A ticker (GPTQ) − 16-bit RL then GPTQ | −2.6, −2.0, +0.2 | −1.47 ± 0.85 | −3.17 | −2 | **FAIL** (stretch above 0: FAIL) |
| W3g-C ticker (GPTQ) − 16-bit RL unrounded | −2.6, −2.0, 0.0 | −1.53 ± 0.79 | −3.11 | −4 | **PASS** |
| W3g-S ticker (GPTQ) − ticker (Wave 3) | −0.8, +1.0, +4.4 | +1.53 ± 1.52 | −1.52 | 0 | **FAIL** |

Decision rule (fixed before the runs): ticker mean ≥ 83.7 → propose the fp32 copy from the same GPTQ start; lower →
report 4B as it is. Mean 83.20: **report 4B as it is.**

## Measured, no line

- **Against the fp32 copy** (Wave 3, round-to-nearest start): −3.2, +1.2, 0.0 → −0.67 ± 1.31. The ticker from a GPTQ
  start lands about level with the fp32 copy from a round-to-nearest start; the two did not start from the same
  values, so this is not a like-for-like comparison.
- **Gain from the start:** +12.9 points (70.3 → 83.2); Wave 3's ticker also gained +12.9 (68.8 → 81.7). The GPTQ start's
  1.5-point head start is about all the difference at the end.
- **Share of 4-bit values changed per step:** 0.172% at step 1 on every seed (Wave 2d's GPTQ start gave 0.172% too),
  0.091% over the run (Wave 3's ticker: 0.105%).
- **In-run checks:** all three passed the start check (0 values moved) and the step-1 check (generator-vs-trainer
  gap 0.0017–0.0019, under 0.01). No tripwire.

## What went wrong, and what was changed

- **Seed 2 ended with exit 7, after finishing.** `s3e_rl.py` crashed three times while writing its summary file,
  after step 200 and the step-200 exam (83.6%). Step 160 had no update (every question's answers were all right or
  all wrong: loss 0, nothing to learn), so it had no weight-refresh time, and the timing mean added None. The log has
  all 200 steps and the full exam. `report/w3g_analysis.py` was changed after this (before seed 1 ended and before
  any line was computed) to follow the plan's words: only a run that stops *before step 200* is scored as not
  learning. The two restarts cost about 7 minutes. The bug needs fixing in a new copy of the trainer before reuse.
- **Launch:** the Vast credit ($27.72) was below the $31 cap; the credit check was overridden at the owner's word.
  Prices were $1.48–1.52/h, so seed 3 did not fit under $31 and was started 15 minutes later after the owner raised
  the cap to $34.

## Money

$16.66 by the launcher's count (seed 1 $6.00, seed 2 $5.58, seed 3 $5.08; one attempt each); Vast credit went from
$27.72 to $10.86 ($16.86). Last projection $16.70: **$0.16 over** (by the credit). Spent on Vast in total: $64.35
(Wave 3 with W3s2 $45.59, W3s $1.90, Wave 3g $16.86). No machine is running.

## Not tested / caveats

- 3 seeds: the standard error has 2 degrees of freedom, so it is itself rough; W3g-A missed by 1.17 points at the
  low end, mostly because of seed 1.
- The fp32 copy was not run from the GPTQ start (the decision rule did not call for it), so ticker vs fp32 copy from
  the same start is untested at 4B.
- One task, one model size, one learning rate, 200 steps.
- The comparison arms are Wave 3's runs from the day before (same seeds, questions, settings, GPU model, software);
  not rerun.
