# Wave 3: Qwen3.5-4B, RL on MATH, 3 arms x 3 seeds (2026-12-09 to 12-10)

**All three pass lines FAIL.** The ticker learns (4-bit start 68.8% → 81.7% on MATH-500), but it ends 2–3 points
behind both the standard 4-bit method and the 16-bit model rounded with GPTQ, and the gap is larger than the lines
allowed.

Setup: Qwen3.5-4B, 200 RL steps on MATH training problems, seeds 1–3, one RTX PRO 6000 Blackwell Workstation Edition
per run (Vast.ai). Every arm is scored as its **final 4-bit model** (NVFP4 values, FP8 block scales) on MATH-500 with
vLLM's 4-bit kernel, greedy, 500 problems. Arms: **ticker** (4-bit weights only, no full-precision copy);
**copy4** (standard 4-bit training with an fp32 master copy kept in main memory, `--offload`); **float** (16-bit
training, then rounded to 4 bits with GPTQ at the end). Numbers are mean ± standard error over the 3 seeds (sample
standard deviation / √3).

## Final 4-bit exam, MATH-500 accuracy (%)

| Arm | Seed 1 | Seed 2 | Seed 3 | Mean ± SE |
|---|---|---|---|---|
| ticker | 82.2 | 82.6 | 80.2 | 81.67 ± 0.74 |
| copy4 (fp32 master copy) | 84.6 | 82.4 | 84.6 | 83.87 ± 0.73 |
| float, rounded with GPTQ | 84.0 | 85.6 | 84.4 | 84.67 ± 0.48 |
| float, 16-bit (not rounded) | 84.0 | 85.6 | 84.6 | 84.73 ± 0.47 |
| float, rounded to nearest (no GPTQ) | 80.8 | 84.8 | 83.4 | 83.00 ± 1.17 |

Starts: 4-bit start (ticker and copy4, same weights) 68.8% on every seed; 16-bit start 72.13 ± 0.74%.

## Pass lines (fixed before the runs; paired by seed; passes if mean − 2·SE > threshold)

| Line | Per-seed difference (points) | Mean ± SE | Mean − 2·SE | Threshold | Result |
|---|---|---|---|---|---|
| W3-A ticker − float-GPTQ | −1.8, −3.0, −4.2 | −3.00 ± 0.69 | −4.39 | −2 | **FAIL** (stretch above 0: FAIL) |
| W3-B ticker − copy4 | −2.4, +0.2, −4.4 | −2.20 ± 1.33 | −4.86 | −3 | **FAIL** (stretch above 0: FAIL) |
| W3-C ticker − float 16-bit | −1.8, −3.0, −4.4 | −3.07 ± 0.75 | −4.57 | −4 | **FAIL** |

On seeds 1 and 2 alone, W3-C had passed (−2.4 ± 0.6, low −3.6). Seed 3's ticker (80.2) was its lowest and moved
it under the line. These are the three-seed numbers the plan asked for; the two-seed numbers were marked preliminary.

## Measured, no line

- **Gain from each start:** ticker +12.9 points, copy4 +15.1 (same 4-bit start), float +12.6 (from a 16-bit start
  3.3 points higher). The ticker gains as much as 16-bit training, but less than copy4 from the same start.
- **Per problem** (1,500 seed-problem pairs): ticker right and GPTQ model wrong 75, the reverse 120; ticker vs copy4 76
  and 109; ticker vs 16-bit 72 and 118.
- **GPTQ vs round to nearest** for the float arm: GPTQ +1.67 on average (+3.2, +0.8, +1.0); GPTQ − 16-bit −0.07.
- **Share of 4-bit values changed per step:** ticker 0.105%, copy4 0.028% (3.7 times fewer). The ticker moves more
  values and still ends lower.
- **Seconds per step:** ticker 51–60, copy4 51–69, float 51–53. **Peak GPU memory:** ticker 79.3 GB, copy4 72.6 GB
  (master copy in main memory), float 76.3 GB.
- **Interruptions:** copy4 s1 ran on an interruptible machine that Vast stopped 4 times (back after 5, 5, 42 and 4
  minutes); each time the run went on on the same machine, and its file records resumes from saves at steps 50 and
  175. Three other runs' first interruptible machines were stopped before their first save and were moved to
  on-demand machines at the owner's word; copy4 s2's first machine did not come back within the hour and was rerun
  from scratch. No run stopped for its own reasons; none is scored as "not learning".
- **Money:** $44.93 for the 9 runs (failed and interrupted attempts included; one run lost to its machine and rerun
  from scratch, 1 of the 2 allowed) plus $0.66 for the W3s2 smoke test, **$45.59**. Per run $2.82–6.58.

## Not tested / caveats

- 3 seeds: the standard error has 2 degrees of freedom, so it is itself rough.
- The 16-bit start's exam differs across seeds (73.6, 71.6, 71.2) although the weights are the same: vLLM's 16-bit
  run is not bit-exact. The 4-bit kernel exam was the same on all three (68.8).
- The analysis script `report/w3_analysis.py` was written after the runs ended (the plan said before); the lines and
  the rule it applies were fixed in the plan before the runs.
- One task (MATH), one model size, one learning rate, 200 steps. Whether the gap shrinks or grows with longer training
  was not tested.
- copy4 s1's same-machine restart allowance was raised from 4 to 6 during the run (logged in the plan's change log);
  it was not needed (4 used).

Files: run JSONs in `runs/s3/W3_dl/<run>_a<k>/<run>/`, summary `runs/s3/W3/w3_summary.json`, fleet record
`runs/s3/W3/fleet_summary.json`.
