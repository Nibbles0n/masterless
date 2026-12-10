# W3a: the QAT master-copy ladder on GPT-2

A100 40GB, torch 2.14.1, script `s2f_gpt2.py` (CPU checks in `check/CHECK.md`). P1's setup: GPT-2 small continued
training, 100M tokens, Muon lr 1e-3, no tuning. Every arm is quantization-aware training: each forward pass uses the
weights rounded to 4 bits (E2M1 codes, FP8 block scales of 16), and the score is the final validation loss of that
4-bit model. References from W1c (same GPU type, torch and format): the ticker `q4_t8_m8_f8` seeds 1–3 and the fp32
master `q4_float_copy_f8` seed 1. Numbers from `w3a_summary.json`, made by `runs/s2/report/analyze_w3a.py`.

Job: first start 21:07–21:13 UTC stopped at its GPU check (the bf16 rounding bug, fixed, see the plan's change log);
second start 22:28 UTC to 01:37 UTC (2026-12-05), stopped by hand at the 3-hour limit with 12 of 14 runs finished.
About 3.2 A100-hours, **about 31 units (cap 30: over by about 1)**. Cause: the plan assumed W1c's 1,650 s per run with
four runs sharing the GPU, but W1c ran two at a time; four at a time took 3,300 s each (the same runs per hour). The
true need was about 33 units. Stopped rather than go further over the cap.

**Final 4-bit validation loss:**

| arm | master copy | bytes (a) state | (b) + stored 4-bit copy | seed 1 | seed 2 | seed 3 | mean |
|---|---|---|---|---|---|---|---|
| ticker `q4_t8_m8_f8` (W1c) | none: 4-bit + 8-bit carry | 2.59 | 2.59 | 3.28938 | 3.29090 | 3.29072 | 3.29033 ± 0.00048 |
| `q4_fp8copy_sr_m8` | FP8, random rounding | 2.09 | 2.66 | 3.33195 | 3.33370 | 3.33337 | 3.33301 ± 0.00054 |
| `q4_bf16copy_m8` | bf16, round to nearest | 3.03 | 3.59 | 3.30003 | 3.30051 | 3.30055 | 3.30036 ± 0.00017 |
| `q4_bf16copy_sr_m8` | bf16, random rounding | 3.03 | 3.59 | 3.29231 | 3.29491 | 3.29299 | 3.29340 ± 0.00078 |
| `q4_float_copy_m8_f8` | fp32, 8-bit momentum | 5.03 | 5.59 | 3.28800 | 3.29038 | not run | 3.28919 (2 seeds) |
| `q4_float_copy_f8` | fp32 (s1 from W1c) | 8 | 8.56 | 3.28855 | 3.28967 | not run | 3.28911 (2 seeds) |

**Gaps to the ticker** (arm minus ticker, seed-matched, paired over 256 evaluation windows; positive = the ticker is
better):

| arm | seed 1 | seed 2 | seed 3 | mean over seeds |
|---|---|---|---|---|
| FP8 master, random rounding | +0.0426 ± 0.0011 | +0.0428 ± 0.0011 | +0.0427 ± 0.0011 | **+0.0427 ± 0.0001** |
| bf16 master, round to nearest | +0.0107 ± 0.0015 | +0.0096 ± 0.0015 | +0.0098 ± 0.0014 | **+0.0100 ± 0.0003** |
| bf16 master, random rounding | +0.0029 ± 0.0007 | +0.0040 ± 0.0007 | +0.0023 ± 0.0006 | **+0.0031 ± 0.0005** |

- **Pass line W3a-B: PASS.** The ticker is lower than the bf16 master with nearest rounding by more than 2 paired
  standard errors in every seed (7, 6 and 7 standard errors).
- **Pass line W3a-F: PASS.** The ticker is lower than the FP8 master by more than 2 paired standard errors in every
  seed (about 40 standard errors).
- **Pass line W3a-S: PASS.** Mean (ticker − bf16 master with random rounding) = −0.0031 ± 0.0005, below the line of
  +0.005. The ticker was lower in every seed (by 4, 6 and 4 standard errors). No direction was claimed before the run,
  so this is an observation, not a tested claim.

**Measured, no pass line** (seeds 1–2 only; seed 3 of both fp32 arms was cut at the limit):

| difference | seed 1 | seed 2 | mean |
|---|---|---|---|
| ticker − fp32 master (8 bytes) | +0.0008 ± 0.0006 | +0.0012 ± 0.0006 | +0.0010 ± 0.0002 |
| ticker − fp32 master with 8-bit momentum: cost of the 8-bit carry alone | +0.0014 ± 0.0006 | +0.0005 ± 0.0005 | +0.0010 ± 0.0004 |
| fp32 master with 8-bit momentum − fp32 master: cost of 8-bit momentum alone | −0.0006 ± 0.0005 | +0.0007 ± 0.0005 | +0.0001 ± 0.0006 |
| bf16 random − fp32 master | +0.0038 ± 0.0006 | +0.0052 ± 0.0007 | +0.0045 ± 0.0007 |
| bf16 nearest − fp32 master | +0.0115 ± 0.0015 | +0.0108 ± 0.0014 | +0.0112 ± 0.0003 |
| FP8 random − fp32 master | +0.0434 ± 0.0010 | +0.0440 ± 0.0010 | +0.0437 ± 0.0003 |

In plain words: the ticker is about 0.001 behind the 8-byte fp32 master copy, and that whole gap is the 8-bit carry;
8-bit momentum costs nothing measurable. Every cheaper master copy is further behind: bf16 with random rounding 0.0045,
bf16 with nearest rounding 0.011, FP8 0.044.

**Code flips per step** (share of 4-bit codes that change per step, mean over training, all seeds): ticker 1.6e-3,
fp32 master 6.7e-4 (both momentum types), bf16 random 8.2e-4, FP8 random 8.1e-4, bf16 nearest 8.4e-5. The bf16 master
with nearest rounding changes about one code in eight compared with the fp32 master: most of Muon's small steps are
smaller than half a bf16 gap and are rounded away, as predicted. Random rounding keeps them on average and flips about as
often as fp32, but adds noise; FP8 (3 mantissa bits) adds much more.

**Bytes.** Under count (a) only the FP8 master is smaller than the ticker (2.09 against 2.59), and it is 0.043 worse.
Under count (b), whenever the 4-bit model must also be stored (an RL generator, a served model), the ticker is the
smallest of all (2.59 against 2.66 for FP8 and 3.59 for bf16).

**Not tested / limits:**
- Seed 3 of `q4_float_copy_m8_f8` and `q4_float_copy_f8` (cut at the time limit; their partial logs are kept). The
  measured-only gaps above use two seeds.
- One model (GPT-2 small, continued training), one learning rate (P1's 1e-3, not tuned per arm), one length (100M
  tokens). A bf16 or FP8 master might prefer a different rate.
- Bytes are counted, not measured: this code keeps every format in fp32 tensors (see W1e's memory table).
- `final_val_ce_fp4` in the JSONs rounds the weights a second time with fp32 block scales; it is a diagnostic and is
  not used.
- The ticker and the fp32 seed-1 reference come from W1c's job (two runs sharing the GPU); the new arms ran four at a
  time. Same GPU type, torch and deterministic flags; sharing changes speed, not the arithmetic.
