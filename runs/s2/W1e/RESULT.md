# W1e: is ECO with Muon fairly beaten?

A100 40GB, torch 2.14.1. Scripts: `s2d_gpt2.py` (memory runs, tuning of the round-to-nearest arm, its long runs, the
frozen control) and `s2e_gpt2.py` (random-rounding arm after the tuning crash; same losses as `s2d_gpt2.py` on the
CPU; see the plan's change log, 2026-12-03 ~19:10). 100M tokens (P1 length), Newton–Schulz in fp32 for both ECO arms.
P1's numbers (A100, torch 2.11) are the references; W1b's check showed P1's ticker repeats on today's A100 and torch
to −0.0001 ± 0.0005. Job 18:28–20:56 UTC, two jobs sharing one A100 (`W1e`, `W1e2`), runtime stopped by the watcher.
Balance 344.17 → 321.91; that drop also includes Wave 2's A100, which ran alongside from about 19:30, so W1e cost at most
22.3 units (cap 30).

**Tuning** (10M tokens, seed 1, final loss; tuning, not evidence):

| Muon lr | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 | picked |
|---|---|---|---|---|---|---|
| ECO-Muon, round to nearest (`eco_muon_q4_rtn`) | – | 3.35548 | 3.35346 | 3.34969 | **3.34332** | 1e-2 |
| ECO-Muon, random rounding (`eco_muon_q4`, P1's arm) | **3.35673** | 3.35682 | 3.36115 | 3.37734 | – | 1e-4 |

Both picks sit at an edge of the grid after the one allowed extension. Round to nearest was still improving at 1e-2;
random rounding is flat between 1e-4 and 3e-4 (0.0001 apart). The random-rounding 3e-4 and 3e-3 losses are from the
logs (those runs failed the old final grid check, a false alarm).

**At P1 length.** Each gap is ECO-Muon minus P1's ticker (`q4_t8_m8`, lr 1e-3), seed-matched, paired over 256
evaluation windows:

| seed | P1 ticker | ECO-Muon, round to nearest (1e-2) | gap | ECO-Muon, random rounding (1e-4) | gap |
|---|---|---|---|---|---|
| 1 | 3.28841 | 3.32040 | +0.0320 ± 0.0017 | 3.32321 | +0.0348 ± 0.0019 |
| 2 | 3.28921 | 3.32148 | +0.0323 ± 0.0017 | 3.32365 | +0.0344 ± 0.0019 |
| 3 | 3.28890 | 3.32072 | +0.0318 ± 0.0016 | 3.32351 | +0.0346 ± 0.0019 |
| mean | | | **+0.0320 ± 0.0001** | | **+0.0346 ± 0.0001** |

Frozen control (`q4_float_copy`, Muon lr 0: the hidden matrices never move, everything else trains), seed 1:
**3.32317**.

- **Pass line W1e-A: PASS.** The ticker is lower than tuned round-to-nearest ECO-Muon by more than 2 paired standard
  errors in every seed (by about 19 standard errors).
- **Pass line W1e-B: PASS.** The same against tuned random-rounding ECO-Muon (about 18 standard errors).
- **Pass line W1e-F: PASS.** Seed 1: round-to-nearest ECO-Muon is 0.0028 from the frozen control
  (−0.0028 ± 0.0006) and 0.0320 from the ticker.

**Split of P1's +0.037** (seed 1, P1's ECO-Muon 3.32534 minus the ticker 3.28841, paired):

| part | size | share |
|---|---|---|
| tuning the learning rate (P1's 1e-3 → 1e-4, random rounding) | +0.0021 ± 0.0002 | 6% |
| random rounding → round to nearest (each at its tuned rate) | +0.0028 ± 0.0006 | 8% |
| left with a fair ECO-Muon | +0.0320 ± 0.0017 | 87% |
| total | +0.0369 ± 0.0019 | |

For ECO-AdamW, W1b found the opposite: random rounding was 0.059 of the 0.080 gap. With Muon, nearly all of the gap
survives a fair comparison.

**Code flips per step** (share of 4-bit values that change, mean over training; same in all three seeds to two
figures): ticker 1.4e-3, float copy 6.8e-4 (P1), ECO-Muon round to nearest 1.5e-6, ECO-Muon random rounding 4.7e-8,
frozen control 0. Over the whole run that is about 0.5% of hidden weights ever changing for round to nearest, and about
0.01% for random rounding. Random-rounding ECO-Muon ends level with the frozen control (+0.00004 ± 0.00003, seed 1): at
its best rate it barely changes its hidden matrices. Round to nearest learns a little (0.0028 below frozen) and wanted
a higher rate.

**Memory and step time** (50 steps each, alone on the A100, seed 1, same batch):

| arm | counted state (bytes per hidden weight) | peak GPU memory measured | step time |
|---|---|---|---|
| float copy `q4_float_copy` | 8 | 5.62 GB | 0.232 s |
| ticker `q4_t8_m8` (P1) | 2.78 | 5.70 GB | 0.234 s |
| ticker, FP8 scales `q4_t8_m8_f8` (W1c) | 2.59 | 5.72 GB | 0.234 s |

The measured memory does **not** show the counted saving (about 0.41 GB for 85M hidden weights): the ticker measured
0.08 GB *more*. This is how the research code stores things, not a property of the method. The code keeps every 4-bit
value and every 8-bit momentum in a 32-bit tensor (simulated, so any rounding rule can be tried) and adds the 8-bit carry
on top. The extra 0.08 GB is that carry: 85M weights × 1 byte. So the paper's memory numbers remain counts. Showing them
on a GPU needs packed 4-bit and 8-bit storage, which this repo does not have. The ticker step takes about 1% longer than
the float copy step.

Not tested: ECO-Muon above 1e-2 (round to nearest was still improving there; the rule allowed one extension) or below
1e-4; the frozen control at seeds 2–3; packed storage; other models or lengths.
