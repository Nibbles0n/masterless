# M1: a masked ("cautious") update for the 4-bit ticker

Tesla T4, torch 2.14.1, `s2c_gpt2.py` (a copy of `s2b_gpt2.py`; with the mask off it repeats `s2b_gpt2.py` bit for bit
on the CPU). 10M tokens, Muon lr 1e-3, fp32 block scales, seeds 1–3. The A100 and L4 were unavailable, so all four
arms ran on one T4 and are compared only with each other. Job 14:27–17:02 UTC, 3.2 units (347.4 → 344.2).

**Mask** (`_caut`): after Newton–Schulz, entries of the update whose sign disagrees with the current gradient are set
to 0, and the kept entries are scaled by (entries in the matrix) / (kept + 1), per matrix (Cautious Optimizers,
Liang et al. 2024).

| seed | float copy | float copy, masked | 4-bit ticker | 4-bit ticker, masked |
|---|---|---|---|---|
| 1 | 3.31583 | 3.31420 | 3.32181 | 3.32177 |
| 2 | 3.31563 | 3.31473 | 3.32159 | 3.32288 |
| 3 | 3.31599 | 3.31430 | 3.32062 | 3.32310 |

Paired over 256 windows per seed; across seeds, mean ± standard error:

| quantity | seed 1 | seed 2 | seed 3 | mean |
|---|---|---|---|---|
| gap, ticker − float copy (no mask) | +0.0060 | +0.0060 | +0.0046 | +0.0055 ± 0.0005 |
| gap, both masked | +0.0076 | +0.0082 | +0.0088 | +0.0082 ± 0.0004 |
| masked float copy − float copy | −0.0016 | −0.0009 | −0.0017 | −0.0014 ± 0.0003 |
| masked ticker − ticker | −0.0000 | +0.0013 | +0.0025 | +0.0012 ± 0.0007 |
| masked ticker − float copy (no mask) | +0.0059 | +0.0073 | +0.0071 | +0.0068 ± 0.0004 |

- **Pass line M1-a: FAIL.** The masked gap (+0.0082) is larger than the unmasked one (+0.0055), not ⅔ of it.
- **Pass line M1-b: FAIL.** The masked ticker is lower in seed 1 only by 0.00004, and higher in seeds 2 and 3.
- **Stretch line M1-c: FAIL.** The masked ticker (3.3226) is above the unmasked float copy (3.3158).

Measured: the mask keeps 62–63% of entries in both arms; it raises the code flip share per step from 6.9e-4 to 8.3e-4
(float copy) and from 4.7e-4 to 5.5e-4 (ticker); 0 carry violations.

**Reading.** The mask works for the float copy (−0.0014, about 5 standard errors) and not for the ticker, so it widens
the gap. The idea was that a masked weight does not move and so collects no rounding noise. A likely reason it fails
(not tested): the block scale is recomputed from the block's largest weight every step, so when any of a block's 16
weights moves, every weight in it is re-expressed and its carry rounded again, masked or not. Meanwhile the kept
weights take steps about 1.6× larger and flip more often. Under the plan's reading, a fail at 10M tokens ends the idea
for this carry.

Not tested: 100M tokens; the 6- and 8-bit carries; FP8 scales; a mask that also freezes the block scale.
