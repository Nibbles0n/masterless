# W1c: the final format at P1 length (8-bit carry + FP8 block scales)

A100 40GB, torch 2.14.1, `s2_gpt2.py`, arm `q4_t8_m8_f8` (W1a's choice), 100M tokens, Muon lr 1e-3. Gaps are paired
over 256 windows against P1's runs of the same seed; across seeds, mean ± standard error.

| seed | final | − P1 float copy | − P1 ticker (fp32 scales) |
|---|---|---|---|
| 1 | 3.28938 | +0.00205 ± 0.00061 | |
| 2 | 3.29090 | +0.00230 ± 0.00061 | |
| 3 | 3.29072 | +0.00411 ± 0.00057 | |
| mean | | **+0.0028 ± 0.0006** | +0.0015 ± 0.0003 |

**Pass line W1c: PASS** (each seed ≤ P1's float copy + 0.03; the largest gap is +0.004).

Measured:
- Float copy with the same FP8 scales (`q4_float_copy_f8`, seed 1): 3.28855, +0.0012 ± 0.0005 over P1's float copy.
  FP8 scales cost about 0.001 to both the float copy and the ticker.
- 0 carry violations, 0 block scales at the 2^-9 floor, on the grid at every evaluation.
- State: 2.59 bytes per hidden weight (codes 0.5, FP8 scales 0.0625, carry 1, momentum 1.03), against 2.78 for P1's
  format with fp32 scales and 8 for the float copy.

Not tested: other model sizes; the cost of FP8 scales at inference (the stored weights are the served weights).
