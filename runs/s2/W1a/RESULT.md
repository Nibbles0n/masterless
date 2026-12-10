# W1a: carry boundary and carry width (T4, 10M tokens, seed 1)

Script `s2_gpt2.py`; all 20 runs on one Tesla T4 (torch 2.14.1). Gap = final loss minus the 4-bit float copy's at the
same Muon rate, paired over the 256 validation windows (± paired standard error; validation noise only, the seed-to-seed
spread is about 0.001–0.002). Flips = share of 4-bit codes that change per step.

**Gate W1-G: PASS.** `s2_gpt2.py` and `p1_paper_gpt2.py` give the same final loss for `q4_t8_m8` (3.31593 both); P3's
A100 number is 3.31670 (−0.00077 here, reported only). 0 carry violations, on the grid at every evaluation.

Float copy: lr 1e-3 3.31583 (flips 6.9e-4), lr 1e-4 3.34020 (flips 6.9e-5).

| carry | lr 1e-3 gap | lr 1e-4 gap |
|---|---|---|
| 4-bit cur | +0.04753 ± 0.00119 (flips 1.7e-2) | +0.05292 ± 0.00164 (1.6e-2) |
| 4-bit odd | +0.02973 ± 0.00116 (8.8e-6) | +0.01479 ± 0.00042 (9.9e-8) |
| 4-bit hys | +0.00719 ± 0.00054 (2.9e-4) | +0.00536 ± 0.00028 (2.6e-5) |
| 6-bit cur | +0.00450 ± 0.00052 (4.1e-3) | −0.00087 ± 0.00036 (3.5e-3) |
| 6-bit odd | +0.02258 ± 0.00101 | +0.01476 ± 0.00042 |
| 6-bit hys | +0.00372 ± 0.00040 (3.5e-4) | +0.00338 ± 0.00023 (2.8e-5) |
| 8-bit cur | +0.00010 ± 0.00032 (1.3e-3) | −0.00067 ± 0.00019 (9.0e-4) |
| 8-bit odd | +0.00606 ± 0.00051 | +0.01442 ± 0.00041 |
| 8-bit hys | +0.00148 ± 0.00035 (3.9e-4) | +0.00157 ± 0.00019 (3.3e-5) |

**W1a-P: PASS.** At 4 bits, `hys` has 15% (1e-3) and 10% (1e-4) of `cur`'s gap (line: at most half).

**Selection rule:** 8-bit `cur` qualifies at both rates (8-bit `hys` too); the smallest qualifying b is 8 and the
simplest variant wins, so W1c uses `q4_t8_m8_f8`. No seed checks are needed at b = 8.

**Findings beyond the lines.**
- `odd` has a design flaw (change log, 2026-12-02): its clamp throws away a slowly moving weight's progress every step,
  so slow weights freeze (flips 1e-7 at 4 bits, lr 1e-4). Its gap at lr 1e-4 (+0.0148, the same at 4, 6 and 8 bits) is
  close to W1d's frozen-weights control on the A100 (+0.0164): `odd` behaves like not training the hidden weights.
- The 4-bit `cur` carry's flips do not depend on the learning rate (1.6–1.7%): they come from the carry's own random
  rounding (end levels on the rounding line), which is the diagnosis the pass line tested.
- Hysteresis removes that noise but also some real progress; at 6 bits and lr 1e-4 plain `cur` beats `hys`
  (−0.00087 vs +0.00338). W1d tunes the band.

Not tested here: seeds 2–3 (not needed by the rule), 100M tokens (W1c, W1d), other GPUs.
