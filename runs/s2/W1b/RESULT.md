# W1b: ECO-AdamW with round-to-nearest (the rounding confound)

**Tuning** (10M tokens, seed 1, final loss; T4 unless noted). Random-rounding ECO (`eco_adamw_q4`, P1's arm):
3e-5 3.33038, **1e-4 3.3289**, 3e-4 3.34684 (3e-5 and 3e-4 trained to the end but failed the final grid check, a false
alarm logged in the plan; the loss is from the log). Best = P1's rate, so it was not re-run. Round-to-nearest ECO
(`eco_adamw_q4_rtn`): 3e-5 3.3562, 1e-4 3.3391, 3e-4 3.3304 on the T4; the grid was extended (logged before the run) and
on the A100 3e-4 → 3.3310, 1e-3 → 3.3417, so the long runs use **3e-4**.

**At P1 length** (A100 40GB, torch 2.14.1, 100M tokens, `s2_gpt2.py`). Gap = ECO-RTN minus P1's ticker, seed-matched,
paired over 256 windows:

| seed | ECO-RTN | P1 ticker | ECO-RTN − ticker |
|---|---|---|---|
| 1 | 3.30999 | 3.28841 | +0.02158 ± 0.00118 |
| 2 | 3.30999 | 3.28921 | +0.02078 ± 0.00118 |
| 3 | 3.30942 | 3.28890 | +0.02051 ± 0.00119 |

**Pass line W1b: PASS** (the ticker is lower by more than 2 paired SE in every seed, by 17–18 SE).

Measured:
- Mean over seeds: ECO-RTN − ticker = +0.0210 ± 0.0003. ECO-RTN − AdamW float copy (P1) = +0.0250 ± 0.0006.
- Random-rounding ECO (P1) − ECO-RTN = +0.0588 ± 0.0005. So of P1's +0.080 gap between ECO-AdamW and the ticker,
  about 0.059 was the random rounding and about 0.021 remains with a fair, round-to-nearest ECO.
- A100 check: P1's own script, `q4_t8_m8` seed 1, on today's A100 and torch: 3.28829 against P1's 3.28841
  (−0.0001 ± 0.0005), so comparing with P1's A100 numbers is like with like.

Not tested: ECO-RTN with Muon (P1's ECO-Muon result stands), other learning rates beyond 1e-3, flip share (ECO logs none).
