# Wave 2c draft (approved 2026-12-04, all three arms; copied into STAGE2_PLAN.md)

Draft, 2026-12-04, after Wave 2b's post mortem (`runs/s2/W2b/POSTMORTEM.md`). Once approved, it is copied into
`STAGE2_PLAN.md` before any run, and its pass lines are not moved afterwards.

## The rule for starting any 4-bit arm

Every 4-bit training arm keeps two things: the 4-bit weights it trains with, and something finer underneath. For the
ticker that is the carry; for QAT it is the master copy. At the start, the finer part must hold **the value the
quantizer rounded**, and the 4-bit weights must be that value rounded.

| start | value the quantizer rounded | ticker carry | master copy | 4-bit weights at step 0 |
|---|---|---|---|---|
| round to nearest (P5, W1, P1) | the 16-bit weight | 16-bit weight − its nearest value (8 bits of the gap) | the 16-bit weight | nearest values |
| GPTQ, Wave 2b (**wrong**) | GPTQ's corrected value | 0 | the GPTQ value | GPTQ values |
| GPTQ, Wave 2c (proposed) | GPTQ's corrected value | corrected value − GPTQ value (8 bits of the gap) | the corrected value | GPTQ values |

Two checks on this table:
- P5's round-to-nearest start already follows the rule. Both arms start from the 16-bit weights; the ticker keeps
  them to 1/254 of a gap. P5 (c) against (d) was a fair comparison.
- Wave 2b broke the rule in both arms in the same way, so it was even-handed but useless.

GPTQ handles one column at a time. It adds corrections for the errors already made in earlier columns, then rounds the
column to nearest. That **corrected value** is what GPTQ rounded. Its leftover is within half a gap by construction,
so it fits the carry exactly. It is computed in `s2_gptq_qwen.gptq()` (`w`, before `q = round_codes(w / s) * s`) and
discarded today.

## The owner's proposal: a master copy of the original 16-bit weights

A QAT run whose master copy is the original 16-bit model rounds that master to nearest after every step. After the
first step, its 4-bit weights are therefore the 16-bit model rounded to nearest. That is 46.3% in the final format.
GPTQ's work (51.7%) is lost: 23% of the values return to their nearest grid value at once. So "GPTQ start + master =
original weights" is really **standard QAT from the original model**.

That is the arm practitioners would run, as DeepSeek-V4's FP4 post-training does. It belongs in the comparison as its
own arm, (e2c), started honestly from round to nearest. It does not replace the matched arm (d2c). Two questions, two
arms:
- **(c2c) vs (d2c)**: same start, same information, different way of storing it. Is the ticker as good as a full
  master copy? This is the method's claim.
- **(c2c) vs (e2c)**: the ticker as you would use it (GPTQ start) against QAT as people use it (16-bit master copy).
  Is the ticker the better choice in practice?

## Arms (3 seeds each; final format: E2M1, FP8 block scales; A100; packages pinned as Wave 2b)

| arm | start | the finer part | script |
|---|---|---|---|
| (c2c) ticker | GPTQ (51.71%) | carry = corrected − GPTQ value, 8-bit, random rounding (as P5's `carry_code`) | `s2g_rl.py` |
| (d2c) fp32 master copy | GPTQ (51.71%) | master = GPTQ's corrected values | `s2g_rl.py` |
| (e2c) fp32 master copy, standard QAT | round to nearest (46.32%) | master = the original 16-bit weights | `s2_rl.py --start rtn` (exists, unchanged) |

References reused from Wave 2b (same environment, format and GPU): (a2b) 16-bit RL 73.06 ± 0.32; (a2b-GPTQ) 70.61 ±
0.69.

New files (one per step):
- `s2g_gptq_qwen.py`, a copy of `s2_gptq_qwen.py` that also saves each matrix's corrected values.
- `s2g_rl.py`, a copy of `s2_rl.py` whose GPTQ start loads them into the carry or the master.

The projection onto the format's own scales (it moved 38% of values slightly, and 410 codes) is applied to the
corrected values too. The leftover is then measured against the projected scales. Carry-range violations are logged.

## Gate W2c-G (setup and a smoke test, before any full run, by script on the runtime)

1. Versions and GPU as Wave 2b. The GPTQ start's exam is 682 / 1,319 again.
2. At step 0, (c2c) and (d2c) use exactly the GPTQ start's 4-bit values: no more than 0.01% of codes differ, and none
   in a clipped block.
3. **Three RL steps** of (c2c) and of (d2c). The share of 4-bit values changed per step must be within 3× of P5's own
   arm over steps 1–3 (P5 (c) 0.0023 / 0.0017 / 0.0016; P5 (d) 0.0016 and below). Wave 2b's arms show 0 here.

If any check fails, the job stops and nothing else runs.

## Pass lines (seed-level, as Wave 2b: a line "above T" passes if mean difference − 2·SE > T)

- **W2c-A:** (c2c) − (a2b-GPTQ) above −2. Stretch **W2c-A+:** above 0. Is RL on the 4-bit model as good as RL in
  16 bits followed by GPTQ?
- **W2c-B:** (c2c) − (d2c) above −3. Matched information: the ticker against a full master copy.
- **W2c-C:** (c2c) − 16-bit RL (P5 (a) + (a2b), 6 seeds) above −4.
- **W2c-D:** (c2c) − (e2c) above 0. The ticker from GPTQ beats standard QAT from the original weights.
- **Predictions, no line:**
  - (c2c) gains as much over its start as P5's ticker did (about +20), so it ends near 70.
  - (d2c) and (c2c) end within 2 points of each other.

## Compute

- About 0.3 h for setup and GPTQ, 0.2 h for the smoke test, and 9 RL runs × about 1.2 h, run back to back on one A100
  (Colab gives one A100 at a time).
- About 11.3 h ≈ 108 units at 9.59 per hour. The balance after W3a is about 215.
- Budget guard as Wave 2b. If the cap binds, it skips (e2c) seed 3 first.
- Cheaper version: drop (e2c) and keep (c2c) + (d2c), 6 runs, about 72 units. W2c-D is then not tested.
