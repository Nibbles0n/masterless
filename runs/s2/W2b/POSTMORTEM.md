# Wave 2b post mortem: RL from the GPTQ start froze (2026-12-04)

Runtime B was stopped early, on the owner's word ("stop what is useless"), after the ticker and the fp32 master copy had
one seed each from the GPTQ start. The registered result, with the pass lines as written, is in `RESULT.md`. This file
covers what went wrong, why, and what to do next.

## What happened

| run (seed 1, GSM8K exam, %) | start | after 200 RL steps | 4-bit values changed per step |
|---|---|---|---|
| P5 ticker, round-to-nearest start (fp32 scales) | 48.1 | 69.7 | 0.11% (0.23% at step 1) |
| P5 fp32 master copy, round-to-nearest start | 48.1 | 68.1 | 0.03% (0.16% at step 1) |
| W2b ticker (c2b), GPTQ start, final format | 51.7 | 55.6 | 0.00006% on average; exactly 0 for the first ~40 steps |
| W2b fp32 master copy (d2b), GPTQ start | 51.7 | 54.7 | 0.00005% on average; 0 at step 1 |

Both 4-bit arms barely moved. In P5, about one 4-bit value in a thousand changed at every step. Here, about one in a
hundred million did, about 600–1,900 times fewer on average. The training reward stayed near its start (0.36 → 0.49 over 200 steps,
against 0.38 → 0.67 in P5). The small exam gain probably comes from the parts that train in float in every arm (the
embedding, the norms and the small vectors), not from the 4-bit matrices. That was not measured.

The step size itself was the same as P5's: the size of lr × update was 1.07e-6 in both.

## Why: nothing was near a rounding boundary

A 4-bit value changes only when the target (weight + carry + step) crosses the halfway point to the next grid value.

- **Round-to-nearest start (P5).** The carry starts as the leftover from rounding the 16-bit weight. Leftovers are
  spread roughly evenly between −½ and +½ of a grid gap, so at every step some weights sit just short of a boundary.
  A step moves a weight by about a thousandth of a gap. The share of weights within that distance of a boundary,
  pushed towards it, is also about a thousandth, which is what P5 measured.
- **GPTQ start (W2b).** The carry starts at 0, so every weight sits exactly on a grid value, half a gap from either
  boundary. At a thousandth of a gap per step, it takes about 500 steps that all push the same way to change one value,
  and RL steps do not all push the same way. In 200 steps, almost nothing crosses.
- **The fp32 master copy** started at the GPTQ values too (so both arms began from the same model), and is stuck the
  same way. This is not a ticker problem. It happens to any 4-bit training that keeps a master copy (or a carry)
  started on the grid, with steps this small.

The less obvious part: P5's round-to-nearest start was not just "a 4-bit model". Its carry held the 16-bit weights to
8 bits of the gap, so the ticker started as a 12-bit copy of the 16-bit model. That leftover is what lets tiny RL steps
act at once. The GPTQ start threw it away.

## Why the carry started at 0

It was a design choice in the Wave 2 draft (`docs/wave2-draft.md`, written by Claude, copied into Wave 2 and Wave 2b):
"(c2) ticker | GPTQ 4-bit | carry starts at 0", and the master copy "starts at the GPTQ values (so both start from the
same model)". The reasoning was fairness (both arms start from the same model and the same information). Also, the
16-bit weight minus its GPTQ value does not fit in the carry wherever GPTQ moved a weight past half a gap. Nobody
checked how far an RL step moves a weight relative to the gap. That one number shows the problem.

On runtime B before it stopped, we measured how far GPTQ moved each weight from the 16-bit model, in grid gaps on
GPTQ's own scales (`gptq_leftover.json`, all 497.6M decoder-matrix weights):
- 77.1% of the GPTQ values are the 16-bit weight's nearest grid value (leftover within half a gap);
- 22.9% are not;
- 3.8% are more than a full gap away;
- the mean distance is 0.35 of a gap.

## Why the checks did not catch it

- The Wave 2 / 2b GPU checks ran only the round-to-nearest path (`s2_rl.py --scales fp32 --start rtn` against
  `p5_rl.py`). No check ran a few steps from the GPTQ start.
- The job had no tripwire. The share of values changed was 0.0 at step 1 against P5's 0.0023, visible in the first
  minute, but the job logs it and does not act on it.
- The GPT-2 work never started from an on-grid model with an empty carry, so it gave no warning.

Rules from now on:
1. Every new start or arm gets a 3-step GPU smoke test first. Its share of values changed per step is compared with
   the reference arm before any full run.
2. RL jobs stop by script if the share changed at step 5 is below a tenth of P5's.

## The owner's question: why not keep the difference from the original as the carry?

That is the right idea. There are two versions of it.

1. **Carry = 16-bit weight − GPTQ value.** This works only where GPTQ left a weight within half a gap of its 16-bit
   value, 77% of weights. For the other 23%, GPTQ moved it further, on purpose to make up for errors in other weights, the leftover does not fit.
   Clipping it leaves the weight at the edge, so its first push back towards the 16-bit value undoes GPTQ's correction.
   The start then drifts back towards round-to-nearest (46.3% instead of 51.7%).
2. **Carry = GPTQ's own rounding leftover (recommended).** GPTQ rounds one column at a time. Before rounding a column,
   it adds corrections for the errors already made in earlier columns. That corrected value minus its rounded value is
   always within half a gap, because GPTQ rounds it to nearest. That leftover says where between two grid values GPTQ
   "wanted" each weight to be. `s2_gptq_qwen.py` computes it (`w - q` in `gptq()`) and throws it away. Saving it gives:
   - the ticker a carry that fits by construction;
   - the master copy a start at the corrected values.

   Both arms then start from the same 4-bit model and the same leftover information, as in P5. The weights would be
   spread across the gap like P5's, so RL steps can act from step 1. What is not known is whether GPTQ's corrected
   values are a good place to train from. That is what a rerun would test.

A third option, a random carry, is a possible control but not a fix. It spreads the weights across the gap but holds no
information.

## Few weights need to change, but they need to be able to change

RL fine-tuning is known to change a small part of a model. For example, Mukherjee et al. (2025) report that RL updates
a small subnetwork and leaves most parameters untouched. So the aim is not to change many 4-bit values. P5 changed about
0.1% per step and gained 21 points. The GPTQ start changed a thousand times fewer, because the values that should have
changed were stuck half a gap from a boundary. A higher learning rate would also produce changes, but it changes the
training (and the 16-bit reference uses 4e-5), so it is a separate question. The start is the fix.

## Cost

Runtime A about 4.4 h, runtime B 2.7 h, at 9.59 units/hour: about 68 units. Stopping early saved about 35.

## What it changes for the paper

- P5's results stand: they start from round to nearest with the leftover in the carry.
- "The ticker starting from GPTQ" is not tested yet. The registered lines W2b-A and W2b-C fail as run (see `RESULT.md`).
- The finding may itself be worth a sentence: 4-bit RL from a rounded checkpoint needs a seeded carry or master copy.
  With an empty one, small steps never cross a boundary, whatever keeps the master. One seed per arm so far.

## Next step (for the owner's approval)

A Wave 2c entry, with pass lines written before any run:
1. `s2g_gptq_qwen.py`, a copy that also saves GPTQ's own rounding leftovers.
2. `s2g_rl.py`, a copy that loads them into the ticker's carry and the master copy.
3. A 3-step GPU smoke test whose share changed per step must be within 3× of P5's.
4. Then the same arms and lines as Wave 2b.

About 0.3 h GPTQ + 6 runs × 1.2 h ≈ 7.5 A100-hours ≈ 72 units.
