# Stage 2 plan: from a solid paper to a main-venue paper

Started 2026-12-02. Same rules as `PAPER_PLAN.md`: every pass line is written here before its run and never moved
after a number is seen; a failed line is a result and goes in the paper. Results go to `runs/s2/<wave>/` with a
`RESULT.md` per step. The source of this plan is the owner's "Masterless Stage 2: Action Plan" (2026-11-25), cut down
and ordered on 2026-12-02.

**Target venue:** ICML 2027 (to be confirmed), or COLM / NeurIPS 2027.
**Compute:** Colab (balance 391 units on 2026-12-02, about 200 free units a month). Wave caps below; going over a cap
needs the owner's yes.

## Order

| wave | what | cap (units) | status |
|---|---|---|---|
| **1** | Cheap GPT-2 runs: carry boundary fix and carry width; ECO-AdamW with round-to-nearest; the final format (new carry + FP8 scales) re-run at P1 length | 50 (raised from 30 by the owner, 2026-12-02) | done 2026-12-03, 44 units |
| 1, W1e | ECO with Muon, made fair: round-to-nearest ECO-Muon and tuned learning rates, at P1 length (added 2026-12-03) | 30 (approved by the owner, 2026-12-03) | done, at most 22.3 |
| 3, W3a | QAT master-copy ladder on GPT-2: bf16 (nearest, random) and FP8 (random) master copies against the ticker, scored as the 4-bit model (added 2026-12-04) | 30 | done, about 31 (over by about 1); 12 of 14 runs |
| 2 | RL from a GPTQ start: ticker, fp32-master 4-bit, and 16-bit RL rounded afterwards (nearest and GPTQ), 3 seeds each; draft `docs/wave2-draft.md` approved by the owner 2026-12-03 | 100 | own session, 2026-12-03 |
| 2c | RL from a GPTQ start with the start's information kept: ticker (carry = GPTQ's leftover), fp32 master (GPTQ's corrected values), standard QAT (master = original weights, round to nearest); 3 seeds each; smoke-test gate | 110 (approved by the owner 2026-12-04) | pre-registered; queued behind W3a on the A100 |
| 3 | One larger model; a same-memory comparison (on one GPU's memory, the ticker trains a larger model than the alternatives fit, against the cheapest strong alternative at that budget, e.g. bf16 + random rounding then GPTQ at 3.03 bytes); fused Triton kernel if time allows | ~100 | ideas approved by the owner 2026-12-03; plan and pass lines to be written |
| 3, W3s + Wave 3 | Qwen3.5-4B, MATH, RL 200 steps: ticker, standard QAT (fp32 master), 16-bit RL + GPTQ; 3 seeds each, real 4-bit generation; smoke test first (added 2026-12-08) | dollars on Vast, cap set by the owner | pre-registered; waits for the owner's yes and money |

Not in stage 2 unless the owner asks: more small ablations; rebuilding 4-bit inference (measure the train/serve gap
instead).

## Wave 1

*Written 2026-12-02, before any wave 1 run.* Script `s2_gpt2.py`, a copy of `p1_paper_gpt2.py` (P1's settings:
pretrained GPT-2 small on FineWeb, 32 × 1,024 tokens per step, 5% warm-up, cosine to 10%, 256 fixed validation
windows, fp16 with loss scaling, TF32 off, strict deterministic mode) with new arms only. The old arms keep their code
paths unchanged. All runs on Colab A100s. ± is the paired standard error over the 256 windows unless said otherwise.

**Amendment, 2026-12-02, before any wave 1 run (no number seen).** Colab A100s are unavailable at peak hours (three
"Service Unavailable" answers today; the owner says this is normal) and H100 is not on this account. So:
- Second note, same day, still before any run: G4 and L4 were also unavailable; T4s are. W1a (with its own float-copy
  references) and the W1b tuning compare runs only with each other, so each runs entirely on one GPU type (T4 now).
  The 100M-token runs (W1b at P1 length, W1c and any baseline re-runs) all run on one GPU type: if an A100 is free,
  they are compared directly with P1's A100 numbers and no baseline is re-run; otherwise the rule below applies.
- Wave 1 runs on one GPU type, the first of G4, L4 that Colab gives, and *every* comparison is made on that type.
- The P1 numbers quoted in the W1b and W1c pass lines are replaced by re-runs on that GPU with P1's own script
  (`p1_paper_gpt2.py`, unchanged) and settings: `q4_t8_m8` seeds 1–3 (for W1b) and `q4_float_copy` seeds 1–3 (for
  W1c), 100M tokens. The lines themselves (each seed, 2 paired SE; +0.03) do not change. P1's A100 numbers are reported
  beside them.
- The gate's code check becomes: `s2_gpt2.py` and `p1_paper_gpt2.py` give the same final loss (within 0.0005) for
  `q4_t8_m8` at P3's setup on that GPU. The difference to P3's A100 number (3.31670) is reported, not a pass line,
  because a different GPU runs different kernels.

### Gate W1-G (must pass before any wave 1 number counts)
- `q4_t8_m8` and `q4_float_copy` at P3's setup (10M tokens = 305 steps, Muon lr 1e-3, seed 1) reproduce
  `runs/paper/P3/` final losses (3.31670 and 3.31672) to within 0.002 each.
- Every new arm passes a CPU smoke test, and on the GPU every new ticker arm reports 0 carry-range violations (bound
  per variant below) and stays on its 4-bit grid at every evaluation.
- If the gate fails: find the cause before going on; nothing below is run on a setup that fails it.

### W1a: the carry boundary and carry width (10M tokens, seed 1)
**Problem.** Today's carry is an integer k in −L..L standing for k/(2L) of the gap on its side (L = 2^(b−1) − 1). Its
two end levels lie exactly on the rounding line (±½ gap). After a weight ticks, its leftover is about −½ gap and the
carry's random rounding puts it on the line most of the time, so the next small step the other way ticks it back. P3's
flip shares (flat ~1.6% at 4 bits whatever the learning rate) fit this reading; it has not been tested.

**Variants** (each at carry bits b ∈ {4, 6, 8}, 8-bit momentum, fp32 block scales):
- `cur` (`q4_t{b}_m8`): today's carry, levels k/(2L) of the gap. Carry bound: |leftover| ≤ L levels.
- `odd` (`q4_t{b}_m8_odd`): levels k/(2L+1) of the gap, so every level lies strictly inside the cell and none sits on
  the rounding line. A leftover in the outermost half level is clamped to ±L (it loses at most half a level, 1/(2(2L+1))
  of a gap, only on those weights). Bound before clamping: L + ½ levels.
- `hys` (`q4_t{b}_m8_hys`): hysteresis. A weight moves to a neighbouring grid value only once its target is past the
  rounding line by δ = one carry level; otherwise it keeps its code (on the new block scale). The carry levels become
  k/(2L−2) of the gap, so ±L covers ±(½ + δ) of a gap, and δ = 1/(2L−2) of a gap (1/12 at 4 bits, 1/30 at 6, 1/254 at 8).
  Bound: L levels.

**Runs.** 3 bits × 3 variants × Muon lr {1e-3, 1e-4}, plus `q4_float_copy` at both rates (the reference): 20 runs. The
gap of a cell is its final loss minus the float copy's at the same rate, with the paired standard error. Logged: the
share of 4-bit codes that change per step.

**Pass line W1a-P (tests the diagnosis):** at 4 bits, the better of `odd` and `hys` has at most half of `cur`'s gap at
both rates. If it fails, the boundary is not the main cause of the narrow carry's damage, and the paper says so.

**Selection rule (fixes the final carry, written now):** a cell *qualifies* if its gap is ≤ max(2 paired SE, 0.002) at
both rates. The final carry is the smallest b with a qualifying variant; among qualifying variants at that b, the
simplest wins (`cur`, then `odd`, then `hys`). If that b is 4 or 6: seeds 2 and 3 of that cell and of the float copy at
lr 1e-3 (10M tokens) must also each qualify (gap ≤ max(2 SE, 0.002), seed-matched), else the next qualifying (b,
variant) is checked the same way. If nothing below 8 bits survives, the final carry stays P1's (`cur`, 8 bits).

### W1b: ECO with AdamW and round-to-nearest (the rounding confound)
P4 showed that rounding the ticker's weights at random instead of to nearest costs it +0.071. P1's ECO-AdamW rounds its
weights at random (as the ECO paper recommends), so its +0.080 gap to the ticker could be the rounding, not where the
error goes. New arm `eco_adamw_q4_rtn`: P1's `eco_adamw_q4` with round-to-nearest; everything else unchanged
(fp32 moments, ECO's injection into the first moment, 8.75 bytes per weight).
- **Tuning, not evidence** (10M tokens, seed 1): `eco_adamw_q4_rtn` and `eco_adamw_q4` at AdamW lr {3e-5, 1e-4, 3e-4};
  the best rate is the one with the lowest final loss.
- **At P1 length** (100M tokens = 3,050 steps), seeds 1–3: `eco_adamw_q4_rtn` at its best rate. If `eco_adamw_q4`'s
  best rate is not 1e-4, it also runs at its best rate, seeds 1–3.
- **Pass line W1b:** P1's ticker (3.28841, 3.28921, 3.28890) is below ECO-AdamW-RTN in each of seeds 1–3 by more than
  2 paired SE. The same line is checked for the re-tuned random-rounding ECO if it runs.
- **If it fails:** the paper's claim narrows from "ECO fails with Muon and loses to the ticker with AdamW" to "where the
  error is fed back matters", and ECO-AdamW-RTN becomes the baseline quoted in the abstract.
- Measured only: ECO-AdamW-RTN against the AdamW float copy (P1: 3.28397, 3.28588, 3.28464), and its flip share.

### W1c: the final format at P1 length
The final format = the carry chosen in W1a + FP8 (E4M3) block scales under one fp32 scale per matrix, as NVFP4 and
`release/ticker_muon.py` do: the global scale maps the matrix's largest block scale to 448, each block scale is rounded
to the nearest E4M3 value (never below 2^-9), and codes above 6 clip to 6. The block scales are kept as stored state
(they are no longer absmax / 6 of the stored codes). Arm name: `q4_t{b}_m8[_odd|_hys]_f8`.
- Runs: 100M tokens, Muon lr 1e-3, seeds 1–3. Measured only, seed 1: `q4_float_copy_f8` (the float copy with the same
  FP8 block scales in its forward pass), which separates the cost of FP8 scales from the cost of the ticker.
- **Pass line W1c (P1a's form):** final format ≤ P1's 4-bit float copy + Muon (3.28733, 3.28860, 3.28661) + 0.03 in
  each of seeds 1–3.
- Measured only: the gap to that float copy (mean ± standard error over seeds; P1's ticker: +0.0013), the gap to P1's
  ticker (seed-matched), block scales that hit the 2^-9 floor, flip share, carry violations.
- Bytes per weight by count (codes 0.5, FP8 scales 0.0625, carry b/8 bit-packed, momentum 1 + 0.03): 4-bit carry 2.09,
  6-bit 2.34, 8-bit 2.59. A 6-bit carry needs bit packing; with one byte per carry it would be 2.59.
- If W1c fails, the paper keeps P1's format (2.78 bytes, fp32 scales) and states that FP8 scales were tested and cost
  the measured amount; the memory table is then given with fp32 scales.

### W1d: tuned hysteresis, a cheaper final format (added 2026-12-02 ~23:30 UTC, after W1a; before any W1d run)
**Why.** W1a's selection rule gives the 8-bit carry (2.59 bytes per weight with FP8 scales). On the loss it cannot be
beaten: its gap to the float copy is within noise. But at 4 bits, hysteresis cut `cur`'s gap 7–10 times (+0.0072 and
+0.0054), and the flip counts suggest the band's width is a knob that was never tuned (W1a used one carry level). If a
tuned 4- or 6-bit carry stays close to the float copy at 100M tokens, the paper can offer 2.09 or 2.34 bytes per
weight. W1c and its pass line are unchanged; W1d adds to them.

**Knob** (`s2b_gpt2.py`, a copy of `s2_gpt2.py`; arm `q4_t{b}_m8_hysx{r}[_soft{P}][_f8]`): a weight ticks only once its
target is δ = r/(2L−2) of a gap past the rounding line (r = 1 is W1a's `hys`, r = 0 is `cur`; checked bit for bit on
the CPU). Carry levels k/D with D = L/(½ + δ), so ±L still covers every leftover. `_soft{P}`: each step, each weight uses
the plain line instead with probability P/100. Wider band = fewer code changes; smaller band or softer = more.

**Sweep** (tuning, not evidence; 10M tokens, seed 1, Muon lr 1e-3 and 1e-4, all on today's A100 with its own float-copy
references at both rates):
- 4 bits: r ∈ {0.5, 1, 2, 3}, and r = 1 with soft 25 and 50.
- 6 bits: r ∈ {0, 0.5, 1}, and r = 1 with soft 50.
- Frozen control: `q4_float_copy` at Muon lr 0 (hidden weights never move; AdamW still trains the embeddings, norms
  and biases), to measure how much of every arm's gain comes from the non-hidden weights.

**Selection rule (written now):** per bit width, the setting with the lowest mean of its two paired gaps (lr 1e-3 and
1e-4). Any setting within 0.001 of that minimum counts as tied, and ties go to the first in this order: 4 bits r = 1,
0.5, 2, 3, soft 25, soft 50; 6 bits r = 0, 1, 0.5, soft 50. The pick is made by script on the runtime.

**Prediction about flip rates (tests the "rough U" reading of W1a; measured, a failed prediction is reported):** at 4 bits,
at each rate, the setting with the lowest gap has a flip share within a factor of 3 of the float copy's.

**Long runs:** the chosen 4-bit and 6-bit settings with FP8 scales (`..._f8`), 100M tokens, Muon lr 1e-3, seeds 1–3, on
the A100.
- **Pass line W1d-P (W1c's form):** each seed ≤ P1's 4-bit float copy + Muon (3.28733, 3.28860, 3.28661) + 0.03.
- **Pass line W1d-T (tight):** the mean over seeds of (final − P1's float copy, seed-matched) ≤ 0.010.
- Suggested reading for the paper (the owner decides): the cheapest format that passes W1d-T is the headline
  low-memory format, with the 8-bit carry as the "no measurable loss" point. If neither passes W1d-T, the tuned 4-bit
  carry is an ablation that shows how far the idea goes.
- Measured: bytes per weight (4 bits 2.09, 6 bits 2.34 bit-packed), flip share, violations, FP8 floor hits.

### W1e: is ECO with Muon fairly beaten? (added 2026-12-03, approved by the owner; written before any run)
**Why.** W1b showed that 0.059 of ECO-AdamW's 0.080 gap to the ticker was its random rounding. P1's ECO-Muon
(`eco_muon_q4`) also rounds at random (as `q4_sr_m8`), ran at one seed and an untuned lr 1e-3, and passed P1b narrowly
(+0.037 against a 0.033 threshold). A reviewer will ask whether the Muon result is also mostly rounding.

**Script:** `s2d_gpt2.py`, a copy of `s2c_gpt2.py` with one new arm, `eco_muon_q4_rtn`: P1's ECO-Muon exactly, but the
target rounded to nearest instead of at random (as `eco_adamw_q4_rtn` does for ECO-AdamW). Check before any GPU run:
the old arms give the same numbers as `s2c_gpt2.py` bit for bit on the CPU. Newton–Schulz in fp32 for both ECO arms
(`--ns-dtype fp32`, as P1's rerun; fp16 overflowed).

**Tuning** (10M tokens, seed 1; tuning, not evidence): `eco_muon_q4_rtn` and `eco_muon_q4` at Muon lr 3e-4, 1e-3 and
3e-3. Each arm's best final loss picks its rate (a diverged run counts as worst). If the best is at the grid's edge,
one more step in that direction (1e-4 or 1e-2) is run and the best of the four is used. The pick is made by script on
the runtime. Run on the A100 with the long runs when one is free (the T4 is allowed for tuning).

**Long runs** (100M tokens, P1 length, A100 only so they compare with P1's A100 numbers; if no A100 within a day, the
step waits and does not switch GPU type):
- tuned `eco_muon_q4_rtn`, seeds 1–3;
- tuned `eco_muon_q4`, seeds 1–3 (if its best rate is 1e-3, P1's seed 1, 3.32534, is reused, relying on W1b's A100
  reproduction check, and only seeds 2–3 run);
- frozen control: `q4_float_copy` at Muon lr 0 (hidden matrices never move, everything else trains as usual), seed 1.
- Measured on every long run: code flip share per step over training, and the final loss.

**Pass lines:**
- **W1e-A (the claim):** in every seed, P1's ticker (`q4_t8_m8`, seed-matched) is lower than the tuned
  `eco_muon_q4_rtn` by more than 2 paired standard errors (256 windows).
- **W1e-B (the same with ECO's own rounding):** the same against the tuned `eco_muon_q4`, every seed.
- **W1e-F (the freezing reading):** for seed 1, tuned `eco_muon_q4_rtn`'s final loss is closer to the frozen control's
  than to the ticker's.
- Reported, no line: the share of P1's +0.037 explained by tuning and by rounding, as W1b's split.

**Measurement, no pass line** (same A100, each run alone on the GPU): peak GPU memory (`torch.cuda.max_memory_allocated`)
and step time for P1's ticker `q4_t8_m8`, W1c's `q4_t8_m8_f8` and `q4_float_copy`, 50 steps each, same batch, seed 1.
Reported as bytes counted against bytes measured.

**Compute:** cap 30 units. Projection: tuning about 1.5 A100-units; long runs (7 at about 15 minutes each alone, three
at a time) about 1.5–2 A100-hours, about 15–20 units.

### M1: a masked ("cautious") update for the ticker (side test, asked for by the owner on 2026-12-03, written before any run)
**Why.** Wave 1 showed the narrow carries lose more with longer training, and the likely cause is the carry's random
rounding: each step adds noise about √(move × carry step), so the noise follows the total distance a weight travels,
while the useful signal is only where it ends up. A weight whose update keeps flipping sign travels far, ends up
nowhere, and collects noise. The owner's question: can the same network-wide learning rate be spent where it helps?

**Change** (`s2c_gpt2.py`, a copy of `s2b_gpt2.py`; suffix `_caut` on any Muon arm): after Newton–Schulz, zero each
entry of the update whose sign disagrees with the current gradient's, and multiply the kept entries by
(entries in the matrix) / (kept + 1), per matrix. This is the rule of "Cautious Optimizers" (Liang et al., 2024).
A zeroed weight does not move, so in the ticker it gets no rounding and adds no noise; the kept weights move further.
Without the suffix the script runs the old arms unchanged.

**Runs** (10M tokens, Muon lr 1e-3, fp32 block scales, seeds 1–3, one T4; Colab had no A100 or L4, so all four arms run on the T4 and are compared with each other only): `q4_float_copy`,
`q4_float_copy_caut`, `q4_t4_m8_hysx0.5`, `q4_t4_m8_hysx0.5_caut`. 12 runs, about 5 units.
- Check (not a pass line): the new script with the mask off repeats `s2b_gpt2.py` bit for bit (CPU, done).
- **Pass line M1-a (the noise claim):** with gap = 4-bit ticker − float copy, seed-matched and averaged over seeds, the
  masked gap (both arms masked) is at most ⅔ of the unmasked gap, and the drop is more than 2 standard errors (over
  seeds).
- **Pass line M1-b (the ticker trains better):** the masked 4-bit ticker's final loss is below the unmasked 4-bit
  ticker's in every seed.
- **Stretch line M1-c ("better than the standard"):** the masked 4-bit ticker's mean final loss is at or below the
  unmasked float copy's.
- Measured: masked float copy − float copy; share of entries kept; code flip share per step.
- Reading: 10M tokens understates a narrow carry's cost about 4× (W1d), so a pass here is a hint, and a 100M-token
  check would need the owner's yes. A fail at 10M ends the idea for this carry.

### Compute
Cap 30 units. Projection: gate + W1a + W1b tuning about 1.3 A100-hours; W1c about 1 hour; W1b at P1 length about 2.5
A100-hours if run one after another (run 3 at once on one GPU where possible). Long jobs through `colab-job`.

## Wave 2: RL from a GPTQ start

*Copied unchanged from `docs/wave2-draft.md` (written 2026-12-03, approved by the owner 2026-12-03, cap 100 units),
before any wave 2 run.*

### The question

P5's ticker ended 3.7 points behind 16-bit RL (P5a failed). Most of that gap was there before training started:
rounding the model to 4 bits to nearest costs 6.5 points (54.7% → 48.1%). GPTQ rounding costs 3.5 (51.2%). Wave 2 asks:
1. From the better start, how far is the ticker from 16-bit RL?
2. Against the strongest practical alternative, does training in 4 bits beat training in 16 bits and rounding to
   4 bits afterwards? That alternative was never run: P5's 16-bit weights weren't saved.
3. Does the ticker still match or beat the fp32 master-copy recipe (DeepSeek-V4 style) from the same start?

### Setup (as P5 unless stated)

- Qwen3.5-0.8B, GSM8K, GRPO, 200 steps × 32 questions × 8 answers, Muon 4e-5 on the decoder matrices (P5's rate after
  its guard fired; no re-tuning), exam on the 1,319 test questions, greedy decoding. 95% intervals pooled over
  seeds 1–3, paired question by question (P5's analysis).
- **One number format for every 4-bit model: the paper's final format** (E2M1 values, FP8 E4M3 scale per 16, 8-bit
  carry for the ticker). W1c showed that FP8 scales cost about 0.001 in loss. Using the final format keeps the RL
  section and the memory table in step. New script `s2_rl.py`, a copy of `p5_rl.py`. With FP8 scales off and the
  RTN start, it must repeat `p5_rl.py` bit for bit on a short CPU or GPU check.
- **GPU:** every arm is rerun, so any single GPU type with at least 40 GB works (A100 40/80 GB, or G4). P5 peaked at
  31 GB. All arms on the same type; only the gate compares with P5's A100 numbers.

### Arms (3 seeds each)

| arm | start | what |
|---|---|---|
| (a2) 16-bit RL, weights saved | bf16 (54.7%) | P5's (a) again, with `--save` |
| (a2-RTN) | (a2)'s final weights | rounded to 4 bits, nearest, then the exam. No RL |
| (a2-GPTQ) | (a2)'s final weights | rounded to 4 bits with GPTQ (P5's calibration set), then the exam. No RL |
| (c2) ticker | GPTQ 4-bit | carry starts at 0 |
| (d2) fp32 master copy | GPTQ 4-bit | master copy starts at the GPTQ values (so both start from the same model) |

P5's (d), whose master copy starts at the bf16 weights, already exists and is reported beside these, not rerun.

### Pass lines (each is "the 95% interval's lower end above X points")

- **W2-G (gate, reproduction):** (a2)'s mean over seeds is within 2 points of P5's (a), 72.3%. If it fails, stop and
  report before using any (a2) number.
- **W2-A (4-bit training vs training in 16 bits and rounding):** (c2) − (a2-GPTQ) above −2.
  Stretch **W2-A+:** above 0, meaning the ticker is better.
- **W2-B (vs the master-copy recipe, same start):** (c2) − (d2) above −3 (P5d's line).
- **W2-C (gap to 16-bit RL, new start):** (c2) − (a2) above −4. This is P5a's line on a new experiment; P5a stays
  failed.
- **Prediction, no line:** the gap to 16-bit RL roughly halves, from −3.7 to about −2.
- **Measured:** each arm's gain over its start; (a2-RTN) vs (a2-GPTQ); peak GPU memory and seconds per step;
  share of 4-bit values changing per step.

### Compute

9 RL runs at about 1 GPU-hour each (P5: 14–18 s per step), plus 3 GPTQ roundings (about 0.2 h each).
On an A100 (9.6 units/hour) that is about 95 units. **Proposed cap: 100.** Balance after W1e: about 315.
Runs go one per GPU through `colab-job`, with weights saved for (a2) only.

## Wave 2b: Wave 2 again, with every package pinned to P5's

Written 2026-12-04, before any wave 2b run, after Wave 2 stopped at its gate (W2-G FAIL; that result stands as
reported). The owner chose to pin the packages to P5's ("pinning to P5 seems to make sense"). Cap 100 units.

### Why

Wave 2's 16-bit RL ended 2.27 points under P5's (a) in an identical setup except one package: flash-linear-attention
0.6.1 (P5: 0.6.0), installed without a pin. Wave 2b reruns all of Wave 2 with P5's versions, so the 4-bit arms are
compared with 16-bit RL in P5's environment, and asks on the side whether the package or seed luck moved (a2).

### Environment (pinned)

P5 recorded (in every run JSON): GPU `NVIDIA A100-SXM4-40GB`, torch `2.13.0+cu130`, transformers `5.19.0`, vllm
`0.32.0`, flash-linear-attention `0.6.0` (which requires fla-core `0.6.0`). P5 kept no pip freeze, and Wave 2 recorded
the same five fields and nothing more, so there is no recorded version for any other package. The pinned list:

| package | pin | source |
|---|---|---|
| torch | 2.13.0 (+cu130) | P5 |
| vllm | 0.32.0 | P5 |
| transformers | 5.19.0 | P5 |
| flash-linear-attention | 0.6.0 | P5 |
| fla-core | 0.6.0 | required by flash-linear-attention 0.6.0 |
| everything else (triton, pyarrow, einops, cuDNN, ...) | as pip resolves them with the pins above on Colab's image | not recorded by P5 or Wave 2 |

A `pip freeze` from each runtime is saved in `runs/s2/W2b/` so the next run can pin the rest. The cuDNN fix of
`p5_rl.py`'s docstring is applied if the conv1d check fails, as in P5 and Wave 2.

### Arms (3 seeds each, `s2_rl.py` and `s2_gptq_qwen.py` unchanged, final format as Wave 2)

| arm | start | what |
|---|---|---|
| (a2b) 16-bit RL, `--save` | bf16 (54.66%) | P5's (a) again |
| (a2b-RTN), (a2b-GPTQ) | (a2b)'s final weights | rounded to 4 bits in the final format, nearest / GPTQ, then the exam. No RL |
| (c2b) ticker | GPTQ 4-bit | carry starts at 0 |
| (d2b) fp32 master copy | GPTQ 4-bit | master starts at the GPTQ values |

Order: the gate, then (a2b) seeds 1–3 and their roundings on runtime A; runtime B starts only after the gate passes
and runs the GPTQ start, then (c2b) and (d2b) interleaved by seed (c2b s1, d2b s1, c2b s2, ...).

### Gate W2b-G (setup, not outcome)

On each runtime before any RL: the installed versions equal the pinned list and the GPU is `NVIDIA A100-SXM4-40GB`;
the 16-bit model's starting exam is exactly 54.663% (721 of 1,319; runtime A with `s2_rl.py --steps 0`, runtime B
with the `float` score of the GPTQ-start script). If it fails, that runtime stops and the failure is reported.

### Pass lines (seed-level errors)

For a difference X − Y of arm means over seeds, SE = sqrt(sd_X²/n_X + sd_Y²/n_Y) (sd over seeds). A line "above T"
passes if (mean difference − 2·SE) > T. P5's question-paired 95% interval is also reported for each line, for
continuity; it does not decide.
- **W2b-A:** (c2b) − (a2b-GPTQ) above −2. Stretch **W2b-A+:** above 0.
- **W2b-B:** (c2b) − (d2b) above −3.
- **W2b-C:** (c2b) − 16-bit RL above −4, the 16-bit reference being P5's (a) seeds 1–3 pooled with (a2b) seeds 1–3
  (6 seeds, same pinned environment).
- **Reported, no line:** (a2b)'s mean vs P5's (a) 72.30 (package or seed luck); (a2b-RTN) vs (a2b-GPTQ); the GPTQ
  start's exam in the final format; each arm's gain over its start; peak memory; seconds per step; share of 4-bit
  values changing per step. Measured once on runtime A: does `p5_rl.py` repeat itself on the GPU (3 short steps), and
  does `s2_rl.py --scales fp32` repeat it (Wave 2's skipped check).
- **Prediction, no line:** the gap to 16-bit RL roughly halves, from −3.7 to about −2.

### Compute

Two A100s (one type for every arm). Runtime A ≈ 4.0 h (setup, gate, checks, 3 × (a2b), 3 roundings); runtime B
≈ 7.0 h (setup, gate, GPTQ start, 6 RL runs). About 11 A100-hours ≈ 108 units at 9.59/hour. A budget guard in each job
skips a run that would not finish inside that runtime's share of the cap (A 4.4 h; B the rest, less 0.3 h for start
and stop); skipped runs are listed in the result. At cap 100 that is likely (d2b) seed 3 and perhaps (c2b) seed 3.

## Wave 2c: RL from a GPTQ start, with the start's information kept (approved by the owner 2026-12-04, written before any run)

From `docs/wave2c-draft.md`, after Wave 2b froze (`runs/s2/W2b/POSTMORTEM.md`). The owner chose all three arms ("Yes, all three arms"). Cap **110 units**.

### The rule for starting any 4-bit arm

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

### The owner's proposal: a master copy of the original 16-bit weights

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

### Arms (3 seeds each; final format: E2M1, FP8 block scales; A100; packages pinned as Wave 2b)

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

### Gate W2c-G (setup and a smoke test, before any full run, by script on the runtime)

1. Versions and GPU as Wave 2b. The GPTQ start's exam is 682 / 1,319 again.
2. At step 0, (c2c) and (d2c) use exactly the GPTQ start's 4-bit values: no more than 0.01% of codes differ, and none
   in a clipped block.
3. **Three RL steps** of (c2c) and of (d2c). The share of 4-bit values changed per step must be within 3× of P5's own
   arm over steps 1–3 (P5 (c) 0.0023 / 0.0017 / 0.0016; P5 (d) 0.0016 and below). Wave 2b's arms show 0 here.

If any check fails, the job stops and nothing else runs.

### Pass lines (seed-level, as Wave 2b: a line "above T" passes if mean difference − 2·SE > T)

- **W2c-A:** (c2c) − (a2b-GPTQ) above −2. Stretch **W2c-A+:** above 0. Is RL on the 4-bit model as good as RL in
  16 bits followed by GPTQ?
- **W2c-B:** (c2c) − (d2c) above −3. Matched information: the ticker against a full master copy.
- **W2c-C:** (c2c) − 16-bit RL (P5 (a) + (a2b), 6 seeds) above −4.
- **W2c-D:** (c2c) − (e2c) above 0. The ticker from GPTQ beats standard QAT from the original weights.
- **Predictions, no line:**
  - (c2c) gains as much over its start as P5's ticker did (about +20), so it ends near 70.
  - (d2c) and (c2c) end within 2 points of each other.

### Compute

- About 0.3 h for setup and GPTQ, 0.2 h for the smoke test, and 9 RL runs × about 1.2 h, run back to back on one A100
  (Colab gives one A100 at a time).
- About 11.3 h ≈ 108 units at 9.59 per hour. The balance after W3a is about 215.
- Budget guard as Wave 2b. If the cap binds, it skips (e2c) seed 3 first.
- Cheaper version: drop (e2c) and keep (c2c) + (d2c), 6 runs, about 72 units. W2c-D is then not tested.

## Wave 2d: Wave 2c again, with the ticker's carry in its full range and a 10-step gate (approved by the owner 2026-12-05, written before any run)

The owner chose a rerun of the GPTQ-start arms after gate W2c-G failed ("GPTQ start I pick a. I think the RL story is
extremely important as far as I can tell and it is probably worth it."). Cap **115 units** (raised from 110 by the
owner on 2026-12-06, before any run: "Yes, cap 115"). Not to be launched until the owner says Colab is free.

### Why Wave 2c's gate failed (`runs/s2/W2c/RESULT.md`)

- **(d2c) was healthy.** It changed 0.028%, 0.030%, 0.030% of 4-bit values at steps 1–3. That is P5 (d)'s settled
  rate (0.033% from step 9 on). The gate's band came from P5's steps 1–3, which are a start transient (P5 (d): 0.160%,
  0.064%, 0.048%).
- **(c2c) could not change anything at step 1, because of the trim's cap.** The cap kept every carry at most 126 of
  127 steps, i.e. 126/254 of a gap. A value changes only when its target passes half a gap (127/254). An RL step is
  about 1/1000 of a gap, well under one carry step (1/254), so at step 1 nothing could cross. After the first
  re-encoding, random rounding put some carries at 127 and changes began (0.032%, then 0.043%, still rising). P5's
  round-to-nearest start had carries at 127, which can change at once.

### What changes from Wave 2c

| | Wave 2c | Wave 2d |
|---|---|---|
| ticker's leftover cap | (L−1)/2L = 126/254 of a gap | **half a gap (k up to ±L = ±127)**, as P5's start |
| fp32 copy's leftover cap | 0.4999 of a gap | 0.4999 of a gap (unchanged) |
| leftover on each block's largest value | 0 | 0 (unchanged) |
| smoke test | 3 steps, each within 3× of P5's steps 1–3 | **10 steps**: tripwire at step 5, band on the mean of steps 6–10 |
| scripts | `s2g_rl.py` | `s2h_rl.py` (a copy; also `--tripwire5`), `s2g_gptq_qwen.py` unchanged |
| job | `jobW2c.sh` | `jobW2d.sh` (a copy; `tail -n` fixed) |

A carry of exactly ±127 is a tie: the value sits exactly halfway between two grid values. If the start were
re-rounded, the ties on the side toward zero (where a tie rounds) would move. The 4-bit weights at step 0 are the GPTQ
values themselves (0 moved); the ties only decide which way those values go at the first step. Measured on the CPU
(`runs/s2/W2d/check/CPU_CHECK.md`):

| start | carries at ±127 | values a re-rounding would move |
|---|---|---|
| GPTQ, Wave 2d trim (real model, first 4 layers, 82.9 M values) | 0.343% | 0.152% |
| P5's round-to-nearest, same matrices | 0.425% | 0.174% |

The trimmed GPTQ start has fewer ties than P5's own start, so no fix is proposed.

### Arms (3 seeds each; final format; A100; packages pinned as Wave 2b)

| arm | start | the finer part | script |
|---|---|---|---|
| (c2d) ticker | GPTQ (51.71%) | carry = trimmed leftover, full carry range | `s2h_rl.py --leftover trim` |
| (d2d) fp32 master copy | GPTQ (51.71%) | master = GPTQ value + trimmed leftover | `s2h_rl.py --leftover trim` |
| (e2d) fp32 master copy, standard QAT | round to nearest (46.32%) | master = the original 16-bit weights | `s2_rl.py --start rtn` (unchanged) |

References reused from Wave 2b: (a2b) 16-bit RL 73.06 ± 0.32; (a2b-GPTQ) 70.61 ± 0.69.

### Gate W2d-G (by script on the runtime, `runs/s2/jobs/w2d_gate.py`, before any full run)

1. Versions and GPU as Wave 2b. The GPTQ start's exam is 682 / 1,319 again.
2. At step 0, (c2d) and (d2d) use exactly the GPTQ start's 4-bit values: 0 values differ (W2c's check; W2c measured
   0 of 497,614,848).
3. **Ten RL steps** of (c2d) and of (d2d), seed 1. P5 seed 1's numbers, read from
   `runs/paper/P5/p5_ticker_muon_c8_vllm_s1_lr4e-5.json` and `p5_copy4_muon_vllm_s1_lr4e-5.json`:

   | arm | P5 arm | P5 at step 5 | tripwire: step 5 at least | P5 mean, steps 6–10 | band for the mean of steps 6–10 |
   |---|---|---|---|---|---|
   | (c2d) | P5 (c) | 0.1480% | 0.01480% | 0.1371% | 0.0457% to 0.4114% |
   | (d2d) | P5 (d) | 0.0383% | 0.00383% | 0.0343% | 0.0114% to 0.1029% |

   - **Tripwire:** a run whose share changed at step 5 is below a tenth of P5's stops there (`s2h_rl.py
     --tripwire5`, exit 4, no final exam). It is on in the smoke test and in every full (c2d) and (d2d) run.
   - **A tripped full run counts as not learning** (added 2026-12-05, before any run; as W3a's "a diverged run
     counts as losing"). It stays in its arm's seeds, scored at its step-0 exam, the start it never left (51.71% for
     (c2d) and (d2d)), and is listed under `tripped` in `w2d_summary.json`. Leaving it out would raise the arm's
     mean.
   - **Band:** the mean share changed over steps 6–10 must be within 3× of P5's own arm over the same steps.

If any check fails, the job stops and nothing else runs.

### Pass lines (copied unchanged from Wave 2c; seed-level, a line "above T" passes if mean difference − 2·SE > T)

- **W2d-A:** (c2d) − (a2b-GPTQ) above −2. Stretch **W2d-A+:** above 0.
- **W2d-B:** (c2d) − (d2d) above −3.
- **W2d-C:** (c2d) − 16-bit RL (P5 (a) + (a2b), 6 seeds) above −4.
- **W2d-D:** (c2d) − (e2d) above 0.
- **Predictions, no line:** (c2d) gains about +20 over its start and ends near 70; (d2d) and (c2d) end within 2
  points of each other.

Analysis: `report/w2d_analysis.py` (a copy of `report/w2c_analysis.py` with the new file names).

### Compute

- About 0.3 h for setup and GPTQ, **about 0.35 h for the 10-step smoke test** (Wave 2c's 3 steps: 0.2 h; 40 s a
  step, plus loading the model twice), and 9 RL runs × about 1.2 h, back to back on one A100.
- About 11.45 h ≈ 110 units at 9.59 per hour. Cap 115 units = 12.0 h; the budget guard keeps the job to 11.7 h from
  its start (about 0.3 h kept for allocation, upload and the stop), so all 9 runs should fit, (e2d) seed 3 included.
  If the guard still binds, it skips (e2d) seed 3 first, as before. Balance about 199 units.
- A gate failure costs about 0.65 h ≈ 6 units.

## W3a: the QAT master-copy ladder on GPT-2 (added 2026-12-04, written before any run)

**Why.** The owner set the paper's framing: the ticker is a quantization-aware training (QAT) method, and every
comparison is of the final 4-bit model. Plain QAT keeps a higher-precision master copy and trains through a 4-bit
forward pass. The question: does QAT with a *cheaper* master copy (bf16 or FP8 instead of fp32) match the ticker?

**Script:** `s2f_gpt2.py`, a copy of `s2e_gpt2.py` with three new arms. Check before any GPU run: on the CPU (small
model, a few steps) `q4_float_copy_f8`, `q4_t8_m8_f8` and `bf16_sr_m8` repeat `s2e_gpt2.py` bit for bit (every logged
number and the final per-window losses).

**Setup:** P1's (GPT-2 small continued training, 100M tokens, Muon lr 1e-3, no tuning), A100 only, seeds 1–3. Every
new arm has 8-bit momentum (as the ticker) and the 4-bit forward pass of W1c's `q4_float_copy_f8`: each step the master
copy is rounded to nearest onto E2M1 with FP8 E4M3 block scales of 16 (one fp32 scale per matrix), gradients pass
straight through to the master. The master starts as the pretrained weights rounded to nearest in its own format. The
score is the final validation loss of that 4-bit forward model, as for `q4_float_copy_f8` and the ticker.

| arm | master copy | master update | bytes per hidden weight (master + momentum) |
|---|---|---|---|
| `q4_bf16copy_m8` | bf16 | round to nearest (even) | 2 + 1 + 4/128 = **3.03125** |
| `q4_bf16copy_sr_m8` | bf16 | random rounding (as `bf16_sr_m8`) | **3.03125** |
| `q4_fp8copy_sr_m8` | E4M3 values times a power-of-two scale per block of 16 (one byte, E8M0 as in the MX formats; the smallest power of two that keeps the block's largest value within ±448, recomputed from the target every step) | random rounding to one of the two neighbouring E4M3 values | 1 + 1/16 + 1 + 4/128 = **2.09375** |

References: W1c's ticker `q4_t8_m8_f8` (seeds 1–3: 3.28938, 3.29090, 3.29072; 2.59 bytes) and W1c's fp32-master QAT
`q4_float_copy_f8` seed 1 (3.28855; 8 bytes). New runs: `q4_float_copy_f8` seeds 2–3 with `s2f_gpt2.py`, so the
fp32-master reference has 3 seeds in the same format. 11 runs in all.

**Pass lines** (gaps paired over 256 windows, seed-matched against W1c's ticker; across seeds, mean ± standard error; a
diverged run counts as losing to the ticker):
- **W3a-B:** the ticker is lower than `q4_bf16copy_m8` by more than 2 paired standard errors in every seed.
  (Prediction: a bf16 master with nearest rounding loses most of Muon's small steps.)
- **W3a-F:** the ticker is lower than `q4_fp8copy_sr_m8` by more than 2 paired standard errors in every seed.
  (Prediction: FP8 has only 2 more mantissa bits than E2M1, much like the 4-bit carry that failed.)
- **W3a-S:** mean over seeds of (ticker − `q4_bf16copy_sr_m8`) ≤ +0.005. (Prediction: close; no direction claimed.)
- Measured, no line: each arm's gap to the 3-seed fp32-master reference; code flip share per step (the same counter
  as `q4_float_copy_f8`: the master's 4-bit codes under fp32 block scales, every log interval); bytes per weight.

**Compute:** cap 30 units. 11 runs at P1 length, four at a time on one A100 (W1c: about 1,650 s each, four at once),
about 1.5–2 hours with setup, about 15–20 units. Queued behind Wave 2b's A100; starts only on the owner's yes; never
switches GPU type.

**Amendment, 2026-12-04, before any W3a run** (an outside reviewer's checks; direction approved by the owner):
1. *True QAT.* Every master-copy arm fake-quantizes the master onto the 4-bit grid (E2M1, FP8 block scales recomputed
   from the master) on every forward pass, with straight-through gradients into the master; none trains in bf16 or FP8
   and rounds at the end. CPU test `runs/s2/W3a/check/qat_test.py` (small model, 5 steps, every arm including
   `q4_float_copy_f8`): at every step the weights handed to each matrix multiply are exactly the master rounded to
   the grid (codes within 1e-4 of E2M1, the fp32 rounding of code × scale; the script's own grid tolerance), the
   master's gradient equals the 4-bit weights' gradient and is non-zero, and the master moves and stays in its format.
2. *Momentum precision apart from master precision.* New arm `q4_float_copy_m8_f8`: `q4_float_copy_f8` (fp32 master)
   with the ticker's 8-bit Muon momentum, seeds 1–3, 4 + 1 + 4/128 = **5.03125** bytes. Measured, no line:
   (ticker − `q4_float_copy_m8_f8`), the cost of the 8-bit carry alone; (`q4_float_copy_m8_f8` − `q4_float_copy_f8`),
   the cost of 8-bit momentum alone.
3. *Two byte counts per arm.* (a) persistent training state, the 4-bit weights made on the fly from the master;
   (b) (a) plus a stored 4-bit copy (codes 0.5 + FP8 scales 1/16 = 0.5625), which a master-copy arm needs whenever the
   4-bit model must exist between steps (RL generator, served model).

   | arm | (a) | (b) |
   |---|---|---|
   | ticker `q4_t8_m8_f8` | 2.59375 | 2.59375 (its stored weights are the 4-bit model) |
   | `q4_fp8copy_sr_m8` | 2.09375 | 2.65625 |
   | `q4_bf16copy_m8`, `q4_bf16copy_sr_m8` | 3.03125 | 3.59375 |
   | `q4_float_copy_m8_f8` | 5.03125 | 5.59375 |
   | `q4_float_copy_f8` | 8 | 8.5625 |

   Compute with the 3 extra runs: 14 runs, four at a time, about 2 A100-hours, about 19–21 units, inside the cap of 30.

## W3m: measuring Wave 3 before planning it (owner's go-ahead 2026-12-08: "Yes, go ahead on Vast"; no pass lines)

A measurement, not a test: it has no pass lines, and Wave 3's plan and lines are written after it, from its numbers.
One Vast A100 80GB (`tools/vast_mcp.py`, cap $3), Qwen3.5-4B, `s3_rl.py` (packed storage, CPU-checked bit for bit
against `s2h_rl.py`: `runs/s3/check/CPU_CHECK.md`), Wave 2d's settings (Muon 4e-5, 32 questions × 8 answers, vLLM).
Job: `runs/s3/jobs/jobW3m.sh`. 10 RL steps per run, in this order (the riskiest first):
1. ticker, packed, round-to-nearest start, GSM8K: the 4-bit start's exam score, memory, time.
2. ticker, fp32 storage (Wave 2d's), no exam: what packing saves in memory and costs in time.
3. fp32 master copy, packed 4-bit weights, no exam: memory, time.
4. 16-bit RL, GSM8K: the 16-bit start's exam score, memory, time.
5. 16-bit RL, MATH: MATH-500 start score, time per step with longer answers.
6. ticker, MATH: the 4-bit MATH-500 start score.
7. If time is left: GPTQ for 4B (`s2g_gptq_qwen.py`): its time and the GPTQ start's GSM8K score.
GPU use is sampled every 5 s (`nvidia-smi`). Out: `runs/s3/W3m/`.
(On hold since 2026-12-08: the owner asked for 4-bit generation on a Blackwell GPU first; see W3k.)

## W3k: do real 4-bit kernels run our 4-bit model? (owner's go-ahead 2026-12-08: "Yes, run the test")

One Colab G4 (RTX PRO 6000, Blackwell), about 10 units. `s3_fp4gen_test.py`, job `runs/s3/jobs/jobW3k.sh`, out
`runs/s3/W3k/`. Qwen3.5-4B, every decoder matrix rounded to nearest in our 4-bit format (`s3_rl.py`'s quantizer), with
one shared matrix scale g for the matrices vLLM fuses (q/k/v, gate/up, in_proj_qkv/z, in_proj_b/a), since vLLM keeps
one g per fused matrix. Written three ways: (bf16) the same values as 16-bit numbers, vLLM's normal path;
(W4A16) packed 4-bit, vLLM's 4-bit-weight kernels with 16-bit layer inputs; (W4A4) packed 4-bit plus a fixed input
scale from 16 calibration texts, Blackwell's 4-bit × 4-bit kernels. The trainer's reference is the Hugging Face model
holding the same values in 16 bits. Measured per mode: load and kernel used, log-probabilities of 16 fixed texts
(MATH problems with their reference solutions) against the trainer's, a step's worth of answers (32 MATH questions ×
8, up to 1,536 tokens), a fixed-length speed test (256 answers × 1,024 tokens), 100 MATH-500 problems greedy, and an
in-place refresh to a second weight set B (1% of 4-bit values moved one step, 0.5% of block scales one step) and back.

Pass lines (W4A16 is the candidate generator; W4A4 is measured, with only the first line):
- **W3k-L (loads):** W4A16 and W4A4 each load our checkpoint and generate.
- **W3k-M (same model):** W4A16's mean |log-probability difference| per token against the trainer is at most 1.5 ×
  the bf16 mode's (which holds the very same values, so its difference is only kernel arithmetic), with set A and
  after the refresh to set B.
- **W3k-S (speed):** W4A16 makes the fixed-length 256 × 1,024 tokens at least 1.3 × as fast as bf16.
- **W3k-R (refresh):** W4A16's in-place refresh of all 4-bit weights, including turning the trainer's packed codes
  into the kernel's format, takes at most 5 s, and refreshing B → A gives back set A's log-probabilities (largest
  difference at most 1e-3).

## W3t: what one RL step costs at 4B on the G4 (owner's go-ahead 2026-12-08: "Yes, go"; written before the run)

One Colab G4, cap 6 units (about 20–25 minutes expected). `s3b_rl.py` (a copy of `s3_rl.py`), job
`runs/s3/jobs/jobW3t.sh`, out `runs/s3/W3t/`. Changes in the copy: (1) the matrices vLLM fuses (q/k/v, gate/up,
in_proj_qkv/z, in_proj_b/a) share one matrix scale g, recomputed from all of them each step, at the start and in every
optimizer step; (2) `--gen vllm4`: vLLM runs the trainer's 4-bit weights with the W4A16 kernel (W3k), started from a
checkpoint written from the start's codes, and after every optimizer step the trainer's packed codes and the other
weights are written into it in place (`reload_weights`); (3) a timing breakdown: the GPU profiler over one step's
training, optimizer step and refresh, and over a short decode (256 answers × 256 tokens after a prompt plus 448
tokens of one of the step's answers, minus the same with 1 token, so the prompt's processing drops out), with GPU time sorted
into matmul, attention, linear attention, sampling and the rest.
Run: Qwen3.5-4B, MATH, ticker, Muon lr 4e-5 (Wave 2d's), round-to-nearest start (a GPTQ start for 4B is not built yet),
32 questions × 8 answers, up to 1,536 tokens, 7 steps, no exam, seed 1. The profile is taken at step 7, which is
not counted in the timing (the profiler slows what it records); the lines below use steps 1–6.

Pass lines:
- **W3t-R (runs):** all 7 steps finish with a finite loss and no carry-range violation, and every fused group has one g
  at the end.
- **W3t-G (generator = trainer):** at every step the mean |generator probability − trainer probability| per sampled
  token is at most 0.01 (Wave 2d's 16-bit copy at 0.8B: about 0.004; a refresh that put the wrong weights in would be
  far above).
- **W3t-C (values move):** the share of 4-bit values changed per step, mean of steps 2–6, is between 0.01% and 1%.
- **W3t-T (time):** the mean time per step over steps 2–6 is at most 140 s (the top of the estimate given to the owner:
  generation 36 s, training 60–95 s, optimizer and refresh about 8 s).
Not a line: the breakdown and the cost of the 9 Wave 3 runs drawn from it.

## W3u: a faster trainer, drafted generation, and the other arms' memory (owner's go-ahead 2026-12-08: "Yes, build it"; written before the run)

One Colab G4, cap 12 units (about 45 minutes expected, about 8 units). `s3c_rl.py` (a copy of `s3b_rl.py`), job
`runs/s3/jobs/jobW3u.sh`, out `runs/s3/W3u/`. Changes in the copy: (1) each decoder matrix is rebuilt from its 4-bit
codes once per step, straight into bf16, instead of in fp32 at every use (the same bits: autocast made that bf16 copy at
every use); (2) micro-batches are padded to a fixed set of shapes (lengths in steps of 256, rows filled up to the token
budget) and each shape is run once before step 1, so the linear-attention library tunes its kernels before training
instead of during it (W3t's profile: 2.3 s of integer fills, which is Triton clearing the cache between tuning trials);
(3) `--spec-mtp K`: vLLM drafts K tokens with the model's own multi-token-prediction layer and checks them with the
4-bit model in one pass; (4) running out of memory is recorded (stage, memory) instead of crashing silently.
Runs, all Qwen3.5-4B, MATH, Muon lr 4e-5, round-to-nearest start, seed 1, no exam, vLLM at 35% of the GPU:
- (A) ticker, 32 × 8 answers, up to 1,536 tokens, 7 steps, 32,768 tokens per micro-batch (16,384 if that runs out of
  memory), step 7 profiled as in W3t.
- (B) as (A) with `--spec-mtp 2`, 4 steps, not profiled.
- (C) copy4 and (D) the 16-bit arm (`float`, vLLM in bf16), 8 × 8 answers, 2 steps each: the peak memory. If one runs
  out of memory: copy4 again without the weight cache, then also with vLLM at 25%; float again with vLLM at 25%.
- (E) the optimizer's Newton–Schulz steps on random matrices of the model's 248 shapes, in fp32 (as now), TF32 and
  bf16: time per optimizer step and how far TF32 and bf16 land from fp32.

Pass lines:
- **W3u-E (same numbers, CPU):** on a tiny model (3 steps; ticker, copy4 and float), `s3c_rl.py` with the weight cache
  and s3b's batching gives `s3b_rl.py`'s numbers bit for bit: per-step hashes of weights, carry, momentum and master,
  every step number, and the saved weights (`runs/s3/W3u/cpu_check.json`). The padded fixed shapes are reported, not
  a line (they may change floating-point rounding).
- **W3u-R (runs):** (A) finishes 7 steps with a finite loss, no carry violation, one g per fused group.
- **W3u-G (generator = trainer):** in (A) and (B), at every step the mean |generator probability − trainer
  probability| per sampled token is at most 0.01 (as W3t-G; for (B) this also checks that drafting returns the 4-bit
  model's probabilities).
- **W3u-T (training faster):** (A)'s training time per 1,000 trained tokens, mean of steps 2–6, is at most 0.75 × W3t's
  (W3t: 38.12 s for 113,828 tokens = 0.335 s; line 0.251 s).
- **W3u-S (drafting faster):** (B)'s generation speed (256 × mean answer length ÷ generation time), mean of steps 2–4,
  is at least 1.25 × (A)'s over the same steps.
Not lines: (C) and (D)'s peak memory or where they ran out; (E)'s times; the cost of the 9 Wave 3 runs redrawn.

## Wave 3: RL at 4B on MATH, the final 4-bit models compared (written 2026-12-08 before any run; waits for the owner's yes and money on Vast)

### The question

At 4B (Qwen3.5-4B), RL on MATH, generating every answer from the trainer's own 4-bit weights through a real 4-bit
kernel (W3k, W3t): is the ticker's final 4-bit model as good as (1) standard QAT with an fp32 master copy (the
DeepSeek-V4 recipe) and (2) 16-bit RL rounded to 4 bits with GPTQ afterwards? Each arm is scored as its final 4-bit
model on all of MATH-500 (the owner's framing, 2026-12-04: the ticker is a QAT method; memory is secondary).

### Arms (3 seeds each, seeds 1–3; 9 runs)

| arm | trained weights | generator during RL | final 4-bit model | script |
|---|---|---|---|---|
| ticker | 4-bit codes + 8-bit carry + 8-bit momentum, no fp32 copy | its own 4-bit weights, Marlin W4A16 | itself | `s3d_rl.py --arm ticker --gen vllm4 --start rtn` |
| copy4 (standard QAT) | fp32 master + fp32 momentum, rounded to nearest every step | its 4-bit weights, Marlin W4A16 | itself | `s3d_rl.py --arm copy4 --gen vllm4 --start rtn` |
| float | fp32 weights, bf16 compute | bf16 vLLM | GPTQ to our format after training | `s3d_rl.py --arm float --gen vllm --save`, then `s3_gptq_math.py` |

- Start: the pretrained model rounded to nearest in the final format (as W3t). Ticker: carry = the leftover; copy4:
  master = the pretrained weights. A GPTQ start for 4B is not built (owner's question).
- Shared: MATH train, Muon lr 4e-5, 32 questions × 8 answers, up to 1,536 tokens, 200 steps; vLLM at 35% unless the
  smoke test's ladder says otherwise; the matrices vLLM fuses share one g (W3t).
- Exams: all 500 MATH-500 problems, greedy, up to 1,536 tokens, at steps 0, 50, 100, 150 and 200. Ticker and copy4:
  through the same Marlin 4-bit kernel they generate with. Float: its in-run exams are 16-bit (the curve only); its
  score is `s3_gptq_math.py`'s exam after training: GPTQ (128 MATH train problems with solutions, seed 1234, up to
  2,048 tokens each; one g per fused group) and, reported, round to nearest, both through the same Marlin kernel.
- Code: `s3d_rl.py` (copy of `s3c_rl.py`): training state saved every 25 steps (`--state-dir`, written to a temporary
  file and renamed) and resumed after a crash; a step whose loss or gradient is not finite is not applied, training
  stops and the last exam is taken on the previous weights. CPU checks required before the 9 runs (tiny model,
  `runs/s3/W3/check/`; result in `cpu_check.json`): with `--bucket 64` it must give `s3c_rl.py`'s numbers bit for bit;
  a run killed after step 2 and resumed must give the uninterrupted run's numbers bit for bit; a NaN at step 3 must
  stop with step 2's weights. `s3_gptq_math.py` on the tiny model (`--no-eval`): both roundings exactly on the 4-bit
  grid, one g per fused group, the checkpoint read back exactly (passed 2026-12-08, `gptq_cpu.json`).
  The owner allowed the GPU checks (W3s, W3x, the self-destroy check) to start before the CPU checks finished
  (2026-12-08). `tools/w3_fleet.py` refuses the 9 runs until the CPU checks pass and until W3s has passed on the exact
  code the runs use (a hash of the scripts; any change means W3s again).
- W3x (a readiness check, not a result): the 3 seed-1 job scripts' real path (`w3_run.sh`, the settings W3s chose,
  the launcher's mirror, finisher and teardown), 8 steps each, full exams at steps 0, 4 and 8; the ticker crashes on
  purpose after step 4 and must be restarted from its saved state; the float arm must round (GPTQ) and take its exams.
  Pass: all 3 exit 0, outputs downloaded, every machine destroyed. A separate cheap machine fires its own self-destroy
  20 s into its job; pass: it leaves Vast's list by itself. `--bucket 0` is s3b's batching (W3u-E: same
  bits as `s3b_rl.py`).
- Environment: `runs/s3/jobs/w3/w3_lock.txt`, 202 packages, all equal to W3t's Colab versions except torchaudio and
  torchcodec (not used), installed from prebuilt files only into a fresh environment (`/opt/w3`).
- Hardware: Vast.ai, on-demand (never interruptible), verified hosts, reliability ≥ 0.98, driver for CUDA ≥ 13.0, 200 GB
  disk, at most $2.10 an hour. **Changed 2026-12-09, before any of the 9 runs, at the owner's word ("interruptible is
  then 100% worth it"):** interruptible (bid) machines at 1.1 × the minimum bid, 150 GB disk, at least 90 GB main
  memory, download at most 1¢ per GB and at least 300 Mbit/s; a machine not started within 12 minutes is destroyed
  and the next offer tried. An outbid machine is stopped by Vast and keeps its disk: the launcher waits for it up to
  60 minutes, and when it runs again starts the run's job again there; the run continues from its last saved state
  (every 25 steps, so up to 25 steps are trained again, from a different vLLM random state: equivalent, not identical);
  the job keeps the time limit it had left, and the waiting time does not count. At most 4 such restarts per machine.
  Not running again within 60 minutes: destroyed, and the run starts from scratch on another host (one of the 2
  re-runs). A restarted run is reported as such (its resumes are in its JSON); its numbers count like any other.
  Checked against a fake Vast: `runs/s3/W3/check/outbid_dryrun.py` (14 cases pass, `outbid_dryrun.json`). **All 9 runs on one GPU variant, the one the smoke test ran on**: RTX PRO 6000
  Blackwell Workstation Edition (12 usable offers on 11 hosts on 2026-12-08) unless the owner picks the Server
  Edition (W3t's; 7 offers on 6 hosts, so the runs would queue). Each run checks the GPU's name at start (exit 6 if not
  the variant). Launched 3 at a time, seed by seed (`tools/w3_fleet.py`).

### Gate: the smoke test W3s (one machine, before any of the 9 runs)

`runs/s3/jobs/w3/jobW3s.sh`, out `runs/s3/W3s/`, judged by `runs/s3/jobs/w3/w3s_decide.py` (on the machine and again
here after download). One machine of the chosen variant, about 75 minutes, job limit 1.75 h, cap $6. Parts: (A) ticker,
`--bucket 0`, 6 steps, full size, 40-problem exams at start and end; (C) copy4, 3 steps, state saved every step, the
process killed after step 1 and restarted; (F) float, 3 steps, `--save`, then `s3_gptq_math.py` with 40-problem exams;
(B) ticker, `--bucket 256`, 6 steps. (C) and (F) climb a memory ladder until one fits: vLLM 35% and 16,384 tokens per
micro-batch; then 8,192; then vLLM 25% and 8,192. GPU memory sampled every 2 s.

Lines (all must pass, or the 9 runs do not start and the owner decides):
- **W3s-E (environment):** the pinned environment installs, the GPU is an RTX PRO 6000 Blackwell with a driver ≥ 580,
  the model downloads.
- **W3s-A (ticker runs):** (A) finishes 6 steps with finite losses, no carry violation, one g per fused group, generator
  vs trainer mean |Δ probability| ≤ 0.01 at every step, mean share of 4-bit values changed over steps 2–6 between 0.01%
  and 1%, and both exams scored.
- **W3s-C (copy4 fits and resumes):** some rung of the ladder runs (C) without running out of memory; the killed run
  restarts from step 1's state, does steps 2 and 3 with finite losses and gap ≤ 0.01, and records one resume at step 1.
- **W3s-F (float fits and rounds):** some rung runs (F) 3 steps with finite losses; `s3_gptq_math.py` finishes, scores
  both roundings, and every fused group has one g.
- **W3s-M (memory headroom):** the device's peak memory in (A), (C) after the restart, and (F) is at most 95% of the card.
- **W3s-T (time):** one run's projected hours, (environment + setup + 200 × the slower 4-bit arm's step time + 5 full
  exams) / 3,600, at most 6.5; the float rounding's projected time with full exams at most 2,700 s.

Settings fixed by rule from W3s (then `w3_settings.sh` is rewritten once, not changed again):
- Batching: `--bucket 256` if (B) is clean (6 steps, finite, no violation, gap ≤ 0.01) and its mean step time is at
  most 0.95 × (A)'s; otherwise `--bucket 0`.
- copy4's and float's memory settings: the first rung that fit. Ticker: vLLM 35%, 16,384.
- Time limit per run: RUN_HOURS = the projected hours × 1.25, rounded up to a quarter hour, at least 5.0. The float
  run gets 1 hour more for the rounding.
- GPU name: the smoke test's, exactly.

**W3s result (2026-12-08, one RTX PRO 6000 Blackwell Workstation Edition, 68 min, $1.90): no go.** E, A, F, T PASS;
**C and M FAIL.** copy4 ran step 1, was killed, and ran out of memory in step 2 after the restart: step 2 is the first
step that holds the optimizer's momentum, and the kill came before it, so the ladder never moved down. Peaks: ticker 91.2
GB, copy4 95.0, float 95.0 (rung 3), against 90.8 (95% of 95.6). The CPU check (`cpu_check.json`) also failed its resume
part for all three arms: s3d drew the question order after restoring the saved random state. `runs/s3/W3s_dl/a3/W3s/`.

### Gate, second try: the shorter smoke test W3s2 (pre-registered 2026-12-09, before it runs)

Changes from W3s: `s3e_rl.py` (copy4 `--offload`: its fp32 master copy and momentum in main memory, copied to the GPU
per matrix, same numbers bit for bit; the question order drawn before the saved state is restored). Its CPU check
(`runs/s3/W3/check/cpu_runs_e.sh`, `cpu_compare_e.py` → `cpu_check_e.json`) was planned here but stopped on
2026-12-09 at the owner's word before any result (15 minutes of warm-up per run on this CPU; copy4 and float killed for
lack of main memory). It is replaced by (changed before W3s2 rents): `runs/s3/W3/check/offload_unit.py`, the optimizer
alone, offload off vs on, 5 steps, equal bits in codes, scales, master and momentum (passed on this CPU in 5 s,
`offload_unit_cpu.json`, and it fails when the copy back is removed), run again on the GPU as line W3s2-U; and the
question order's fingerprint saved with the state and compared on restart (W3s2-A, C, F).

`runs/s3/jobs/w3/jobW3s2.sh`, out `runs/s3/W3s2/`, judged by `runs/s3/jobs/w3/w3s2_decide.py`. One machine of the
same variant, about 45 minutes, job limit 1.25 h, cap $6. Carried from W3s and not repeated: the bucket (256), the
float rounding (W3s-F passed; 840 s projected). Every part uses `--bucket 256`, 3 steps, state saved at step 2, the
process killed after step 2 and restarted for step 3. Parts: (A) ticker, 40-problem exams at start and end; (C) copy4
`--offload`; (F) float, `--save`. Memory ladder per arm, rungs (0) vLLM 35%, 16,384 tokens per micro-batch; (1) 35%,
8,192; (2) 25%, 8,192; (3) 25%, 4,096; (4) 20%, 4,096; ticker and copy4 start at rung 1, float at rung 2. A rung is
taken when the killed run exits 17, the restarted run exits 0, and the device peak of both is at most 95% of the card.

Lines (all must pass, or the 9 runs do not start and the owner decides):
- **W3s2-E:** as W3s-E.
- **W3s2-U:** `offload_unit.py` on the GPU: all equal, master and momentum in pinned main memory.
- **W3s2-A, C, F (added before the run):** each restarted run's question order has the fingerprint saved before the kill.
- **W3s2-A (ticker):** a rung is taken; steps 1–3 logged, one resume at step 2, finite losses, gap ≤ 0.01 at every
  step, no carry violation, one g per fused group, mean share of 4-bit values changed over steps 2–3 between 0.01% and
  1%, both exams scored.
- **W3s2-C (copy4 with offload):** a rung is taken; steps 1–3, one resume at step 2, finite losses, gap ≤ 0.01, one g
  per fused group, the header says offload, and the training state held on the GPU is under 1 byte per weight.
- **W3s2-F (float):** a rung is taken; steps 1–3, one resume at step 2, finite losses, gap ≤ 0.01, the weights file
  for the rounding is written.
- **W3s2-M:** every rung taken has a device peak at most 95% of the card (both processes).
- **W3s2-T:** one run's projected hours, (environment + setup + 200 × the slowest arm's step time + 5 full exams) /
  3,600, at most 6.5.

Settings fixed by rule from W3s2 (then `w3_settings.sh` is rewritten once): bucket 256 (from W3s); each arm's rung the
one its ladder took (copy4 with `--offload`); RUN_HOURS as in W3s; the GPU name W3s2's. The 9 runs need a separate yes
from the owner. Interruptible (bid) machines for W3s2 if the owner says so: an outbid machine ends the job, and W3s2
runs again.

**Result (2026-12-09): all seven lines pass; go.** One interruptible RTX PRO 6000 Blackwell Workstation Edition
(Thailand, bid $0.444/h), 39 minutes, $0.66 with a first machine (Spain) that never started and was destroyed after 25
minutes. E: environment 171 s. U: offload off and on equal in every bit on the GPU, state pinned in main memory. A:
rung 1, restarted on the same question order, gap ≤ 0.0024, 68 s per step, 40-problem exams 75.0% → 77.5%. C: rung 1,
82% of the card, 0.56 bytes of state per weight on the GPU, 66 s per step. F: rung 4 (the last; rungs 2 and 3 ran but
peaked at 97.9% and 95.1%), 90% of the card, 69 s per step. M: peaks 85.6, 78.4, 86.1 GB (line 90.8). T: 4.05 h per
run projected. Main memory peak (programs, not file cache): ticker 28.5 GB, copy4 58.5 GB, float 28.0 GB. Settings
written by rule to `w3_settings.sh`: ticker and copy4 at 8,192 tokens and vLLM 35% (copy4 `--offload`), float at
4,096 and 20%, RUN_HOURS 5.25. Outputs `runs/s3/W3s2_dl/a5/W3s2/`. Not tested: a run longer than 3 steps at these
settings (the float arm has no lower rung left), an outbid machine on the real Vast.

### Pass lines (seed-level, paired by seed; a line "above T" passes if mean difference − 2·SE > T, in points of MATH-500 accuracy)

- **W3-A:** ticker − float-GPTQ above −2. Stretch **W3-A+:** above 0.
- **W3-B:** ticker − copy4 above −3. Stretch **W3-B+:** above 0.
- **W3-C:** ticker − float (its own 16-bit exam at step 200, unrounded) above −4.
- Measured, no line: each arm's exam curve (steps 0–200); float's GPTQ − round to nearest; share of 4-bit values
  changed per step; generator vs trainer gap per step; time per step; peak memory per arm; dollars per run.
- A run that stops before step 200 for its own reasons (not finite, out of memory, three crashes, the time limit, or
  float's rounding failing) **counts as not learning**: it is scored at the 4-bit start's exam of its seed (the
  ticker's and copy4's step-0 exam, the same weights), and listed. Leaving it out would raise its arm's mean.
- A run lost to the machine (host gone, unreachable, the environment failing to install, the wrong GPU) is started
  again from scratch on another host, at most 2 such restarts in the wave. A run restarted from its saved state after a
  crash on the same machine counts as it is (listed in `resumes`).

Analysis: a `report/w3_analysis.py` (to be written from the run JSONs, before the runs finish).

**Result (2026-12-10): W3-A, W3-B and W3-C FAIL** (stretch lines too). Final 4-bit exam on MATH-500, mean ± SE over
seeds 1–3: ticker 81.67 ± 0.74 (82.2, 82.6, 80.2); copy4 83.87 ± 0.73 (84.6, 82.4, 84.6); float rounded with GPTQ
84.67 ± 0.48 (84.0, 85.6, 84.4); float 16-bit 84.73 ± 0.47; float rounded to nearest 83.00 ± 1.17; 4-bit start 68.8.
W3-A: ticker − float-GPTQ −3.00 ± 0.69, mean − 2·SE −4.39 (line −2). W3-B: ticker − copy4 −2.20 ± 1.33, −4.86 (line
−3). W3-C: ticker − 16-bit −3.07 ± 0.75, −4.57 (line −4); it passed on seeds 1–2 alone, seed 3's ticker moved it
under. Measured: gain from start ticker +12.9, copy4 +15.1, float +12.6 (from a 16-bit start 3.3 higher); the ticker
changes 0.105% of 4-bit values per step, copy4 0.028%. All 9 runs reached step 200; none scored as not learning; one
rerun from scratch (copy4 s2, machine lost), 1 of 2 allowed. $44.93 for the runs, $45.59 with W3s2. The analysis
script was written after the runs ended (the plan said before). `runs/s3/W3/RESULT.md`, `w3_summary.json`.

### Compute and money (the owner sets the fleet cap)

- Per run (W3t's speed): environment about 0.2 h, setup 0.07 h, 200 steps × 81 s = 4.5 h, exams about 0.15 h, plus
  Vast's boot and the download about 0.2 h: about 5.1 h; float plus about 0.6 h of rounding. 9 runs about 48 machine
  hours; with the smoke test about 50.
- Prices on 2026-12-08 (Workstation Edition, 200 GB disk included): the 9 cheapest $1.52–1.84 an hour, mean $1.69.
- Guards: each run's dollar cap = its price × (its time limit + 0.83 h); the fleet never launches a run whose worst case
  would take everything committed past the fleet cap, and stops every job if the spend reaches it; the fleet refuses to
  start if the Vast credit is below the cap (a machine stops when the credit runs out). Every machine destroys itself
  at its deadline even if this computer is off.

## Wave 3g: the ticker at 4B from a GPTQ start (owner's go-ahead to write the plan 2026-12-10: "Yes, write the plan"; written before any run; every item marked ◆ needs the owner's yes before anything is rented)

### Why

Wave 3 started both 4-bit arms from the 4B model rounded to nearest (68.8%). Wave 2d, the 0.8B run where the ticker
held its own, started them from GPTQ with the leftover kept (the rule in Wave 2c). The Wave 3 plan said "A GPTQ start
for 4B is not built (owner's question)", and nobody asked the owner. So 4B did not repeat the setup that worked at
0.8B. This wave fixes that one difference, for the ticker only, at the owner's word: "run the ticker to see if it
makes enough of a difference where rerunning the fp32 copy is worth it."

Wave 3's results stand as they are: W3-A, W3-B and W3-C failed, and they are reported as failed. This wave is a new
question with its own lines, not a second try at Wave 3's lines.

Checked before writing (2026-12-10): within a seed, Wave 3's ticker, fp32 copy and 16-bit RL trained on the same
questions in the same order (the order's fingerprint is the same in all 10 logs). The order comes from its own random
generator (`data_rng`), not the one the carry uses. This wave's runs use seeds 1–3, so they get the same questions
too.

### The arm (3 seeds, seeds 1–3)

| arm | start | the finer part | final 4-bit model | scripts |
|---|---|---|---|---|
| (c3g) ticker | GPTQ of the pretrained 4B model, in the final format | carry = GPTQ's leftover (corrected value − GPTQ value), trimmed as Wave 2d (`--leftover trim`: full carry range, none on each block's largest value) | itself | `s3f_gptq_start.py`, then `s3e_rl.py --arm ticker --start gptq --start-file F --leftover trim --tripwire5 X` |

Compared with Wave 3's runs, read from `runs/s3/W3_dl` (same seeds, questions, GPU variant and environment):
- 16-bit RL then GPTQ: 84.67 ± 0.48;
- 16-bit RL, unrounded: 84.73 ± 0.47;
- ticker from round to nearest: 81.67 ± 0.74;
- fp32 copy from round to nearest: 83.87 ± 0.73 (context only; it has a different start, so there is no line on it).

### What changes from Wave 3's ticker runs (◆ each needs the owner's yes)

| | Wave 3 ticker | Wave 3g ticker |
|---|---|---|
| ◆ start | pretrained model rounded to nearest; carry = the leftover | **GPTQ of the pretrained model** (128 MATH training problems with reference solutions, seed 1234, up to 2,048 tokens each; 1% damping; blocks of 128; one g per fused group: the same GPTQ settings as Wave 3's 16-bit RL then GPTQ); carry = GPTQ's leftover, trimmed as Wave 2d |
| ◆ new code | — | `s3f_gptq_start.py`: a copy of `s3_gptq_math.py` that (1) rounds the pretrained model when no `--weights` is given, (2) also keeps each value GPTQ rounded (the "corrected value", today discarded) and (3) writes `--save-start F` = {"q", "corrected"}, fp32, as `s2g_gptq_qwen.py` did for Wave 2d (about 28.6 GB for 3.57 billion values). `s3e_rl.py` is unchanged: its `--start gptq --leftover trim` path exists, but it has never run with the matrices vLLM fuses sharing one g, so it gets a CPU check (below). |
| ◆ where the start is built | — | **on each run's own machine, at the start of the run** (about 15–20 minutes; no exam in the builder, `--no-eval`; the run's step-0 exam scores the start). Moving a 28.6 GB file between machines through this computer is slower. **Hash check (owner, 2026-12-10):** the builder runs with PyTorch's deterministic mode on and writes a SHA-256 of the start file's contents (every matrix's `q` and `corrected`, in name order). The launcher compares the three hashes as soon as all three are in; if any differ, it stops all three runs, and the owner decides. The CPU check also runs the builder twice and requires equal hashes. |
| ◆ gate | separate smoke tests (W3s, W3s2) | **no separate smoke test**: W3s2 already passed this script, GPU, environment and memory settings. The checks run inside each run (below), and a failed check stops that run. |
| ◆ launcher | `tools/w3_fleet.py`, `w3_run.sh` | copies (`tools/w3g_fleet.py`, `w3g_run.sh`) that run the builder before the trainer and pin the new scripts' hash; machine rules, caps and self-destroy as Wave 3 |
| everything else | | unchanged: Qwen3.5-4B, MATH train, Muon lr 4e-5, 32 questions × 8 answers, up to 1,536 tokens, 200 steps, the 4-bit Marlin generator and exams (all of MATH-500 at steps 0, 50, 100, 150, 200), bucket 256, rung 1 (8,192 tokens, vLLM 35%), RTX PRO 6000 Blackwell Workstation Edition, the pinned environment, seeds 1–3 |

What still differs from Wave 2d (0.8B), where the ticker held its own, and is **not** changed here (the owner chose
these for Wave 3 on 2026-12-08): the model (4B, not 0.8B), the task (MATH, not GSM8K), the answer length (1,536
tokens, not 768), the generator (4-bit Marlin kernel, not bf16 vLLM) and the GPU (Blackwell, not A100). The learning
rate (4e-5), steps (200), batch (32 × 8) and carry (8 bits) are the same as Wave 2d.

### Checks

Before renting anything, on this machine's CPU with a tiny model (`runs/s3/W3g/check/`):
- the builder writes a start whose `q` is on the format's grid with one g per fused group;
- `s3e_rl.py --start gptq --leftover trim`, 2 steps, `--gen hf`, gives:
  - 0 start values moved;
  - 0 carry violations;
  - one g per fused group;
  - finite losses.

Inside every run (stop rules; a stopped run counts as not learning, as in Wave 3):
- **start:** `start_values_moved` = 0 and `start_carry_violations` = 0 (the trainer's 4-bit weights at step 0 are
  GPTQ's exactly);
- **tripwire:** with `--tripwire5`, a run whose share of 4-bit values changed at step 5 is below a tenth of Wave 3's
  ticker on the same seed stops there. Wave 3's ticker at step 5 changed 0.143% (seed 1), 0.151% (seed 2) and 0.144%
  (seed 3), so the thresholds are 0.0143%, 0.0151% and 0.0144%. This catches a frozen start, as in Wave 2c;
- **generator:** the launcher reads step 1's row; if the generator-vs-trainer gap is above 0.01 (for example, vLLM
  still holding the round-to-nearest start), that run is stopped.
- ◆ **step 1 (proposed 2026-12-10, after checking the tripwire against 0.8B):** the launcher stops a run whose share
  of 4-bit values changed at step 1 is below 0.0172%, a tenth of Wave 2d's GPTQ-start ticker at step 1 (0.172% on
  all 3 seeds). Why it is needed:
  - The step-5 tripwire catches a start where nothing ever moves (Wave 2b's GPTQ start: 0 at every step).
  - It would miss Wave 2c's failure, the carry capped one step short of a boundary: 0.0004% at step 1, then 0.032%
    and 0.043%, already above the step-5 threshold by step 2.
  - A step-1 line catches both.
- Expected healthy values, so neither line triggers by mistake. At 0.8B the GPTQ start changed 0.86 × what the
  round-to-nearest start did at step 5 (0.127% vs 0.148%), and 0.76 × at step 1 (0.172% vs 0.226%). At 4B that
  predicts about 0.12% at step 5 and about 0.22% at step 1, roughly 9 and 13 times the thresholds.

### Pass lines (seed-level, paired by seed; "above T" passes if mean difference − 2·SE > T; MATH-500 points)

The lines against the references are copied unchanged from Wave 3:
- **W3g-A:** ticker (GPTQ start) − 16-bit RL then GPTQ above −2. Stretch **W3g-A+:** above 0.
- **W3g-C:** ticker (GPTQ start) − 16-bit RL unrounded above −4.
- **W3g-S (the start's effect, new):** ticker (GPTQ start) − ticker (round-to-nearest start, Wave 3) above 0.
- **Prediction, no line:** the GPTQ start scores above the round-to-nearest start's 68.8% at step 0. At 0.8B it was
  51.7% vs 46.3%.
- With 3 seeds and a standard error near 0.7, W3g-A needs a mean difference of about −0.6 or better to pass.

What follows (◆ the owner may change this rule before the run, not after):
- If the ticker's mean is **at least 83.7** (within 1 point of 16-bit RL then GPTQ), the start was the problem. The
  next proposal is the fp32 copy from the same GPTQ start, 3 seeds, so that "the ticker matches the fp32 copy" can be
  tested at 4B. It is a separate plan with its own yes.
- If it is lower, 4B is reported as it is (Wave 3 and Wave 3g), and the fp32 copy is not rerun.

Analysis: `report/w3g_analysis.py`, written and run on Wave 3's files **before** the runs end (Wave 3's analysis
script was written after).

Owner's answers, 2026-12-10: start (1), new code (2) and money with the follow-up rule (6) approved; building the
start on each machine (3) approved with the hash check above; no separate smoke test (4) agreed. Open: the launcher
copies (5) and the step-1 line.

### Compute and money (◆)

- Wave 3's three ticker runs cost $5.44, $2.82 and $4.58 ($12.84). This wave adds about 0.3 h per run for building
  the start.
- Projected **about $15**; proposed cap **$20** for the wave (the fleet stops every job at the cap).
- 3 machines at once; results about 4.5 hours after launch.
- About 1.5–2 hours of building and CPU checks come before that, at no cost.
- Spent on Vast so far: $45.59 (Wave 3 with W3s2), plus the earlier W3s ($1.90).

## Checklist

- [x] Wave 1 (2026-12-03): W1-G, W1a-P, W1b, W1c, W1d-P PASS; W1d-T PASS at 6 bits, FAIL at 4 bits; the
  flip-rate prediction FAILED. Results in `runs/s2/W1a`–`W1d` (`RESULT.md` each), numbers in `runs/s2/w1_summary.json`.
- [x] W1e (approved 2026-12-03): W1e-A, W1e-B, W1e-F PASS. Tuned ECO-Muon stays +0.032 (round to nearest, 1e-2) and
  +0.035 (random rounding, 1e-4) above P1's ticker; of P1's +0.037, tuning explains 6% and rounding 8%. Random-rounding
  ECO-Muon ends level with the frozen control. Measured memory does not show the counted saving (the code simulates
  4-bit storage in 32-bit tensors). `runs/s2/W1e/RESULT.md`.
- [x] M1 (side test, the owner's request on 2026-12-03): M1-a, M1-b, M1-c FAIL; the mask helps the float copy
  (−0.0014 ± 0.0003) but not the ticker, so the gap grows (+0.0055 → +0.0082). `runs/s2/M1/RESULT.md`.
- [x] Wave 2 (2026-12-04): **stopped at the gate, W2-G FAIL.** (a2) 16-bit RL ended 70.03 ± 0.96% (68.39, 69.98,
  71.72) against P5's (a) 72.30%, −2.27 points (the line allowed 2). No other wave 2 arm ran; W2-A, W2-A+, W2-B, W2-C
  untested. `runs/s2/W2/RESULT.md`.
- [x] Wave 2b (2026-12-04, stopped early by the owner after seed 1 of the 4-bit arms): 16-bit RL reproduces P5
  (73.06 ± 0.32, +0.76 ± 0.68). From the GPTQ start both 4-bit arms froze (ticker 51.71 → 55.57, master copy → 54.66;
  ~1,000× fewer 4-bit values changed per step than P5). W2b-A, W2b-A+, W2b-C **FAIL as run** (one seed, −15.0 and −17.1
  points); W2b-B not decided. `runs/s2/W2b/RESULT.md`, `POSTMORTEM.md`.
- [x] Wave 2c (2026-12-05): **stopped at the gate, W2c-G FAIL.** The trimmed GPTQ start moved no 4-bit value, but
  too few values changed in the 3-step test: the ticker's cap (126/254 of a gap) left every value just out of reach of
  a boundary at step 1 (0.00035%, then 0.032%, 0.043%); the fp32 copy (0.028–0.030%) was at P5 (d)'s settled rate,
  below a band taken from P5's start transient. No full run; W2c-A to D not decided. `runs/s2/W2c/RESULT.md`.
- [x] Wave 2d (2026-12-07): W2d-G, W2d-A, W2d-B, W2d-C, W2d-D PASS; W2d-A+ FAIL. (c2d) ticker 71.92 ± 1.02,
  (d2d) fp32 master copy 70.23 ± 1.75, (e2d) standard QAT 64.06 ± 1.56; ticker − (a2b-GPTQ) +1.31 ± 1.23, − 16-bit RL
  −0.76 ± 1.08, − (e2d) +7.86 ± 1.86. 104.1 units. `runs/s2/W2d/RESULT.md`.
- [x] W3a (pre-registered 2026-12-04): QAT master-copy ladder on GPT-2. W3a-B, W3a-F, W3a-S PASS. Arm minus ticker:
  bf16 nearest +0.0100 ± 0.0003, bf16 random +0.0031 ± 0.0005, FP8 random +0.0427 ± 0.0001 (3 seeds). Measured (2
  seeds): ticker − fp32 master +0.0010 ± 0.0002, all of it the 8-bit carry; 8-bit momentum costs +0.0001 ± 0.0006.
  Seed 3 of both fp32 arms not run (time limit). `runs/s2/W3a/RESULT.md`.
- [x] W3k (2026-12-08): W3k-L, W3k-M, W3k-R PASS; W3k-S FAIL (4-bit weights 1.00 × the 16-bit speed, line 1.3).
  Marlin W4A16 matches the trainer as closely as 16-bit (1.06 ×), refresh 0.21 s and exact; W4A4 1.19 × faster but
  9 × further from the trainer. Generation 36 s per step at 4B on MATH. `runs/s3/W3k/RESULT.md`.
- [x] W3t (2026-12-08): W3t-R, W3t-G, W3t-C, W3t-T PASS. Ticker RL at 4B on one G4 with the trainer's own 4-bit
  weights in vLLM: 81.2 s per step (generation 37.8, training 38.1, optimizer 5.0, refresh 0.21), generator vs
  trainer 0.0023 at most. 9 Wave 3 runs at these settings: about 42 GPU hours, about 464 units. `runs/s3/W3t/RESULT.md`.
- [x] W3u (2026-12-08): **stopped by the owner before the GPU run** (Colab had no G4 free for 2 hours). W3u-E PASS on
  CPU (the once-per-step weight cache gives s3b's numbers bit for bit for ticker, copy4 and float). W3u-R, W3u-G,
  W3u-T, W3u-S not run. `runs/s3/W3u/cpu_check.json`, `cpu_drift.txt`.
- [x] W3s smoke test (2026-12-08): **no go**, W3s-C and W3s-M FAIL (copy4 out of memory in step 2; peaks above 95%).
  `runs/s3/W3s_dl/a3/W3s/decision.json`.
- [x] W3s2 shorter smoke test (pre-registered 2026-12-09): all seven lines pass, $0.66 (2026-12-09)
- [x] Wave 3 (2026-12-09 to 12-10, 9 runs on Vast, $45.59 with W3s2): **W3-A, W3-B, W3-C FAIL.** Ticker 81.67 ± 0.74,
  copy4 83.87 ± 0.73, float + GPTQ 84.67 ± 0.48 (MATH-500, final 4-bit models); the ticker is 2–3 points behind.
  `runs/s3/W3/RESULT.md`.
- [x] Wave 3g (written 2026-12-10, run 2026-12-10): the ticker at 4B from a GPTQ start, 3 seeds. **W3g-C PASS;
  W3g-A FAIL (low end −3.17, needed above −2); W3g-S FAIL (low end −1.52, needed above 0); prediction held (start
  70.3 > 68.8).** Ticker mean 83.20 ± 0.95 (Wave 3: 81.67); decision rule: under 83.7, so 4B is reported as it is
  and the fp32 copy is not rerun. $16.86. `runs/s3/W3g/RESULT.md`, `runs/s3/W3g/w3g_summary.json`.
  - [x] Built 2026-12-10, nothing rented: start builder `s3f_gptq_start.py`; launcher copies
    (`runs/s3/jobs/w3/w3g_run.sh`, `w3g_check.py`, `jobW3g_ticker_s{1,2,3}.sh`, `tools/w3g_fleet.py`); analysis
    `report/w3g_analysis.py`. CPU check `runs/s3/W3g/check/cpu_check.json`: 13 of 13 pass (two builds give equal
    hashes; the trainer from the start moves 0 values, 0 carry violations, one g per fused group, finite losses; a
    start with one value moved off the grid gets a different hash, the trainer counts exactly 1 moved value and the
    in-run check stops it). Run-script test 8 of 8, fleet dry run 19 of 19 (hash mismatch stops all; a step-1 stop
    is not relaunched; changed code or a failed check is refused), analysis test 4 of 4. Under the $20 cap the fleet
    launches only 2 on-demand machines at once (each job counts its worst case, about $10).
  - [x] Owner's yes to rent, 2026-12-10, after the check results, the list of differences and the spend estimate:
    "On-demand, cap $31". Expected spend $15.3 (likely $14.0-16.4: Wave 3's on-demand ticker runs billed $5.26 and
    $4.48, plus about $0.20 each for building the start); the $31 cap is the room the launcher needs to start all
    three at once (each job counts its worst case, about $10). Pass lines unchanged. Vast credit at the go: $27.72.
    Launched 16:27 UTC with the credit check overridden at the owner's word ("No, I overide just launch it bro. We
    have the money to do this. Just go"; `--credit-override`). Prices were $1.48-1.52/h, so seed 3's worst case
    did not fit under $31; at the owner's word ("Yes run them all in parralel") the cap became **$34** at 16:43 UTC
    (launcher restarted; seeds 1-2 kept running). Expected spend then about $16.7.
    Seed 2 ended with exit 7 at 20:06 UTC: `s3e_rl.py` crashed three times while writing its summary file, after
    step 200 and the step-200 exam (83.6%). Step 160 had no update (every question's answers all right or all wrong,
    loss 0), so it had no refresh time, and the timing mean added None. Its log has all 200 steps and the full exam.
    `report/w3g_analysis.py` was changed then (before seed 1 ended, before any line was computed) to follow the plan's
    words: only a run that stops *before step 200* is scored as not learning; a run whose log has all 200 steps and a
    full step-200 exam counts as done. Pass lines unchanged.
- [ ] Paper restructure (owner writes; Claude does template, figures, tables, number checks)

## Change log

- 2026-12-02: plan started; wave 1 approved by the owner.
- 2026-12-02, after the W1a 4- and 6-bit runs: the `odd` variant freezes slowly moving weights. Its end level stops
  short of the rounding line and the clamp throws away the excess every step, so a weight pushed slowly never ticks
  (logged code changes ~1e-7 per step at 4 bits, lr 1e-4, against 7e-5 for the float copy; a steady-push test on
  `ticker_update_v2` moves 4-bit `odd` weights half the intended distance with no ticks, `cur` and `hys` the full
  distance). The plan's "loses at most half a level, only on those weights" is wrong: it loses it every step. A design
  flaw, not a code bug; the `odd` numbers stand as a result. Also a text slip in W1a: δ = 1/(2L−2) is 1/60 at 6 bits
  and 1/252 at 8 bits (not 1/30 and 1/254); the code uses the formula.
- 2026-12-02, W1b tuning: `eco_adamw_q4` at lr 3e-5 trained to the end (val 3.33038 at step 305, in its log) but
  failed the final on-grid assert, so no JSON was written. Cause: random rounding can, rarely, round a block's
  largest code (6) down to 4 when float error puts it just under 6; the stored weights are still codes times a scale,
  but no longer with scale = absmax / 6, which the check assumes. P1's script has the same code. Tuning uses the
  logged final loss. The 100M-token ECO runs use a copy of the script that counts such blocks instead of crashing.
- 2026-12-02, ~23:00 UTC, after W1a and the W1b tuning, before any run below. An A100 is free, so the 100M-token runs
  go there and are compared with P1's A100 numbers directly (second note of the amendment).
  - W1a outcome under the selection rule: 8-bit `cur` qualifies at both rates, so W1c's arm is `q4_t8_m8_f8`. No seed
    checks (b = 8).
  - W1b tuning (T4, final loss): random-rounding ECO 3.33038 / **3.3289** / 3.34684 at 3e-5 / 1e-4 / 3e-4, best 1e-4 =
    P1's rate, so it does not run again. Round-to-nearest ECO 3.3562 / 3.3391 / **3.3304**: the best is at the edge of
    the grid, so the grid is extended by 1e-3. Both 3e-4 and 1e-3 run on the A100 (10M tokens, seed 1); the lower final
    loss there is the rate for the three 100M-token seeds. (Random-rounding ECO never reaches the crashing check in
    `eco_adamw_q4_rtn`: round-to-nearest of a value just under 6 gives 6.)
  - One measured check, not a pass line: P1's `q4_t8_m8` seed 1 with `p1_paper_gpt2.py` on today's A100 (torch 2.14)
    against P1's 3.28841, to show the A100 comparison is like with like.
  - Round-to-nearest ECO on the A100 (10M tokens): 3e-4 → 3.3310, 1e-3 → 3.3417, so the long runs use 3e-4.
  - The A100 bills 9.59 units/hour (not 5.4). Projection: the W1b + W1c long runs end near 26 units for the wave, under
    the cap; W1d's sweep and long runs would add about 20 and need the owner's yes. Their lists wait off the queue.
  - 23:19 UTC: the owner raised the wave 1 cap to 50 units; W1d's lists are back on the A100's queue.
- 2026-12-03, wave 1 done (A100 job 22:59–02:53 UTC; wave total 44.0 units: 391.4 → 347.4). W1b PASS (ticker ahead of
  round-to-nearest ECO-AdamW by +0.0210 ± 0.0003; random rounding was 0.059 of P1's 0.080). W1c PASS (+0.0028 ± 0.0006
  to the float copy at 2.59 bytes). W1d: the rule picked 4-bit band ½ and 6-bit band 1 soft 50; both pass W1d-P, only
  the 6-bit passes W1d-T (+0.0083 ± 0.0009 at 2.34 bytes; 4-bit +0.0207 ± 0.0007 at 2.09). The flip-rate prediction
  failed at lr 1e-4. A100 check: P1's script reproduces P1 seed 1 within 0.0001.
- 2026-12-03, M1 added at the owner's request (pass lines above, before any run). Colab had no A100 ("Service
  Unavailable" three times); the owner asked about an L4, then no L4 either; M1 runs on one T4 (already approved for this
  project) with its own unmasked controls.
- 2026-12-03, M1 done (T4 job 14:27–17:02 UTC, 3.2 units: 347.4 → 344.2). All three lines FAIL; the masked
  ticker is +0.0012 ± 0.0007 worse than the plain one, while the masked float copy gains 0.0014.
- 2026-12-03, Wave 2 pre-registered: `docs/wave2-draft.md` copied unchanged into the Wave 2 section (pass lines W2-G,
  W2-A, W2-A+, W2-B, W2-C and the prediction) before any wave 2 run or script. Cap 100 units (owner, 2026-12-03).
- 2026-12-03 ~19:30 UTC, Wave 2, before any GPU run. Scripts `s2_rl.py` (copy of `p5_rl.py`: `--scales fp8` final
  format for ticker and copy4, `--start gptq --start-file`) and `s2_gptq_qwen.py` (copy of `gptq_qwen.py`: FP8 block
  scales in GPTQ, then each rounded matrix projected onto the format's own rounding rule so that it is a fixed point of
  what the ticker and copy4 do every step; the share of values this moves is logged). Check: on the CPU (a 4-layer
  random Qwen3.5 with the real tokenizer, 3 steps, ticker, copy4 and 16-bit), `s2_rl.py --scales fp32` repeats
  `p5_rl.py` bit for bit, logged numbers and every saved tensor (`runs/s2/W2/check_p5.py`); a short GPU check on the
  real model runs first in the A100 job. Two clarifications of the text above, not changes: W2-G is read as
  |mean − 72.302%| ≤ 2 points (P5's (a) seeds 72.934, 71.114, 72.858); the gate runs by script on the runtime and the
  roundings of (a2) run only if it passes. The owner OK'd two A100s at once and raised the cap to **110 units**
  ("Yes, cap 110", 2026-12-03).
- 2026-12-03 ~19:10 UTC, W1e during the job, before any random-rounding run below. Tuning (A100, 10M tokens, seed 1):
  round-to-nearest ECO-Muon 3e-4 3.35548, 1e-3 3.35346, 3e-3 3.34969, edge step 1e-2 3.34332 → **1e-2** (still falling
  at the edge; the rule allows one step, so it stops there). Random-rounding ECO-Muon at 3e-4 and 3e-3 trained to the
  end but failed the final on-grid check (the false alarm logged for W1b: a block's top code 6 rounded to 4), so no
  JSON was written and the pick script saw only 1e-3 and chose it. From the logged final losses: 3e-4 **3.35682**,
  1e-3 3.36115, 3e-3 3.37734, so the best is 3e-4, at the edge, and the rule adds 1e-4. The two 100M-token
  random-rounding runs started at 1e-3 (seed 2 at step ~900, seed 3 queued) were stopped and are not results.
  - New script `s2e_gpt2.py` (a copy of `s2d_gpt2.py`): for random-rounding arms the final check accepts a block on
    the grid with absmax / 6 or absmax / 4, counts the second kind, and still stops on any other block. Same losses
    as `s2d_gpt2.py` on the CPU.
  - Second job on the same A100 (`W1e2`): `eco_muon_q4` at 1e-4 (10M, seed 1); its rate is the best of 1e-4 and the
    three logged losses above; then `eco_muon_q4` at that rate, 100M tokens, seeds 1–3 (all three run, since the rate
    is not 1e-3). The round-to-nearest runs and the frozen control continue in the first job.
- 2026-12-03 ~21:00 UTC, W1e done (after the runs): `eco_muon_q4` tuning picked 1e-4 (3.35673 against 3e-4's
  3.35682), again at the grid edge; no further extension, as the rule allows one. Results in `runs/s2/W1e/RESULT.md`;
  the A100 was stopped by the watcher at 20:56 UTC.
- 2026-12-04 ~00:30 UTC, Wave 2 stopped at the gate (after the runs). A100 job `W2A` 21:16–00:27 UTC: the real-model
  GPU check of `s2_rl.py --scales fp32` against `p5_rl.py` was not bit for bit (equal at step 1's loss, then drifting;
  the CPU check was); whether `p5_rl.py` repeats itself on the GPU was not checked (a `| tee` hid the exit code).
  (a2) seeds 1–3: 68.39, 69.98, 71.72%, mean 70.03 against 72.302 → **W2-G FAIL** (−2.27). The job stopped by script;
  runtime B (GPTQ start, (c2), (d2)) never started, and (a2)'s weights were not rounded. Only environment difference
  found: flash-linear-attention 0.6.1 (P5: 0.6.0, unpinned in both setups). Units: about 30 of the 110 cap
  (321.91 → 291.95). `runs/s2/W2/RESULT.md`.
- 2026-12-04, Wave 2b pre-registered (section above) before any wave 2b run or job script: Wave 2 rerun with the
  packages pinned to P5's (the owner's choice), gate W2b-G on setup only, pass lines on seed-level errors, (c2b)'s
  16-bit reference pools P5's (a) with (a2b). Cap 100 units (owner, via the parent session).
- 2026-12-04, Wave 2b launch: the owner said yes to two A100s overnight and raised the cap to **110 units** ("Yes, cap
  110", in this session). Job scripts `runs/s2/jobs/w2b_common.sh` (pins: torch 2.13.0, vllm 0.32.0, transformers
  5.19.0, flash-linear-attention 0.6.0, fla-core 0.6.0; pip freeze saved), `w2b_versions.py` (the gate's version
  check), `jobW2bA.sh`, `jobW2bB.sh`, launcher `w2b_launch.sh`; analysis `report/w2b_analysis.py`. Budget guard from
  the cap: runtime A 4.4 h, runtime B 6.77 h (110 / 9.59 − 4.4 − 0.3). Run JSONs still say `study: "W2"` (the
  unchanged `s2_rl.py`); their folder `runs/s2/W2b/` marks them as Wave 2b.
- 2026-12-04, W3a before any GPU run: `s2f_gpt2.py` checked on the CPU (`runs/s2/W3a/check/CHECK.md`): old arms
  identical to `s2e_gpt2.py`; the new arms run and keep their formats. The FP8 master's scale is a power of two (one
  byte, E8M0), as written above. Job `runs/s2/jobs/jobW3a.sh`: a 20-step compiled check of each new arm, then the 11
  runs four at a time.
- 2026-12-04, W3a amendment (before any run): the reviewer's three items written into the W3a section; arm
  `q4_float_copy_m8_f8` added to `s2f_gpt2.py` (not yet run on a GPU); `qat_test.py` passes; the job now has 14 runs.
- 2026-12-04 21:13 UTC, W3a first A100 start stopped at its GPU check (about 6 minutes, about 1 unit): compiled, the
  bf16 master left bf16 (`torch.compile` dropped the `.to(bfloat16).float()` round trip inside the fused update).
  Fix in `s2f_gpt2.py`: nearest-even rounding to bf16 on the bits (`round_bf16_rtn`), equal to PyTorch's cast on
  6.5 M test values and 373 M values from GPT-2's weights; CPU run identical to the old cast. The GPU check now runs
  all four new arms before stopping. No result was produced; arms, pass lines and cap unchanged.
- 2026-12-04 ~20:30 UTC, Wave 2b runtime B stopped early (owner: "stop what is useless"). From the GPTQ start, both
  4-bit arms froze: (c2b) seed 1 went 51.71 → 55.57% with 0.00006% of 4-bit values changing per step (P5's ticker:
  0.11%), and (d2b) seed 1 changed almost none either. Cause: the GPTQ start puts every weight on the grid with an
  empty carry (ticker) or a master copy at the grid values (copy4), and an RL step moves a weight about a thousandth of
  a gap, so almost none cross a rounding boundary in 200 steps. Runtime B ran (d2b) seed 1 to the end, then a helper
  on the runtime ended the job script (it also killed `colab-job`'s wrapper, so the watcher exited 4 and the runtime was downloaded and stopped by hand, gone at 20:56 UTC); (c2b) and (d2b) seeds 2–3 were not
  run. Pass lines unchanged; verdicts in `runs/s2/W2b/RESULT.md`, causes and the proposed fix (carry = GPTQ's own
  rounding leftover) in `runs/s2/W2b/POSTMORTEM.md`.
- 2026-12-04 ~21:15 UTC, Wave 2c pre-registered (section above) before any run or script: the owner approved the draft with all three arms ("Yes, all three arms"), cap 110 units. Scripts `s2g_gptq_qwen.py`, `s2g_rl.py` to be written as copies; the gate W2c-G includes a 3-step smoke test of the share of values changed.
- 2026-12-05 ~00:10 UTC, Wave 2c amendment before any run: GPTQ leftover trimmed (owner: "Yes, with trim"; reviewed
  and recommended by the Stage 2 session). Reason, found in the CPU tests: 3.5% of GPTQ's corrected values lie beyond
  ±6 of their block (GPTQ fixes a block's scale before it corrects that block's later columns), and the final
  format recomputes each block's scale from its largest value. Untrimmed, step 1 would re-round 3.9% of 4-bit values
  (real model, first 4 layers, CPU), so (c2c) and (d2c) would not start from the GPTQ values and the gate's step-1
  band would stop the job. Fix: `s2g_rl.py --leftover trim` (job `jobW2c.sh`, `LO="--leftover trim"`), the same for
  both GPTQ arms: no leftover on each block's largest value (as P5's round-to-nearest start, where that value sits on
  6 by construction), and each leftover capped just under half a gap ((L−1)/2L = 126/254 for the ticker, one carry
  step below the tie; 0.4999 for the fp32 copy). Share trimmed on the real model's first 4 layers (CPU): 11.7%
  (ticker), 11.1% (fp32 copy); the trimmed start re-rounds 0 values. The full-model share is measured by the GPTQ
  step on the runtime (`gptq_start.json`, `gptq_info.leftover.share_trimmed_*`, `trim_requant_*`). Arms, pass lines,
  gate bands and cap unchanged.
- 2026-12-05 ~01:40 UTC, W3a done. Second start 22:28–01:37 UTC on one A100 after the bf16 fix; all four GPU checks
  passed. The runs took 3,300 s each, not 1,650: this plan's compute note was wrong (W1c ran two runs at a time, not
  four; four at a time gives the same runs per hour, at half the speed each). The real need was about 33 units, over
  the cap. At the 3-hour limit 12 of 14 runs were done, including every run the three pass lines use; the runtime was
  stopped then, so seed 3 of `q4_float_copy_m8_f8` and `q4_float_copy_f8` (measured only) was not run. Spend about 31
  units (cap 30). W3a-B, W3a-F, W3a-S PASS; numbers in `runs/s2/W3a/RESULT.md`. Pass lines unchanged.
- 2026-12-05 03:03 UTC, Wave 2c gate W2c-G FAIL at the 3-step smoke test (A100, about 35 minutes, about 5.6 units;
  the job stopped itself and the runtime was stopped). Start part passed (versions, GPTQ exam 682). The trimmed start
  moved no 4-bit value at step 0, but too few values changed afterwards: (c2c) 0.00035%, 0.032%, 0.043% at steps 1–3
  (band from P5 (c): 0.075/0.056/0.055% and up); (d2c) 0.028% at step 1 (band 0.053% and up), steps 2–3 in band
  (0.030%, at P5 (d)'s settled rate). No full run; lines W2c-A to D not decided. Details: `runs/s2/W2c/RESULT.md`.
- 2026-12-05, Wave 2d pre-registered (section above) before any run: the owner chose to rerun the GPTQ-start arms
  ("GPTQ start I pick a. I think the RL story is extremely important as far as I can tell and it is probably worth
  it."), cap 110 units, not to be launched until the owner says Colab is free. Changes from Wave 2c: the ticker's
  trimmed leftover may use the full carry range (±127, as P5's start; 126/254 left nothing within one RL step of a
  boundary); a 10-step smoke gate (tripwire at step 5 below a tenth of P5; mean of steps 6–10 within 3× of P5's own
  arm, bands from P5 seed 1's files); the tripwire also on every full (c2d) and (d2d) run. Pass lines copied
  unchanged. Scripts `s2h_rl.py` (copy of `s2g_rl.py`), job `jobW2d.sh`, gate `w2d_gate.py`, analysis
  `report/w2d_analysis.py`; CPU checks in `runs/s2/W2d/check/CPU_CHECK.md`.
- 2026-12-06, Wave 2d cap raised from 110 to **115 units** by the owner ("Yes, cap 115"), before any run, so all 9 runs
  fit, (e2d) seed 3 included. Budget guard `runs/s2/jobs/w2d_budget.sh` raised from 11.2 h to 11.7 h from the job's
  start (115 / 9.59 = 12.0 h, less about 0.3 h); same skip order. Pass lines and gate bands unchanged. Still waits for
  the owner to say Colab is free.
- 2026-12-08, Wave 3 and its smoke test W3s pre-registered (sections above) before any run. Rented on Vast.ai (the
  owner's go-ahead for Vast, with a yes per rental); nothing rented yet. New: `s3d_rl.py` (state saved and resumed,
  non-finite guard), `s3_gptq_math.py` (float → GPTQ → 4-bit kernel exam), `runs/s3/jobs/w3/` (job scripts, pinned
  environment, smoke test and its decision script), `tools/w3_fleet.py` (the launcher). Arms, start and GPU variant
  wait for the owner's confirmation.
- 2026-12-09, W3s failed W3s-C and W3s-M (recorded above; lines unchanged). W3s2 pre-registered before it runs: new
  `s3e_rl.py` (copy4 `--offload`, question-order fix on resume), `jobW3s2.sh`, `w3s2_decide.py`, `cpu_runs_e.sh`,
  `cpu_compare_e.py`; `w3_run.sh` and `tools/w3_fleet.py` now run `s3e_rl.py`; the Vast tool can rent interruptible
  machines (bid), used only if the owner says so.
- 2026-12-09, before W3s2 rents: the slow CPU check stopped at the owner's word; replaced by the optimizer-only test
  (`offload_unit.py`, line W3s2-U on the GPU) and the question-order fingerprint check on restart (W3s2-A, C, F); main
  memory sampled per part (for per-arm machine filters, not a line).
- 2026-12-09, W3s2 passed (recorded above). Then, before any of the 9 runs, at the owner's word: interruptible machines
  with wait-and-resume after an outbid stop (Hardware, Wave 3), 12-minute start limit, the filters above;
  `tools/vast_mcp.py` (finisher), `tools/w3_fleet.py`, `runs/s3/W3/check/outbid_dryrun.py`.

- 2026-12-09 18:15 UTC, during Wave 3, at the owner's word ("Run on demand with just 1 or 2 seeds for each. Lets make
  sure everything works and then i add more money when we get the results"): 8 of 9 runs had started on interruptible
  machines at 17:14-17:38; 4 were stopped by Vast 10-20 minutes into training (ticker s1 and s3, float s1 and s2), all
  before their first save, with bids still above the listed minimum (most likely taken by on-demand renters). Changed:
  Wave 3 now runs seeds 1 and 2 only (6 runs); seed 3 (ticker, copy4, float) waits for the owner. copy4 s3 (training,
  about step 20) and the paused ticker s3 were stopped and destroyed; float s3 never started. The three interrupted
  seed 1-2 runs (ticker s1, float s1, float s2) were destroyed and start from scratch on on-demand machines; the three
  interruptible runs that kept running (copy4 s1, ticker s2, copy4 s2) carry on. The pass lines are unchanged; with two
  seeds they are reported as two-seed numbers (the standard error from two seeds is rough), and the wave is complete
  only with seed 3.
- 2026-12-09 22:45 UTC, during Wave 3: copy4 s1 had used all 4 same-machine restarts (outbid stops at 18:58, 19:09,
  19:18 and 22:33, each back within 4-41 minutes) with about 50 steps left; its restart counter was set back to 2 so
  two more restarts on the same machine are allowed before a from-scratch rerun (each restart redoes at most 25 steps;
  a rerun would redo all 200). The 4-restart limit stays for every other run.
- 2026-12-09 23:25 UTC, during Wave 3, at the owner's word ("should we launch seed 3 then? Like really get the ball
  rolling?"), after five of the six seed 1-2 runs had finished: seed 3 (ticker, copy4, float) started on on-demand
  machines, so Wave 3 is again the planned 3 x 3. Launcher fix before it: the credit check compared the credit with the
  whole fleet cap, which counts money already spent (and already gone from the credit); it now compares the credit
  with the cap minus that spend (`tools/w3_fleet.py`, `fleet_dryrun_e.py` passes).
- 2026-12-10 03:00 UTC: Wave 3 finished (all 9 runs at step 200, no machine left). `report/w3_analysis.py` written
  then, from the run JSONs, applying the pass lines and rule above unchanged. All three lines fail; W3-C, which had
  passed on two seeds, fails on three.
