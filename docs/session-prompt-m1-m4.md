Paste everything below the line into a new Claude Code session started in `~/masterless`.

---

Read `CLAUDE.md`, `PLAN.md` and `runs/m0/RESULT.md`. Milestone 0 has passed. Your job: run milestones 1 to 4 of
`PLAN.md` at the CPU preset, in order, then report. The pass lines in `PLAN.md` are fixed: never change them after
seeing a number.

General rules:
- Every milestone is a new self-contained file (`m1_muon.py`, `m2_fake4.py`, ...), copied from the one before with one
  change. Same data, the same 256 fixed validation windows, the same schedule, 3 seeds (1, 2, 3) per arm.
- On this machine, run at most 3 jobs at once with `OMP_NUM_THREADS=2`. Smoke-test each file for 20 steps first.
- Results go to `runs/m<k>/*.json`, plus a `runs/m<k>/RESULT.md` for each milestone. That note holds a table of mean ±
  standard error over seeds, PASS/FAIL against the pass line, training-state bytes per weight for each arm, and what was
  not tested. Tick the milestone in `PLAN.md`. You may make one commit per finished milestone.
- A failed milestone is a finding: record it and move on. Do not tune to rescue it. If the same script fails twice in
  a row, stop and report the root cause.
- No paid GPUs. Kaggle runs are optional: only if `~/.kaggle/kaggle.json` exists, and never print it.

Milestone 1: Muon on the hidden matrices.
- Muon (write it inline, no pip dependency): Nesterov momentum 0.95, then 5 Newton-Schulz steps with coefficients
  (3.4445, -4.7750, 2.0315) on the bf16/fp32 momentum, scaled by `max(1, rows/cols) ** 0.5`.
- Muon covers the 2-D matrices inside the blocks: `qkv`, `proj`, `fc`, `fc_out`. AdamW, as in milestone 0, covers the
  embeddings, the tied head and the norms.
- Muon learning rate: a 3-point sweep {0.01, 0.02, 0.04} on seed 1, then 3 seeds at the best value. Record the sweep in
  RESULT.md as tuning, not evidence. AdamW's settings stay as milestone 0, which were already tuned by nanoGPT.
- Compare against `runs/m0`. If Muon fails its pass line, still use it for milestones 2 to 4: the question is about
  Muon. Say so in RESULT.md.

Milestone 2: fake 4-bit weights with a float copy (arm C1).
- The four Muon matrices are quantized in the forward pass. Use a straight-through gradient. Embeddings and head stay
  full precision.
- Grid: the NVFP4 value set (E2M1: 0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6) with one scale per block of 16 weights along the
  input dimension, `scale = absmax / 6`. Keep the scale in fp32 and say in RESULT.md that this simplifies real NVFP4,
  whose scales are FP8.
- Round to nearest. The optimizer updates the float copy as in milestone 1.

Milestone 3: no float copy, stochastic rounding (arm C3a).
- The stored weight is the grid value itself, as 4-bit codes plus block scales.
- Each step computes `w_new = w - lr * muon_update`, recomputes the block scale from `w_new`, and rounds to the grid at
  random (unbiased). Muon's momentum is the only state.
- Report bytes per weight against milestone 2.

Milestone 4: no float copy, error feedback into momentum (the paper test).
- Read the method section of ECO (arXiv 2601.22101) and implement its rule exactly. Cite the equation you used.
- Arms, each with 3 seeds:
  - (a) ECO with Adam on the four matrices: the prior-art control.
  - (b) Muon, error injected into the momentum before the Newton-Schulz step: it passes through the orthogonalisation.
  - (c) Muon, error added straight to the next step's update after the Newton-Schulz step: it bypasses the
    orthogonalisation.
- Measure for (b) every 100 steps: how much of the injected error survives orthogonalisation, as the cosine between the
  error and `NS(M + e) - NS(M)` and the norm ratio. This answers the paper's core question, whatever the loss result.
- Pass line from `PLAN.md`: the best Muon arm is within 0.03 of milestone 2 in 3 of 3 seeds.

Final report to me, under one page, plain words:
- A table of every arm: loss mean ± SE, bytes per weight, PASS/FAIL.
- The survival measurement.
- What surprised you and what was not tested.
- What milestone 5 should look like given these results.
