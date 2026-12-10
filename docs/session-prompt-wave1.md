Paste everything below the line into a new Claude Code session started in `~/masterless`.

---

You are the Wave 1 session for Stage 2 of masterless. The owner approved Wave 1 and wants it finished today. Run it end
to end, then report. Read `CLAUDE.md`, `STAGE2_PLAN.md`, `PAPER_PLAN.md` (sections P1, P3, P4 and the checklist) and
`runs/paper/P1_RESULT.md`, `P3_RESULT.md`, `P4_RESULT.md` first. Touch only `STAGE2_PLAN.md` (its Wave 1 section,
checklist, change log), new scripts you create, and `runs/s2/`. Do NOT edit `paper/`, `PAPER_PLAN.md`, `PLAN.md`, or
any existing script. Commit nothing.

## Step 0: pre-register (before any GPU run)
Write the Wave 1 section of `STAGE2_PLAN.md`: arms, settings, pass lines, selection rule, and what each outcome means
for the paper. Never move these after seeing a number. Small tuning checks are labelled tuning, not evidence.

## Code
New script `s2_gpt2.py`, copied from `p1_paper_gpt2.py` (original untouched). Add new arms only; old arms must behave
identically. Reproduction gate first: the old ticker (`q4_t8_m8`) and the 4-bit float copy at P3's setup (10M tokens,
lr 1e-3, seed 1) reproduce `runs/paper/P3/` final losses within 0.002 on an A100 (fp16, TF32 off, deterministic).
Smoke-test every new arm on CPU; keep the carry-range and on-grid checks (G0c) working for the new variants.

## W1a: carry boundary fix and carry width (P3 setup, 10M tokens, seed 1)
The carry k'/(2L)·g can sit exactly on ±g/2, so after a tick the carry's random rounding bounces weights back and forth
(flat ~1.6% flip rate at 4 bits). Variants at carry bits {4, 6, 8}:
- `cur`: today's carry.
- `odd`: levels strictly inside the cell, carry = k'/(2L+1)·g, so |c| < g/2.
- `hys`: a weight ticks only when its target is past the boundary by a margin δ (fix δ before running, e.g. one carry
  level); the carry range widens to ±(1/2+δ)g with the same number of levels.
Learning rates 1e-3 and 1e-4, plus the 4-bit float copy at each rate (gap = cell − float copy, paired SE over 256
windows). Log flip share per step. Selection rule: the final carry is the fewest bits whose best variant is within 2
paired SE of the float copy (or ≤ +0.002) at both rates; ties go to the simpler variant. If 4 or 6 bits qualifies, run
2 more seeds of that cell and the float copy at lr 1e-3 before adopting it.

## W1b: ECO-AdamW with round-to-nearest (P4 shows random rounding of weights costs the ticker +0.071)
Tuning (10M tokens, seed 1): ECO-AdamW with nearest rounding (new arm `eco_adamw_q4_rtn`) and the existing random-
rounding version at AdamW lr {3e-5, 1e-4, 3e-4}. Then P1 length (100M tokens), seeds 1–3: ECO-AdamW-RTN at its best
rate (and the SR version at its best rate if that is not 1e-4). Pass line (finalize before running): the ticker (P1
numbers) is below ECO-AdamW-RTN in each seed by more than 2 paired SE. Write down beforehand that a fail narrows the
paper's ECO claim.

## W1c: final format at P1 length
Carry chosen in W1a + FP8 (E4M3) block scales under one fp32 scale per tensor (NVFP4 style; see
`ablate_fp8_scales.py`, `release/ticker_muon.py`). P1 settings, A100, seeds 1–3. Compare seed-matched with P1's 4-bit
float copy + Muon and P1's ticker. Pass line in P1a's form: ≤ float copy + 0.03 each seed; report the gap against the
0.0013 headline too. Bytes per weight by byte count. Report any FP8 scale overflow/underflow.

## Compute
Colab A100 through `colab-job` per `~/.claude/COMPUTE.md`; every remote call under `timeout`; redact tokens. Pack
short runs into one job; run W1b and W1c in parallel sessions if Colab allows. Wave cap 30 units; stop and ask the
owner if the projection passes it. Download everything before a runtime stops; end with `colab sessions` empty.

## Done means
- `runs/s2/W1a/`, `W1b/`, `W1c/` JSONs + `RESULT.md` each (mean ± SE, pass/fail, not tested, units spent).
- `STAGE2_PLAN.md`: Wave 1 ticked with one-line verdicts, change-log entries.
- A private visual report Artifact (charts: carry grid gap and flip rate; ECO-AdamW RTN vs SR vs ticker; final format
  vs P1), plain-words captions. Load `artifact-design` and `dataviz` first.
- Final message: chosen carry and format, each pass line's outcome, units used, the new numbers for the abstract and
  memory table.
If a script fails twice in a row for the same reason, stop and report the root cause.
