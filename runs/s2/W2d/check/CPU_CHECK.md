# Wave 2d: checks on this machine's CPU before any GPU run (2026-12-05)

Plan: `STAGE2_PLAN.md`, section "Wave 2d". These checks used two models:
- a tiny random 4-layer Qwen3.5 (4 layers, 707,584 matrix weights), with 2 questions × 2 answers, 16 new tokens and a
  coin-flip reward;
- the real Qwen3.5-0.8B, only its first 4 layers (82.9 M values) rounded by GPTQ with 8 calibration texts, held in
  bf16 because this machine's memory cannot hold it in fp32.

None of these numbers are results; they check that the code does what the plan says.

## 1. The start moves no 4-bit value

| run | 4-bit values moved at step 0 | carry ties (±127) | values a re-rounding would move |
|---|---|---|---|
| (c2d) ticker, tiny model | 0 of 707,584 | 0.48% | 0.26% |
| (d2d) fp32 copy, tiny model | 0 of 707,584 | — | 0 |
| P5's round-to-nearest ticker start, tiny model, same script | — | — | 0.255% |
| (c2d)'s start, real model, first 4 layers (`real4_ties.json`) | — | 0.343% | 0.152% |
| P5's round-to-nearest start, same 4 layers | — | 0.425% | 0.174% |

The ties are values whose carry is exactly ±127, i.e. exactly halfway between two grid values. A re-rounding would
move the ties on the side toward zero, the side a tie rounds to. The trimmed GPTQ start has fewer ties than P5's own
start, so no fix is proposed. The real-model rows come from `w2d_ties.py`, which builds both starts with the training
script's own functions (`carry_code_v`, `carry_code`, `quant_f8`).

## 2. Values change from step 1 (tiny model, 10 steps, seed 1)

Share of 4-bit values changed per step, in %. Step 7 had no update in all three runs: every answer got the same
coin-flip reward. That step logs "changed" as empty, and the gate skips it.

| run | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| (c2d) ticker, trimmed GPTQ start | 0.234 | 0.198 | 0.174 | 0.155 | 0.163 | 0.154 | 0.145 | 0.131 | 0.146 |
| ticker, P5's round-to-nearest start | 0.403 | 0.240 | 0.207 | 0.173 | 0.179 | 0.182 | 0.165 | 0.163 | 0.166 |
| (d2d) fp32 copy, trimmed GPTQ start | 0.087 | 0.071 | 0.065 | 0.059 | 0.053 | 0.061 | 0.055 | 0.052 | 0.051 |

For comparison, Wave 2c's ticker (cap 126/254) changed 0.00035% at step 1 on the GPU. The tiny model's shares are not
the real model's; the gate measures those on the GPU.

## 3. The gate script

`runs/s2/jobs/w2d_gate.py` was run on copies of these files, renamed as the GPU job names them:
- start part on Wave 2c's `gptq_start.json`: PASS (682 / 1,319);
- smoke part on the tiny (c2d) and (d2d) runs: PASS. It checks 0 moved, 10 steps, step 5 at or above the tripwire,
  and the mean of steps 6–10 inside the band (the bands are wide enough for the tiny model's rates too);
- smoke part on Wave 2c's 3-step runs: FAIL (fewer than 10 steps; no steps 5–10), as it should.

## 4. The tripwire (`tripwire_test.json`)

A run of (c2d) on the tiny model with `--tripwire5 1.0` (no run can reach that) and a 2-question exam:
- stopped after step 5 with exit code 4;
- `tripped: true`;
- exams only at step 0 (the final exam is skipped).

`report/w2d_analysis.py` keeps a tripped run in its arm, scored at its step-0 exam, and lists it under `tripped`
(checked on stand-in files, section 5).

## 5. The analysis

On stand-in files (Wave 2b's runs renamed), `report/w2d_analysis.py` gives the same numbers as
`report/w2c_analysis.py` on the same files (W2d-A −15.04, W2d-C −17.11).

## Not checked here

- Anything on the GPU: vLLM generation, speed, memory, and the whole model's numbers.
- The real model's per-step change shares.
