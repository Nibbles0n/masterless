# Wave 2 draft: RL from a GPTQ start (for the owner to approve)

**Copied into STAGE2_PLAN.md** (section "Wave 2", 2026-12-03, after the owner's approval). That copy is the
pre-registration; this file is no longer edited.

DRAFT, 2026-12-03. Nothing here has run. When the owner approves it, it is copied into `STAGE2_PLAN.md` as the
Wave 2 section, unchanged, before any run. It is kept in this file so it can't clash with the wave1 session's edits
to the plan.

## The question

P5's ticker ended 3.7 points behind 16-bit RL (P5a failed). Most of that gap was there before training started:
rounding the model to 4 bits to nearest costs 6.5 points (54.7% → 48.1%). GPTQ rounding costs 3.5 (51.2%). Wave 2 asks:
1. From the better start, how far is the ticker from 16-bit RL?
2. Against the strongest practical alternative, does training in 4 bits beat training in 16 bits and rounding to
   4 bits afterwards? That alternative was never run: P5's 16-bit weights weren't saved.
3. Does the ticker still match or beat the fp32 master-copy recipe (DeepSeek-V4 style) from the same start?

## Setup (as P5 unless stated)

- Qwen3.5-0.8B, GSM8K, GRPO, 200 steps × 32 questions × 8 answers, Muon 4e-5 on the decoder matrices (P5's rate after
  its guard fired; no re-tuning), exam on the 1,319 test questions, greedy decoding. 95% intervals pooled over
  seeds 1–3, paired question by question (P5's analysis).
- **One number format for every 4-bit model: the paper's final format** (E2M1 values, FP8 E4M3 scale per 16, 8-bit
  carry for the ticker). W1c showed that FP8 scales cost about 0.001 in loss. Using the final format keeps the RL
  section and the memory table in step. New script `s2_rl.py`, a copy of `p5_rl.py`. With FP8 scales off and the
  RTN start, it must repeat `p5_rl.py` bit for bit on a short CPU or GPU check.
- **GPU:** every arm is rerun, so any single GPU type with at least 40 GB works (A100 40/80 GB, or G4). P5 peaked at
  31 GB. All arms on the same type; only the gate compares with P5's A100 numbers.

## Arms (3 seeds each)

| arm | start | what |
|---|---|---|
| (a2) 16-bit RL, weights saved | bf16 (54.7%) | P5's (a) again, with `--save` |
| (a2-RTN) | (a2)'s final weights | rounded to 4 bits, nearest, then the exam. No RL |
| (a2-GPTQ) | (a2)'s final weights | rounded to 4 bits with GPTQ (P5's calibration set), then the exam. No RL |
| (c2) ticker | GPTQ 4-bit | carry starts at 0 |
| (d2) fp32 master copy | GPTQ 4-bit | master copy starts at the GPTQ values (so both start from the same model) |

P5's (d), whose master copy starts at the bf16 weights, already exists and is reported beside these, not rerun.

## Pass lines (each is "the 95% interval's lower end above X points")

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

## Compute

9 RL runs at about 1 GPU-hour each (P5: 14–18 s per step), plus 3 GPTQ roundings (about 0.2 h each).
On an A100 (9.6 units/hour) that is about 95 units. **Proposed cap: 100.** Balance after W1e: about 315.
Runs go one per GPU through `colab-job`, with weights saved for (a2) only.
