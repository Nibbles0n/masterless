# Wave 2: RL from a GPTQ start. Stopped at the gate (W2-G FAIL)

A100 40GB (`NVIDIA A100-SXM4-40GB`), torch 2.13.0+cu130, vLLM 0.32.0, transformers 5.19.0, flash-linear-attention
0.6.1. Script `s2_rl.py` (`--arm float --save`, P5's settings: Muon 4e-5, 200 steps × 32 questions × 8 answers, vLLM
generation, exam on the 1,319 GSM8K test questions, greedy, 1,024 new tokens). Job `W2A` 21:16–00:27 UTC
(2026-12-03/04); the watcher downloaded the results and stopped the runtime. Units: 321.91 → 291.95, about **30 units**
of the 110 cap (including an aborted first start at 20:56 that cost about 0.2).

## Gate W2-G: FAIL

Pass line (pre-registered): (a2)'s mean over seeds is within 2 points of P5's (a), 72.302%.

| seed | (a2) start | (a2) end | P5 (a) end | (a2) − P5 (a) |
|---|---|---|---|---|
| 1 | 54.66% | 68.39% | 72.93% | −4.55 |
| 2 | 54.66% | 69.98% | 71.11% | −1.14 |
| 3 | 54.66% | 71.72% | 72.86% | −1.14 |
| mean ± standard error over seeds | | **70.03 ± 0.96** | **72.30 ± 0.59** | **−2.27** |

- **W2-G: FAIL.** The mean is 2.27 points below P5's (a); the line allowed 2.00.
- The same difference with P5's paired analysis (seeds pooled per question, paired question by question):
  −2.27, 95% interval [−3.80, −0.75]. This interval counts only the spread over questions, not over seeds.
  Over seeds, the difference is 2.27 ± 1.13 (about 2 standard errors, 3 seeds per arm).
- As the plan says, the job stopped here. **No other wave 2 number exists.** The roundings of (a2), the GPTQ start, (c2)
  and (d2) were never run.

## What is the same as P5, and what is not

| per seed | (a2) s1 | s2 | s3 | P5 (a) s1 | s2 | s3 |
|---|---|---|---|---|---|---|
| exam at step 0 | 54.66% | 54.66% | 54.66% | 54.66% | 54.66% | 54.66% |
| exam at step 200 | 68.39% | 69.98% | 71.72% | 72.93% | 71.11% | 72.86% |
| training reward, last 50 steps | 0.720 | 0.732 | 0.737 | 0.730 | 0.721 | 0.716 |
| exam answer length (tokens) | 373 | 452 | 345 | 423 | 341 | 447 |
| exam answers cut at 1,024 tokens | 1.8% | 7.5% | 3.2% | 5.2% | 3.1% | 3.6% |
| seconds per step | 16.5 | 15.5 | 15.1 | 14.4 | 14.3 | 18.0 |
| peak GPU memory (GB) | 26.8 | 29.3 | 29.3 | 29.3 | 29.3 | 26.8 |

- Same: GPU type, torch, vLLM, transformers, every command-line setting, the starting exam (identical to the last
  digit), and how the training reward rises. The training reward ends at the same level (0.730 against 0.722 on
  average). Only the held-out exam is lower.
- Different: `flash-linear-attention` 0.6.1 here, 0.6.0 in P5. The setup installs it without a version pin
  (`runs/s2/jobs/w2_common.sh`, as in P5's setup). Its kernels run the linear-attention layers in the training forward
  and backward pass.
- Not known which explains the gap: the package version, or seed-to-seed luck. P5's three seeds spread over 1.8 points,
  these over 3.3. Neither was tested.

## Check that `s2_rl.py` repeats `p5_rl.py`

- CPU (before the run; a 4-layer random Qwen3.5 with the real tokenizer, 3 steps, ticker, copy4 and 16-bit):
  **bit for bit**, every logged number and every saved tensor.
- A100 (real model, ticker, 3 short steps, `check/gpu_check.json`): **not bit for bit.** Step 1's loss and reward are
  equal; the gradient size differs in the 4th digit (15.928 vs 15.927), and from step 2 on the runs drift apart (all
  320 saved tensors differ after 3 steps). This is what non-repeatable GPU sums look like, but it was not proven: the
  follow-up check (does `p5_rl.py` repeat *itself* on the GPU?) was skipped by a script bug (`| tee` hid the failed
  exit code). The 16-bit arm does not go through the new code at all (FP8 scales and the GPTQ start apply only to 4-bit
  arms), and both scripts' 16-bit paths matched on the CPU.

## Not tested

W2-A, W2-A+, W2-B, W2-C and the prediction (no (c2), (d2), (a2-RTN) or (a2-GPTQ) runs). The GPTQ start's exam score in
the final format, the share of 4-bit values changing per step, FP8 floored blocks and carry overflows on the real model:
not measured. (a2)'s saved weights stayed on the runtime and are gone with it, as planned (not to be used after a
failed gate). Whether `p5_rl.py` repeats itself on an A100, and whether `flash-linear-attention` 0.6.0 brings (a2)
back to P5's level: not tested.

Files: `s2_float_muon_vllm_s{1,2,3}_lr4e-5.json/.jsonl` (per-step logs, per-question exam results), `a2_s*.log`,
`gate.txt`, `check/`, `w2_summary.json` (from `report/w2_analysis.py`).
