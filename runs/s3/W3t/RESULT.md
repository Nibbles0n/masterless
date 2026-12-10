# W3t: what one RL step costs at 4B on the G4 (2026-12-08)

One Colab G4 (NVIDIA RTX PRO 6000 Blackwell Server Edition), torch 2.13.0 (CUDA 13.0), vLLM 0.32.0, transformers
5.19.0. `s3b_rl.py`, job `runs/s3/jobs/jobW3t.sh`, checked on the CPU first by `runs/s3/W3t/cpu_check.py`
(`cpu_check.json`: all checks pass, and with every matrix alone in its group the optimizer gives `s3_rl.py`'s
numbers bit for bit, ticker and copy4). Qwen3.5-4B, MATH, ticker, Muon lr 4e-5, round-to-nearest start,
32 questions × 8 answers, up to 1,536 tokens, 7 steps, seed 1, no exam. vLLM generated from the trainer's own 4-bit
weights (W4A16 kernel `MarlinNvFp4LinearKernel`), refreshed in place after every optimizer step. About 20.5 minutes
of GPU time, 3.81 units (about 11.1 units per hour).

## Pass lines (STAGE2_PLAN.md, W3t)

| Line | Test | Measured | |
|---|---|---|---|
| W3t-R | 7 steps, finite loss, no carry violation, one g per fused group | 7 steps, 0 violations, 88 fused groups share one g | PASS |
| W3t-G | generator vs trainer, mean \|Δ probability\| per sampled token ≤ 0.01 every step | largest 0.00233 (steps 1–7: 0.0019–0.0023) | PASS |
| W3t-C | share of 4-bit values changed per step, steps 2–6, between 0.01% and 1% | 0.157% | PASS |
| W3t-T | mean step time, steps 2–6, ≤ 140 s | 81.2 s | PASS |

Before training, the generator's log-probabilities of 4 MATH texts (1,129 tokens) differ from the trainer's by
0.020 on average (largest 0.56), the same size as W3k's 16-bit mode (0.022): the arithmetic of two different sets of
kernels, not different weights.

## Where one step's time goes (mean of steps 2–6)

| Part | Seconds | Notes |
|---|---|---|
| generation (256 answers) | 37.8 | mean answer 1,021 tokens, 37% cut at 1,536; about 6,900 tokens/s |
| training (forward and backward) | 38.1 | 113,828 tokens from 84.8 answers (groups where all 8 answers score the same are skipped: 67% of groups); about 100 TFLOPS by a rough count |
| optimizer step | 5.04 | |
| refresh of vLLM's weights | 0.21 | all weights in place, no fallback needed |
| **step** | **81.2** | step 1: 104.9 s (warm-up); step 7: profiled, not counted |

Step reward 0.634 on average. Peak GPU memory 75.45 GB of 96 (vLLM given 35%: KV cache 27.7 GB, 494,784 tokens).
Setup before step 1: checkpoint write 41 s, vLLM load 171 s, about 262 s in all.

## Profile (GPU kernel time, step 7)

| Phase | Kernel time | By kind |
|---|---|---|
| decode, 256 answers × 256 tokens (context about 532) | 8.04 s (8,128 tokens/s) | linear attention 4.43, matmul (Marlin 4-bit) 2.27, attention 1.05, other 0.24, sampling 0.05 |
| prefill of the same prompts | 4.03 s | matmul 2.92, other 0.86, linear attention 0.16, attention 0.10 |
| training | 22.3 s (unprofiled wall time of the same step: 30.3 s) | other (elementwise, casts, copies, fills) 12.1, matmul 5.85, linear attention 4.14, attention 0.17 |
| optimizer | 4.94 s | matmul 3.32 (32-bit Newton–Schulz, tensor cores unused), other 1.63 |
| refresh | 0.04 s | |

`s3b_rl.py` writes its own sorting into the profile file; it is wrong (it counts profiler bookkeeping rows and
operator rows twice). `report/w3t_analysis.py` re-sorts the saved kernel rows; use its numbers.

What it says: in generation, more than half of the time is the linear-attention layers reading and writing each
answer's own state, which 4-bit weights cannot shrink. In training, half of the time is not matrix multiplication
but small element-by-element work (rebuilding weights from 4-bit codes, casts, copies).

## Cost of Wave 3 at these settings (not a line)

200 steps × 81.2 s + 262 s setup + about 200 s for two MATH-500 exams = 4.64 hours per run; 9 runs = 41.8 hours,
about 464 units at 11.1 units per hour. Units on hand after this run: 88.27.

## Not tested

- Only the ticker was timed. copy4 adds a 32-bit master copy and momentum (about 21 GB more by count) and the 16-bit
  arm needs 32-bit weights, gradients and momentum (about 51 GB) plus vLLM's 16-bit copy; at vLLM's 35% share
  neither is likely to fit in 96 GB. Their memory and speed are unmeasured.
- One seed, 7 steps, round-to-nearest start (not GPTQ), no exam.
- Speed-ups (rebuilding weights once per step, bigger micro-batches, a 16-bit Newton–Schulz) are not tried; the
  profiler's own slowdown makes the training profile a share, not a time.
