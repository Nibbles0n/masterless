# W3k: do real 4-bit kernels run our 4-bit model? (2026-12-08)

One Colab G4 (NVIDIA RTX PRO 6000 Blackwell Server Edition, compute capability 12.0), torch 2.13.0 (CUDA 13.0),
vLLM 0.32.0, transformers 5.19.0. `s3_fp4gen_test.py`, job `runs/s3/jobs/jobW3k.sh`. Qwen3.5-4B, all 248 decoder
matrices (3.57 billion weights) rounded to nearest in our 4-bit format, with one shared matrix scale for each of the
88 groups vLLM fuses. One run, about 17 minutes of GPU time (about 3 units); the G4 took 3 hours of retries to get.

## Numbers

| | bf16 (same values in 16 bits) | W4A16 (4-bit weights) | W4A4 (4-bit weights and inputs) |
|---|---|---|---|
| kernel vLLM chose | normal 16-bit | `MarlinNvFp4LinearKernel` | `FlashInferCutlassNvFp4LinearKernel` |
| weights in GPU memory | 8.41 GB | 3.28 GB | 3.28 GB |
| load time | 162 s | 54 s | 131 s |
| mean \|log-prob difference\| vs trainer, set A | 0.0223 | 0.0235 (1.06 ×) | 0.2008 (9.0 ×) |
| same, after refresh to set B | 0.0198 | 0.0214 (1.08 ×) | 0.2099 (10.6 ×) |
| a step's answers (32 × 8 MATH, up to 1,536 tokens) | 36.5 s | 37.4 s | 31.5 s |
| fixed length, 256 × 1,024 tokens | 8,160 tokens/s | 8,148 tokens/s (1.00 ×) | 9,694 tokens/s (1.19 ×) |
| step's reward (share right, 256 answers) | 0.621 | 0.652 | 0.566 |
| mean answer length; share cut at 1,536 | 1,025; 34% | 1,036; 33% | 1,071; 38% |
| MATH-500, first 100, greedy | 78 ± 4.1% | 81 ± 3.9% | 78 ± 4.1% |
| in-place refresh A → B (incl. format change) | 0.13 s | 0.21 s | 0.20 s |
| refresh back B → A gives A's numbers | exactly (0.0) | exactly (0.0) | exactly (0.0) |

The trainer's reference: the Hugging Face model holding the same values in 16 bits, 16 MATH problems with their
reference solutions (4,357 tokens). For scale: set B (1% of 4-bit values moved one step) moves the log-probabilities
by 0.078 on average, so W4A4's difference from the trainer is about 2.6 times a whole simulated step's change.

## Pass lines (STAGE2_PLAN.md, W3k)

- **W3k-L PASS.** Both 4-bit modes load our checkpoint and generate.
- **W3k-M PASS.** W4A16 / bf16 = 1.06 (set A) and 1.08 (set B), line ≤ 1.5.
- **W3k-S FAIL.** W4A16 makes the 256 × 1,024 tokens 1.00 × as fast as bf16, line ≥ 1.3.
- **W3k-R PASS.** W4A16 refresh 0.21 s (line ≤ 5 s), back to A exactly (line ≤ 1e-3).

## What it means

- The 4-bit kernels work on Blackwell with our format as it is, once the fused matrices share one scale. W4A16 is
  the same model as the trainer's, as close as the 16-bit path is.
- 4-bit weights did not make generation faster here. With 256 answers at once the GPU was at 100% use in all modes,
  so reading the weights is not what limits speed at this batch size. Other work dominates. Candidates (not measured):
  attention and the linear-attention layers, the 16-bit output layer over 248,320 words, and sampling.
- 4-bit inputs (W4A4) are 1.19 × faster but give a different model: 9–11 × the 16-bit path's difference from the
  trainer, and a lower step reward (0.57 vs 0.62–0.65, one step's 256 answers).
- The refresh after each training step costs 0.2 s, with no second 16-bit copy: the generator keeps its own 4-bit
  copy (3.28 GB with the 16-bit embedding) that the kernel rearranges; the trainer's codes turn into the kernel's
  format in 0.015 s.
- Generation on the G4 is about 36 s per step at Wave 2d's settings with MATH answers (mean 1,025 tokens).

## Not tested

- Why decoding is not faster (no profile was taken). Each request had its own random seed here (`seed=1`), which
  slows vLLM's sampling for every mode alike; `s3_rl.py` does not set one.
- W4A4 kernels on other batch sizes; vLLM's other 4-bit-weight kernels (B12x, CuteDSL) were not forced.
- Training with the shared fused-group scale (the trainer still uses one scale per matrix).
- One run per mode; the exam has 100 problems (± 4 points), so the exam differences are noise.
