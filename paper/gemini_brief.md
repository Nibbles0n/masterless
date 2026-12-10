# Paper brief for an outside review (claim + data only)

## What I want from you

You are a tough, experienced reviewer for ICML (main track). Below is the claim and every result of a paper I am
submitting to ICML 2027 (8 pages, double-blind). The prose is still being written, so judge the claim and the evidence,
not the wording.

Please answer, in this order:

1. **Would this be accepted as it stands?** Give a score (1–10, ICML scale) and the one-paragraph summary a reviewer
   would write.
2. **What is wrong.** The weakest points in the claim, the method, the comparisons, the statistics, or the framing.
   Rank them from most to least damaging. Be blunt.
3. **What is missing for a solid submission.** Experiments, baselines, ablations, analyses or measurements a reviewer
   would expect. For each one, say how much it would change the decision.
4. **Given my limits** (below), the 3 things to do first, and anything I should cut or stop claiming.
5. **The best honest framing** of this paper given the results, in 3 sentences.

My limits: sole author, no institution compute. About $60–100 of rented GPUs (one RTX PRO 6000 Blackwell, 96 GB, about
$0.70–1.35/hour) plus free Colab (T4, L4). Experiments freeze in about 10 days; abstract deadline about 5 weeks away.

---

## The claim

Low-bit training normally keeps a full-precision (fp32) "master copy" of the weights, because one training step is
usually much smaller than the gap between neighbouring 4-bit values, so without a copy most updates round away.

A recent method, ECO (Nikdan et al., 2026, "ECO: Quantized Training without Full-Precision Master Weights"), removes
the copy for AdamW by feeding each step's rounding error back into the optimizer's momentum. **We show this breaks for
the Muon optimizer:** Muon orthogonalises the momentum (Newton–Schulz iterations), which bends and shrinks the fed-back
error, so only about 5% of it reaches the weights.

**We propose the "ticker":** keep the rounding error beside each weight as a small integer (an 8-bit "carry"), counted
in units of that weight's own 4-bit grid gap. When the carry passes half a gap, the 4-bit value ticks to its
neighbour. The weights stay in 4-bit (NVFP4-style: E2M1 values, one FP8 scale per 16 weights), so the same weights
serve training and fast 4-bit inference with no copy and no conversion step.

Storage: **2.59 bytes per weight** for weights + carry + 8-bit Muon momentum, against 8 bytes (4-bit weights + fp32
copy + fp32 momentum) or 14 bytes (standard bf16 + AdamW with an fp32 copy). The "minus ticker" numbers below are the
other method's result minus the ticker's.

Headline results:
- **Language-model training (GPT-2 small, 124M, continued training, 100M tokens):** within 0.001 nats of an fp32 master
  copy in the same 4-bit format; well ahead of every method without a copy (ECO-AdamW, ECO adapted to Muon, naive
  rounding) and of cheaper master copies (bf16, FP8).
- **From scratch (45M model, 0.9B tokens):** within 0.005–0.013 of the fp32 copy, but training in 16-bit and then
  rounding with GPTQ ties the ticker.
- **Full-parameter reinforcement learning (RL) in 4-bit (Qwen3.5-0.8B, GSM8K):** level with the fp32 master copy and
  with 16-bit RL then GPTQ; well ahead of standard QAT (quantization-aware training).
- **At 4B (Qwen3.5-4B, MATH):** learns as fast as the others but ends about 1 point behind the fp32 master copy and
  about 2.4 points behind 16-bit RL then GPTQ (2 of 3 seeds in; preliminary).
- **Memory:** a full-parameter training step of Qwen3.5-0.8B peaks at 0.318× the standard setup's memory, but takes
  about 2× as long per step.
- **Pre-registration:** every experiment and pass/fail threshold was written down before the run. Failed criteria are
  reported.

Related methods we compare with or cite: ECO (AdamW, error fed into momentum); DeepSeek-V4's FP4 QAT with an fp32
master copy; Kahan-style compensated summation; bf16 with stochastic (random) rounding; GPTQ post-training rounding;
Muon (Keller Jordan et al.).

---

## 1. Why ECO fails under Muon (measured, no training)

Pretrained GPT-2 small, its 48 block matrices, real gradients. An error is injected into the momentum and we measure
how much of the intended correction reaches the update (1 = arrives whole). Means over the 48 matrices ± standard
error.

| optimizer, error size (× the momentum's size) | cosine with the error (1 = direction kept) | share of the correction arriving |
|---|---|---|
| SGD with momentum, any size | 1.000 | 1.000 |
| Adam with ECO's per-weight rule, any size | 1.000 | 1.000 |
| Muon, 0.01 | 0.77 ± 0.01 | 7.6 ± 0.5 |
| Muon, 0.1 | 0.71 ± 0.01 | 5.1 ± 0.2 |
| Muon, 1 | 0.71 ± 0.01 | 0.90 ± 0.01 |
| Muon, 10 | 0.65 ± 0.01 | 0.093 ± 0.001 |
| **Muon, at the size ECO's rule gives (about 22× the momentum at learning rate 1e-3)** | **0.65 ± 0.01** | **0.046 ± 0.002** |

Why: about 22% of the error's energy only changes the momentum's singular values, which orthogonalisation sets to
about 1, so it is discarded; the rest is reweighted. Muon's step size is nearly fixed: scaling the momentum by 1,000
changes the update by under 0.02%.

---

## 2. GPT-2 small, continued training, 100M tokens: final 4-bit validation loss (nats)

Mean ± standard error over seeds. "Minus ticker" > 0 means worse than the ticker.

**(a) First number format (fp32 block scales; ticker = 2.78 bytes/weight)**

| method | bytes/weight | final loss | minus ticker | seeds |
|---|---|---|---|---|
| **ticker (8-bit carry)** | 2.78 | 3.2888 ± 0.0002 | — | 3 |
| 4-bit + fp32 copy, Muon | 8.00 | 3.2875 ± 0.0006 | −0.0013 ± 0.0005 | 3 |
| 4-bit + fp32 copy, AdamW | 12.00 | 3.2848 ± 0.0006 | −0.0040 ± 0.0003 | 3 |
| Kahan (exact fp32 carry) | 5.78 | 3.2872 | −0.0012 | 1 |
| ECO-AdamW, random rounding | 8.75 | 3.3686 ± 0.0004 | +0.0798 ± 0.0002 | 3 |
| ECO-AdamW, round to nearest | 8.75 | 3.3098 ± 0.0002 | +0.0210 ± 0.0003 | 3 |
| ECO adapted to Muon, round to nearest (tuned) | 1.78 | 3.3209 ± 0.0003 | +0.0320 ± 0.0001 | 3 |
| ECO adapted to Muon, random rounding (tuned) | 1.78 | 3.3235 ± 0.0001 | +0.0346 ± 0.0001 | 3 |
| naive (random rounding, no carry) | 1.78 | 3.4483 | +0.1599 | 1 |
| bf16 + random rounding, then rounded to 4-bit (nearest) | 3.03 | 3.3351 ± 0.0019 | +0.0463 ± 0.0018 | 3 |
| bf16 + random rounding, then rounded with GPTQ | 3.03 | 3.3006 | +0.0122 | 1 |
| fp32 Muon, then rounded to 4-bit (nearest) | 8.00 | 3.3303 | +0.0419 | 1 |
| fp32 Muon, then rounded with GPTQ | 8.00 | 3.2975 | +0.0091 | 1 |
| *reference: fp32 Muon scored in fp32 (not 4-bit)* | 8.00 | 3.2670 | 16-bit model | 1 |
| *reference: bf16 + random rounding scored in bf16* | 3.03 | 3.2702 ± 0.0009 | 16-bit model | 3 |

The tuned ECO-Muon with random rounding ends level with simply freezing the hidden weights.

**(b) Final number format (FP8 block scales, NVFP4-style; ticker = 2.59 bytes/weight): cheaper master copies**

| method | bytes/weight | final loss | minus ticker | seeds |
|---|---|---|---|---|
| **ticker (8-bit carry)** | 2.59 | 3.2903 ± 0.0005 | — | 3 |
| fp32 copy | 8.00 | 3.2891 ± 0.0006 | −0.0010 ± 0.0002 | 2 |
| fp32 copy, 8-bit momentum | 5.03 | 3.2892 ± 0.0012 | −0.0010 ± 0.0004 | 2 |
| bf16 copy, random rounding | 3.03 | 3.2934 ± 0.0008 | +0.0031 ± 0.0005 | 3 |
| bf16 copy, round to nearest | 3.03 | 3.3004 ± 0.0002 | +0.0100 ± 0.0003 | 3 |
| FP8 copy, random rounding | 2.09 | 3.3330 ± 0.0005 | +0.0427 ± 0.0001 | 3 |

**(c) How wide must the carry be?** Gap to P1's fp32 copy (fp32 Muon in P1's format), at 100M tokens: 4-bit carry
+0.0207 ± 0.0007 (2.09 bytes), 6-bit +0.0083 ± 0.0009 (2.34 bytes), 8-bit +0.0028 ± 0.0006 (2.59 bytes). At 10M
tokens the 4-bit carry's cost looked about 4× smaller, so short runs understate it.

---

## 3. 45M model trained from scratch, 0.9B tokens (fp32 block scales)

| method | bytes/weight | final loss | minus ticker | seeds |
|---|---|---|---|---|
| **ticker (8-bit carry)** | 2.78 | 3.9195 ± 0.0039 | — | 3 |
| 4-bit + fp32 copy, Muon | 8.00 | 3.9102 ± 0.0016 | −0.0093 ± 0.0023 | 3 |
| bf16 + random rounding, then rounded to nearest | 3.03 | 5.0515 | +1.1388 | 1 |
| bf16 + random rounding, then rounded with GPTQ | 3.03 | 3.9155 | +0.0028 | 1 |
| *reference: bf16 + random rounding scored in bf16* | 3.03 | 3.8894 | 16-bit model | 1 |

---

## 4. Full-parameter RL in 4-bit: Qwen3.5-0.8B, GSM8K (1,319 test problems)

200 RL steps, Muon, learning rate 4e-5. Generation runs on the same 4-bit weights the trainer updates (vLLM 4-bit
kernel). Accuracy (%) after 200 steps, mean ± standard error over seeds.

**(a) Main comparison: start from GPTQ-rounded weights, final format (FP8 scales)**

| method | start | seeds 1, 2, 3 | mean ± SE |
|---|---|---|---|
| **ticker** (carry starts as the GPTQ leftover) | 51.71 | 70.36, 71.57, 73.84 | **71.92 ± 1.02** |
| 4-bit + fp32 master copy (DeepSeek-V4 recipe), same start | 51.71 | 70.81, 72.93, 66.94 | 70.23 ± 1.75 |
| standard QAT (fp32 copy = original weights, round-to-nearest start) | 46.32 | 67.10, 61.94, 63.15 | 64.06 ± 1.56 |
| 16-bit RL, then rounded with GPTQ | — | 71.95, 69.67, 70.20 | 70.61 ± 0.69 |
| 16-bit RL, then rounded to nearest | — | 63.46, 62.02, 65.50 | 63.66 ± 1.01 |
| 16-bit RL, scored in 16-bit (6 seeds) | 54.66 | 72.93, 71.11, 72.86, 73.69, 72.63, 72.86 | 72.68 ± 0.35 |
| LoRA trained in 16-bit, merged, then rounded to 4-bit (round-to-nearest start, first format) | 48.1 | | 47.7 (not one 4-bit value changed) |

Differences (ticker minus other), mean ± SE: vs fp32 master copy +1.69 ± 2.03; vs 16-bit RL then GPTQ +1.31 ± 1.23;
vs 16-bit RL (6 seeds) −0.76 ± 1.08; vs standard QAT +7.86 ± 1.86. Only the last is clearly above zero.
Most of the lead over standard QAT comes from the GPTQ start, which the ticker keeps through its carry.

**(b) Earlier setup: round-to-nearest start, first format (fp32 scales)**

| method | start | after 200 steps, mean ± SE (3 seeds) |
|---|---|---|
| ticker | 48.14 | 68.59 ± 0.58 |
| 4-bit + fp32 master copy | 48.14 | 66.57 ± 1.16 |
| 16-bit RL (scored in 16-bit) | | 72.30 ± 0.59 |

Ticker minus 16-bit RL here: −3.7 (95% interval −5.2 to −2.2); the pre-registered line (lower end above −4) failed.

**Memory in this RL setup:** 2.59 vs 8.56 bytes of weight-and-optimizer state per weight; peak GPU memory 29.89 vs
31.28 GB (generation and activations dominate the peak at this size).

---

## 5. Full-parameter RL in 4-bit at 4B: Qwen3.5-4B, MATH (MATH-500 test)  [PRELIMINARY: 2 of 3 seeds]

200 RL steps, same recipe, round-to-nearest 4-bit start, final format. One RTX PRO 6000 Blackwell (96 GB) per run.
Exam: 500 problems, greedy; one exam's standard error is about ±1.7 points.

| method | start | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| **ticker** | 68.8 | 82.2 | 82.6 | **82.4** |
| 4-bit + fp32 master copy (DeepSeek-V4 recipe), same start | 68.8 | 84.6 | 82.4 | 83.5 |
| 16-bit RL, then rounded with GPTQ | 73.6 / 71.6 | 84.0 | 85.6 | 84.8 |
| 16-bit RL, then rounded to nearest | | 80.8 | 84.8 | 82.8 |
| 16-bit RL, scored in 16-bit | 73.6 / 71.6 | 84.0 | 85.6 | 84.8 |

Accuracy over training (%), steps 0 / 50 / 100 / 150 / 200:
- ticker seed 1: 68.8 / 79.4 / 81.0 / 82.0 / 82.2; seed 2: 68.8 / 78.2 / 77.8 / 79.0 / 82.6
- fp32 copy seed 1: 68.8 / 81.4 / 83.8 / 84.8 / 84.6; seed 2: 68.8 / 80.0 / 80.2 / 82.4 / 82.4
- 16-bit seed 1: 73.6 / 81.2 / 84.6 / 84.4 / 84.0; seed 2: 71.6 / 82.2 / 84.6 / 84.2 / 85.6

Pre-registered lines (pass if mean difference − 2 × SE over seeds is above the threshold; judged when seed 3 lands):

| line | ticker minus | difference | mean − 2 SE | threshold | reading on 2 seeds |
|---|---|---|---|---|---|
| W3-A | 16-bit RL then GPTQ | −2.4 ± 0.6 | −3.6 | above −2 | fails |
| W3-B | fp32 master copy | −1.1 ± 1.3 | −3.7 | above −3 | fails |
| W3-C | 16-bit RL (unrounded) | −2.4 ± 0.6 | −3.6 | above −4 | passes |

Within one seed, on the same 500 problems, the per-seed differences have a standard error of about ±1.6 points.

Cost and memory at 4B (per run): seconds per step: ticker 56–60, fp32 copy 53–69, 16-bit 51–53. Weight-and-optimizer
state: ticker 2.59 bytes/weight, fp32 copy 8.56. Peak GPU memory is not a clean comparison here: the arms used
different memory settings, and the fp32-copy arm kept its master copy in main (CPU) memory to fit (ticker 79.3 GB GPU
peak; fp32 copy 72.6 GB GPU plus about 58 GB of main memory; 16-bit 76.3 GB).

---

## 6. Memory and speed of one training step (Qwen3.5-0.8B, one T4, 2 × 1,024 tokens)

| setup | peak (GiB) | peak ÷ standard | seconds per step |
|---|---|---|---|
| standard: bf16 weights + fp32 master copy + fp32 AdamW | 11.74 | 1.00 | 6.3 |
| fp32 Muon | 10.33 | 0.88 | 7.3 |
| bf16 + random rounding, 8-bit momentum, no copy | 4.31 | 0.37 | 11.5 |
| **ticker: 4-bit codes, FP8 scales, 8-bit carry, 8-bit momentum** | **3.74** | **0.318** | 13.5 |

No fused low-level (CUDA) kernel yet: the ticker's update runs as ordinary PyTorch operations.

---

## 7. Every pre-registered criterion and its outcome

| ID | criterion | result | outcome |
|---|---|---|---|
| P1a | ticker ≤ fp32 copy (Muon) + 0.03, each seed | +0.0011, +0.0006, +0.0023 | met |
| P1b | ticker at least 0.02 below naive rounding and ECO-Muon | 0.160, 0.037 | met |
| P1d | ticker within 0.01 of the exact fp32 carry (Kahan) | +0.0012 | met |
| P1e | ticker below ECO-AdamW by > 2 SE, each seed | 0.079, 0.080, 0.080 | met |
| P2a | from scratch: ticker ≤ fp32 copy + 0.03, each seed | +0.0049, +0.0128, +0.0101 | met |
| GPTQ | every 16-bit model rounded with GPTQ above the ticker by > 2 SE | P1 +0.0091, +0.0122; P2 +0.0028 | **not met** |
| P3a | rank correlation of our noise model with the gap ≥ 0.8 | 0.795 | **not met** |
| P3b | noise model predicts the smallest working carry | 12 bits predicted, 6 worked | **not met** |
| W1a-P | 4-bit carry with hysteresis at most half the plain carry's gap | 15%, 10% | met |
| W1b | ticker below round-to-nearest ECO-AdamW by > 2 SE, each seed | 0.022, 0.021, 0.021 | met |
| W1c | final format ≤ fp32 copy + 0.03, each seed | +0.0021, +0.0023, +0.0041 | met |
| W1d-T | a 4- or 6-bit carry within 0.010 of the fp32 copy | 4-bit +0.0207, 6-bit +0.0083 | 6-bit met, **4-bit not met** |
| W1e-A/B | ticker below tuned ECO-Muon (both roundings), each seed | 0.032, 0.035 | met |
| W3a-B/F | ticker below bf16 (nearest) and FP8 master copies, each seed | 0.0100, 0.0427 | met |
| P5a | RL: ticker − 16-bit RL, 95% lower end above −4 points | −3.7 [−5.2, −2.2] | **not met** |
| P5d | RL: ticker − fp32 master copy, 95% lower end above −3 | +2.0 [+0.5, +3.6] | met |
| W2d-A | RL, GPTQ start: ticker − (16-bit RL + GPTQ), mean − 2 SE above −2 | +1.31 ± 1.23 | met |
| W2d-A+ | the same, above 0 (stretch) | +1.31 ± 1.23 | **not met** |
| W2d-B | ticker − fp32 master copy, above −3 | +1.69 ± 2.03 | met |
| W2d-C | ticker − 16-bit RL (6 seeds), above −4 | −0.76 ± 1.08 | met |
| W2d-D | ticker − standard QAT, above 0 | +7.86 ± 1.86 | met |
| P6a | ticker's peak memory ≤ 0.35 × the standard setup's | 0.318 | met |
| W3-A | 4B: ticker − (16-bit RL + GPTQ), above −2 | −2.4 ± 0.6 (2 seeds) | **failing so far** |
| W3-B | 4B: ticker − fp32 master copy, above −3 | −1.1 ± 1.3 (2 seeds) | **failing so far** |
| W3-C | 4B: ticker − 16-bit RL, above −4 | −2.4 ± 0.6 (2 seeds) | passing so far |
