# Review request: an ICML submission (claims and results)

You are reviewing a submission to ICML (main track, 8 pages, double-blind). You do not know the authors. The prose is
not final, so below are the paper's claims, setup and every reported result, in the order the paper presents them.
Judge whether the evidence supports the claims.

Please write a standard ICML review:

1. **Summary** of what the paper claims and shows (3–5 sentences, in your own words).
2. **Strengths.**
3. **Weaknesses**, ranked from most to least important. For each, say whether it is a flaw in the claims, the
   experiments, the statistics or the presentation.
4. **Claim by claim:** for each of the four claims under "The paper's claims", say whether the results below
   support it fully, partly or not, and why.
5. **Questions for the authors**, and what answers or experiments would change your score.
6. **Scores:** soundness (1–4), presentation (1–4), significance (1–4), originality (1–4), overall (1–10, ICML scale),
   and your confidence (1–5).

Use only what is written here and what you know of the field. Where something you would need is missing, say so
rather than assuming either way.

---

## Problem

Training a network whose weights are stored in 4 bits normally keeps a full-precision (fp32) "master copy" of the
weights. One training step is usually much smaller than the gap between neighbouring 4-bit values, so without a copy
most updates round away. The copy, plus fp32 optimizer state, costs several bytes per weight.

## Method ("ticker")

Each weight is stored as a 4-bit value (NVFP4-style: E2M1 values, one FP8 E4M3 scale per block of 16 weights, one
fp32 scale per matrix) plus an 8-bit signed integer "carry". The carry k in [−127, 127] stands for k/254 of the gap
from the 4-bit value to its neighbour on that side. Each step, the optimizer's update is added to (4-bit value +
carry), the result is rounded to the nearest 4-bit value, and the remainder is stored back in the carry (random
rounding to the carry's grid). Optimizer: Muon with 8-bit momentum. Training state: 2.59 bytes per weight (4-bit value,
carry, scales, momentum).

Details. Each step the block scales are recomputed from the updated values (largest magnitude in the block ÷ 6,
stored in FP8), and the carry is re-encoded against the new scale and the gaps around the new 4-bit value. E2M1 gaps
are uneven (0.5 near zero, up to 2 at the top), so the carry's resolution is a fixed share of each gap, not a fixed
step size. The paper states that 4-bit value + 8-bit carry acts roughly like a 12-bit fixed-point copy that shares the
block scale (roughly, because of the uneven gaps), and that with an exact (fp32) carry the scheme is Kahan summation
and equals training with a float copy.

Narrower carries (4 and 6 bits) are also tested. With few carry levels, the random rounding of the carry makes the
4-bit value flip back and forth across the rounding line, so these use hysteresis: a weight moves to the neighbouring
4-bit value only once its target is past the rounding line by a small band (a fraction of one carry level). The band
was picked from short runs (10M tokens), then fixed before the long runs.

## The paper's claims

1. **Under Muon, ECO's error feedback does not reach the weights.** ECO (Nikdan et al., 2026, "ECO: Quantized
   Training without Full-Precision Master Weights") removes the master copy for AdamW by feeding each step's rounding
   error into the momentum. The paper measures how much of that fed-back error survives Muon's orthogonalisation
   (Newton–Schulz) at the size ECO's rule gives: about 5% (section 1). In training (section 2a), ECO adapted to Muon,
   with its learning rate tuned, ends within 0.003 of a control whose 4-bit matrices are never trained. With AdamW
   the paper does not find ECO working fully either: with round to nearest it ends 0.025 behind an fp32 copy with
   AdamW (and 0.013 below the never-trained control); with random rounding it ends above that control. The claim is
   only that under Muon the fed-back error is mostly lost.
2. **A carry beats a cheap master copy.** On GPT-2 in one 4-bit format (section 2b), against each cheap master copy
   tested, a carry that stores no more bytes ends lower: at 2.09 bytes per weight, a 4-bit carry beats an FP8 copy (by
   0.025); the 8-bit carry (2.59 bytes) beats a bf16 copy (3.03 bytes) by 0.003. The 6-bit carry (2.34 bytes) does not
   beat the bf16 copy. The 8-bit
   carry ends 0.0010 ± 0.0002 above an fp32 copy that stores 8.00 bytes.
3. **Full-parameter RL works with the ticker**, generating answers from its own 4-bit weights. At 0.8B from a GPTQ
   start it is level with 16-bit RL then GPTQ (+1.31 ± 1.23 points). At 4B it ends 1.47 ± 0.85 points below 16-bit RL
   then GPTQ, which misses the line the authors set (not worse than 2 points, with margin).
4. **Memory:** the ticker stores 2.59 bytes per weight against 8.00 for an fp32 copy with fp32 momentum (3.1×; 8.56
   and 3.3× when the 4-bit weights are also stored, as RL's generator needs). Of that, the carry gives 1.94× (an fp32
   copy with 8-bit momentum stores 5.03) and 8-bit momentum the rest. Against bf16 weights with random rounding and
   8-bit momentum (3.03 bytes), the ticker's measured peak memory is 0.87× (section 6). At 4B the fp32 copy did not fit
   on one 96 GB GPU unless its copy and momentum were moved to main memory; the ticker fit.

Section 7 lists every pass/fail line the authors set before each experiment, met or not.

Related work cited or compared: ECO; DeepSeek-V4's FP4 quantization-aware training (QAT) with an fp32 master copy;
Kahan compensated summation; bf16 with stochastic (random) rounding; GPTQ (post-training rounding); Muon; bf16 training with stochastic rounding (Zamirai et al., 2020, "Revisiting BFloat16 Training"); Collage
(Yu et al., 2024, low-precision training with multi-component floats in place of a master copy); Error
Diffusion (Bonin, 2026, "Error Diffusion Replaces Latent Weights: Training Binary-Weight Language Models on a Few Bits
of Dithered State"), which keeps a few bits of rounding state beside binary weights.

Conventions: mean ± standard error (SE) over seeds. "Minus ticker" is the other method's result minus the ticker's
(for losses, > 0 means worse than the ticker). Learning rates: Muon 1e-3 for GPT-2 (not tuned per method); ECO-AdamW
tuned over {3e-5, 1e-4, 3e-4} (3e-4 used for round to nearest); ECO-Muon tuned (section 2).
Bytes per weight count the weights and optimizer state kept between steps (gradients and the one fp32 scale per matrix
are not counted). A master copy makes its 4-bit weights afresh each step, so on GPT-2 they are not counted (fp32 copy:
8.00); in RL the generator reads them, so they are (8.56).

---

## 1. ECO under Muon (measured, no training)

Pretrained GPT-2 small, its 48 block matrices, real gradients. An error is injected into the momentum; measured is
how much of the intended correction reaches the update (1 = all of it). Means over the 48 matrices ± SE.

| optimizer, error size (× the momentum's size) | cosine with the error | share of the correction arriving |
|---|---|---|
| SGD with momentum, any size | 1.000 | 1.000 |
| Adam with ECO's per-weight rule, any size | 1.000 | 1.000 |
| Muon, 0.01 | 0.77 ± 0.01 | 7.6 ± 0.5 |
| Muon, 0.1 | 0.71 ± 0.01 | 5.1 ± 0.2 |
| Muon, 1 | 0.71 ± 0.01 | 0.90 ± 0.01 |
| Muon, 10 | 0.65 ± 0.01 | 0.093 ± 0.001 |
| Muon, at the size ECO's rule gives (about 22× the momentum at learning rate 1e-3) | 0.65 ± 0.01 | 0.046 ± 0.002 |

The paper's explanation: about 22% of the error's energy only changes the momentum's singular values, which
orthogonalisation sets to about 1; the rest is reweighted. Scaling the momentum by 1,000 changes Muon's update by
under 0.02%.

## 2. GPT-2 small (124M), continued training, 100M tokens: final 4-bit validation loss (nats)

**(a) First number format (fp32 block scales; ticker = 2.78 bytes/weight)**

| method | bytes/weight | final loss | minus ticker | seeds |
|---|---|---|---|---|
| ticker (8-bit carry) | 2.78 | 3.2888 ± 0.0002 | — | 3 |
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
| reference: fp32 Muon scored in fp32 (not 4-bit) | 8.00 | 3.2670 | 16-bit model | 1 |
| reference: bf16 + random rounding scored in bf16 | 3.03 | 3.2702 ± 0.0009 | 16-bit model | 3 |
| control: fp32 copy at learning rate 0 (4-bit matrices never trained; everything else trains) | — | 3.3232 | control | 1 |

Single-seed rows are compared with the ticker's seed 1 (3.2884), paired over validation windows.

**(b) Final number format (FP8 block scales; ticker = 2.59 bytes/weight): carries and master copies of different
sizes.** Each copy is rounded to 4-bit for the forward pass every step; all use 8-bit momentum except the fp32 copy.
All rows ran on the same GPU type.

| method | bytes/weight | final loss | minus ticker | seeds |
|---|---|---|---|---|
| ticker (8-bit carry) | 2.59 | 3.2903 ± 0.0005 | — | 3 |
| fp32 copy | 8.00 | 3.2891 ± 0.0006 | −0.0010 ± 0.0002 | 2 |
| fp32 copy, 8-bit momentum | 5.03 | 3.2892 ± 0.0012 | −0.0010 ± 0.0004 | 2 |
| bf16 copy, random rounding | 3.03 | 3.2934 ± 0.0008 | +0.0031 ± 0.0005 | 3 |
| bf16 copy, round to nearest | 3.03 | 3.3004 ± 0.0002 | +0.0100 ± 0.0003 | 3 |
| FP8 copy, random rounding | 2.09 | 3.3330 ± 0.0005 | +0.0427 ± 0.0001 | 3 |
| 6-bit carry, hysteresis | 2.34 | 3.2959 ± 0.0010 | +0.0055 ± 0.0006 | 3 |
| 4-bit carry, hysteresis | 2.09 | 3.3082 ± 0.0005 | +0.0178 ± 0.0001 | 3 |

Differences in (b) are averaged over the seeds both rows have; for the fp32 copies, seeds 1–2.

**(c) Carry width over training.** Same format as (b). Minus the fp32 copy (seeds 1–2): 4-bit carry +0.019, 6-bit
+0.007, 8-bit +0.001. The narrow carries' gaps grow with training: at 10M tokens the chosen 4-bit setting was +0.005
and the 6-bit +0.002. The 8-bit carry's gap stays at about 0.001–0.002 over the 100M tokens. In the from-scratch run
(section 3) the 8-bit carry's gap to the fp32 copy shrinks from about 0.02 to about 0.009 over 0.9B tokens.

## 3. 45M model trained from scratch, 0.9B tokens (fp32 block scales)

| method | bytes/weight | final loss | minus ticker | seeds |
|---|---|---|---|---|
| ticker (8-bit carry) | 2.78 | 3.9195 ± 0.0039 | — | 3 |
| 4-bit + fp32 copy, Muon | 8.00 | 3.9102 ± 0.0016 | −0.0093 ± 0.0023 | 3 |
| bf16 + random rounding, then rounded to nearest | 3.03 | 5.0515 | +1.1388 | 1 |
| bf16 + random rounding, then rounded with GPTQ | 3.03 | 3.9155 | +0.0028 ± 0.0021 | 1 |
| reference: bf16 + random rounding scored in bf16 | 3.03 | 3.8894 | 16-bit model | 1 |

Single-seed rows are compared with the ticker's seed 1 (3.9127), paired over validation windows; 3.9195 is the
ticker's 3-seed mean.

## 4. Full-parameter RL in 4 bits: Qwen3.5-0.8B, GSM8K (1,319 test problems)

200 RL steps, Muon, learning rate 4e-5 for every method (chosen from a short 16-bit test at 0.8B; the first choice,
1e-4, collapsed). Answers are generated from the trainer's current 4-bit weights. Accuracy (%) after 200 steps.

**(a) Start from GPTQ-rounded weights, final format (FP8 scales)**

| method | start | seeds 1, 2, 3 | mean ± SE |
|---|---|---|---|
| ticker (carry starts as GPTQ's leftover) | 51.71 | 70.36, 71.57, 73.84 | 71.92 ± 1.02 |
| 4-bit + fp32 master copy (DeepSeek-V4 recipe), same start | 51.71 | 70.81, 72.93, 66.94 | 70.23 ± 1.75 |
| standard QAT (fp32 copy = original weights, round-to-nearest start) | 46.32 | 67.10, 61.94, 63.15 | 64.06 ± 1.56 |
| 16-bit RL, then rounded with GPTQ | — | 71.95, 69.67, 70.20 | 70.61 ± 0.69 |
| 16-bit RL, then rounded to nearest | — | 63.46, 62.02, 65.50 | 63.66 ± 1.01 |
| 16-bit RL, scored in 16-bit (6 seeds) | 54.66 | 72.93, 71.11, 72.86, 73.69, 72.63, 72.86 | 72.68 ± 0.35 |

Ticker minus other, paired by seed: fp32 master copy +1.69 ± 2.03; 16-bit RL then GPTQ +1.31 ± 1.23; 16-bit RL (6
seeds) −0.76 ± 1.08; standard QAT +7.86 ± 1.86.

**(b) Earlier setup: round-to-nearest start, first format (fp32 scales), 3 seeds**

| method | start | after 200 steps |
|---|---|---|
| ticker | 48.14 | 68.59 ± 0.58 |
| 4-bit + fp32 master copy | 48.14 | 66.57 ± 1.16 |
| 16-bit RL (scored in 16-bit) | | 72.30 ± 0.59 |

Ticker minus 16-bit RL: −3.7 (95% interval −5.2 to −2.2). Ticker minus fp32 copy: +2.0 (95% interval +0.5 to +3.6).

A LoRA baseline (trained in 16-bit, merged, rounded to 4-bit) went from 48.1 to 47.7: no 4-bit value changed.

Training state in this setup: 2.59 (ticker) vs 8.56 (fp32 copy) bytes per weight; peak GPU memory 29.89 vs 31.28 GB
(generation and activations dominate the peak at this size).

## 5. Full-parameter RL in 4 bits: Qwen3.5-4B, MATH (MATH-500 test)

200 RL steps, same recipe and learning rate as section 4 (not re-tuned at 4B), final format, one RTX PRO 6000
Blackwell (96 GB) per run, seeds 1–3. Within a seed all methods train on the same questions in the same order. Exam:
all 500 problems, greedy, scored on the final 4-bit model through a 4-bit kernel (exactly repeatable). 16-bit models
are scored through a 16-bit kernel that is not bit-exact: the same weights scored 73.6, 71.6 and 71.2 at the start.

Two waves:
- **Wave 3** (planned first): ticker and fp32 master copy both start from the pretrained model rounded to nearest;
  16-bit RL starts from the 16-bit model and is rounded afterwards.
- **Wave 3g** (planned after Wave 3's results, with its own criteria written before it ran): the ticker alone, started
  from GPTQ-rounded weights with the carry holding GPTQ's leftover, as in section 4(a). The fp32 copy was not rerun
  from this start: the rule written beforehand was to rerun it only if the ticker's mean reached 83.7.

| method | start | seeds 1, 2, 3 | mean ± SE | training bytes/weight |
|---|---|---|---|---|
| ticker, round-to-nearest start (Wave 3) | 68.8 | 82.2, 82.6, 80.2 | 81.67 ± 0.74 | 2.59 |
| ticker, GPTQ start (Wave 3g) | 70.2, 70.4, 70.4 | 81.4, 83.6, 84.6 | 83.20 ± 0.95 | 2.59 |
| 4-bit + fp32 master copy, round-to-nearest start (Wave 3) | 68.8 | 84.6, 82.4, 84.6 | 83.87 ± 0.73 | 8.56 |
| 16-bit RL, then rounded with GPTQ (Wave 3) | — | 84.0, 85.6, 84.4 | 84.67 ± 0.48 | 8 |
| 16-bit RL, then rounded to nearest (Wave 3) | — | 80.8, 84.8, 83.4 | 83.00 ± 1.17 | 8 |
| 16-bit RL, scored in 16-bit (Wave 3) | 73.6, 71.6, 71.2 | 84.0, 85.6, 84.6 | 84.73 ± 0.47 | 8 |

Mean exam accuracy over training (%), steps 0 / 50 / 100 / 150 / 200:
- ticker, round-to-nearest start: 68.8 / 78.5 / 80.1 / 80.8 / 81.7
- ticker, GPTQ start: 70.3 / 81.7 / 81.9 / 83.5 / 83.2
- fp32 copy, round-to-nearest start: 68.8 / 81.4 / 82.1 / 82.1 / 83.9
- 16-bit RL (16-bit exam): 72.1 / 81.7 / 84.4 / 84.5 / 84.7

Ticker minus other, paired by seed:
- same start (round to nearest), ticker vs fp32 copy: −2.20 ± 1.33;
- ticker (GPTQ start) vs 16-bit RL then GPTQ: −1.47 ± 0.85;
- ticker (GPTQ start) vs fp32 copy (round-to-nearest start; different starts): −0.67 ± 1.31;
- ticker (GPTQ start) vs ticker (round-to-nearest start): +1.53 ± 1.52.

Memory and time at 4B: training state 2.59 (ticker) vs 8.56 (fp32 copy) bytes per weight. In a pre-run test, the fp32
copy ran out of GPU memory on the 96 GB card at every memory setting tried; it was run with its master copy and
momentum kept in CPU memory (about 58 GB) and copied to the GPU per matrix. The ticker ran entirely on the GPU. 16-bit
RL fit on the GPU only at the smallest memory setting tried. Peak GPU memory is therefore not a like-for-like
comparison (ticker 79.3 GB; fp32 copy 72.6 GB plus CPU memory; 16-bit 76.3 GB). Seconds per RL step: ticker 51–60,
fp32 copy 53–69, 16-bit 51–53.

## 6. Memory and speed of one training step (Qwen3.5-0.8B, one T4, 2 × 1,024 tokens)

| setup | peak (GiB) | peak ÷ standard | seconds per step |
|---|---|---|---|
| standard: bf16 weights + fp32 master copy + fp32 AdamW | 11.74 | 1.00 | 6.3 |
| fp32 Muon | 10.33 | 0.88 | 7.3 |
| bf16 + random rounding, 8-bit momentum, no copy | 4.31 | 0.37 | 11.5 |
| ticker: 4-bit values, FP8 scales, 8-bit carry, 8-bit momentum | 3.74 | 0.318 | 13.5 |

The ticker's update runs as ordinary PyTorch operations (no fused kernel). Ticker ÷ bf16 + random rounding: 0.87 at
the peak, 0.91 between steps.

## 7. Every pass/fail line set before an experiment, and its outcome

| ID | criterion | result | outcome |
|---|---|---|---|
| P1a | ticker ≤ fp32 copy (Muon) + 0.03, each seed | +0.0011, +0.0006, +0.0023 | met |
| P1b | ticker at least 0.02 below naive rounding and ECO-Muon | 0.160, 0.037 | met |
| P1c | ticker below bf16 + random rounding rounded to 4-bit after training, each seed | 0.046, 0.049, 0.043 | met |
| P1d | ticker within 0.01 of the exact fp32 carry (Kahan) | +0.0012 | met |
| P1e | ticker below ECO-AdamW by > 2 SE, each seed | 0.079, 0.080, 0.080 | met |
| P2a | from scratch: ticker ≤ fp32 copy + 0.03, each seed | +0.0049, +0.0128, +0.0101 | met |
| P2c | from scratch: ticker below bf16 + random rounding rounded to 4-bit, by > 2 SD of the ticker's seeds | 1.132 (need 0.013) | met |
| GPTQ | every 16-bit model rounded with GPTQ above the ticker by > 2 SE | P1 +0.0091, +0.0122; P2 +0.0028 | not met |
| P3a | rank correlation of the paper's noise model with the gap ≥ 0.8 | 0.795 | not met |
| P3b | noise model predicts the smallest working carry | 12 bits predicted, 6 worked | not met |
| P3c | prediction, before any RL run, of the carry RL needs | 12 bits; RL ran 8 bits and trained | not borne out |
| W1a-P | 4-bit carry with hysteresis at most half the plain carry's gap | 15%, 10% | met |
| W1b | ticker below round-to-nearest ECO-AdamW by > 2 SE, each seed | 0.022, 0.021, 0.021 | met |
| W1c | final format ≤ fp32 copy + 0.03, each seed | +0.0021, +0.0023, +0.0041 | met |
| W1-G | gate: the GPU setup reproduces earlier losses within 0.002 | −0.0001 | met |
| W1d-P | 4- and 6-bit carries ≤ fp32 copy + 0.03, each seed | 4-bit +0.0207, 6-bit +0.0083 | met |
| W1d-T | a 4- or 6-bit carry within 0.010 of the fp32 copy | 4-bit +0.0207, 6-bit +0.0083 | 6-bit met, 4-bit not met |
| W1e-A/B | ticker below tuned ECO-Muon (both roundings), each seed | 0.032, 0.035 | met |
| W1e-F | tuned ECO-Muon closer to the never-trained control than to the ticker | −0.0028 vs +0.0320 | met |
| M1-a/b/c | side test: masking part of the update helps the ticker | the mask helped the fp32 copy only | not met |
| W3a-B/F | ticker below bf16 (nearest) and FP8 master copies, each seed | 0.0100, 0.0427 | met |
| W3a-S | mean (ticker − bf16 copy with random rounding) ≤ +0.005 | −0.0031 | met |
| P5a | RL 0.8B: ticker − 16-bit RL, 95% lower end above −4 points | −3.7 [−5.2, −2.2] | not met |
| P5b | RL 0.8B: ticker gains ≥ 5 points over its 4-bit start, 95% interval above 0 | +20.4 [+18.0, +22.9] | met |
| P5d | RL 0.8B: ticker − fp32 master copy, 95% lower end above −3 | +2.0 [+0.5, +3.6] | met |
| W2-G | gate: 16-bit RL repeats P5 within 2 points | −2.27; wave stopped, W2-A to C not run | not met |
| W2b-A/A+/C | RL 0.8B, first GPTQ start (1 seed; the 4-bit arms barely moved) | −15.0, −17.1; W2b-B undecided | not met |
| W2c-G | gate: 4-bit values move in a 3-step test | wave stopped; W2c-A to D not run | not met |
| W2d-G | gate: start and settings as planned, values move | | met |
| W2d-A | RL 0.8B, GPTQ start: ticker − (16-bit RL + GPTQ), mean − 2 SE above −2 | +1.31 ± 1.23 | met |
| W2d-A+ | the same, above 0 (stretch) | +1.31 ± 1.23 | not met |
| W2d-B | ticker − fp32 master copy, above −3 | +1.69 ± 2.03 | met |
| W2d-C | ticker − 16-bit RL (6 seeds), above −4 | −0.76 ± 1.08 | met |
| W2d-D | ticker − standard QAT, above 0 | +7.86 ± 1.86 | met |
| W3-A | RL 4B, round-to-nearest start: ticker − (16-bit RL + GPTQ), above −2 | −3.00 ± 0.69 | not met |
| W3-B | ticker − fp32 master copy (same start), above −3 | −2.20 ± 1.33 | not met |
| W3-C | ticker − 16-bit RL, above −4 | −3.07 ± 0.75 | not met |
| W3k, W3t, W3u, W3s | 4B setup checks: the 4-bit generator loads and matches the trainer; runs, fits, time | 4-bit generator speed (line 1.3× of 16-bit) not met; first memory test not met, second met; some W3u lines not run | mixed |
| W3g-A | RL 4B, GPTQ start: ticker − (16-bit RL + GPTQ), above −2 | −1.47 ± 0.85 | not met |
| W3g-C | ticker − 16-bit RL, above −4 | −1.53 ± 0.79 | met |
| W3g-S | ticker from GPTQ start − ticker from round-to-nearest start, above 0 | +1.53 ± 1.52 | not met |
| P6a | ticker's peak memory ≤ 0.35 × the standard setup's | 0.318 | met |

For the RL rows (W2d, W3, W3g), "above T" means mean difference − 2 × SE > T. Wave 3's analysis script was written after its
runs ended (the criteria were fixed before). The authors changed one scoring rule during Wave 3g, before its
criteria were computed: a run whose summary file failed to write after it finished all 200 steps and its final exam
counts as finished, as the written rule's wording ("stops before step 200") already implied.
