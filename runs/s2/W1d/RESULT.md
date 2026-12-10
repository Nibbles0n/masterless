# W1d: tuned hysteresis, a cheaper final format

Script `s2b_gpt2.py` (a copy of `s2_gpt2.py` with the band knob; band 1 and band 0 reproduce W1a's `hys` and `cur` bit for
bit on the CPU). All on one A100 40GB, torch 2.14.1. Knob: a weight ticks only once its target is r × W1a's band past
the rounding line (`hysx{r}`); `_soft{P}`: each step a weight uses the plain line with probability P%.

## Sweep (10M tokens, seed 1; tuning, not evidence)
Float copy on this A100: lr 1e-3 3.31652 (flips 6.9e-4), lr 1e-4 3.34052 (flips 6.9e-5). Gap ± paired SE (flips).

| carry | setting | lr 1e-3 | lr 1e-4 | mean |
|---|---|---|---|---|
| 4-bit | band ½ | +0.00515 ± 0.00056 (4.7e-4) | +0.00090 ± 0.00030 (5.2e-5) | **+0.00302** |
| 4-bit | band 1 (W1a `hys`) | +0.00711 ± 0.00050 (2.9e-4) | +0.00561 ± 0.00027 (2.6e-5) | +0.00636 |
| 4-bit | band 2 | +0.00958 ± 0.00060 (1.4e-4) | +0.01169 ± 0.00034 (4.5e-6) | +0.01064 |
| 4-bit | band 3 | +0.01275 ± 0.00073 (8.1e-5) | +0.01349 ± 0.00038 (1.4e-6) | +0.01312 |
| 4-bit | band 1, soft 25 | +0.01231 ± 0.00070 (6.0e-3) | −0.00248 ± 0.00067 (5.6e-3) | +0.00491 |
| 4-bit | band 1, soft 50 | +0.01846 ± 0.00076 (1.1e-2) | +0.00531 ± 0.00080 (1.0e-2) | +0.01189 |
| 6-bit | band 0 (`cur`) | +0.00358 ± 0.00045 (4.1e-3) | −0.00161 ± 0.00033 (3.5e-3) | +0.00099 |
| 6-bit | band ½ | +0.00235 ± 0.00042 (4.8e-4) | +0.00034 ± 0.00024 (5.0e-5) | +0.00134 |
| 6-bit | band 1 | +0.00343 ± 0.00041 (3.4e-4) | +0.00327 ± 0.00021 (2.8e-5) | +0.00335 |
| 6-bit | band 1, soft 50 | +0.00204 ± 0.00046 (2.4e-3) | −0.00228 ± 0.00032 (2.0e-3) | **−0.00012** |

Selection rule (by script on the runtime): 4 bits → band ½ (`q4_t4_m8_hysx0.5`); 6 bits → band 1 soft 50
(`q4_t6_m8_hysx1_soft50`; no other 6-bit setting within 0.001 of it).

Frozen control (`q4_float_copy`, Muon lr 0: hidden weights never move): 3.35689, gap +0.0404 ± 0.0014 to the lr 1e-3
float copy and +0.0164 ± 0.0004 to the lr 1e-4 one. Everything an arm gains beyond these gaps comes from training the
hidden weights; W1a's `odd` at lr 1e-4 (+0.0148 on the T4) is almost exactly "frozen".

**Flip-rate prediction: FAILED.** At lr 1e-3 the best 4-bit setting flips 0.68 × the float copy's rate (within ×3,
as predicted); at lr 1e-4 the best (band 1 soft 25, gap −0.0025) flips 80 × the float copy's rate. So the flip rate
alone does not place a setting on a "U": at the slow rate, extra random flips (carry noise let through) helped, and
more so than matching the float copy's flips. The same pattern shows in 6-bit `cur` and 6-bit soft 50 at lr 1e-4.
Wider bands (2, 3) were worse at both rates, as expected.

## Long runs (100M tokens, Muon lr 1e-3, FP8 scales, seeds 1–3)
Gaps paired against P1's float copy (A100) of the same seed.

| format | bytes / weight | seed 1 | seed 2 | seed 3 | mean gap | W1d-P | W1d-T (≤ 0.010) |
|---|---|---|---|---|---|---|---|
| 4-bit carry, band ½ | 2.09 | 3.30713 | 3.30876 | 3.30866 | +0.0207 ± 0.0007 | PASS | **FAIL** |
| 6-bit carry, band 1 soft 50 | 2.34 (bit-packed) | 3.29397 | 3.29740 | 3.29621 | +0.0083 ± 0.0009 | PASS | **PASS** |
| *(W1c) 8-bit carry, plain* | 2.59 | 3.28938 | 3.29090 | 3.29072 | +0.0028 ± 0.0006 | | |

Per-seed gaps: 4-bit +0.0198, +0.0202, +0.0220; 6-bit +0.0066, +0.0088, +0.0096 (each ± ~0.0008). 0 carry
violations, 0 FP8 floor hits in every run.

**The narrow carries lose more with longer training.** At 10M tokens (lr 1e-3) the chosen 4-bit setting was +0.005
and the 6-bit +0.002; at 100M they are +0.021 and +0.008. The 8-bit carry goes from about 0 to +0.003. Short sweeps
understate the cost of a narrow carry by about 4×; a lower-bit study needs long runs.

Not tested: settings tuned at 100M tokens; a 6-bit carry stored one byte per carry (2.59 bytes, no gain over 8-bit);
seeds of the sweep; other model sizes.
