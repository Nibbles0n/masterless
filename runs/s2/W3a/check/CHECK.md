# W3a CPU check (2026-12-04, before any GPU run)

`s2f_gpt2.py` against `s2e_gpt2.py`, every logged number and the final per-window losses compared by `compare.py`
(script name and timings left out):

- Small model (2 layers, width 128, from scratch, 8 steps): `q4_float_copy_f8`, `q4_t8_m8_f8`, `bf16_sr_m8` identical.
- Pretrained GPT-2 small (6 steps of 2 × 128 tokens): `q4_float_copy_f8`, `bf16_sr_m8` identical. `q4_t8_m8_f8` ran
  out of this machine's memory in both scripts (its eager update makes several 340 MB temporaries); its code path is
  unchanged (`diff s2e_gpt2.py s2f_gpt2.py` changes only the docstring, the script name and three conditions that
  add the new stores), and it is identical on the small model.
- New arms, pretrained, 6 steps: all three run and pass their final format check (bf16 masters are bf16 values; the
  FP8 master is E4M3 values times power-of-two block scales). Bytes per weight 3.0312, 3.0312, 2.0938.
- FP8 random rounding alone: output always on the E4M3 grid, only ever one of the two neighbours, exact values kept,
  the mean over 400 draws matches the input (median relative error 0.001).
- Not checked here: the compiled path (no C++ compiler on this machine). The job's first step runs each new arm
  compiled for 20 steps on the A100 and stops if any fails.

## Amendment checks (2026-12-04, still before any GPU run)

- New arm `q4_float_copy_m8_f8` added to `s2f_gpt2.py` (one arm line and its docstring line). It runs on the small
  model (`m8/`).
- True QAT: `qat_test.py`, output in `qat_test.out`. All five master-copy arms pass at every step: the forward weights
  are on the 4-bit grid (largest code distance 4.8e-7, from fp32 rounding of code × scale) and are exactly what each
  matrix multiply receives (difference 0); the master's gradient is non-zero and equals the 4-bit weights' gradient;
  the master moves and stays in its format.
- Old arms after the edit, small model: `q4_float_copy_f8` and `bf16_sr_m8` identical to `s2e_gpt2.py`. `q4_t8_m8_f8`
  differed slightly from step 4 when three CPU runs shared the machine. Run one at a time (`t_e1`, `t_e2`, `t_f1`,
  `t_f2`), s2e against s2e, s2f against s2f and s2e against s2f, all four are identical. So the difference was CPU
  run-to-run variation under load, not the code.

## First A100 start (2026-12-04 21:08–21:13 UTC): stopped at the GPU check, fixed

- `q4_bf16copy_m8`, compiled, 20 steps: trained normally, then the final format check failed ("a master left bf16").
  `torch.compile` fuses the update and is allowed to keep the intermediate in fp32, dropping the
  `.to(bfloat16).float()` round trip. The CPU runs are not compiled, so they could not show this.
- Fix: `round_bf16_rtn` rounds to the nearest bf16 (ties to even) with integer operations on the bits, which the
  compiler cannot drop. It equals `x.to(torch.bfloat16).float()` on 6.5 M test values (all exponents, exact ties,
  near-ties) and on 373 M values made from GPT-2's own weights with Muon-sized steps: 0 differences.
- CPU, pretrained, 6 steps (`p_fix/`, `p_fix2/`, `p_oldcast/`): the fixed script twice, and the old cast swapped in
  from outside the script, all three identical. The earlier `p_new/` run differs from them from step 3 (in the
  fourth or fifth digit); like the ticker case above, that was CPU run-to-run variation under the conditions at the
  time, since the old cast reproduces the fix exactly today.
- `qat_test.py` again ALL PASS after the fix (`qat_test_fix.out`).
- The GPU check in `jobW3a.sh` now runs all four new arms and then stops if any failed, so one failure cannot hide
  another. Not checked here: the compiled path of `q4_bf16copy_sr_m8` and `q4_fp8copy_sr_m8` (already integer or
  exact power-of-two arithmetic); the GPU check covers them.
