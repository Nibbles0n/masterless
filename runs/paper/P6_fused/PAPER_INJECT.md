# Paper Injection Notes: P6 Fused Triton Kernels

Exact numbers and file locations to update Table 7, Section 4.4 / Section 6 / Appendix (`app:memory`), and `paper/NUMBERS.md`. No paper prose is drafted here.

## 1. Drop-In LaTeX Table

Standalone table ready for `\input{tables/tab_memory_fused}`:
- `paper/icml/tables/tab_memory_fused.tex`
- Source JSONs: `runs/paper/P6_fused/t4_summary.json`, `runs/paper/P6_fused/equiv_t4.json`, `runs/paper/P6_memory.json` (for 2B standard OOM).

## 2. Authoritative Numbers Summary (Tesla T4, `torch 2.14.1+cu130`, `triton 3.8.0`)

### Qwen3.5-0.8B (`batch 2 × 1024`, mean over steps 2–4)
| Method | Peak (GiB) | State (GiB) | Peak / std | Unfused (s) | Fused (s) | Fused / std |
|---|---:|---:|---:|---:|---:|---:|
| standard (bf16 + fp32 copy + AdamW) | 11.74 | 9.83 | 1.000 | 6.35 | — | 1.00 |
| float Muon | 10.33 | 6.55 | 0.880 | 7.52 | — | 1.18 |
| bf16-SR (8-bit momentum) | 4.31 | 2.40 | 0.367 | 11.63 | 7.44 | 1.17 |
| bf16-SR (layer by layer) | 3.95 | 2.40 | 0.337 | 11.47 | 7.49 | 1.18 |
| **ticker (layer by layer)** | **3.74** | **2.18** | **0.318** | 12.56 | **7.65** | **1.20** |
| ticker (frozen) | 3.74 | 2.18 | 0.318 | 8.04 | 6.03 | 0.95 |

### Qwen3.5-2B (`batch 2 × 1024`, mean over steps 2–4)
- standard: OOM at 14.41 GiB (from `runs/paper/P6_memory.json`)
- ticker unfused: peak **8.34 GiB**, steady **5.25 GiB**, **30.02 s/step**
- ticker fused: peak **8.34 GiB**, steady **5.25 GiB**, **18.58 s/step** (**1.62×** speedup)

### Key Ratios & Breakdown (0.8B)
- Fused ticker speedup vs unfused ticker: **1.64×** (`12.56 → 7.65 s`)
- Fused ticker vs standard: **0.318×** peak (`3.74 / 11.74 GiB`), **1.20×** step time (`7.65 / 6.35 s`)
- Fused ticker vs float Muon: **0.362×** peak (`3.74 / 10.33 GiB`), **1.02×** step time (`7.65 / 7.52 s`, +0.13 s)
- Fused ticker vs fused layerwise bf16-SR: **0.945×** peak (`3.74 / 3.95 GiB`), **1.02×** step time (`7.65 / 7.49 s`, +0.16 s)
- Fused ticker vs fused non-layerwise bf16-SR: **0.867×** peak (`3.74 / 4.31 GiB`), **1.03×** step time (`7.65 / 7.44 s`)
- Layer update time (`d` → `d_fused`): **3.99 s → 0.78 s** (of which Newton–Schulz fp16 is **0.72 s** = **92.1%**)
- Non-NS custom ops (`dequant` + `momentum` + `ticker_round` + `AdamW8bit`):
  - 0.8B: **5.34 s → 0.10 s** (**54×** faster; **1.3%** of step): dequant `0.339 → 0.021 s`, momentum `1.278 → 0.018 s`, ticker round `2.049 → 0.044 s`, AdamW8bit `1.675 → 0.016 s`
  - 2B: **13.18 s → 0.26 s** (**52×** faster; **1.4%** of step): dequant `0.914 → 0.053 s`, momentum `3.501 → 0.051 s`, ticker round `5.599 → 0.120 s`, AdamW8bit `3.170 → 0.032 s` (NS `3.31 s` = **95.1%** of 3.48 s layer update)
- Equivalence (`runs/paper/P6_fused/equiv_t4.json`): **175 / 175** checks **bit-exact** (0 mismatches across `lowbias32` RNG, dequant, 8-bit momentum, FP8/fp32 ticker round with 4/6/8/12-bit carry, 8-bit AdamW, `sr_sub_bf16`, and 15-step trajectories with `max_loss_diff = 0.0`).

## 3. Exact Spots to Update

1. **`paper/NUMBERS.md`:**
   - **Section 5.6 (lines 109–116):** replace or extend the 4-row table with the fused T4 timings (`6.35 / 7.52 / 7.44 (11.63 unfused) / 7.49 (11.47) / 7.65 (12.56)` s/step; same peak memory `11.74 / 10.33 / 4.31 / 3.95 / 3.74 GiB`), citing `[runs/paper/P6_fused/t4_summary.json, equiv_t4.json]`.
   - **Section 6 (line 121):** currently says `"Step about 2× slower than standard (13.5 vs 6.3 s), no fused kernel."` → update to **1.20×** standard (**7.65 vs 6.35 s**), **1.02×** float Muon (**7.52 s**), and **1.02×** fused layerwise bf16-SR (**7.49 s**) with bit-exact fused Triton kernels (`0/175` diffs).
2. **`paper/icml/sections/4_method.tex` (lines 30–32, Section 4.4 / memory summary):**
   - Alongside `0.318` peak memory, note fused Triton step time is **1.20×** standard / **1.02×** float Muon (`7.65` vs `6.35` / `7.52` s on T4) with bit-exact equivalence (`175/175` checks, `0` diffs).
3. **`paper/icml/sections/6_discussion.tex` (line 14):**
   - Currently notes `"the packed kernel is measured for memory only, and is slower unfused, +35% on a T4"` → update to fused Triton results: **+20%** over standard AdamW (`7.65` vs `6.35` s), **+1.7%** over float Muon (`7.52` s), **+2.1%** over fused layerwise bf16-SR (`7.49` s); non-NS ticker overhead is **0.10 s** (1.3% of step). Note remaining caveat: custom 4-bit Tensor Core GEMMs were not implemented (`F.linear` on dequantized bf16 weights).
4. **`paper/icml/sections/A_appendix.tex` (line 20–21, `\label{app:memory}`, Table 7 / Appendix F):**
   - Replace/update Table 7 with `\input{tables/tab_memory_fused}` (which keeps peak/state memory identical to P6 and reports both unfused and fused step times for 0.8B and 2B, plus fair fused bf16-SR rows).
   - Reference `runs/paper/P6_fused/equiv_t4.json` for bit-exact verification (175/175, 0 diffs) justifying that prior accuracy numbers require no reruns.
5. **`paper/main.tex` (legacy draft, lines 709–738):**
   - Same numeric updates if the legacy draft is still maintained (`tab:p6` + line 737 `4.8 s / 13.5 s` → fused `0.78 s` layer update (`0.72 s` NS) / `7.65 s` step; 2B `18.58 s` vs `30.02 s`).
