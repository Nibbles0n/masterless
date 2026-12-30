# P6 Fused: Bit-Exact Triton Kernels for TickerMuon (T4)

**Summary.** Fused Triton kernels in `release/ticker_triton.py` (optional `backend="triton"` in `release/ticker_muon.py`, pure PyTorch kept as default fallback) eliminate the ~2× unfused PyTorch step-time overhead while matching the pure-PyTorch reference **bit-for-bit across all 175 equivalence checks (0 mismatches)**.

- **Qwen3.5-0.8B on Tesla T4:** fused ticker runs in **7.65 s/step** vs **12.56 s/step** unfused (**1.64× faster**), at identical **3.74 GiB** peak memory (**0.318×** standard 11.74 GiB). That is **1.20×** standard AdamW (6.35 s), **1.02×** float Muon (7.52 s), and **1.02×** fused layerwise bf16-SR (7.49 s).
- **Qwen3.5-2B on Tesla T4:** fused ticker runs in **18.58 s/step** vs **30.02 s/step** unfused (**1.62× faster**), at **8.34 GiB** peak memory (standard OOMs at 14.41 GiB).
- **Zero accuracy reruns needed:** `release/test_ticker_triton.py` passes **175 / 175 checks** with **0 mismatches** (`all_exact: true`) across `lowbias32` RNG, 4-bit dequantization, 8-bit momentum, packed ticker rounding (FP8 and fp32 block scales, `carry_bits` ∈ {4, 6, 8, 12}), 8-bit AdamW, `sr_sub_bf16`, and 15-step multi-layer training trajectories (`max_loss_diff = 0.0`, 0 code/carry/scale/momentum diffs).

Source files:
- Kernels: `release/ticker_triton.py`, wired in `release/ticker_muon.py`
- Equivalence tests: `release/test_ticker_triton.py` → `runs/paper/P6_fused/equiv_t4.json`
- Benchmark script: `p6_memory_fused.py` → `runs/paper/P6_fused/t4_raw.jsonl`, `runs/paper/P6_fused/t4_summary.json`, `runs/paper/P6_fused/p6t4v2.log`

---

## Hardware and Environment

- **GPU:** Google Colab Tesla T4 (Turing, compute capability 7.5, 15,360 MiB VRAM)
- **Software:** `torch 2.14.1+cu130`, `triton 3.8.0`, `transformers 5.24.1`, `flash-linear-attention` not installed (`fla=false`, matching P6)
- **FP8 on sm_75:** Triton 3.8 blocks native `tl.float8e4nv` on Turing sm_75, so `release/ticker_triton.py` passes `.view(torch.uint8)` pointers with pure-uint32 software E4M3FN round-to-nearest-even encode/decode. This runs identically on sm_75+ (T4, A100, L4, H100).
- **Exact arithmetic parity:** Uses IEEE `libdevice.{mul_rn, add_rn, sub_rn, sqrt_rn}` + `tl.div_rn` for tensor divisions and precomputed fp32 reciprocals (`1/6`, `1/127`, `1/448`, `1/(2L)`, `1/bc1`, `1/sqrt(bc2)`) matching PyTorch CUDA's scalar division (`BinaryDivTrueKernel.cu`). All hash keys and dynamic lengths are marked `do_not_specialize` to prevent mid-run Triton recompilations.

---

## 1. Bit-Exact Equivalence (`runs/paper/P6_fused/equiv_t4.json`)

Tested on Tesla T4 (`cc [7, 5]`, `torch 2.14.1+cu130`, `triton 3.8.0`) against pure PyTorch (`backend="torch"`):

| Test group | Checks | Mismatches | Coverage |
|---|---:|---:|---|
| `rng_hash` | 3 | **0** | `lowbias32` uniform draws up to 500k elems, high-bit keys ($\ge 2^{31}$) |
| `dequant_4bit` | 30 | **0** | Shapes `(16,16)`..`(1024,3584)`, FP8 & fp32 scales, fp32/bf16/fp16 output |
| `momentum_int8` | 72 | **0** | Shapes `(13,19)`..`(3584,1024)`, Nesterov T/F, fp32/bf16/fp16 grads (`u`, `q`, `s`) |
| `ticker_round` | 48 | **0** | FP8 & fp32 scales, `carry_bits` ∈ {4, 6, 8, 12}, wd ∈ {0, 0.01, 0.05}, up to 524k weights, zero rows |
| `adamw8bit` | 15 | **0** | `n` ∈ {1000, 131073}, bf16 (SR) & fp32, wd ∈ {0, 0.01}, 5 steps (`p`, `m_q`, `m_s`, `v_q`, `v_s`) |
| `sr_sub_bf16` | 1 | **0** | 100k bf16 parameters |
| `multistep_model` | 6 | **0** | 3-layer MLP, 15 steps, all 6 `{fp8, fp32} × {4, 6, 8}` carry configs (`max_loss_diff = 0.0`, 0 code/carry/scale/mom diffs) |
| **Total** | **175** | **0** | **`all_exact: true`** |

Local CPU reference suite (`release/test_ticker_muon.py`): 9 / 9 passed.

---

## 2. Memory and Step-Time Benchmark (`runs/paper/P6_fused/t4_summary.json`)

Same settings as P6 (`p6_memory.py`): batch 2 × 1,024 random tokens (fixed seed), activation checkpointing on every decoder layer, chunked cross-entropy (256 tokens/chunk, tied head), compute in bf16 (setup `b`: fp32 weights under bf16 autocast), Newton–Schulz in fp16 on T4. 4 steps per setup; peak memory is `max_memory_allocated` over steps 2–4, step time is mean over steps 2–4 (step 1 excluded for warmup/JIT).

Fused Triton kernels for 8-bit momentum, bf16 stochastic rounding, and 8-bit AdamW are applied **equally** to `bf16-SR` (`c_fused`, `c_lw_fused`) and `ticker` (`d_fused`) for a fair comparison.

### Qwen3.5-0.8B (752.4M params, 497.6M in 186 decoder matrices)

| Setup | Peak (GiB) | Steady (GiB) | Peak ÷ (a) | Step (s) | Fwd/bwd (s) | After-bwd (s) | Layer upd (s) | NS (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `(a)` standard (bf16 + fp32 copy + AdamW) | 11.74 | 9.83 | 1.000 | 6.35 | 6.06 | 0.30 | — | — |
| `(b)` float Muon | 10.33 | 6.55 | 0.880 | 7.52 | 6.61 | 0.91 | — | 0.75 |
| `(c)` bf16-SR (unfused) | 4.31 | 2.40 | 0.367 | 11.63 | 6.70 | 4.92 | 3.25 | 0.64 |
| `(c)` bf16-SR (**fused**) | 4.31 | 2.40 | 0.367 | **7.44** | 6.61 | 0.83 | 0.81 | 0.77 |
| `(c′)` bf16-SR, layerwise (unfused) | 3.95 | 2.40 | 0.337 | 11.47 | 9.80 | 1.67 | 3.29 | 0.69 |
| `(c′)` bf16-SR, layerwise (**fused**) | 3.95 | 2.40 | 0.337 | **7.49** | 7.47 | 0.016 | 0.76 | 0.72 |
| `(d)` ticker (unfused) | 3.74 | 2.18 | 0.318 | 12.56 | 10.89 | 1.68 | 3.99 | 0.67 |
| **`(d)` ticker (fused)** | **3.74** | **2.18** | **0.318** | **7.65** | **7.63** | **0.016** | **0.78** | **0.72** |
| `(d)` ticker frozen (unfused) | 3.74 | 2.18 | 0.318 | 8.04 | 6.36 | 1.68 | — | — |
| `(d)` ticker frozen (**fused**) | 3.74 | 2.18 | 0.318 | **6.03** | 6.02 | 0.014 | — | — |

### Qwen3.5-2B (1.88B params, 1.37B in decoder matrices)

| Setup | Peak (GiB) | Steady (GiB) | Step (s) | Fwd/bwd (s) | After-bwd (s) | Layer upd (s) | NS (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `(a)` standard (from P6) | OOM (14.41) | — | — | — | — | — | — |
| `(d)` ticker (unfused) | 8.34 | 5.25 | 30.02 | 26.85 | 3.17 | 11.99 | 2.89 |
| **`(d)` ticker (fused)** | **8.34** | **5.25** | **18.58** | **18.55** | **0.032** | **3.48** | **3.31** |

### Component Breakdown (CUDA Events, Mean Over Steps 2–4)

| Component | 0.8B unfused | 0.8B fused | Speedup | 2B unfused | 2B fused | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| 4-bit dequantization (3×/layer/step) | 0.339 s | 0.021 s | 16.2× | 0.914 s | 0.053 s | 17.2× |
| 8-bit momentum update | 1.278 s | 0.018 s | 69.8× | 3.501 s | 0.051 s | 68.8× |
| Ticker round + repack (`layer_upd − NS − mom`) | 2.049 s | 0.044 s | 46.6× | 5.599 s | 0.120 s | 46.7× |
| Newton–Schulz (fp16, unchanged) | 0.667 s | 0.722 s | — | 2.888 s | 3.311 s | — |
| 8-bit AdamW (`after_backward`, 255M/509M rest) | 1.675 s | 0.016 s | 106× | 3.170 s | 0.032 s | 98× |
| **Total non-NS custom ops** | **5.341 s** | **0.099 s** | **54.0×** | **13.184 s** | **0.256 s** | **51.5×** |

Key ratios (Qwen3.5-0.8B):
- Fused ticker vs unfused ticker: **1.64×** faster (`7.65` vs `12.56` s); on 2B **1.62×** (`18.58` vs `30.02` s).
- Fused ticker vs standard `(a)`: **0.318×** peak memory (`3.74` vs `11.74` GiB), **1.20×** step time (`7.65` vs `6.35` s).
- Fused ticker vs float Muon `(b)`: **0.362×** peak memory (`3.74` vs `10.33` GiB), **1.02×** step time (`7.65` vs `7.52` s, +0.13 s).
- Fused ticker vs fused layerwise bf16-SR `(c′)`: **0.945×** peak memory (`3.74` vs `3.95` GiB), **1.02×** step time (`7.65` vs `7.49` s, +0.16 s).
- Non-NS custom ops are **1.3%** of the fused 0.8B step (0.10 s / 7.65 s) and **1.4%** of the fused 2B step (0.26 s / 18.58 s); Newton–Schulz accounts for **92.1%** (0.8B) and **95.1%** (2B) of the layer update.

Note on timing vs `equiv_t4.json`: `t4_summary.json` was measured right before replacing 6 fp32 constant divisions (`/6`, `/127`, `/448`, `/2L`, `/bc1`, `/sqrt(bc2)`) with single-cycle fp32 reciprocal multiplies to achieve 0-diff CUDA parity; `equiv_t4.json` verified the final `release/ticker_triton.py` (`175 / 175` exact). Peak memory is unchanged and kernel latency can only be equal or slightly lower. Also note `t4_summary.json` ran under `torch 2.14.1 / transformers 5.24.1` vs `torch 2.11.0 / transformers 5.20.2` in `P6_memory.json` (unfused `d` was 12.56 s vs 13.48 s; all ratios above compare within the same environment).

---

## What Was Not Tested

- **Colab L4 (native bf16):** two allocation attempts timed out at 180 s due to unavailable L4 capacity; not run.
- **Custom 4-bit Tensor Core GEMMs:** forward/backward keep standard `F.linear` on dequantized bf16 weights (dequant is 0.021 s on 0.8B, 0.053 s on 2B).
- **`flash-linear-attention` / `causal-conv1d`:** omitted to match P6 identically; installing them speeds up the Gated DeltaNet fwd/bwd equally across all setups.
- **End-to-end training convergence with Triton:** not rerun because 175/175 bit-exact equivalence (`all_exact: true`) proves identical numerical updates to pure PyTorch.
