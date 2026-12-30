# Masterless Muon — Locked Swiss ICML Figures

All PDFs below are exact **1:1 ICML print-width vector PDFs** (embedded `Lato` Type 42 fonts, strictly `>= 7.0 pt`, zero `bbox_inches="tight"` rescaling). Use `\begin{figure}[t]` for `3.25 in` and `\begin{figure*}[t]` for `6.75 in` so LaTeX keeps exact 1:1 typography.

| File | Figure | Print Size | LaTeX Env | Suggested Placement | Generator Script |
|---|---|---:|---|---|---|
| `fig_method.pdf` | G1 — 3-method schematic (fp32 / ECO-Muon / Ticker) | `6.75 × 3.72 in` | `figure*` | Main (Method) | `make_swiss_figures/g1_method.py` |
| `fig1_ladder.pdf` | G2 — Matched-byte memory-vs-loss Pareto frontier | `3.25 × 2.18 in` | `figure` | Main (Intro / Results) | `make_swiss_figures/g2_ladder.py` |
| `fig2_mechanism.pdf` | G3 — Newton–Schulz dual quarter-circle mechanism | `6.75 × 3.45 in` | `figure*` | Main (Mechanism) | `make_swiss_figures/g3_mechanism.py` |
| `fig3_curves.pdf` | G4 — GPT-2 (100M) + 45M from-scratch loss curves | `6.75 × 2.74 in` | `figure*` | Main (Sec 5.1–5.2) | `make_swiss_figures/g4_curves.py` |
| `fig_carry_deadzone.pdf` | G5 — 4-bit dead zone V-curve + 10M→100M drift | `6.75 × 2.78 in` | `figure*` | Main (Sec 5.4) / Appendix | `make_swiss_figures/g5_carry_deadzone.py` |
| `fig4_rl.pdf` | G6 — Qwen3.5-0.8B RL on GSM8K + LoRA collapse | `6.75 × 2.52 in` | `figure*` | Main (Sec 5.3 RL) | `make_swiss_figures/g6_rl_08b.py` |
| `fig5_rl4b.pdf` | G7 — Qwen3.5-4B RL on MATH-500 + 96 GB GPU VRAM | `6.75 × 2.74 in` | `figure*` | Main (Sec 5.3 RL) | `make_swiss_figures/g7_rl_4b.py` |
| `gap_over_training.pdf` | G4b — Validation-loss gap over training | `6.75 × 2.38 in` | `figure*` | Appendix / Poster | `make_swiss_figures/g4b_gap_appendix.py` |
| `fig_t4_memory_speed.pdf` | G8 — T4 peak memory + fused Triton step time | `6.75 × 2.70 in` | `figure*` | Appendix / Poster | `make_swiss_figures/g8_t4_memory_speed.py` |
| `fig_state_bytes.pdf` | G9 — Per-weight state memory + RL 4-bit copy | `6.75 × 2.38 in` | `figure*` | Appendix / Poster | `make_swiss_figures/g9_state_bytes.py` |

To rebuild all 10 PDFs from raw run JSONs (or add 600-DPI poster PNGs):
```bash
python paper/icml/make_swiss_figures.py            # 1:1 paper PDFs
python paper/icml/make_swiss_figures.py --poster   # + 600-DPI PNGs in paper/icml/out/poster/
```
