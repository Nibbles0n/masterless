"""G4 Round 5 (r24_g4_swiss) — Symmetrical Swiss Twin Training Curves (ICML 2-Column).

Complete ground-up visual rethink to eliminate lopsidedness and clutter:
  1. Two 100% IDENTICAL, symmetrical plot boxes (2.76 in x 1.78 in each) — curves fill
     100% of BOTH panels with equal visual weight and generous Swiss margins.
  2. Eliminated the floating right-hand spreadsheet, brackets, leader wires, and
     box-inside-a-box inset!
  3. Left panel ("GPT-2, 100M tokens"): all 5 FP8-scale runs flow cleanly across the full
     width with quiet 1-word direct curve tags ("fp8 copy", "4-bit", "6-bit", "8-bit ≈ fp32")
     tucked naturally in open whitespace right beside each curve.
  4. Right panel ("45M from scratch, 0.9B tokens"): clean full-width loss curve (4.7 -> 3.9)
     showing Ticker 8-bit riding indistinguishably on top of fp32 copy across 0.9B tokens,
     with ONE calm two-line readout in the open upper-right whitespace
     ("8-bit Ticker tracks fp32 copy / final: 3.920 vs. 3.910 (+0.009 ± 0.002)").
  5. Unified single-row hairline-separated bottom key (matching locked G1 & locked G3!)
     giving exact line styles and bytes/weight in one crisp, balanced horizontal row.
  6. Exact ICML 2-column vector PDF (6.75 x 2.74 in = 486.00 x 197.28 pt), pure
     Lato-Regular Type 42 fonts strictly in [7.0, 7.5] pt (zero bold shouting).
"""
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import C, ROOT, load  # noqa: E402

# ---- pure Lato typography, Type 42 vector fonts ---------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Lato", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Lato",
    "mathtext.it": "Lato:italic",
    "mathtext.bf": "Lato:bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": C["white"],
})

FS_HDR = 7.5      # Regular: panel titles & axis titles
FS_LBL = 7.0      # Regular: all ticks, curve tags, key items (zero bold shouting)

# Locked semantic colors (harmonized with locked G1, G2, G3)
BLUE = C["blue"]          # #1F4E8C  Ticker, 8-bit (ours)
BLUE_MD = "#6B8BB5"       # Ticker, 6-bit
BLUE_LT = "#A6BCD6"       # Ticker, 4-bit
SLATE = "#475569"         # fp32 copy & calm text
SLATE_LT = "#94A3B8"      # fp8 copy baseline
INK = "#141923"           # panel titles & key primary ink
AXIS_INK = "#334155"      # axis titles
TICK_COL = "#64748B"      # tick numbers
SPINE_COL = "#CBD5E1"     # axis spines
GRID_COL = "#EEF1F5"      # subtle horizontal gridlines
RULE_COL = "#E2E8F0"      # hairline footer rule (matches locked G1 & G3)

def load_curves(paths, min_step=0):
    curves = [dict(load(p)["evals"]) for p in paths]
    steps = sorted(k for k in set.intersection(*(set(c.keys()) for c in curves)) if k >= min_step)
    mat = np.array([[c[k] for k in steps] for c in curves], dtype=float)
    mean = mat.mean(axis=0)
    se = mat.std(axis=0, ddof=1) / math.sqrt(len(paths)) if len(paths) > 1 else np.zeros(len(steps))
    return np.array(steps, dtype=float), mean, se

# ---- Load exact same-format FP8-scale GPT-2 curves (3.3M..100M tokens) ----
TOK_GPT2 = 32768.0 / 1e6
st_g, m_fc_g, se_fc_g = load_curves(
    ["runs/s2/W1c/q4_float_copy_f8_lr0.001_s1.json",
     "runs/s2/W3a/q4_float_copy_f8_lr0.001_s2.json"], min_step=100
)
_, m_t8_g, se_t8_g = load_curves(
    [f"runs/s2/W1c/q4_t8_m8_f8_lr0.001_s{i}.json" for i in (1, 2, 3)], min_step=100
)
_, m_t6_g, se_t6_g = load_curves(
    [f"runs/s2/W1d/q4_t6_m8_hysx1_soft50_f8_lr0.001_s{i}.json" for i in (1, 2, 3)], min_step=100
)
_, m_t4_g, se_t4_g = load_curves(
    [f"runs/s2/W1d/q4_t4_m8_hysx0.5_f8_lr0.001_s{i}.json" for i in (1, 2, 3)], min_step=100
)
_, m_fp8_g, se_fp8_g = load_curves(
    [f"runs/s2/W3a/q4_fp8copy_sr_m8_lr0.001_s{i}.json" for i in (1, 2, 3)], min_step=100
)
toks_g = st_g * TOK_GPT2

# ---- Load exact P2 45M from-scratch curves (0.07B..0.90B tokens) ----------
st_p, m_t8_p, se_t8_p = load_curves(
    [f"runs/paper/P2/q4_t8_m8_lr0.04_s{i}.json" for i in (1, 2, 3)], min_step=2000
)
_, m_fc_p, se_fc_p = load_curves(
    [f"runs/paper/P2/q4_float_copy_lr0.04_s{i}.json" for i in (1, 2, 3)], min_step=2000
)
toks_p = st_p / 27466.0 * 0.9

pair_end = np.array([
    dict(load(f"runs/paper/P2/q4_t8_m8_lr0.04_s{i}.json")["evals"])[27466]
    - dict(load(f"runs/paper/P2/q4_float_copy_lr0.04_s{i}.json")["evals"])[27466]
    for i in (1, 2, 3)
], dtype=float)
gap_p_m = float(pair_end.mean())
gap_p_se = float(pair_end.std(ddof=1) / math.sqrt(3.0))

# ---- exact ICML 2-column canvas (6.75 x 2.74 in = 486.00 x 197.28 pt) -----
WD, HT = 6.75, 2.74
fig = plt.figure(figsize=(WD, HT), dpi=300)

# Strictly symmetrical twin plot boxes (IDENTICAL width & height!)
left_in = 0.56
right_in = 0.20
mid_gap = 0.62     # generous clean air for right panel's y-ticks (3.9..4.7)
panel_w = (WD - left_in - right_in - mid_gap) / 2.0   # 2.685 in EACH!
bot_in = 0.72      # leaves room for Tokens label + sleek hairline footer key
top_in = 0.28
panel_h = HT - bot_in - top_in                        # 1.74 in EACH!

ax1 = fig.add_axes([left_in / WD, bot_in / HT, panel_w / WD, panel_h / HT])
ax2 = fig.add_axes([(left_in + panel_w + mid_gap) / WD, bot_in / HT, panel_w / WD, panel_h / HT])
ax_leg = fig.add_axes([left_in / WD, 0.06 / HT, (WD - left_in - right_in) / WD, 0.28 / HT])

for ax in (ax1, ax2):
    ax.set_facecolor(C["white"])
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COL)
    ax.spines["bottom"].set_color(SPINE_COL)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.grid(axis="y", color=GRID_COL, linewidth=0.55, zorder=0)

# ===========================================================================
# LEFT PANEL: GPT-2, 100M tokens (100% full-width plot!)
# ===========================================================================
ax1.fill_between(toks_g, m_fp8_g - se_fp8_g, m_fp8_g + se_fp8_g, color=SLATE_LT, alpha=0.14, lw=0, zorder=2)
ax1.plot(toks_g, m_fp8_g, color=SLATE_LT, linewidth=1.25, linestyle=(0, (3.2, 2.0)), zorder=3)

ax1.fill_between(toks_g, m_t4_g - se_t4_g, m_t4_g + se_t4_g, color=BLUE_LT, alpha=0.15, lw=0, zorder=2)
ax1.plot(toks_g, m_t4_g, color=BLUE_LT, linewidth=1.40, zorder=3)

ax1.fill_between(toks_g, m_t6_g - se_t6_g, m_t6_g + se_t6_g, color=BLUE_MD, alpha=0.14, lw=0, zorder=2)
ax1.plot(toks_g, m_t6_g, color=BLUE_MD, linewidth=1.50, zorder=3)

ax1.fill_between(toks_g, m_t8_g - se_t8_g, m_t8_g + se_t8_g, color=BLUE, alpha=0.14, lw=0, zorder=3)
ax1.plot(toks_g, m_t8_g, color=BLUE, linewidth=1.85, zorder=5)
# Thin crisp fp32 dashes drawn ON TOP so overlap reads cleanly
ax1.plot(toks_g, m_fc_g, color=SLATE, linewidth=0.95, linestyle=(0, (2.4, 1.8)), zorder=6)

# Quiet, minimal inline curve tags sitting effortlessly in open whitespace (zero wires!)
ax1.text(98.5, 3.3375, "fp8 copy", ha="right", va="bottom", fontsize=FS_LBL, color=SLATE)
ax1.text(98.5, 3.3125, "4-bit", ha="right", va="bottom", fontsize=FS_LBL, color=SLATE)
ax1.text(98.5, 3.2995, "6-bit", ha="right", va="bottom", fontsize=FS_LBL, color=SLATE)
ax1.text(72.0, 3.2855, "8-bit Ticker ≈ fp32 copy", ha="center", va="top", fontsize=FS_LBL, color=BLUE)

ax1.set_xlim(0.0, 102.0)
ax1.xaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
ax1.xaxis.set_minor_locator(NullLocator())
ax1.set_ylim(3.278, 3.360)
ax1.yaxis.set_major_locator(FixedLocator([3.29, 3.31, 3.33, 3.35]))
ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
ax1.yaxis.set_minor_locator(NullLocator())
ax1.tick_params(axis="both", which="major", labelsize=FS_LBL, colors=TICK_COL,
                length=2.6, width=0.6, pad=2.8)
ax1.set_xlabel("Tokens (M)", fontsize=FS_HDR, color=AXIS_INK, labelpad=3.5)
ax1.set_ylabel("Validation loss (cross-entropy)", fontsize=FS_HDR, color=AXIS_INK, labelpad=5.0)
ax1.set_title("GPT-2, 100M tokens (FP8 scales)", loc="left", fontsize=FS_HDR,
              fontweight="regular", color=INK, pad=6.0)

# ===========================================================================
# RIGHT PANEL: 45M from scratch, 0.9B tokens (100% full-width, ZERO inset!)
# ===========================================================================
ax2.fill_between(toks_p, m_t8_p - se_t8_p, m_t8_p + se_t8_p, color=BLUE, alpha=0.14, lw=0, zorder=2)
ax2.plot(toks_p, m_t8_p, color=BLUE, linewidth=1.85, zorder=5)
ax2.plot(toks_p, m_fc_p, color=SLATE, linewidth=0.95, linestyle=(0, (2.4, 1.8)), zorder=6)

# Calm, crisp readout tucked cleanly in the wide-open upper-right whitespace
ax2.text(0.89, 4.62, "8-bit Ticker (2.78 B/wt) tracks fp32 copy",
         ha="right", va="top", fontsize=FS_LBL, color=BLUE)
ax2.text(0.89, 4.53, f"final: {m_t8_p[-1]:.3f} vs. {m_fc_p[-1]:.3f} (+{gap_p_m:.3f} ± {gap_p_se:.3f})",
         ha="right", va="top", fontsize=FS_LBL, color=SLATE)

ax2.set_xlim(0.0, 0.92)
ax2.xaxis.set_major_locator(FixedLocator([0.0, 0.3, 0.6, 0.9]))
ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:g}"))
ax2.xaxis.set_minor_locator(NullLocator())
ax2.set_ylim(3.86, 4.74)
ax2.yaxis.set_major_locator(FixedLocator([3.9, 4.1, 4.3, 4.5, 4.7]))
ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
ax2.yaxis.set_minor_locator(NullLocator())
ax2.tick_params(axis="both", which="major", labelsize=FS_LBL, colors=TICK_COL,
                length=2.6, width=0.6, pad=2.8)
ax2.set_xlabel("Tokens (B)", fontsize=FS_HDR, color=AXIS_INK, labelpad=3.5)
ax2.set_title("45M from scratch, 0.9B tokens (fp32 scales)", loc="left", fontsize=FS_HDR,
              fontweight="regular", color=INK, pad=6.0)

# ===========================================================================
# SLEEK SINGLE-ROW BOTTOM KEY (matches locked G1 & G3 hairline footer!)
# ===========================================================================
ax_leg.set_facecolor(C["white"])
ax_leg.set_xlim(0.0, 1.0)
ax_leg.set_ylim(0.0, 1.0)
for sp in ax_leg.spines.values():
    sp.set_visible(False)
ax_leg.set_xticks([])
ax_leg.set_yticks([])

ax_leg.plot([0.0, 1.0], [0.88, 0.88], color=RULE_COL, linewidth=0.65)

# Five evenly distributed items spanning flush left-to-right across the grid
key_items = [
    (0.000, BLUE,     "-",            1.85, "8-bit Ticker (2.59 B/wt)", BLUE),
    (0.285, BLUE_MD,  "-",            1.50, "6-bit (2.34)",             SLATE),
    (0.455, BLUE_LT,  "-",            1.40, "4-bit (2.09)",             SLATE),
    (0.625, SLATE,    (0, (2.4, 1.8)), 1.05, "fp32 copy (8.0)",         SLATE),
    (0.835, SLATE_LT, (0, (3.2, 2.0)), 1.25, "fp8 copy (2.09)",         SLATE),
]
yk = 0.34
sw_len = 0.026
for x0, col, ls, lw, lbl, tcol in key_items:
    ax_leg.plot([x0, x0 + sw_len], [yk, yk], color=col, linestyle=ls, linewidth=lw,
                solid_capstyle="butt")
    ax_leg.text(x0 + sw_len + 0.011, yk, lbl, ha="left", va="center",
                fontsize=FS_LBL, color=tcol)

# ---- save exact 1:1 vector PDF + 300-DPI PNG ------------------------------
out_dir = os.path.join(ROOT, "paper", "figures_v2", "round24")
os.makedirs(out_dir, exist_ok=True)
pdf_path = os.path.join(out_dir, "r24_g4_swiss.pdf")
png_path = os.path.join(out_dir, "r24_g4_swiss.png")
fig.savefig(pdf_path)
fig.savefig(png_path, dpi=300)
plt.close(fig)
print(f"Saved {pdf_path} and {png_path}")
