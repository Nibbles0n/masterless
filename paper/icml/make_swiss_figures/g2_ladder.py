"""G2 Round 3 — True ICML 1-Column Swiss Publication Figure.

Built to ICML/NeurIPS/COLM main-conference standards:
  - Exact 1-column width (3.25 x 2.18 in = 234 x 157 pt, crisp 3:2 proportion).
  - No blog-style title inside the 1-panel plot (title/details belong in the LaTeX caption).
  - Strictly TWO series colors: Mature Prussian Cobalt (#1F4E8C) for all carry points/labels,
    and one consistent Cool Slate (#475569) for all master-copy points/labels.
  - Uniform calm Lato Regular typography: 7.0 pt for all point labels & ticks,
    7.5 pt for the two axis labels (zero bold shouting, uniform marker sizes).
  - Zero redundant key, zero arrows/brackets, zero 'lower-left is better' hand-holding.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import C, ROOT, load, mse  # noqa: E402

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

FS_AXIS = 7.5     # Regular: x & y axis labels (one quiet notch below 9 pt ICML caption)
FS_LABEL = 7.0    # Regular: all point labels and axis ticks (strict ICML >= 7 pt floor)

# Strictly TWO series colors + quiet structural grey
BLUE = C["blue"]          # #1F4E8C  all Carry / Ticker points, line, labels
GREY = "#475569"          # single consistent slate for all master-copy points, line, labels
AXIS_INK = "#334155"      # calm axis titles (not heavy black)
TICK_COL = "#64748B"      # tick numbers
SPINE_COL = "#CBD5E1"     # left & bottom spines + zero dashed line
GRID_COL = "#EEF1F5"      # subtle horizontal gridlines

# ---- load verified data from JSONs ----------------------------------------
w3a = load("runs/s2/W3a/w3a_summary.json")
w1 = load("runs/s2/w1_summary.json")

def w1d_stats(key):
    rows = w1["W1d"][key]["rows"]
    m, se = mse([r["final"] for r in rows])
    return float(rows[0]["bytes"]), m, se

b4, l4, se4 = w1d_stats("4")
b6, l6, se6 = w1d_stats("6")
tk = w3a["runs"]["ticker"]
bt, lt, set_ = float(tk["bytes_a"]), float(tk["mean"][0]), float(tk["mean"][1])

fp8 = w3a["runs"]["fp8copy_sr"]
bf_sr = w3a["runs"]["bf16copy_sr"]
bf_rtn = w3a["runs"]["bf16copy"]
fc8 = w3a["runs"]["float_copy_m8"]
fc = w3a["runs"]["float_copy"]
fc_mean = float(fc["mean"][0])

def d(val):
    return float(val) - fc_mean

copy_xs = [float(fp8["bytes_a"]), float(bf_sr["bytes_a"]), float(fc8["bytes_a"]), float(fc["bytes_a"])]
copy_ys = [d(fp8["mean"][0]), d(bf_sr["mean"][0]), d(fc8["mean"][0]), d(fc["mean"][0])]
copy_ses = [float(fp8["mean"][1]), float(bf_sr["mean"][1]), float(fc8["mean"][1]), float(fc["mean"][1])]

carry_xs = [b4, b6, bt]
carry_ys = [d(l4), d(l6), d(lt)]
carry_ses = [se4, se6, set_]

bf_rtn_x = float(bf_rtn["bytes_a"])
bf_rtn_y = d(bf_rtn["mean"][0])
bf_rtn_se = float(bf_rtn["mean"][1])

# ---- exact ICML 1-column canvas (3.25 x 2.18 in, clean 3:2 proportion) ----
WD, HT = 3.25, 2.18
fig = plt.figure(figsize=(WD, HT), dpi=300)

left_in, bottom_in, right_in, top_in = 0.54, 0.39, 0.08, 0.08
ax = fig.add_axes([
    left_in / WD,
    bottom_in / HT,
    (WD - left_in - right_in) / WD,
    (HT - bottom_in - top_in) / HT,
])

ax.set_facecolor(C["white"])
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color(SPINE_COL)
ax.spines["bottom"].set_color(SPINE_COL)
ax.spines["left"].set_linewidth(0.65)
ax.spines["bottom"].set_linewidth(0.65)

# Subtle horizontal gridlines + zero baseline
ax.grid(axis="y", color=GRID_COL, linewidth=0.55, zorder=0)
ax.axhline(0.0, color=SPINE_COL, linewidth=0.75, linestyle=(0, (3, 2.2)), zorder=1)

# Master-copy frontier (dashed cool slate)
ax.plot(copy_xs, copy_ys, color=GREY, linewidth=1.1, linestyle=(0, (3.2, 2.2)), zorder=2)

# Carry frontier (solid Mature Prussian Cobalt)
ax.plot(carry_xs, carry_ys, color=BLUE, linewidth=1.6, zorder=3, solid_capstyle="butt")

# Uniform refined marker size across all points (nothing oversized)
MS = 4.0

# Master-copy points (uniform grey circles + square for fp32 copy reference)
for x, y, se in zip(copy_xs[:-1], copy_ys[:-1], copy_ses[:-1]):
    ax.errorbar(
        [x], [y], yerr=[se], fmt="o", color=GREY,
        markersize=MS, markeredgecolor=C["white"], markeredgewidth=0.55,
        ecolor=GREY, elinewidth=0.75, capsize=1.5, zorder=4,
    )

# Hollow bf16 (RTN) — same grey, hollow fill distinguishes RTN from SR
ax.errorbar(
    [bf_rtn_x], [bf_rtn_y], yerr=[bf_rtn_se], fmt="o",
    markerfacecolor=C["white"], markeredgecolor=GREY, markeredgewidth=0.95,
    ecolor=GREY, markersize=MS, elinewidth=0.75, capsize=1.5, zorder=4,
)

# fp32 copy square at (8.00, 0.000) — same grey
ax.errorbar(
    [copy_xs[-1]], [copy_ys[-1]], yerr=[copy_ses[-1]], fmt="s", color=GREY,
    markersize=MS, markeredgecolor=C["white"], markeredgewidth=0.55,
    ecolor=GREY, elinewidth=0.75, capsize=1.5, zorder=4,
)

# Carry points — uniform cobalt circles (4-bit, 6-bit, 8-bit Ticker)
for x, y, se in zip(carry_xs, carry_ys, carry_ses):
    ax.errorbar(
        [x], [y], yerr=[se], fmt="o", color=BLUE,
        markersize=MS, markeredgecolor=C["white"], markeredgewidth=0.55,
        ecolor=BLUE, elinewidth=0.8, capsize=1.5, zorder=5,
    )

# ---- Uniform, calm direct point labels (ALL 7.0 pt Regular, 2 colors only)
# Carry curve (Cobalt)
ax.text(b4 * 0.945, d(l4), "4-bit carry",
        ha="right", va="center", fontsize=FS_LABEL, color=BLUE)
ax.text(b6 * 0.945, d(l6) + 0.0005, "6-bit carry",
        ha="right", va="center", fontsize=FS_LABEL, color=BLUE)
ax.text(bt * 0.940, d(lt) + 0.0002, "Ticker (8-bit)",
        ha="right", va="center", fontsize=FS_LABEL, color=BLUE)

# Master-copy curve (Single consistent Cool Slate)
ax.text(copy_xs[0] * 1.055, copy_ys[0], "FP8 copy (SR)",
        ha="left", va="center", fontsize=FS_LABEL, color=GREY)
ax.text(bf_rtn_x * 1.055, bf_rtn_y + 0.0008, "bf16 (RTN)",
        ha="left", va="center", fontsize=FS_LABEL, color=GREY)
ax.text(copy_xs[1] * 1.055, copy_ys[1] + 0.0010, "bf16 (SR)",
        ha="left", va="bottom", fontsize=FS_LABEL, color=GREY)
ax.text(copy_xs[2] * 0.96, 0.0046, "fp32 +\n8-bit mom.",
        ha="left", va="bottom", fontsize=FS_LABEL, color=GREY, linespacing=1.15)
ax.text(copy_xs[3] * 1.02, 0.0046, "fp32\ncopy",
        ha="right", va="bottom", fontsize=FS_LABEL, color=GREY, linespacing=1.15)

# ---- Axes scales, ticks, labels -------------------------------------------
ax.set_xscale("log")
ax.set_xlim(1.38, 9.05)
ax.set_ylim(-0.0032, 0.0485)

ax.xaxis.set_major_locator(FixedLocator([2.0, 2.5, 3.0, 5.0, 8.0]))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "2.5" if abs(v - 2.5) < 0.05 else f"{int(round(v))}"))
ax.xaxis.set_minor_locator(NullLocator())

ax.yaxis.set_major_locator(FixedLocator([0.0, 0.01, 0.02, 0.03, 0.04]))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0.00" if abs(v) < 1e-6 else f"+{v:.2f}"))
ax.yaxis.set_minor_locator(NullLocator())

ax.tick_params(axis="both", which="major", labelsize=FS_LABEL, colors=TICK_COL,
               length=2.6, width=0.6, pad=3.0)
ax.set_xlabel("Training state (bytes/weight, log scale)",
              fontsize=FS_AXIS, color=AXIS_INK, labelpad=4.0)
ax.set_ylabel("Val loss above fp32 copy",
              fontsize=FS_AXIS, color=AXIS_INK, labelpad=4.0)

# ---- save exact 1:1 vector PDF + 300-DPI PNG ------------------------------
out_dir = os.path.join(ROOT, "paper", "figures_v2", "round11")
os.makedirs(out_dir, exist_ok=True)
pdf_path = os.path.join(out_dir, "r11_g2_icml.pdf")
png_path = os.path.join(out_dir, "r11_g2_icml.png")
fig.savefig(pdf_path)
fig.savefig(png_path, dpi=300)
plt.close(fig)
print(f"Saved {pdf_path} and {png_path}")
