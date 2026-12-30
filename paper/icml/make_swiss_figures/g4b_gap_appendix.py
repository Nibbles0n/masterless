"""G4 Appendix (r23_g4_appendix_gap) — Gap to fp32 Copy Over Training (Clean Swiss Twin).

Visual twin to Main G4 (r23_g4_swiss):
  - Same-format FP8-scale fp32_copy_f8 baseline (3.2891) so every final gap (+0.019,
    +0.007, +0.001, +0.009 ± 0.002) matches Main G4 identically.
  - Same clean 2-column Swiss ledger on left ("bytes/weight" header, bold Cobalt
    "Ticker, 8-bit   2.59"), same titles "(a) GPT-2, 100M tokens" / "(b) 45M from
    scratch, 0.9B tokens", dropped "B" on right ticks, pure Lato [7.0, 7.5] pt.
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

FS_HDR = 7.5
FS_LBL = 7.0

BLUE = C["blue"]
BLUE_MD = "#6B8BB5"
BLUE_LT = "#A6BCD6"
SLATE = "#475569"
INK = "#141923"
AXIS_INK = "#334155"
TICK_COL = "#64748B"
SPINE_COL = "#CBD5E1"
GRID_COL = "#EEF1F5"

def load_mat(paths, min_step=200):
    curves = [dict(load(p)["evals"]) for p in paths]
    steps = sorted(k for k in set.intersection(*(set(c.keys()) for c in curves)) if k >= min_step)
    mat = np.array([[c[k] for k in steps] for c in curves], dtype=float)
    return np.array(steps, dtype=float), mat

TOK_GPT2 = 32768.0 / 1e6
st_g, mat_fc = load_mat(
    ["runs/s2/W1c/q4_float_copy_f8_lr0.001_s1.json",
     "runs/s2/W3a/q4_float_copy_f8_lr0.001_s2.json"], min_step=200
)
_, mat_t8 = load_mat([f"runs/s2/W1c/q4_t8_m8_f8_lr0.001_s{i}.json" for i in (1, 2, 3)], min_step=200)
_, mat_t6 = load_mat([f"runs/s2/W1d/q4_t6_m8_hysx1_soft50_f8_lr0.001_s{i}.json" for i in (1, 2, 3)], min_step=200)
_, mat_t4 = load_mat([f"runs/s2/W1d/q4_t4_m8_hysx0.5_f8_lr0.001_s{i}.json" for i in (1, 2, 3)], min_step=200)
toks_g = st_g * TOK_GPT2

fc_m = mat_fc.mean(axis=0)
def gap_stats(mat_arm):
    m_gap = mat_arm.mean(axis=0) - fc_m
    pdiff = mat_arm[:2] - mat_fc[:2]
    se_gap = pdiff.std(axis=0, ddof=1) / math.sqrt(2.0)
    return m_gap, se_gap

g4_m, g4_se = gap_stats(mat_t4)
g6_m, g6_se = gap_stats(mat_t6)
g8_m, g8_se = gap_stats(mat_t8)

st_p, mat_pt8 = load_mat([f"runs/paper/P2/q4_t8_m8_lr0.04_s{i}.json" for i in (1, 2, 3)], min_step=2000)
_, mat_pfc = load_mat([f"runs/paper/P2/q4_float_copy_lr0.04_s{i}.json" for i in (1, 2, 3)], min_step=2000)
toks_p = st_p / 27466.0 * 0.9
pair_p = mat_pt8 - mat_pfc
mean_b = pair_p.mean(axis=0)
se_b = pair_p.std(axis=0, ddof=1) / math.sqrt(3.0)

WD, HT = 6.75, 2.38
fig = plt.figure(figsize=(WD, HT), dpi=300)

left_in = 0.60
right_in = 0.14
mid_gap = 0.34
bot_in = 0.38
top_in = 0.28
panel_w = (WD - left_in - right_in - mid_gap) / 2.0
panel_h = HT - bot_in - top_in

ax1 = fig.add_axes([left_in / WD, bot_in / HT, panel_w / WD, panel_h / HT])
ax2 = fig.add_axes([(left_in + panel_w + mid_gap) / WD, bot_in / HT, panel_w / WD, panel_h / HT],
                   sharey=ax1)

for ax in (ax1, ax2):
    ax.set_facecolor(C["white"])
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COL)
    ax.spines["bottom"].set_color(SPINE_COL)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)

Y_LO, Y_HI = -0.0044, 0.0345
Y_TICKS = [0.000, 0.010, 0.020, 0.030]

# ---- LEFT: (a) GPT-2, 100M tokens ----
ax1.spines["bottom"].set_bounds(0.0, 100.0)
for yt in Y_TICKS[1:]:
    ax1.plot([0.0, 100.0], [yt, yt], color=GRID_COL, linewidth=0.55, zorder=0)
ax1.plot([0.0, 100.0], [0.0, 0.0], color=SLATE, linewidth=0.90, linestyle=(0, (3.0, 2.2)), zorder=1)

lx_name = 105.5
lx_num = 169.0
ax1.text(lx_num, 0.0268, "bytes/weight", ha="right", va="bottom",
         fontsize=FS_LBL, color=TICK_COL)
ax1.plot([lx_name, lx_num], [0.0258, 0.0258], color=GRID_COL, linewidth=0.65, zorder=1)

for (ys, ses, name, bw, line_col, txt_col, lw, fw, y_off) in [
    (g4_m, g4_se, "Ticker, 4-bit", "2.09", BLUE_LT, SLATE, 1.35, "regular",  0.0000),
    (g6_m, g6_se, "Ticker, 6-bit", "2.34", BLUE_MD, SLATE, 1.45, "regular",  0.0004),
    (g8_m, g8_se, "Ticker, 8-bit", "2.59", BLUE,    BLUE,  1.75, "regular", -0.0002),
]:
    ax1.fill_between(toks_g, ys - ses, ys + ses, color=line_col, alpha=0.15, lw=0, zorder=2)
    ax1.plot(toks_g, ys, color=line_col, linewidth=lw, zorder=3)
    ax1.plot(toks_g[-1], ys[-1], "o", ms=3.2, color=line_col, mec=C["white"], mew=0.45, zorder=4)
    ax1.text(lx_name, ys[-1] + y_off, name, ha="left", va="center",
             fontsize=FS_LBL, fontweight=fw, color=txt_col)
    ax1.text(lx_num, ys[-1] + y_off, bw, ha="right", va="center",
             fontsize=FS_LBL, fontweight=fw, color=txt_col)

ax1.text(2.5, -0.0012, "fp32 copy", ha="left", va="top", fontsize=FS_LBL, color=SLATE)
ax1.set_xlim(0.0, 172.0)
ax1.xaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
ax1.xaxis.set_minor_locator(NullLocator())
ax1.set_ylim(Y_LO, Y_HI)
ax1.yaxis.set_major_locator(FixedLocator(Y_TICKS))
ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0.000" if abs(v) < 1e-9 else f"+{v:.3f}"))
ax1.yaxis.set_minor_locator(NullLocator())
ax1.tick_params(axis="both", which="major", labelsize=FS_LBL, colors=TICK_COL,
                length=2.6, width=0.6, pad=2.8)
ax1.set_xlabel("Tokens (M)", fontsize=FS_HDR, color=AXIS_INK)
ax1.xaxis.set_label_coords(50.0 / 172.0, -0.15)
ax1.set_ylabel("Gap to fp32 (all runs still improving)", fontsize=FS_HDR, color=AXIS_INK, labelpad=5.0)
ax1.set_title("GPT-2, 100M tokens (FP8 scales)", loc="left", fontsize=FS_HDR,
              fontweight="regular", color=INK, pad=6.0)

# ---- RIGHT: (b) 45M from scratch, 0.9B tokens ----
end_m, end_se = float(mean_b[-1]), float(se_b[-1])
ax2.spines["bottom"].set_bounds(0.0, 0.90)
for yt in Y_TICKS[1:]:
    ax2.plot([0.0, 0.90], [yt, yt], color=GRID_COL, linewidth=0.55, zorder=0)
ax2.plot([0.0, 0.90], [0.0, 0.0], color=SLATE, linewidth=0.90, linestyle=(0, (3.0, 2.2)), zorder=1)

ax2.fill_between(toks_p, mean_b - se_b, mean_b + se_b, color=BLUE, alpha=0.14, lw=0, zorder=2)
ax2.plot(toks_p, mean_b, color=BLUE, linewidth=1.75, zorder=3)
ax2.errorbar([toks_p[-1]], [end_m], yerr=[end_se], fmt="o", color=BLUE, ms=3.6,
             mec=C["white"], mew=0.5, ecolor=BLUE, elinewidth=1.0, capsize=2.2, zorder=5)
ax2.text(toks_p[-1] + 0.036, end_m + 0.0024, "Ticker, 8-bit",
         ha="left", va="bottom", fontsize=FS_LBL, fontweight="regular", color=BLUE)
ax2.text(toks_p[-1] + 0.036, end_m + 0.0000, "2.78 B/wt",
         ha="left", va="center", fontsize=FS_LBL, color=SLATE)
ax2.text(toks_p[-1] + 0.036, end_m - 0.0024, f"+{end_m:.3f} ± {end_se:.3f}",
         ha="left", va="top", fontsize=FS_LBL, color=BLUE)
ax2.text(0.025, -0.0012, "fp32 copy", ha="left", va="top", fontsize=FS_LBL, color=SLATE)

ax2.set_xlim(0.0, 1.32)
ax2.xaxis.set_major_locator(FixedLocator([0.0, 0.3, 0.6, 0.9]))
ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:g}"))
ax2.xaxis.set_minor_locator(NullLocator())
ax2.tick_params(axis="x", which="major", labelsize=FS_LBL, colors=TICK_COL,
                length=2.6, width=0.6, pad=2.8)
ax2.tick_params(axis="y", which="major", labelleft=False, colors=SPINE_COL,
                length=2.4, width=0.6)
ax2.set_xlabel("Tokens (B)", fontsize=FS_HDR, color=AXIS_INK)
ax2.xaxis.set_label_coords(0.45 / 1.32, -0.15)
ax2.set_title("45M from scratch, 0.9B tokens (fp32 scales)", loc="left", fontsize=FS_HDR,
              fontweight="regular", color=INK, pad=6.0)

out_dir = os.path.join(ROOT, "paper", "figures_v2", "round23")
os.makedirs(out_dir, exist_ok=True)
pdf_path = os.path.join(out_dir, "r23_g4_appendix_gap.pdf")
png_path = os.path.join(out_dir, "r23_g4_appendix_gap.png")
fig.savefig(pdf_path)
fig.savefig(png_path, dpi=300)
plt.close(fig)
print(f"Saved {pdf_path} and {png_path}")
