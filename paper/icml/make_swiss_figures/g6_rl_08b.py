"""G6 Round 2 (r34_g6_swiss) — Qwen3.5-0.8B RL on GSM8K (Swiss ICML 2-Column).

Refinements from Malcolm's feedback:
  - Directional arrowheads (start -> final) on every trajectory so RL improvement reads
    unmistakably as motion/gain rather than a static range.
  - Dropped the heavy detached right-hand spreadsheet column that pulled visual mass right;
    concise final percentages sit right beside each final marker (error bars carry ±1 SE).
  - Replaced the 5-item redundant key with a minimal 2-item key encoding ONLY symbols not
    already stated on the rows (start -> final ±1 SE, LoRA merged to 4-bit), flush-aligned
    to the exact plot spine rail matching the panel title.
  - Exact ICML 2-column vector PDF (6.75 x 2.52 in = 486.00 x 181.44 pt), pure
    Lato-Regular Type 42 strictly [7.0, 7.5] pt.
"""
import os
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import C, ROOT, load, mse  # noqa: E402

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

BLUE = C["blue"]          # #1F4E8C  Ticker (ours)
RED = C["red"]            # #A82438  LoRA merge collapse
SLATE = "#475569"         # baselines
SLATE_MD = "#64748B"      # ticks & start values
SLATE_LT = "#94A3B8"      # faint guides / dashed tracks
INK = "#141923"           # title & key ink
AXIS_INK = "#334155"      # row & axis labels
SPINE_COL = "#CBD5E1"
GRID_COL = "#EEF1F5"
RULE_COL = "#E2E8F0"

# ---- Load verified data dynamically from repo JSONs -----------------------
w2d = load("runs/s2/W2d/w2d_summary.json")
p5 = load("runs/paper/P5main_summary.json")

arms = w2d["arms"]
starts = w2d["start"]

ref16 = arms["ref16"]       # 72.681 ± 0.347 (6 seeds)
a2bgptq = arms["a2bgptq"]   # 70.609 ± 0.687 (3 seeds)
c2d = arms["c2d"]           # 71.923 ± 1.022 (3 seeds)
d2d = arms["d2d"]           # 70.230 ± 1.753 (3 seeds)
e2d = arms["e2d"]           # 64.064 ± 1.556 (3 seeds)

start_float = starts["float"]["acc"] * 100.0
start_gptq = starts["gptq_f8"]["acc"] * 100.0
start_rtn = starts["rtn_f8"]["acc"] * 100.0

b_runs = [r for r in p5["runs"] if r["arm"] == "b"]
lora_start = st.mean(r["acc_start"] * 100.0 for r in b_runs)
lora_addon_seeds = [r["acc_end"] * 100.0 for r in b_runs]
lora_addon_mean, lora_addon_se = mse(lora_addon_seeds)
lora_merged_seeds = [r["lora_rounded"]["acc"] * 100.0 for r in b_runs if r["lora_rounded"] is not None]
lora_merged_mean, _ = mse(lora_merged_seeds)

# ---- Exact ICML 2-column canvas (6.75 x 2.52 in = 486.00 x 181.44 pt) ----
WD, HT = 6.75, 2.52
fig = plt.figure(figsize=(WD, HT), dpi=300)

left_in = 1.56
right_in = 0.14
bot_in = 0.68
top_in = 0.28
panel_w = WD - left_in - right_in
panel_h = HT - bot_in - top_in

ax = fig.add_axes([left_in / WD, bot_in / HT, panel_w / WD, panel_h / HT])
ax_leg = fig.add_axes([left_in / WD, 0.04 / HT, panel_w / WD, 0.24 / HT])

ax.set_facecolor(C["white"])
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color(SPINE_COL)
ax.spines["bottom"].set_color(SPINE_COL)
ax.spines["left"].set_linewidth(0.65)
ax.spines["bottom"].set_linewidth(0.65)
ax.grid(axis="x", color=GRID_COL, linewidth=0.55, zorder=0)

ys = [5.35, 4.40, 3.45, 2.50, 1.15, 0.12]
y_labels = [
    "16-bit RL (unrounded)",
    "16-bit RL then GPTQ",
    "Ticker (GPTQ start)",
    "fp32 copy (GPTQ start)",
    "Standard QAT (RTN start)",
    "4-bit + LoRA (RTN start)",
]

# Hairline separator dividing matched GPTQ/16-bit starts from unmatched RTN starts
y_sep = 1.82
ax.axhline(y_sep, color=RULE_COL, linewidth=0.70, zorder=1)
y_min, y_max = -0.62, 5.95
y_sep_fig = (bot_in + panel_h * (y_sep - y_min) / (y_max - y_min)) / HT
fig.lines.append(Line2D([0.10 / WD, left_in / WD], [y_sep_fig, y_sep_fig],
                        transform=fig.transFigure, color=RULE_COL, linewidth=0.70))

# Reference line at 16-bit RL then GPTQ (70.61%) + faint vertical guide from GPTQ start (51.7%)
ax.axvline(a2bgptq["mean"], color=SLATE_LT, linewidth=0.80, linestyle=(0, (3.0, 2.2)), zorder=1)
ax.plot([start_gptq, start_gptq], [ys[4] + 0.18, ys[2] - 0.18],
        color=SPINE_COL, linewidth=0.75, linestyle=(0, (1.8, 1.8)), zorder=1)


def draw_seeds(y0, seeds, col):
    n = len(seeds)
    if n == 3:
        offs = [-0.16, 0.0, 0.16]
    elif n == 2:
        offs = [-0.11, 0.11]
    elif n == 6:
        offs = [0.20, -0.20, 0.11, -0.09, 0.02, -0.15]
    else:
        offs = [0.0] * n
    for sx, dy in zip(seeds, offs):
        ax.plot(sx, y0 + dy, "o", ms=2.3, color=col, alpha=0.35, mew=0.0, zorder=3)


def draw_arrow(x0, x1, y0, col, lw=1.20, ls="-"):
    # Directional shaft + crisp arrowhead stopping cleanly just before the final dot
    ax.annotate(
        "", xy=(x1 - 0.55, y0), xytext=(x0 + 0.35, y0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22",
                        color=col, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0),
        zorder=3,
    )


# Row 1: 16-bit RL (unrounded)
y = ys[0]
draw_arrow(start_float, ref16["mean"], y, SLATE_LT, lw=1.10, ls=(0, (2.6, 1.8)))
draw_seeds(y, ref16["seeds"], SLATE)
ax.plot(start_float, y, "o", ms=4.0, mfc=C["white"], mec=SLATE, mew=1.05, zorder=4)
ax.errorbar([ref16["mean"]], [y], xerr=[ref16["se"]], fmt="s", ms=4.3,
            color=SLATE, ecolor=SLATE, elinewidth=0.95, capsize=0,
            mec=C["white"], mew=0.45, zorder=5)
ax.text(max(ref16["seeds"]) + 0.55, y, f"{ref16['mean']:.1f}%", ha="left", va="center",
        fontsize=FS_LBL, color=SLATE)

# Row 2: 16-bit RL then GPTQ
y = ys[1]
draw_seeds(y, a2bgptq["seeds"], SLATE)
ax.errorbar([a2bgptq["mean"]], [y], xerr=[a2bgptq["se"]], fmt="D", ms=4.3,
            mfc=C["white"], mec=SLATE, mew=1.05, ecolor=SLATE,
            elinewidth=0.95, capsize=0, zorder=5)
ax.text(max(a2bgptq["seeds"]) + 0.55, y, f"{a2bgptq['mean']:.1f}%", ha="left", va="center",
        fontsize=FS_LBL, color=SLATE)

# Row 3: Ticker (GPTQ start) — hero Prussian Cobalt
y = ys[2]
draw_arrow(start_gptq, c2d["mean"], y, BLUE, lw=1.60)
draw_seeds(y, c2d["seeds"], BLUE)
ax.plot(start_gptq, y, "o", ms=4.0, mfc=C["white"], mec=BLUE, mew=1.10, zorder=4)
ax.errorbar([c2d["mean"]], [y], xerr=[c2d["se"]], fmt="o", ms=4.7,
            color=BLUE, ecolor=BLUE, elinewidth=1.05, capsize=0,
            mec=C["white"], mew=0.45, zorder=6)
ax.text(max(c2d["seeds"]) + 0.55, y, f"{c2d['mean']:.1f}%", ha="left", va="center",
        fontsize=FS_LBL, color=BLUE)

# Row 4: fp32 copy (GPTQ start)
y = ys[3]
draw_arrow(start_gptq, d2d["mean"], y, SLATE, lw=1.15)
draw_seeds(y, d2d["seeds"], SLATE)
ax.plot(start_gptq, y, "o", ms=4.0, mfc=C["white"], mec=SLATE, mew=1.05, zorder=4)
ax.errorbar([d2d["mean"]], [y], xerr=[d2d["se"]], fmt="o", ms=4.4,
            color=SLATE, ecolor=SLATE, elinewidth=0.95, capsize=0,
            mec=C["white"], mew=0.45, zorder=5)
ax.text(max(d2d["seeds"]) + 0.55, y, f"{d2d['mean']:.1f}%", ha="left", va="center",
        fontsize=FS_LBL, color=SLATE)

# Row 5: Standard QAT (RTN start)
y = ys[4]
draw_arrow(start_rtn, e2d["mean"], y, SLATE, lw=1.15)
draw_seeds(y, e2d["seeds"], SLATE)
ax.plot(start_rtn, y, "o", ms=4.0, mfc=C["white"], mec=SLATE, mew=1.05, zorder=4)
ax.errorbar([e2d["mean"]], [y], xerr=[e2d["se"]], fmt="o", ms=4.4,
            color=SLATE, ecolor=SLATE, elinewidth=0.95, capsize=0,
            mec=C["white"], mew=0.45, zorder=5)
ax.text(max(e2d["seeds"]) + 0.55, y, f"{e2d['mean']:.1f}%", ha="left", va="center",
        fontsize=FS_LBL, color=SLATE)

# Row 6: 4-bit + LoRA (RTN start) — forward to 71.2% (16-bit), backward crimson plunge to 47.7%
y_fwd = ys[5] + 0.20
y_rev = ys[5] - 0.18
draw_arrow(lora_start, lora_addon_mean, y_fwd, SLATE_LT, lw=1.00, ls=(0, (2.4, 1.8)))
for sx, dy in zip(lora_addon_seeds, [-0.12, 0.0, 0.12]):
    ax.plot(sx, y_fwd + dy, "o", ms=2.2, color=SLATE, alpha=0.35, mew=0.0, zorder=3)
ax.plot(lora_start, y_fwd, "o", ms=3.8, mfc=C["white"], mec=SLATE, mew=1.00, zorder=4)
ax.errorbar([lora_addon_mean], [y_fwd], xerr=[lora_addon_se], fmt="s", ms=4.2,
            color=SLATE, mec=C["white"], mew=0.45, ecolor=SLATE,
            elinewidth=0.85, capsize=0, zorder=5)
ax.text(max(lora_addon_seeds) + 0.55, y_fwd, f"{lora_addon_mean:.1f}% (16-bit)",
        ha="left", va="center", fontsize=FS_LBL, color=SLATE)

# Backward crimson plunge to 47.7%
ax.plot([lora_addon_mean, lora_addon_mean], [y_fwd - 0.12, y_rev],
        color=RED, lw=0.70, linestyle=(0, (1.4, 1.2)), zorder=4)
ax.annotate(
    "", xy=(lora_merged_mean + 0.45, y_rev), xytext=(lora_addon_mean - 0.12, y_rev),
    arrowprops=dict(arrowstyle="-|>,head_length=0.48,head_width=0.24",
                    color=RED, lw=1.35, shrinkA=0, shrinkB=0),
    zorder=5,
)
ax.plot(lora_merged_seeds, [y_rev - 0.12, y_rev + 0.12], "o", ms=2.2,
        color=RED, alpha=0.38, mew=0.0, zorder=4)
ax.plot(lora_merged_mean, y_rev, "o", ms=4.5, color=RED,
        mec=C["white"], mew=0.45, zorder=6)
ax.text(lora_merged_mean - 0.55, y_rev, f"{lora_merged_mean:.1f}%", ha="right", va="center",
        fontsize=FS_LBL, color=RED)

# Crisp start labels (one per distinct start)
ax.text(start_float - 0.55, ys[0], f"{start_float:.1f}%", ha="right", va="center",
        fontsize=FS_LBL, color=SLATE_MD)
ax.text(start_gptq - 0.55, ys[2], f"{start_gptq:.1f}%", ha="right", va="center",
        fontsize=FS_LBL, color=BLUE)
ax.text(start_rtn - 0.50, ys[4], f"{start_rtn:.1f}%", ha="right", va="center",
        fontsize=FS_LBL, color=SLATE_MD)
ax.text(lora_start - 0.50, y_fwd, f"{lora_start:.1f}%", ha="right", va="center",
        fontsize=FS_LBL, color=SLATE_MD)

ax.set_xlim(43.2, 79.2)
ax.set_ylim(y_min, y_max)
ax.xaxis.set_major_locator(FixedLocator([45, 50, 55, 60, 65, 70, 75]))
ax.xaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_locator(FixedLocator(ys))
ax.set_yticklabels(y_labels, fontsize=FS_LBL, color=AXIS_INK)
ax.yaxis.set_minor_locator(NullLocator())
ax.tick_params(axis="x", which="major", labelsize=FS_LBL, colors=SLATE_MD,
               length=2.6, width=0.6, pad=2.8)
ax.tick_params(axis="y", which="major", length=0.0, pad=5.0)
ax.set_xlabel("GSM8K accuracy (%)", fontsize=FS_HDR, color=AXIS_INK, labelpad=3.6)
ax.set_title("Qwen3.5-0.8B RL on GSM8K (200 steps)", loc="left",
             fontsize=FS_HDR, fontweight="regular", color=INK, pad=6.0)

# ---- Minimal non-redundant bottom key (ONLY symbols not stated on rows!) --
ax_leg.set_xlim(0.0, 1.0)
ax_leg.set_ylim(0.0, 1.0)
ax_leg.axis("off")
ax_leg.plot([0.0, 1.0], [0.88, 0.88], color=RULE_COL, linewidth=0.65, clip_on=False)

ym = 0.34
# 1. start -> final (±1 SE)
kx = 0.010
ax_leg.plot(kx, ym, "o", ms=3.9, mfc=C["white"], mec=SLATE, mew=1.05, clip_on=False)
ax_leg.annotate("", xy=(kx + 0.046, ym), xytext=(kx + 0.009, ym),
                arrowprops=dict(arrowstyle="-|>,head_length=0.40,head_width=0.20",
                                color=SLATE, lw=1.10, shrinkA=0, shrinkB=0))
ax_leg.errorbar([kx + 0.062], [ym], xerr=[0.011], fmt="o", ms=4.1, color=SLATE,
                ecolor=SLATE, elinewidth=0.95, capsize=0, mec=C["white"], mew=0.45)
ax_leg.text(kx + 0.083, ym, "start to final (\u00b11 SE)", ha="left", va="center",
            fontsize=FS_LBL, color=INK)

# 2. LoRA merged & rounded to 4-bit
kx2 = 0.44
ax_leg.annotate("", xy=(kx2, ym), xytext=(kx2 + 0.036, ym),
                arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.20",
                                color=RED, lw=1.25, shrinkA=0, shrinkB=0))
ax_leg.text(kx2 + 0.046, ym, "merged and rounded to 4-bit", ha="left", va="center",
            fontsize=FS_LBL, color=INK)

out_dir = os.path.join(ROOT, "paper", "figures_v2", "round34")
os.makedirs(out_dir, exist_ok=True)
pdf_path = os.path.join(out_dir, "r34_g6_swiss.pdf")
png_path = os.path.join(out_dir, "r34_g6_swiss.png")
fig.savefig(pdf_path)
fig.savefig(png_path, dpi=300)
plt.close(fig)
print(f"Saved {pdf_path} and {png_path}")
