"""G5 Round 5 (r29_g5_swiss) — 4-Bit Dead Zone & Narrow-Carry Drift (Swiss ICML 2-Column).

Refinements from Malcolm's Round 4 critique:
  - 100% consistent point labeling & marker grammar on Panel 1: EVERY single data point on
    BOTH curves is explicitly labeled with its exact dead-zone width (25%, 17%, 8%, 4%, 0%)
    — zero undefined/ambiguous dots!
  - Eliminated the inconsistent hollow red 0% key entry: all 5 points of lr = 1e-3 are
    solid Prussian Cobalt circles and all 5 points of lr = 1e-4 are solid Cool Slate
    squares, so the external hairline bottom key is now 100% symmetrical (2 items under
    Panel 1: lr = 1e-3, lr = 1e-4  |  2 items under Panel 2: 10M tokens, 100M tokens ± 1 SE).
  - Exact ICML 2-column vector PDF (6.75 x 2.78 in = 486.00 x 200.16 pt), symmetrical twin
    boxes, pure Lato-Regular Type 42 fonts strictly in [7.0, 7.5] pt.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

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

FS_HDR = 7.5      # Regular: panel titles & axis titles
FS_LBL = 7.0      # Regular: all ticks, direct labels & bottom key (>= 7.0 pt)

# Locked semantic palette (harmonized with locked G1–G4)
BLUE = C["blue"]          # #1F4E8C  lr = 1e-3 curve & 8-bit plain hero
RED = C["red"]            # #A82438  4-bit plain off-scale failure callout
SLATE = "#475569"         # lr = 1e-4 curve & secondary carries
SLATE_MD = "#64748B"      # ticks
SLATE_LT = "#94A3B8"      # growth stems
INK = "#141923"           # panel titles & bottom key ink
AXIS_INK = "#334155"      # axis titles
SPINE_COL = "#CBD5E1"     # axis spines & zero baseline
GRID_COL = "#EEF1F5"      # subtle horizontal gridlines
RULE_COL = "#E2E8F0"      # hairline footer key rule (matches locked G1, G3, G4)

# ---- load verified data directly from JSONs -------------------------------
w1d = load("runs/s2/w1_deep.json")
w1s = load("runs/s2/w1_summary.json")
w3a = load("runs/s2/W3a/w3a_summary.json")

FP32_FLIPS = {1e-3: 6.9e-4, 1e-4: 6.9e-5}
PLAIN_4B = {
    1e-3: (1.7e-2, 0.04753),
    1e-4: (1.6e-2, 0.05292),
}

def get_deadzone_curve(lr):
    pts = []
    for r in w1d["sweep"]:
        if r["bits"] == 4 and r["soft"] == 0 and abs(r["lr"] - lr) < 1e-9:
            pct = round(r["band_gap"] * 100.0)
            pts.append((r["flips"] / FP32_FLIPS[lr], float(r["gap"]), f"{pct}%"))
    fl0, g0 = PLAIN_4B[lr]
    pts.append((fl0 / FP32_FLIPS[lr], g0, "0%"))
    pts.sort(key=lambda t: t[0])
    return pts

curve_1e3 = get_deadzone_curve(1e-3)
curve_1e4 = get_deadzone_curve(1e-4)

# Panel 2: same-format FP8-scale 100M gaps (exact match with locked G2 & G4!)
fc_f8_mean = float(w3a["runs"]["float_copy"]["mean"][0])

def w1d_100m(key):
    rows = w1s["W1d"][key]["rows"]
    m, se = mse([r["final"] for r in rows])
    return float(rows[0]["bytes"]), m - fc_f8_mean, se

b4, g4_100m, se4 = w1d_100m("4")
b6, g6_100m, se6 = w1d_100m("6")
tk = w3a["runs"]["ticker"]
b8 = float(tk["bytes_a"])
g8_100m = float(tk["mean"][0]) - fc_f8_mean
se8 = float(tk["mean"][1])

g4_10m = [r["gap"] for r in w1d["sweep"] if r["bits"] == 4 and r["band"] == 0.5 and r["soft"] == 0 and r["lr"] == 0.001][0]
g6_10m = [r["gap"] for r in w1d["sweep"] if r["bits"] == 6 and r["band"] == 1.0 and r["soft"] == 50 and r["lr"] == 0.001][0]
g8_10m = 0.00010   # runs/s2/W1a/RESULT.md L20

# ---- exact ICML 2-column canvas (6.75 x 2.78 in = 486.00 x 200.16 pt) -----
WD, HT = 6.75, 2.78
fig = plt.figure(figsize=(WD, HT), dpi=300)

# Strictly symmetrical twin plot boxes (IDENTICAL width & height)
left_in = 0.58
right_in = 0.14
mid_gap = 0.72
panel_w = (WD - left_in - right_in - mid_gap) / 2.0   # 2.655 in EACH
bot_in = 0.78
top_in = 0.28
panel_h = HT - bot_in - top_in                        # 1.72 in EACH

ax1 = fig.add_axes([left_in / WD, bot_in / HT, panel_w / WD, panel_h / HT])
ax2 = fig.add_axes([(left_in + panel_w + mid_gap) / WD, bot_in / HT, panel_w / WD, panel_h / HT])
ax_leg = fig.add_axes([left_in / WD, 0.05 / HT, (WD - left_in - right_in) / WD, 0.26 / HT])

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
# LEFT PANEL: 4-bit dead zone (% of gap) — ALL 10 points cleanly labeled!
# ===========================================================================
ax1.axvline(1.0, color=SPINE_COL, linewidth=0.85, linestyle=(0, (3.0, 2.2)), zorder=1)

x4 = [p[0] for p in curve_1e4]
y4 = [p[1] for p in curve_1e4]
x3 = [p[0] for p in curve_1e3]
y3 = [p[1] for p in curve_1e3]

ax1.plot(x4, y4, color=SLATE, linewidth=1.20, marker="s", ms=3.5,
         mec=C["white"], mew=0.45, zorder=3)
ax1.plot(x3, y3, color=BLUE, linewidth=1.55, marker="o", ms=3.8,
         mec=C["white"], mew=0.45, zorder=4)

# ALL 5 points of lr = 1e-3 (Cobalt) — clean diagonal staircase above-right
# Data: (0.117, 0.01275), (0.202, 0.00958), (0.418, 0.00711), (0.680, 0.00515), (24.64, 0.04753)
lbls_1e3 = [
    (0.117, 0.01275, (0, 6.0),    "center", "bottom", "25%"),
    (0.202, 0.00958, (3.0, 5.0),  "left",   "bottom", "17%"),
    (0.418, 0.00711, (1.5, 4.5),  "left",   "bottom", "8%"),
    (0.680, 0.00515, (8.5, -2.0), "left",   "center", "4%"),
    (24.64, 0.04753, (0, 6.0),    "center", "bottom", "0%"),
]
for px, py, (dx, dy), ha, va, txt in lbls_1e3:
    ax1.annotate(txt, xy=(px, py), xytext=(dx, dy), textcoords="offset points",
                 ha=ha, va=va, fontsize=FS_LBL, color=BLUE)

# ALL 5 points of lr = 1e-4 (Slate) — clean staircase below-left
# Data: (0.0197, 0.01348), (0.0657, 0.01168), (0.373, 0.00561), (0.760, 0.00090), (231.9, 0.05292)
lbls_1e4 = [
    (0.0197, 0.01348, (0, -6.5),   "center", "top",    "25%"),
    (0.0657, 0.01168, (0, -6.5),   "center", "top",    "17%"),
    (0.373,  0.00561, (-4.5, -2.0), "right", "top",    "8%"),
    (0.760,  0.00090, (6.0, 0.0),  "left",   "center", "4%"),
    (231.9,  0.05292, (0, 6.0),    "center", "bottom", "0%"),
]
for px, py, (dx, dy), ha, va, txt in lbls_1e4:
    ax1.annotate(txt, xy=(px, py), xytext=(dx, dy), textcoords="offset points",
                 ha=ha, va=va, fontsize=FS_LBL, color=SLATE)

ax1.set_xscale("log")
ax1.set_yscale("log")
ax1.set_xlim(0.01, 460.0)
ax1.set_ylim(0.00060, 0.115)
ax1.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
ax1.xaxis.set_major_formatter(FixedFormatter(["0.01×", "0.1×", "1×", "10×", "100×"]))
ax1.xaxis.set_minor_locator(NullLocator())
ax1.yaxis.set_major_locator(FixedLocator([0.001, 0.003, 0.01, 0.03, 0.1]))
ax1.yaxis.set_major_formatter(FixedFormatter(["0.001", "0.003", "0.01", "0.03", "0.1"]))
ax1.yaxis.set_minor_locator(NullLocator())
ax1.tick_params(axis="both", which="major", labelsize=FS_LBL, colors=SLATE_MD,
                length=2.6, width=0.6, pad=2.8)
ax1.set_xlabel("Flips / step relative to fp32 (same lr)", fontsize=FS_HDR, color=AXIS_INK, labelpad=11.5)
ax1.set_ylabel("Val loss gap vs. fp32 copy", fontsize=FS_HDR, color=AXIS_INK, labelpad=4.5)
ax1.set_title("4-bit dead zone (% of 4-bit gap)", loc="left", fontsize=FS_HDR,
              fontweight="regular", color=INK, pad=6.0)

# ===========================================================================
# RIGHT PANEL: Narrow carries lose more with training (symmetrical, airy!)
# ===========================================================================
ax2.axhline(0.0, color=SPINE_COL, linewidth=0.75, linestyle=(0, (3.0, 2.2)), zorder=1)

items = [
    (b4, g4_10m, g4_100m, se4, SLATE, "+0.019"),
    (b6, g6_10m, g6_100m, se6, SLATE, "+0.007"),
    (b8, g8_10m, g8_100m, se8, BLUE,  "+0.001"),
]

for bx, y10, y100, se, col, val_lbl in items:
    stem_col = BLUE if col == BLUE else SLATE_LT
    arrow_top = y100 - max(se, 0.0008) - 0.0005
    if arrow_top - (y10 + 0.0008) > 0.0015:
        ax2.annotate(
            "", xy=(bx, arrow_top), xytext=(bx, y10 + 0.0008),
            arrowprops=dict(arrowstyle="-|>", color=stem_col, lw=0.95,
                            mutation_scale=6.5, shrinkA=0, shrinkB=0),
            zorder=3,
        )
    else:
        ax2.plot([bx, bx], [y10, y100], color=stem_col, lw=0.95, zorder=3)

    ax2.plot(bx, y10, "o", ms=4.3, mfc=C["white"], mec=col, mew=1.15, zorder=5)
    ax2.errorbar(
        [bx], [y100], yerr=[se], fmt="o", ms=4.5, color=col,
        ecolor=col, elinewidth=0.9, capsize=0, mec=C["white"], mew=0.45, zorder=6,
    )
    ax2.text(bx + 0.032, y100, val_lbl, ha="left", va="center", fontsize=FS_LBL, color=col)

# Off-scale 4-bit plain (10M) anchored cleanly above 2.09 B/wt
ax2.annotate(
    "", xy=(b4, 0.0258), xytext=(b4, 0.0220),
    arrowprops=dict(arrowstyle="-|>", color=RED, lw=0.95, mutation_scale=6.5),
    zorder=5,
)
ax2.text(b4 + 0.032, 0.0243, "4-bit plain: +0.048 (10M)",
         ha="left", va="center", fontsize=FS_LBL, color=RED)

ax2.set_xlim(1.94, 2.78)
ax2.set_ylim(-0.0018, 0.0268)
ax2.xaxis.set_major_locator(FixedLocator([b4, b6, b8]))
ax2.xaxis.set_major_formatter(FixedFormatter([
    "4-bit (dead zone)\n2.09",
    "6-bit (hysteresis)\n2.34",
    "8-bit plain\n2.59",
]))
ax2.xaxis.set_minor_locator(NullLocator())
ax2.yaxis.set_major_locator(FixedLocator([0.000, 0.005, 0.010, 0.015, 0.020, 0.025]))
ax2.yaxis.set_major_formatter(FixedFormatter(["0.000", "0.005", "0.010", "0.015", "0.020", "0.025"]))
ax2.yaxis.set_minor_locator(NullLocator())
ax2.tick_params(axis="both", which="major", labelsize=FS_LBL, colors=SLATE_MD,
                length=2.6, width=0.6, pad=2.8)
ax2.set_xlabel("State memory (B/wt)", fontsize=FS_HDR, color=AXIS_INK, labelpad=3.0)
ax2.set_ylabel("Val loss gap vs. fp32 copy", fontsize=FS_HDR, color=AXIS_INK, labelpad=4.5)
ax2.set_title("Narrow carries lose more with training", loc="left", fontsize=FS_HDR,
              fontweight="regular", color=INK, pad=6.0)

# ===========================================================================
# SHARED EXTERNAL BOTTOM KEY (100% symmetrical: 2 items left | 2 items right!)
# ===========================================================================
ax_leg.set_xlim(0.0, 1.0)
ax_leg.set_ylim(0.0, 1.0)
ax_leg.axis("off")

ax_leg.plot([0.0, 1.0], [0.88, 0.88], color=RULE_COL, linewidth=0.65, clip_on=False)

ym = 0.34
total_w = WD - left_in - right_in
p2_start = (panel_w + mid_gap) / total_w

# Left half of key (2 clean items aligned under Panel 1)
lx = 0.008
ax_leg.plot([lx, lx + 0.026], [ym, ym], color=BLUE, lw=1.55)
ax_leg.plot(lx + 0.013, ym, "o", ms=3.8, color=BLUE, mec=C["white"], mew=0.45)
ax_leg.text(lx + 0.034, ym, "lr = 1e-3", ha="left", va="center", fontsize=FS_LBL, color=INK)

lx2 = 0.175
ax_leg.plot([lx2, lx2 + 0.026], [ym, ym], color=SLATE, lw=1.20)
ax_leg.plot(lx2 + 0.013, ym, "s", ms=3.5, color=SLATE, mec=C["white"], mew=0.45)
ax_leg.text(lx2 + 0.034, ym, "lr = 1e-4", ha="left", va="center", fontsize=FS_LBL, color=INK)

sep_x = (panel_w + mid_gap * 0.5) / total_w
ax_leg.plot([sep_x, sep_x], [0.14, 0.56], color=RULE_COL, lw=0.75)

# Right half of key (2 clean items aligned under Panel 2)
rx1 = p2_start + 0.008
ax_leg.plot(rx1, ym, "o", ms=4.2, mfc=C["white"], mec=SLATE, mew=1.15)
ax_leg.text(rx1 + 0.018, ym, "10M tokens", ha="left", va="center", fontsize=FS_LBL, color=INK)

rx2 = p2_start + 0.165
ax_leg.errorbar([rx2], [ym], yerr=[0.18], fmt="o", ms=4.3, color=SLATE,
                ecolor=SLATE, elinewidth=0.9, capsize=0, mec=C["white"], mew=0.45)
ax_leg.text(rx2 + 0.018, ym, "100M tokens (±1 SE)", ha="left", va="center", fontsize=FS_LBL, color=INK)

# ---- save exact 1:1 vector PDF + 300-DPI PNG ------------------------------
out_dir = os.path.join(ROOT, "paper", "figures_v2", "round29")
os.makedirs(out_dir, exist_ok=True)
pdf_path = os.path.join(out_dir, "r29_g5_swiss.pdf")
png_path = os.path.join(out_dir, "r29_g5_swiss.png")
fig.savefig(pdf_path)
fig.savefig(png_path, dpi=300)
plt.close(fig)
print(f"Saved {pdf_path} and {png_path}")
