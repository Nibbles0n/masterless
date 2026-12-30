"""G9 Round 2 (r37_g9_swiss) — Unified Pretraining + RL Extra State Memory (Swiss ICML 2-Col).

Refinements from Malcolm's feedback:
  - Collapsed the two redundant side-by-side panels into ONE clean unified stacked-bar chart
    (inspired by G8): each master-copy bar shows its pretraining state plus a hatched
    Sharp Crimson +0.56 B/wt RL extension (stored 4-bit weights for the rollout generator),
    while Ticker already holds the 4-bit weights in its 2.59 B/wt total (+0 extra in RL).
  - Removed the inaccurate 'serving' label (serving holds no optimizer state; this extra
    0.56 B/wt copy is specifically for on-policy RL rollouts).
  - Crisp dashed Prussian Cobalt line at 2.59 B/wt visually slices through FP8 copy's RL
    extension (2.09 -> 2.66 B/wt), showing Ticker becomes the smallest format of all in RL.
  - Exact ICML 2-column vector PDF (6.75 x 2.38 in = 486.00 x 171.36 pt), pure
    Lato-Regular Type 42 strictly [7.0, 7.5] pt.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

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

BLUE = C["blue"]          # #1F4E8C  8-bit carry (Ticker)
RED = C["red"]            # #A82438  +0.56 B/wt extra 4-bit copy required in RL
RED_BG = "#F5D5DA"        # hatched fill for RL extra copy
DARK = "#334155"          # 4-bit weights + scale (canonical on Ticker)
SLATE = "#475569"         # numbers
SLATE_MD = "#64748B"      # ticks
SLATE_LT = "#94A3B8"      # master copy
PALE = "#DCE3EC"          # momentum
INK = "#141923"           # title & key ink
AXIS_INK = "#334155"
SPINE_COL = "#CBD5E1"
GRID_COL = "#EEF1F5"
RULE_COL = "#E2E8F0"

# ---- Load & cross-check exact totals against runs/s2/W3a/w3a_summary.json -
w3a = load("runs/s2/W3a/w3a_summary.json")["runs"]
W4 = 0.5625
M8 = 1.03125
M32 = 4.0

# (y, label, w4_canon, carry, copy, mom, rl_extra, is_hero, json_key)
rows = [
    (4.0, "Ticker (8-bit carry)",    W4,  1.0000, 0.0000, M8,  0.0, True,  "ticker"),
    (3.0, "FP8 copy",                0.0, 0.0000, 1.0625, M8,  W4,  False, "fp8copy_sr"),
    (2.0, "bf16 copy",               0.0, 0.0000, 2.0000, M8,  W4,  False, "bf16copy_sr"),
    (1.0, "fp32 copy (8-bit mom.)",  0.0, 0.0000, 4.0000, M8,  W4,  False, "float_copy_m8"),
    (0.0, "fp32 copy",               0.0, 0.0000, 4.0000, M32, W4,  False, "float_copy"),
]
for _, _, w4c, car, cop, mom, rlx, _, key in rows:
    ba = w4c + car + cop + mom
    bb = ba + rlx
    assert abs(ba - float(w3a[key]["bytes_a"])) < 1e-4, f"Mismatch bytes_a for {key}"
    assert abs(bb - float(w3a[key]["bytes_b"])) < 1e-4, f"Mismatch bytes_b for {key}"

TICKER_B = float(w3a["ticker"]["bytes_a"])   # 2.59375

# ---- Exact ICML 2-column canvas (6.75 x 2.38 in = 486.00 x 171.36 pt) ----
WD, HT = 6.75, 2.38
fig = plt.figure(figsize=(WD, HT), dpi=300)

left_in = 1.46
right_in = 0.16
bot_in = 0.66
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

# Dashed Prussian Cobalt reference at Ticker's 2.59 B/wt
ax.axvline(TICKER_B, color=BLUE, linewidth=0.85, linestyle=(0, (3.0, 2.2)), zorder=2)

BAR_H = 0.56
for y, lbl, w4c, car, cop, mom, rlx, is_hero, _ in rows:
    left = 0.0
    if w4c > 0:
        ax.barh(y, w4c, left=left, height=BAR_H, color=DARK, edgecolor="none", zorder=3)
        left += w4c
    if car > 0:
        ax.barh(y, car, left=left, height=BAR_H, color=BLUE, edgecolor="none", zorder=3)
        left += car
    if cop > 0:
        ax.barh(y, cop, left=left, height=BAR_H, color=SLATE_LT, edgecolor="none", zorder=3)
        left += cop
    if mom > 0:
        ax.barh(y, mom, left=left, height=BAR_H, color=PALE, edgecolor=SLATE_LT,
                linewidth=0.55, zorder=3)
        left += mom

    pre_tot = left
    if rlx > 0:
        # Hatched Sharp Crimson extension for the extra 4-bit weights stored in RL
        ax.barh(y, rlx, left=left, height=BAR_H, color=RED_BG, edgecolor=RED,
                linewidth=0.65, hatch="////", zorder=4)
        ax.add_patch(Rectangle((left, y - BAR_H / 2), rlx, BAR_H,
                               fill=False, edgecolor=RED, linewidth=0.65, zorder=5))
        rl_tot = pre_tot + rlx
        ax.text(rl_tot + 0.16, y, f"{pre_tot:.2f} \u2192 {rl_tot:.2f}",
                ha="left", va="center", fontsize=FS_LBL, color=SLATE,
                bbox=dict(facecolor=C["white"], edgecolor="none", pad=0.6), zorder=6)
    else:
        ax.text(pre_tot + 0.16, y, f"{pre_tot:.2f} (unchanged in RL)",
                ha="left", va="center", fontsize=FS_LBL, color=BLUE,
                bbox=dict(facecolor=C["white"], edgecolor="none", pad=0.6), zorder=6)

ax.set_xlim(0.0, 9.95)
ax.set_ylim(-0.62, 4.62)
ax.xaxis.set_major_locator(FixedLocator([0, 2, 4, 6, 8]))
ax.xaxis.set_major_formatter(FixedFormatter(["0", "2", "4", "6", "8"]))
ax.xaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_locator(FixedLocator([r[0] for r in rows]))
ax.yaxis.set_major_formatter(FixedFormatter([r[1] for r in rows]))
ax.yaxis.set_minor_locator(NullLocator())
ax.tick_params(axis="x", which="major", labelsize=FS_LBL, colors=SLATE_MD,
               length=2.6, width=0.6, pad=2.8)
ax.tick_params(axis="y", which="major", labelsize=FS_LBL, colors=AXIS_INK,
               length=0, pad=5.0)
ax.set_xlabel("State memory (B/wt)", fontsize=FS_HDR, color=AXIS_INK, labelpad=3.2)
ax.set_title("Per-weight state memory: pretraining and extra RL 4-bit copy", loc="left",
             fontsize=FS_HDR, fontweight="regular", color=INK, pad=6.0)

# ---- Flush-aligned external bottom key (all 5 non-redundant bar segments!) -
ax_leg.set_xlim(0.0, 1.0)
ax_leg.set_ylim(0.0, 1.0)
ax_leg.axis("off")
ax_leg.plot([0.0, 1.0], [0.88, 0.88], color=RULE_COL, linewidth=0.65, clip_on=False)

ym = 0.34
sw, sh = 0.017, 0.36
key_items = [
    (0.002, DARK,     "none",   0.0,  None,   "4-bit + scale"),
    (0.188, BLUE,     "none",   0.0,  None,   "8-bit carry"),
    (0.355, SLATE_LT, "none",   0.0,  None,   "master copy"),
    (0.542, PALE,     SLATE_LT, 0.55, None,   "momentum"),
    (0.715, RED_BG,   RED,      0.60, "////", "+0.56 stored 4-bit (RL)"),
]
for x0, fc, ec, lw, hatch, txt in key_items:
    ax_leg.add_patch(Rectangle((x0, ym - sh / 2), sw, sh,
                               facecolor=fc, edgecolor=ec, linewidth=lw,
                               hatch=hatch, clip_on=False))
    ax_leg.text(x0 + sw + 0.010, ym, txt, ha="left", va="center",
                fontsize=FS_LBL, color=INK)

out_dir = os.path.join(ROOT, "paper", "figures_v2", "round37")
os.makedirs(out_dir, exist_ok=True)
pdf_path = os.path.join(out_dir, "r37_g9_swiss.pdf")
png_path = os.path.join(out_dir, "r37_g9_swiss.png")
fig.savefig(pdf_path)
fig.savefig(png_path, dpi=300)
plt.close(fig)
print(f"Saved {pdf_path} and {png_path}")
