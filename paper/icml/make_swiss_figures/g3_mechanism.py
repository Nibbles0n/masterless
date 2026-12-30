"""G3 Round 6 (r19_g3_swiss) — Balanced Visual Mass & Airy Swiss Proportions.

Refinements from Malcolm's Round 5 critique:
  1. Balanced visual centers of mass across both panels: pulled the right panel's
     single unit arc cleanly inward from r = 0.96 to r = 0.74 (matching the left
     panel's visual mass centered around r = 0.61..0.75), while keeping both panels'
     30 / 60 / 90 deg coordinate frames identical (R_SPOKE = 0.96) and both baselines
     matched (0..1.02). Both Cobalt bullseyes now sit in visual harmony (0.61 vs 0.74).
  2. Airy, balanced whitespace all around: expanded outer left/right margins (0.24 in),
     top/bottom breathing room (0.14 in / 0.10 in), Goldilocks center gap (0.29 in),
     generous separation between Ticker notes and the bottom hairline rule, and extra
     gap between the key title and first swatch.
  3. Kept all locked Round 5 consistency wins: flush-left dark-ink key on the exact
     left rail, ONE unified Sharp Crimson (#A82438) for all Muon callouts/leaders,
     consistent "off" wording on every angle, and pure Lato-Regular [7.0, 7.5] pt.
  4. Exact ICML 2-column vector PDF (6.75 x 3.45 in = 486.00 x 248.40 pt).
"""
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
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

FS_HDR = 7.5      # Regular: clean flush-left panel titles
FS_LBL = 7.0      # Regular: all ticks, labels, annotations, swatch text

# Strictly unified semantic colors (harmonized with locked G1 & G2)
BLUE = C["blue"]          # #1F4E8C  Ticker (by design) ONLY
RED_TXT = C["red"]        # #A82438  ONE consistent Sharp Crimson for ALL Muon callout text/leaders
SLATE = "#475569"         # SGD / ECO-Adam & reference 1x r / unit arc / 0 deg baseline
INK = "#141923"           # crisp primary dark ink for headers & key label
MUTED = "#64748B"         # axis / degree ticks
RING_COL = "#CBD5E1"      # dashed reference arcs & 90 deg spine
SPOKE_COL = "#E6EBF1"     # subtle 30 / 60 deg spokes
RULE_COL = "#E2E8F0"      # hairline separator above bottom key

# 8-step Sharp Crimson sequential ramp for data points & ribbon ONLY
CRIMSON_RAMP = [
    "#E8BDC3",   # 0.01x
    "#DC9FA8",   # 0.03x
    "#CE7C88",   # 0.1x
    "#BC5263",   # 0.3x
    "#A82438",   # 1x   (exact locked Sharp Crimson)
    "#8E1B2E",   # 3x
    "#731324",   # 10x
    "#570C1A",   # 22x (ECO-Muon, deep burgundy)
]

# ---- load verified data from runs/paper/M_ns_survival.json ----------------
ns = load("runs/paper/M_ns_survival.json")
pm40 = ns["per_matrix"]["40"]
s40 = ns["summary"]["40"]

KEYS = [
    "muon_s0.01", "muon_s0.03", "muon_s0.1", "muon_s0.3",
    "muon_s1", "muon_s3", "muon_s10", "muon_eco_lr0.001",
]
SIZE_LABELS = ["0.01×", "0.03×", "0.1×", "0.3×", "1×", "3×", "10×", "22× (ECO)"]

per_ratio, per_ang_a, per_ang_b = [], [], []
mean_ratio, mean_ang_a, mean_ang_b = [], [], []
for k in KEYS:
    rows = pm40[k]["per_matrix"]
    rats = np.array([float(r["ratio"]) for r in rows], dtype=float)
    ang_a = np.array([math.acos(max(-1.0, min(1.0, float(r["cos"])))) for r in rows], dtype=float)
    ang_b = np.array([math.acos(max(-1.0, min(1.0, float(r["keep"])))) for r in rows], dtype=float)
    per_ratio.append(rats)
    per_ang_a.append(ang_a)
    per_ang_b.append(ang_b)

    mean_ratio.append(float(s40[k]["ratio"]["mean"]))
    mean_ang_a.append(math.acos(max(-1.0, min(1.0, float(s40[k]["cos"]["mean"])))))
    mean_ang_b.append(math.acos(max(-1.0, min(1.0, float(s40[k]["keep"]["mean"])))))

# ---- exact ICML 2-column canvas (6.75 x 3.45 in = 486.00 x 248.40 pt) -----
WD, HT = 6.75, 3.45
fig = plt.figure(figsize=(WD, HT), dpi=300)

# Airy, balanced Swiss outer margins + Goldilocks center gap
outer_m = 0.24
mid_gap = 0.29
panel_w = (WD - 2.0 * outer_m - mid_gap) / 2.0   # 2.99 in each
panel_b = 0.56
panel_h = 2.75                                    # leaves 0.14 in crisp top air

# Exact 1:1 equal-aspect limits: panel_w / panel_h = 2.99 / 2.75 = 1.0873
# dy = 1.38 (-0.25 to 1.13) -> dx = 1.5004 (-0.03 to 1.4704)
XLIM = (-0.03, 1.4704)
YLIM = (-0.25, 1.13)

ax_a = fig.add_axes([outer_m / WD, panel_b / HT, panel_w / WD, panel_h / HT])
ax_b = fig.add_axes([(outer_m + panel_w + mid_gap) / WD, panel_b / HT, panel_w / WD, panel_h / HT])

# Flush-left rail aligned precisely with Panel 1's x = 0 vertical spine
rail_left_in = outer_m + panel_w * ((0.0 - XLIM[0]) / (XLIM[1] - XLIM[0]))
rail_right_in = WD - outer_m - 0.14
ax_leg = fig.add_axes([rail_left_in / WD, 0.08 / HT, (rail_right_in - rail_left_in) / WD, 0.38 / HT])

for ax in (ax_a, ax_b):
    ax.set_facecolor(C["white"])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

theta_arc = np.linspace(0.0, math.pi / 2.0, 240)

def draw_bullseye(ax, x, y, zorder=12):
    """Prussian Cobalt concentric target ring for Ticker (by design)."""
    ax.plot(x, y, "o", ms=7.0, color=BLUE, mec=C["white"], mew=0.9, zorder=zorder)
    ax.plot(x, y, "o", ms=3.3, color=C["white"], mec="none", zorder=zorder + 1)
    ax.plot(x, y, "o", ms=1.6, color=BLUE, mec="none", zorder=zorder + 2)

# Identical outer coordinate frame across both panels
R_SPOKE = 0.96
R_DEG_LBL = 1.018

def draw_degree_labels(ax):
    """Identical 30, 60, 90 deg geometry on both panels."""
    ax.text(R_DEG_LBL * math.cos(math.radians(30)), R_DEG_LBL * math.sin(math.radians(30)),
            "30°", ha="left", va="bottom", fontsize=FS_LBL, color=MUTED)
    ax.text(R_DEG_LBL * math.cos(math.radians(60)), R_DEG_LBL * math.sin(math.radians(60)),
            "60°", ha="center", va="bottom", fontsize=FS_LBL, color=MUTED)
    ax.text(0.0, R_SPOKE + 0.032, "90°", ha="left", va="bottom", fontsize=FS_LBL, color=MUTED)

# ===========================================================================
# LEFT PANEL: Where the rounding error r arrives
# Exact equal log-decades: 0.01x -> 0.00, 0.1x -> 0.307, 1x -> 0.613, 10x -> 0.920
# ===========================================================================
R_MIN_LOG = math.log10(0.01)
DECADE = 0.3067

def r_map_a(val):
    return (np.log10(val) - R_MIN_LOG) * DECADE

r_01 = r_map_a(0.1)     # 0.307
r_10 = r_map_a(1.0)     # 0.613
r_100 = r_map_a(10.0)   # 0.920

for deg in (30, 60, 90):
    rad = math.radians(deg)
    ax_a.plot([0.0, R_SPOKE * math.cos(rad)], [0.0, R_SPOKE * math.sin(rad)],
              color=SPOKE_COL if deg < 90 else RING_COL, linewidth=0.65, zorder=1)

ax_a.plot([0.0, 1.02], [0.0, 0.0], color=SLATE, linewidth=0.95, zorder=2)

ax_a.plot(r_01 * np.cos(theta_arc), r_01 * np.sin(theta_arc),
          color=RING_COL, linewidth=0.80, linestyle=(0, (2.4, 2.0)), zorder=2)
ax_a.plot(r_10 * np.cos(theta_arc), r_10 * np.sin(theta_arc),
          color=SLATE, linewidth=1.15, zorder=3)
ax_a.plot(r_100 * np.cos(theta_arc), r_100 * np.sin(theta_arc),
          color=RING_COL, linewidth=0.80, linestyle=(0, (2.4, 2.0)), zorder=2)

ax_a.text(0.0, -0.044, "0.01× r", ha="left", va="top", fontsize=FS_LBL, color=MUTED)
ax_a.text(r_01 + 0.02, -0.044, "0.1× r", ha="center", va="top", fontsize=FS_LBL, color=MUTED)
ax_a.text(r_100, -0.044, "10× r", ha="center", va="top", fontsize=FS_LBL, color=MUTED)
ax_a.text(1.06, 0.0, "direction\nof r", ha="left", va="center", fontsize=FS_LBL,
          color=MUTED, linespacing=1.15)
ax_a.text(r_10 * math.cos(math.radians(73)), r_10 * math.sin(math.radians(73)) + 0.028,
          "size of r", ha="center", va="bottom", fontsize=FS_LBL, color=SLATE)

draw_degree_labels(ax_a)

mx_a, my_a = [], []
for i in range(len(KEYS)):
    col = CRIMSON_RAMP[i]
    rp = r_map_a(per_ratio[i])
    xs = rp * np.cos(per_ang_a[i])
    ys = rp * np.sin(per_ang_a[i])
    ax_a.scatter(xs, ys, s=6.8, color=col, alpha=0.58, edgecolors="none", zorder=4 + i * 0.05)
    mx_a.append(r_map_a(mean_ratio[i]) * math.cos(mean_ang_a[i]))
    my_a.append(r_map_a(mean_ratio[i]) * math.sin(mean_ang_a[i]))

for i in range(len(KEYS)):
    ax_a.plot(mx_a[i], my_a[i], "o", ms=4.8, color=CRIMSON_RAMP[i],
              mec=C["white"], mew=0.85, zorder=7 + i * 0.05)

# Unified Sharp Crimson (#A82438) & consistent "off" angle wording
ax_a.annotate("0.01×: 9.7×, 40° off",
              xy=(mx_a[0], my_a[0]),
              xytext=(0.76, 0.77),
              ha="left", va="bottom", fontsize=FS_LBL, color=RED_TXT,
              arrowprops=dict(arrowstyle="-", color=RED_TXT, lw=0.60,
                              shrinkA=2, shrinkB=4))

ax_a.annotate("ECO-Muon:\n4.6% (7%, 50° off)",
              xy=(mx_a[-1], my_a[-1]),
              xytext=(0.175, 0.13),
              ha="left", va="center", fontsize=FS_LBL, color=RED_TXT,
              linespacing=1.14,
              bbox=dict(fc=C["white"], ec="none", pad=0.55, alpha=0.90),
              arrowprops=dict(arrowstyle="-", color=RED_TXT, lw=0.60,
                              shrinkA=2, shrinkB=4))

draw_bullseye(ax_a, r_10, 0.0, zorder=12)
ax_a.plot([r_10, r_10], [-0.044, -0.102], color=BLUE, linewidth=0.75, zorder=9)
ax_a.text(r_10 - 0.015, -0.128, "Ticker (by design):\nnever enters NS(·)",
          ha="left", va="top", fontsize=FS_LBL, color=BLUE, linespacing=1.16)
ax_a.text(r_10 - 0.085, -0.128, "also SGD,\nECO-Adam",
          ha="right", va="top", fontsize=FS_LBL, color=SLATE, linespacing=1.16)

ax_a.text(0.0, 1.08, "Where the rounding error r arrives",
          ha="left", va="bottom", fontsize=FS_HDR, color=INK)

# ===========================================================================
# RIGHT PANEL: Where Muon's step points
# Pulled-in single unit arc at R_UNIT = 0.74 so visual center of mass matches
# the left panel's cloud (0.55..0.75) inside the same 0.96 coordinate frame!
# ===========================================================================
R_UNIT = 0.74

for deg in (30, 60, 90):
    rad = math.radians(deg)
    ax_b.plot([0.0, R_SPOKE * math.cos(rad)], [0.0, R_SPOKE * math.sin(rad)],
              color=SPOKE_COL if deg < 90 else RING_COL, linewidth=0.65, zorder=1)

ax_b.plot([0.0, 1.02], [0.0, 0.0], color=SLATE, linewidth=0.95, zorder=2)

# Single truthful unit-circle arc pulled inward to r = 0.74
ax_b.plot(R_UNIT * np.cos(theta_arc), R_UNIT * np.sin(theta_arc),
          color=SLATE, linewidth=1.15, zorder=3)

draw_degree_labels(ax_b)

ax_b.text(1.06, 0.0, "gradient\nstep", ha="left", va="center", fontsize=FS_LBL,
          color=MUTED, linespacing=1.15)

# Clean physical truth outside the r = 0.74 arc with generous breathing room
ax_b.text(0.66, 0.68, "every step has\nthe same length",
          ha="left", va="center", fontsize=FS_LBL, color=SLATE, linespacing=1.16)

rng = np.random.default_rng(42)
mx_b, my_b = [], []
for i in range(len(KEYS)):
    col = CRIMSON_RAMP[i]
    jitter = rng.uniform(-0.010, 0.010, size=len(per_ang_b[i]))
    rr = R_UNIT + jitter
    xs = rr * np.cos(per_ang_b[i])
    ys = rr * np.sin(per_ang_b[i])
    ax_b.scatter(xs, ys, s=6.5, color=col, alpha=0.52, edgecolors="none", zorder=4 + i * 0.05)
    mx_b.append(R_UNIT * math.cos(mean_ang_b[i]))
    my_b.append(R_UNIT * math.sin(mean_ang_b[i]))

draw_order = [0, 1, 3, 5, 6, 2, 4, 7]
for i in draw_order:
    ax_b.plot(mx_b[i], my_b[i], "o", ms=4.8, color=CRIMSON_RAMP[i],
              mec=C["white"], mew=0.85, zorder=7 + i * 0.05)

# Three crisp, parallel callouts in unified Sharp Crimson with ample room
ax_b.annotate("0.1×: 40° off",
              xy=(mx_b[2], my_b[2]),
              xytext=(0.38, 0.34),
              ha="center", va="top", fontsize=FS_LBL, color=RED_TXT,
              arrowprops=dict(arrowstyle="-", color=RED_TXT, lw=0.60,
                              shrinkA=2, shrinkB=5))

ax_b.annotate("1×: 78° off",
              xy=(mx_b[4], my_b[4]),
              xytext=(0.20, 0.56),
              ha="center", va="top", fontsize=FS_LBL, color=RED_TXT,
              arrowprops=dict(arrowstyle="-", color=RED_TXT, lw=0.60,
                              shrinkA=2, shrinkB=5))

ax_b.annotate("ECO-Muon:\n89° off",
              xy=(mx_b[7], my_b[7]),
              xytext=(0.10, 0.845),
              ha="left", va="bottom", fontsize=FS_LBL, color=RED_TXT,
              linespacing=1.14,
              arrowprops=dict(arrowstyle="-", color=RED_TXT, lw=0.60,
                              shrinkA=2, shrinkB=5))

# Cobalt bullseye at (0.74, 0 deg) — now balanced horizontally with left panel's (0.61, 0 deg)!
draw_bullseye(ax_b, R_UNIT, 0.0, zorder=12)
ax_b.plot([R_UNIT, R_UNIT], [-0.044, -0.102], color=BLUE, linewidth=0.75, zorder=9)
ax_b.text(R_UNIT, -0.128, "Ticker (by design):\n0° at any size",
          ha="center", va="top", fontsize=FS_LBL, color=BLUE, linespacing=1.16)

ax_b.text(0.0, 1.08, "Where Muon's step points",
          ha="left", va="bottom", fontsize=FS_HDR, color=INK)

# ===========================================================================
# CRISP FLUSH-LEFT SWISS KEY (airy vertical spacing, locked to left rail)
# ===========================================================================
ax_leg.set_facecolor(C["white"])
ax_leg.set_xlim(0.0, 1.0)
ax_leg.set_ylim(0.0, 1.0)
for sp in ax_leg.spines.values():
    sp.set_visible(False)
ax_leg.set_xticks([])
ax_leg.set_yticks([])

ax_leg.plot([0.0, 1.0], [0.94, 0.94], color=RULE_COL, linewidth=0.65)

sw_y = 0.49
sw_h = 0.165   # 0.165 * 0.38 in = 0.0627 in (4.5 pt sleek ribbon)

ax_leg.text(0.0, sw_y + sw_h / 2.0, "Error added to momentum (× momentum)",
            ha="left", va="center", fontsize=FS_LBL, color=INK)

x_start = 0.340
x_end = 1.000
n_sw = len(KEYS)
gap = 0.006
sw_w = (x_end - x_start - gap * (n_sw - 1)) / n_sw

for i in range(n_sw):
    x0 = x_start + i * (sw_w + gap)
    ax_leg.add_patch(Rectangle((x0, sw_y), sw_w, sw_h,
                               facecolor=CRIMSON_RAMP[i], edgecolor="none"))
    txt_col = RED_TXT if i == n_sw - 1 else SLATE
    ax_leg.text(x0 + sw_w / 2.0, 0.33, SIZE_LABELS[i],
                ha="center", va="top", fontsize=FS_LBL, color=txt_col)

# ---- save exact 1:1 vector PDF + 300-DPI PNG ------------------------------
out_dir = os.path.join(ROOT, "paper", "figures_v2", "round19")
os.makedirs(out_dir, exist_ok=True)
pdf_path = os.path.join(out_dir, "r19_g3_swiss.pdf")
png_path = os.path.join(out_dir, "r19_g3_swiss.png")
fig.savefig(pdf_path)
fig.savefig(png_path, dpi=300)
plt.close(fig)
print(f"Saved {pdf_path} and {png_path}")
