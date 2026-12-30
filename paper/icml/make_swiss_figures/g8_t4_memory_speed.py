"""G8 Round 2 (r36_g8_swiss) — Tesla T4 Memory & Fused Triton Step Time (Swiss ICML 2-Col).

Refinements from Malcolm's feedback:
  - Confirmed T4 usable VRAM = 15,360 MiB = 15.00 GiB exact (runs/paper/P6_fused/RESULT.md L18).
  - Removed the entire redundant left half of the bottom key ('Ticker', 'baseline', 'OOM'
    are already written directly on the rows and bars); placed the sleek hairline key ONLY
    under Panel 2 for the genuinely non-redundant unfused PyTorch stem + hollow circle!
  - Exact ICML 2-column vector PDF (6.75 x 2.70 in = 486.00 x 194.40 pt), pure
    Lato-Regular Type 42 strictly [7.0, 7.5] pt.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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

BLUE = C["blue"]
RED = C["red"]
RED_BG = "#F5D5DA"
SLATE = "#475569"
SLATE_MD = "#64748B"
SLATE_LT = "#94A3B8"
INK = "#141923"
AXIS_INK = "#334155"
SPINE_COL = "#CBD5E1"
GRID_COL = "#EEF1F5"
RULE_COL = "#E2E8F0"

t4_fused = load("runs/paper/P6_fused/t4_summary.json")
t4_mem = load("runs/paper/P6_memory.json")
rf = t4_fused["rows"]
rm = t4_mem["rows"]

oom_row = rm["Qwen/Qwen3.5-2B|a"]
assert oom_row["status"] == "OOM"
oom_peak = float(oom_row["peak_before_oom_GiB"])  # 14.4129 GiB

rows = [
    (6.2, "Standard (AdamW)",
     float(rf["Qwen/Qwen3.5-0.8B|a"]["peak_GiB"]),
     float(rf["Qwen/Qwen3.5-0.8B|a"]["step_seconds"]),
     None, "base"),
    (5.2, "Float Muon",
     float(rf["Qwen/Qwen3.5-0.8B|b"]["peak_GiB"]),
     float(rf["Qwen/Qwen3.5-0.8B|b"]["step_seconds"]),
     None, "base"),
    (4.2, "bf16 training",
     float(rf["Qwen/Qwen3.5-0.8B|c_fused"]["peak_GiB"]),
     float(rf["Qwen/Qwen3.5-0.8B|c_fused"]["step_seconds"]),
     float(rf["Qwen/Qwen3.5-0.8B|c"]["step_seconds"]), "base"),
    (3.2, "bf16 training (layerwise)",
     float(rf["Qwen/Qwen3.5-0.8B|c_lw_fused"]["peak_GiB"]),
     float(rf["Qwen/Qwen3.5-0.8B|c_lw_fused"]["step_seconds"]),
     float(rf["Qwen/Qwen3.5-0.8B|c_lw"]["step_seconds"]), "base"),
    (2.2, "Ticker (layerwise)",
     float(rf["Qwen/Qwen3.5-0.8B|d_fused"]["peak_GiB"]),
     float(rf["Qwen/Qwen3.5-0.8B|d_fused"]["step_seconds"]),
     float(rf["Qwen/Qwen3.5-0.8B|d"]["step_seconds"]), "hero"),
    (0.7, "Standard (AdamW)", oom_peak, None, None, "oom"),
    (-0.3, "Ticker (layerwise)",
     float(rf["Qwen/Qwen3.5-2B|d_fused"]["peak_GiB"]),
     float(rf["Qwen/Qwen3.5-2B|d_fused"]["step_seconds"]),
     float(rf["Qwen/Qwen3.5-2B|d"]["step_seconds"]), "hero"),
]

# ---- Exact ICML 2-column canvas (6.75 x 2.70 in = 486.00 x 194.40 pt) ----
WD, HT = 6.75, 2.70
fig = plt.figure(figsize=(WD, HT), dpi=300)

left_in = 1.44
right_in = 0.14
mid_gap = 0.30
panel_w = (WD - left_in - right_in - mid_gap) / 2.0   # 2.435 in EACH
bot_in = 0.66
top_in = 0.28
panel_h = HT - bot_in - top_in

ax1 = fig.add_axes([left_in / WD, bot_in / HT, panel_w / WD, panel_h / HT])
ax2 = fig.add_axes([(left_in + panel_w + mid_gap) / WD, bot_in / HT, panel_w / WD, panel_h / HT])
# Key rail sits ONLY beneath Panel 2 — zero redundant key under Panel 1!
ax_leg = fig.add_axes([(left_in + panel_w + mid_gap) / WD, 0.04 / HT, panel_w / WD, 0.24 / HT])

BAR_H = 0.60
YMIN, YMAX = -0.88, 6.78
DIV_Y = 1.45

for ax in (ax1, ax2):
    ax.set_facecolor(C["white"])
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COL)
    ax.spines["bottom"].set_color(SPINE_COL)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.grid(axis="x", color=GRID_COL, linewidth=0.55, zorder=0)
    ax.set_ylim(YMIN, YMAX)
    ax.axhline(DIV_Y, color=RULE_COL, linewidth=0.70, zorder=1)

div_fig_y = (bot_in + panel_h * (DIV_Y - YMIN) / (YMAX - YMIN)) / HT
fig.lines.append(Line2D([0.10 / WD, left_in / WD], [div_fig_y, div_fig_y],
                        transform=fig.transFigure, color=RULE_COL, linewidth=0.70))

def y_to_fig(yval):
    return (bot_in + panel_h * (yval - YMIN) / (YMAX - YMIN)) / HT

fig.text(0.10 / WD, y_to_fig(4.2), "0.8B", ha="left", va="center", fontsize=FS_LBL, color=SLATE_MD)
fig.text(0.10 / WD, y_to_fig(0.2), "2B", ha="left", va="center", fontsize=FS_LBL, color=SLATE_MD)

# Left panel: Peak GPU memory on T4 (15,360 MiB = 15.00 GiB)
T4_LIM = 15.0
ax1.axvline(T4_LIM, color=RED, linewidth=0.90, linestyle=(0, (3.0, 2.2)), zorder=2)
ax1.text(T4_LIM, 1.047, "15 GiB T4", ha="center", va="bottom",
         transform=ax1.get_xaxis_transform(), fontsize=FS_LBL, color=RED)

for y, label, peak, s_fused, s_unfused, role in rows:
    if role == "oom":
        ax1.barh(y, T4_LIM, height=BAR_H, color=RED_BG, edgecolor=RED,
                 linewidth=0.65, hatch="////", zorder=3)
        ax1.add_patch(Rectangle((0, y - BAR_H / 2), T4_LIM, BAR_H,
                                fill=False, edgecolor=RED, linewidth=0.65, zorder=4))
        ax1.text(T4_LIM * 0.48, y, f"OOM ({oom_peak:.1f}+ GiB)",
                 ha="center", va="center", fontsize=FS_LBL, color=RED,
                 bbox=dict(facecolor=C["white"], edgecolor="none", pad=1.0, alpha=0.95),
                 zorder=5)
    else:
        col = BLUE if role == "hero" else SLATE_LT
        txt_col = BLUE if role == "hero" else SLATE
        ax1.barh(y, peak, height=BAR_H, color=col, edgecolor="none", zorder=3)
        ax1.text(peak + 0.30, y, f"{peak:.1f}", ha="left", va="center",
                 fontsize=FS_LBL, color=txt_col, zorder=5)

ax1.set_xlim(0.0, 18.2)
ax1.xaxis.set_major_locator(FixedLocator([0, 5, 10, 15]))
ax1.xaxis.set_major_formatter(FixedFormatter(["0", "5", "10", "15"]))
ax1.xaxis.set_minor_locator(NullLocator())
ax1.yaxis.set_major_locator(FixedLocator([r[0] for r in rows]))
ax1.yaxis.set_major_formatter(FixedFormatter([r[1] for r in rows]))
ax1.yaxis.set_minor_locator(NullLocator())
ax1.tick_params(axis="x", which="major", labelsize=FS_LBL, colors=SLATE_MD,
                length=2.6, width=0.6, pad=2.8)
ax1.tick_params(axis="y", which="major", labelsize=FS_LBL, colors=AXIS_INK,
                length=0, pad=5.0)
ax1.set_xlabel("Memory (GiB)", fontsize=FS_HDR, color=AXIS_INK, labelpad=3.2)
ax1.set_title("Peak GPU memory on T4", loc="left", fontsize=FS_HDR,
              fontweight="regular", color=INK, pad=6.0)

# Right panel: Step time on T4
for y, label, peak, s_fused, s_unfused, role in rows:
    if role == "oom":
        ax2.text(0.75, y, "OOM", ha="left", va="center", fontsize=FS_LBL, color=RED, zorder=5)
        continue
    col = BLUE if role == "hero" else SLATE_LT
    line_col = BLUE if role == "hero" else SLATE
    txt_col = BLUE if role == "hero" else SLATE
    ax2.barh(y, s_fused, height=BAR_H, color=col, edgecolor="none", zorder=3)
    if s_unfused is None:
        ax2.text(s_fused + 0.65, y, f"{s_fused:.1f}", ha="left", va="center",
                 fontsize=FS_LBL, color=txt_col, zorder=5)
    else:
        ax2.plot([s_fused, s_unfused], [y, y], color=line_col, linewidth=0.95, zorder=4)
        ax2.plot(s_unfused, y, "o", ms=4.1, mfc=C["white"], mec=line_col, mew=1.05, zorder=5)
        in_col = C["white"] if role == "hero" else INK
        ax2.text(s_fused - 0.60, y, f"{s_fused:.1f}", ha="right", va="center",
                 fontsize=FS_LBL, color=in_col, zorder=5)
        ax2.text(s_unfused + 0.90, y, f"{s_unfused:.1f}", ha="left", va="center",
                 fontsize=FS_LBL, color=line_col, zorder=5)

ax2.set_xlim(0.0, 35.8)
ax2.xaxis.set_major_locator(FixedLocator([0, 10, 20, 30]))
ax2.xaxis.set_major_formatter(FixedFormatter(["0", "10", "20", "30"]))
ax2.xaxis.set_minor_locator(NullLocator())
ax2.yaxis.set_major_locator(FixedLocator([r[0] for r in rows]))
ax2.yaxis.set_major_formatter(FixedFormatter(["" for _ in rows]))
ax2.yaxis.set_minor_locator(NullLocator())
ax2.tick_params(axis="x", which="major", labelsize=FS_LBL, colors=SLATE_MD,
                length=2.6, width=0.6, pad=2.8)
ax2.tick_params(axis="y", which="major", length=0)
ax2.set_xlabel("Time per step (s)", fontsize=FS_HDR, color=AXIS_INK, labelpad=3.2)
ax2.set_title("Step time on T4", loc="left", fontsize=FS_HDR,
              fontweight="regular", color=INK, pad=6.0)

# Focused hairline key ONLY under Panel 2 (zero redundant left key!)
ax_leg.set_xlim(0.0, 1.0)
ax_leg.set_ylim(0.0, 1.0)
ax_leg.axis("off")
ax_leg.plot([0.0, 1.0], [0.88, 0.88], color=RULE_COL, linewidth=0.65, clip_on=False)

ym = 0.34
ax_leg.plot([0.01, 0.08], [ym, ym], color=SLATE, lw=0.95, clip_on=False)
ax_leg.plot(0.08, ym, "o", ms=4.1, mfc=C["white"], mec=SLATE, mew=1.05, clip_on=False)
ax_leg.text(0.115, ym, "unfused PyTorch (bar = fused / native)", ha="left", va="center",
            fontsize=FS_LBL, color=INK)

out_dir = os.path.join(ROOT, "paper", "figures_v2", "round36")
os.makedirs(out_dir, exist_ok=True)
pdf_path = os.path.join(out_dir, "r36_g8_swiss.pdf")
png_path = os.path.join(out_dir, "r36_g8_swiss.png")
fig.savefig(pdf_path)
fig.savefig(png_path, dpi=300)
plt.close(fig)
print(f"Saved {pdf_path} and {png_path}")
