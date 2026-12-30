"""G7 Round 2 (r35_g7_swiss) — Qwen3.5-4B RL on MATH-500 & 96 GB GPU Fit (Swiss ICML 2-Col).

Refinements from Malcolm's feedback:
  - Added directional arrowheads (start -> final) on every trajectory in Panel 1 so RL
    improvement reads clearly as gain rather than a range.
  - Dropped redundant '16-bit' and 'post-RL quant' items from Panel 1's key (already stated
    on the row labels), leaving a single crisp 'start to final (±1 SE)' encoding.
  - Fixed Panel 2's memory key to explicitly account for BOTH GPU VRAM fill colors
    (paired Cobalt + Slate swatch for Ticker / baseline GPU VRAM, plus crimson-hatched
    offloaded state).
  - Exact ICML 2-column vector PDF (6.75 x 2.74 in = 486.00 x 197.28 pt), pure
    Lato-Regular Type 42 strictly [7.0, 7.5] pt.
"""
import os
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, NullLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import C, ROOT, load, mse, dedupe_curve  # noqa: E402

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

# ---- Load verified data dynamically ---------------------------------------
w3 = load("runs/s3/W3/w3_summary.json")
w3g = load("runs/s3/W3g/w3g_summary.json")
w3s2 = load("runs/s3/W3s2_dl/a5/W3s2/decision.json")

ps = w3["per_seed"]
fl_seeds = [ps[str(s)]["float"] * 100.0 for s in (1, 2, 3)]
fg_seeds = [ps[str(s)]["float_gptq"] * 100.0 for s in (1, 2, 3)]
fr_seeds = [ps[str(s)]["float_rtn"] * 100.0 for s in (1, 2, 3)]
cp_seeds = [ps[str(s)]["copy4"] * 100.0 for s in (1, 2, 3)]
tr_seeds = [ps[str(s)]["ticker"] * 100.0 for s in (1, 2, 3)]
tg_seeds = [w3g["score"][str(s)] * 100.0 for s in (1, 2, 3)]

fl_start = float(w3["start_16bit"]["mean"])
rtn_start = float(w3["start_4bit"]["mean"])
tg_start = st.mean(dedupe_curve(w3g["runs"][str(s)]["curve"])[0][1] * 100.0 for s in (1, 2, 3))

cp_run = load(w3["runs"]["copy4_s1"]["file"])
offload_gb = (
    cp_run["decoder_matrix_weights"]
    * (cp_run["state_bytes_held"] - cp_run["state_bytes_on_gpu"])
    / 1e9
)
det = w3s2["detail"]
card_gb = float(det["W3s2-M"]["card_gb"])
mem_float = float(det["W3s2-F"]["peak_gpu_gb"])
mem_ticker = float(det["W3s2-A"]["peak_gpu_gb"])
mem_copy4_gpu = float(det["W3s2-C"]["peak_gpu_gb"])
mem_copy4_tot = mem_copy4_gpu + offload_gb

# ---- Exact ICML 2-column canvas (6.75 x 2.74 in = 486.00 x 197.28 pt) ----
WD, HT = 6.75, 2.74
fig = plt.figure(figsize=(WD, HT), dpi=300)

left_in = 1.32
right_in = 0.14
mid_gap = 0.62
left_w = 3.07
right_w = WD - left_in - right_in - mid_gap - left_w   # 1.60 in
bot_in = 0.72
top_in = 0.28
panel_h = HT - bot_in - top_in

ax1 = fig.add_axes([left_in / WD, bot_in / HT, left_w / WD, panel_h / HT])
ax2 = fig.add_axes([(left_in + left_w + mid_gap) / WD, bot_in / HT, right_w / WD, panel_h / HT])
ax_leg = fig.add_axes([left_in / WD, 0.04 / HT, (WD - left_in - right_in) / WD, 0.26 / HT])

for ax, gaxis in ((ax1, "x"), (ax2, "y")):
    ax.set_facecolor(C["white"])
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COL)
    ax.spines["bottom"].set_color(SPINE_COL)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.grid(axis=gaxis, color=GRID_COL, linewidth=0.55, zorder=0)

# ===========================================================================
# LEFT PANEL: 4B RL on MATH-500 (directional start -> final arrows!)
# ===========================================================================
fg_mean, _ = mse(fg_seeds)
ax1.axvline(fg_mean, color=SLATE_LT, linewidth=0.80, linestyle=(0, (3.0, 2.2)), zorder=1)

rows = [
    ("16-bit RL (unrounded)", fl_start,  fl_seeds, SLATE,   (0, (2.6, 1.8)), "s", False, 1.10),
    ("16-bit RL then GPTQ",   None,      fg_seeds, SLATE,   None,            "D", True,  1.10),
    ("fp32 copy (RTN start)", rtn_start, cp_seeds, SLATE,   "-",             "o", False, 1.15),
    ("Ticker (GPTQ start)",   tg_start,  tg_seeds, BLUE,    "-",             "o", False, 1.60),
    ("16-bit RL then RTN",    None,      fr_seeds, SLATE,   None,            "D", True,  1.10),
    ("Ticker (RTN start)",    rtn_start, tr_seeds, BLUE_MD, "-",             "o", False, 1.25),
]
ys = [5.0, 4.0, 3.0, 2.0, 1.0, 0.0]

for y, (lbl, s_val, seeds, col, ls, mk, hollow, lw) in zip(ys, rows):
    m, se = mse(seeds)
    if s_val is not None:
        line_col = SLATE_LT if ls != "-" else col
        ax1.annotate(
            "", xy=(m - 0.50, y), xytext=(s_val + 0.30, y),
            arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.20",
                            color=line_col, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0),
            zorder=3,
        )
        ax1.plot(s_val, y, "o", ms=3.9, mfc=C["white"], mec=col, mew=1.05, zorder=4)

    for sx, dy in zip(seeds, [-0.15, 0.0, 0.15]):
        ax1.plot(sx, y + dy, "o", ms=2.2, color=col, alpha=0.35, mew=0.0, zorder=3)

    if hollow:
        ax1.errorbar([m], [y], xerr=[se], fmt=mk, ms=4.3,
                     mfc=C["white"], mec=col, mew=1.05, ecolor=col,
                     elinewidth=0.95, capsize=0, zorder=5)
    else:
        ax1.errorbar([m], [y], xerr=[se], fmt=mk, ms=4.6 if col == BLUE else 4.3,
                     color=col, ecolor=col, elinewidth=0.95, capsize=0,
                     mec=C["white"], mew=0.45, zorder=6 if col == BLUE else 5)

    # Concise final value with crisp white halo so dashed reference line breaks cleanly behind 81.7%
    x_txt = max(max(seeds), m + se) + 0.55
    ax1.text(x_txt, y, f"{m:.1f}%", ha="left", va="center", fontsize=FS_LBL,
             color=BLUE if col == BLUE else SLATE,
             bbox=dict(facecolor=C["white"], edgecolor="none", pad=0.6), zorder=7)

ax1.set_xlim(67.2, 89.2)
ax1.set_ylim(-0.62, 5.62)
ax1.xaxis.set_major_locator(FixedLocator([70, 75, 80, 85]))
ax1.xaxis.set_minor_locator(NullLocator())
ax1.yaxis.set_major_locator(FixedLocator(ys))
ax1.set_yticklabels([r[0] for r in rows], fontsize=FS_LBL, color=AXIS_INK)
ax1.yaxis.set_minor_locator(NullLocator())
ax1.tick_params(axis="x", which="major", labelsize=FS_LBL, colors=SLATE_MD,
                length=2.6, width=0.6, pad=2.8)
ax1.tick_params(axis="y", which="major", length=0.0, pad=5.0)
ax1.set_xlabel("MATH-500 accuracy (%)", fontsize=FS_HDR, color=AXIS_INK, labelpad=3.8)
ax1.set_title("4B RL on MATH-500 (n = 3 seeds)", loc="left",
              fontsize=FS_HDR, fontweight="regular", color=INK, pad=6.0)

# ===========================================================================
# RIGHT PANEL: Memory on 96 GB GPU
# ===========================================================================
xs = [0, 1, 2]
bw = 0.58

ax2.bar(0, mem_float, width=bw, color=SLATE_LT, edgecolor="none", zorder=3)
ax2.bar(1, mem_ticker, width=bw, color=BLUE, edgecolor="none", zorder=3)
ax2.bar(2, mem_copy4_gpu, width=bw, color=SLATE_LT, edgecolor="none", zorder=3)
ax2.bar(2, offload_gb, bottom=mem_copy4_gpu, width=bw,
        facecolor=RED_BG, edgecolor=RED, linewidth=0.80, hatch="///", zorder=4)

ax2.axhline(card_gb, color=RED, linewidth=0.90, linestyle=(0, (3.0, 2.0)), zorder=5)
ax2.text(-0.46, card_gb + 2.2, "96 GB GPU", ha="left", va="bottom",
         fontsize=FS_LBL, color=RED, zorder=6)

ax2.text(0, (mem_float + card_gb) / 2.0 - 0.2, f"{round(mem_float)} GB", ha="center", va="center",
         fontsize=FS_LBL, color=AXIS_INK, zorder=6)
ax2.text(1, (mem_ticker + card_gb) / 2.0 - 0.2, f"{round(mem_ticker)} GB", ha="center", va="center",
         fontsize=FS_LBL, color=BLUE, zorder=6)
ax2.text(2, mem_copy4_tot + 2.2, f"{round(mem_copy4_tot)} GB", ha="center", va="bottom",
         fontsize=FS_LBL, color=RED, zorder=6)

ax2.set_xlim(-0.55, 2.55)
ax2.set_ylim(0.0, 118.0)
ax2.xaxis.set_major_locator(FixedLocator(xs))
ax2.set_xticklabels(["16-bit RL", "Ticker", "fp32 copy"], fontsize=FS_LBL, color=AXIS_INK)
ax2.xaxis.set_minor_locator(NullLocator())
ax2.yaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
ax2.yaxis.set_minor_locator(NullLocator())
ax2.tick_params(axis="x", which="major", length=0.0, pad=4.2)
ax2.tick_params(axis="y", which="major", labelsize=FS_LBL, colors=SLATE_MD,
                length=2.6, width=0.6, pad=2.8)
ax2.set_ylabel("Memory (GB)", fontsize=FS_HDR, color=AXIS_INK, labelpad=4.0)
ax2.set_title("Memory on 96 GB GPU", loc="left",
              fontsize=FS_HDR, fontweight="regular", color=INK, pad=6.0)

# ===========================================================================
# LEAN, COLOR-COMPLETE EXTERNAL BOTTOM KEY
# ===========================================================================
ax_leg.set_xlim(0.0, 1.0)
ax_leg.set_ylim(0.0, 1.0)
ax_leg.axis("off")
ax_leg.plot([0.0, 1.0], [0.88, 0.88], color=RULE_COL, linewidth=0.65, clip_on=False)

ym = 0.34
total_w = WD - left_in - right_in
p2_start = (left_w + mid_gap) / total_w
sep_x = (left_w + mid_gap * 0.5) / total_w

# Left half: ONLY the non-redundant start -> final (±1 SE) encoding!
lx = 0.010
ax_leg.plot(lx, ym, "o", ms=3.8, mfc=C["white"], mec=SLATE, mew=1.05, clip_on=False)
ax_leg.annotate("", xy=(lx + 0.042, ym), xytext=(lx + 0.008, ym),
                arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.19",
                                color=SLATE, lw=1.10, shrinkA=0, shrinkB=0))
ax_leg.errorbar([lx + 0.058], [ym], xerr=[0.011], fmt="o", ms=4.0, color=SLATE,
                ecolor=SLATE, elinewidth=0.95, capsize=0, mec=C["white"], mew=0.45)
ax_leg.text(lx + 0.078, ym, "start to final (\u00b11 SE)", ha="left", va="center",
            fontsize=FS_LBL, color=INK)

ax_leg.plot([sep_x, sep_x], [0.14, 0.56], color=RULE_COL, lw=0.75)

# Right half: paired [Cobalt|Slate] GPU VRAM swatch (accounts for BOTH colors!) + offloaded
rx = p2_start - 0.048
sw = 0.013
sh = 0.34
ax_leg.add_patch(Rectangle((rx, ym - sh / 2), sw, sh, facecolor=BLUE, edgecolor="none"))
ax_leg.add_patch(Rectangle((rx + sw, ym - sh / 2), sw, sh, facecolor=SLATE_LT, edgecolor="none"))
ax_leg.text(rx + 2 * sw + 0.009, ym, "GPU VRAM", ha="left", va="center",
            fontsize=FS_LBL, color=INK)

rx2 = p2_start + 0.118
ax_leg.add_patch(Rectangle((rx2, ym - sh / 2), 0.018, sh,
                           facecolor=RED_BG, edgecolor=RED, linewidth=0.75, hatch="///"))
ax_leg.text(rx2 + 0.027, ym, f"offloaded (+{round(offload_gb)} GB)",
            ha="left", va="center", fontsize=FS_LBL, color=INK)

out_dir = os.path.join(ROOT, "paper", "figures_v2", "round35")
os.makedirs(out_dir, exist_ok=True)
pdf_path = os.path.join(out_dir, "r35_g7_swiss.pdf")
png_path = os.path.join(out_dir, "r35_g7_swiss.png")
fig.savefig(pdf_path)
fig.savefig(png_path, dpi=300)
plt.close(fig)
print(f"Saved {pdf_path} and {png_path}")
