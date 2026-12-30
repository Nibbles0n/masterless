"""G1 Round 8 — Pure Swiss Booktabs 3-Column Grid (Full-Width, Zero Side Stub).

Refinements applied from Malcolm's Round 5 G1 feedback:
  1. Eliminated the awkward far-left stub column completely: all 3 equal columns and the
     connected 3-segment top bar span 100% of the 6.75 in ICML text width.
  2. Integrated q_{i+1}, 1/2 gap, and q_i directly inline flush-left inside Column 1's chart
     on the exact same Swiss vertical left axis as all text (with a clean short initial flat
     segment before step 1 so q_i sits completely clear of the rising trajectory).
  3. Classic Swiss booktabs rule structure (consistent & minimal):
       - Continuous 3-segment full-width top bar
       - Column headers (fp32 copy | ECO-Muon | Ticker (ours))
       - ONE crisp horizontal midrule separating headers from the body
       - 3 spacious body bands aligned by calm whitespace (no cluttered interior hairlines)
       - ONE crisp bottom rule above the full-width Key
       - ONLY 2 interior vertical column dividers
  4. Restored the single clean straight dashed trajectory in Ticker (matching fp32 copy).
  5. Strict 3-size, 2-weight, 1-family Lato typography (10 pt Bold, 8 pt Regular, 7 pt Regular).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle as R

from style import C, ROOT

# ---- typography: pure Lato (Regular / Bold / Italic), Type 42 vector -----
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

# Strict 3-step Swiss typographic scale
FS_TITLE = 10.0   # Bold:    only the 3 column titles
FS_BODY = 8.0     # Regular: memory totals, middle-row tokens, q_i / q_{i+1}, outcomes
FS_META = 7.0     # Regular: subtitles, ticks, inline annotations, key

# ---- exact numbers from paper/NUMBERS.md & s2f_gpt2.py:ticker_update ------
W4 = 0.5625         # 4-bit codes (0.50) + FP8 block-16 scale (0.0625)
CARRY = 1.00        # int8 carry
MOM8 = 1.03125      # int8 momentum (1.00) + fp32 block-128 scale (0.03125)

L, D = 127, 254     # int8 carry limit & carry units per grid gap
STEP = 55           # illustrative update per step (+55 -> +110 -> 165-254 = -89)
T_CROSS = L / STEP  # exact crossing of 1/2 gap (127/55 = 2.309)
TGT = [STEP * t / D for t in (0, 1, 2, 3)]
CARRY_SEQ = [STEP, 2 * STEP, 3 * STEP - D]   # [+55, +110, -89]

# ---- locked Swiss palette -------------------------------------------------
INK = C["ink"]            # #141923  primary text & 4-bit weight line
SLATE_DK = C["slate_dk"]  # #374151  band subtitles
SLATE = C["slate"]        # #64748B  labels, ticks, arrows, key
SLATE_LT = C["slate_lt"]  # #94A3B8  ECO top bar & ticks
RULE = "#DCE2EA"          # crisp hairlines (header midrule & 2 column dividers)
RULE_DK = "#CBD5E1"       # bottom footer rule & 1/2 gap dashed line
TRACK = "#EEF1F5"         # empty gauge / memory bar track

C_W4 = "#263040"          # 4-bit weight + FP8 scale
C_CARRY = C["blue"]       # #1F4E8C  Mature Prussian Cobalt (8-bit carry)
C_FP32 = "#7B91AC"        # Muted steel blue-grey (fp32 copy everywhere)
C_MOM = C["slate_bar"]    # #D5DCE4  Momentum (fp32 or 8-bit)
C_RED = C["red"]          # #A82438  Matched Sharp Crimson (ONLY where error is lost)

# ---- Full-width Swiss canvas (6.75 in ICML text width) --------------------
WD, HT = 6.75, 3.72
fig = plt.figure(figsize=(WD, HT), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, WD)
ax.set_ylim(0, HT)
ax.axis("off")

def txt(x, y, s, size=FS_META, c=SLATE, ha="left", weight="regular", **kw):
    return ax.text(x, y, s, fontsize=size, color=c, ha=ha, va="baseline",
                   fontweight=weight, **kw)

def rect(x, y, w, h, c, z=2, **kw):
    ax.add_patch(R((x, y), w, h, fc=c, lw=0, zorder=z, **kw))

def arrow(x0, x1, y, c=SLATE):
    ax.annotate(
        "", (x1, y), (x0, y),
        arrowprops=dict(arrowstyle="-|>,head_width=0.12,head_length=0.25",
                        lw=0.78, color=c, shrinkA=0, shrinkB=0),
        zorder=4,
    )

# ---- 100% full-width 3-column grid (zero side stub) -----------------------
X0 = 0.03                      # symmetric tiny outer safety margin
X_END = WD - 0.03              # 6.72 in
GRID_W = X_END - X0            # 6.69 in -> 3 exact equal columns of 2.23 in
CW = GRID_W / 3.0              # 2.23 in
PAD = 0.14                     # clean internal column padding -> inner w = 1.95 in

Y_TOP = 3.66                   # top edge of full-width 3-segment bar
BAR_H = 0.048                  # top structural accent strip
Y_HDR = 3.24                   # ONE crisp booktabs midrule under titles
Y_BOT = 0.30                   # ONE crisp bottom rule above footer key

Q0 = 0.78                      # baseline y for q_i
GAP_H = 1.00                   # height of one full quantization gap (q_i -> q_{i+1})

# ---- booktabs horizontal rules (100% full width) --------------------------
ax.plot([X0, X_END], [Y_HDR, Y_HDR], color=RULE, lw=0.65, zorder=1)
ax.plot([X0, X_END], [Y_BOT, Y_BOT], color=RULE_DK, lw=0.75, zorder=1)

# ---- column definitions ---------------------------------------------------
NAMES = ["fp32 copy", "ECO-Muon", "Ticker (ours)"]
TOP_COLS = [C_W4, SLATE_LT, C_CARRY]
TITLE_COLS = [INK, INK, C_CARRY]
STATE = [
    [(4.00, C_FP32), (4.00, C_MOM)],
    [(W4, C_W4), (MOM8, C_MOM)],
    [(W4, C_W4), (CARRY, C_CARRY), (MOM8, C_MOM)],
]
SUBS = [
    "Updates add up in an fp32 copy",
    "Rounding error goes via momentum",
    "Remainder stays in an 8-bit carry",
]
ENDS = [
    "Weight steps",
    "Small updates are lost",
    "Weight steps, matching fp32",
]

for i in range(3):
    x = X0 + i * CW
    l = x + PAD
    r = x + CW - PAD
    w = r - l
    mid = (l + r) / 2.0

    # Continuous full-width 3-segment top bar
    rect(x, Y_TOP - BAR_H, CW, BAR_H, TOP_COLS[i], z=3)
    if i > 0:
        ax.plot([x, x], [Y_TOP - BAR_H, Y_TOP], color=C["white"], lw=0.95, zorder=4)
        ax.plot([x, x], [Y_BOT, Y_TOP - BAR_H], color=RULE, lw=0.6, zorder=1)

    # ---- Header row (cleanly separated from body by Y_HDR) ----------------
    txt(l, 3.385, NAMES[i], size=FS_TITLE, c=TITLE_COLS[i], weight="bold")

    # ---- Band 1: State memory (0 to 8 B/wt) -------------------------------
    tot = sum(b for b, _ in STATE[i])
    txt(l, 3.04, "State memory", size=FS_META, c=SLATE)
    txt(r, 3.04, f"{tot:.2f} B/wt", size=FS_BODY,
        c=C_CARRY if i == 2 else INK, ha="right")

    by, bh = 2.885, 0.092
    rect(l, by, w, bh, TRACK, z=1)
    acc = l
    for idx_s, (b, col) in enumerate(STATE[i]):
        seg_w = b * w / 8.0
        rect(acc, by, seg_w, bh, col, z=2)
        acc += seg_w
        if idx_s < len(STATE[i]) - 1:
            ax.plot([acc, acc], [by, by + bh], color=C["white"], lw=0.85, zorder=3)

    for b in (0, 2, 4, 6, 8):
        tx = l + b * w / 8.0
        ax.plot([tx, tx], [by - 0.036, by - 0.005], color=SLATE_LT, lw=0.6, zorder=2)
        ha = "left" if b == 0 else ("right" if b == 8 else "center")
        txt(tx, 2.74, "8 B" if b == 8 else str(b), size=FS_META, c=SLATE, ha=ha)

    # ---- Band 2: Where small updates go (calm whitespace separation) ------
    txt(l, 2.48, SUBS[i], size=FS_META, c=SLATE_DK)

    cx = [l + 0.27, mid - (0.035 if i == 1 else 0.0), r - 0.27]
    gw = 0.47
    ty = 2.265
    gy = 2.14
    gh = 0.048

    tokens = [
        ["Δ$w$", "2Δ$w$", "3Δ$w$"],
        ["error $r$", "NS(·)", "4.6% of $r$"],
        [f"{v:+d}".replace("-", "−") for v in CARRY_SEQ],
    ][i]
    half_w = [
        [0.095, 0.125, 0.125],
        [0.185, 0.145, 0.235],
        [0.12, 0.15, 0.12],
    ][i]

    for k in range(3):
        is_red_tok = (i == 1 and k == 2)
        txt(cx[k], ty, tokens[k], size=FS_BODY,
            c=C_RED if is_red_tok else INK, ha="center")
        if k < 2:
            arrow(cx[k] + half_w[k] + 0.06, cx[k + 1] - half_w[k + 1] - 0.06, ty + 0.034)

        g0 = cx[k] - gw / 2.0
        if (i, k) != (1, 1):
            rect(g0, gy, gw, gh, TRACK, z=1)
        if i == 0:
            rect(g0, gy, gw * (k + 1) / 3.0, gh, C_FP32, z=2)
        elif i == 1 and k != 1:
            frac = 1.0 if k == 0 else 0.046
            rect(g0, gy, gw * frac, gh, C_RED, z=2)
        elif i == 2:
            val_w = (CARRY_SEQ[k] / L) * (gw / 2.0)
            rect(cx[k] + min(val_w, 0.0), gy, abs(val_w), gh, C_CARRY, z=2)
            ax.plot([cx[k], cx[k]], [gy - 0.022, gy + gh + 0.022],
                    color=INK, lw=0.7, zorder=4)

    # ---- Band 3: 4-bit weight over 3 steps --------------------------------
    t_max = 3.48
    sx = lambda t: l + (t / t_max) * w
    qy = lambda q: Q0 + q * GAP_H

    # Reference levels: current level, halfway point, next 4-bit value
    ax.plot([l, r], [qy(0.0), qy(0.0)], color=RULE, lw=0.7, zorder=1)
    ax.plot([l, r], [qy(0.5), qy(0.5)], color=RULE_DK, lw=0.7, ls=(0, (3, 2.5)), zorder=1)
    ax.plot([l, r], [qy(1.0), qy(1.0)], color=RULE, lw=0.7, zorder=1)

    # Plain-English inline level labels flush-left inside Col 1 (identical size/weight/color)
    if i == 0:
        txt(l, qy(1.0) + 0.048, "next 4-bit value", size=FS_META, c=INK)
        txt(l, qy(0.5) + 0.048, "halfway point", size=FS_META, c=INK)

    # Step ticks + labels
    for t in (1, 2, 3):
        ax.plot([sx(t), sx(t)], [qy(0.0) - 0.042, qy(0.0)],
                color=SLATE_LT, lw=0.6, zorder=2)
        txt(sx(t), 0.61, f"step {t}" if t == 1 else str(t), size=FS_META, c=SLATE, ha="center")

    if i == 1:
        # ECO-Muon: stuck at q_i; sawtooth rounded back each step
        ax.plot([l, r], [qy(0.0), qy(0.0)], color=INK, lw=2.25,
                zorder=5, solid_capstyle="butt")
        for t in (1, 2, 3):
            ax.plot([sx(t - 1), sx(t)], [qy(0.0), qy(TGT[1])],
                    color=SLATE_LT, lw=1.0, ls=(0, (3, 2)), zorder=3)
            ax.annotate(
                "", (sx(t), qy(0.0) + 0.024), (sx(t), qy(TGT[1])),
                zorder=6,
                arrowprops=dict(arrowstyle="-|>,head_width=0.13,head_length=0.26",
                                lw=1.1, color=C_RED, shrinkA=0, shrinkB=0),
            )
        txt(sx(1.92), qy(TGT[1]) + 0.088, "rounded back each step",
            size=FS_META, c=C_RED, ha="center")
    else:
        # Single clean straight dashed trajectory (identical in fp32 copy & Ticker)
        ax.plot([sx(0), sx(t_max)], [qy(0.0), qy(t_max * STEP / D)],
                color=C_FP32, lw=1.05, ls=(0, (3, 2)), zorder=3)
        # Heavy black 4-bit weight line jumping cleanly at exact (T_CROSS, 1/2 gap)
        ax.plot([l, sx(T_CROSS), sx(T_CROSS), r],
                [qy(0.0), qy(0.0), qy(1.0), qy(1.0)],
                color=INK, lw=2.25, zorder=5,
                solid_capstyle="butt", solid_joinstyle="miter")

        if i == 0:
            for t in (1, 2, 3):
                ax.plot(sx(t), qy(TGT[t]), "o", ms=3.9, color=C_FP32,
                        mec=C["white"], mew=0.65, zorder=6)
            txt(sx(1.24), qy(0.35), "fp32 copy", size=FS_META, c=SLATE, ha="right")
            txt(sx(2.14), qy(0.0) + 0.068, "4-bit weight", size=FS_META, c=INK, ha="right")
        else:
            bw = 0.115
            for t in (1, 2, 3):
                base = 1.0 if t == 3 else 0.0
                y0, y1 = sorted((qy(base), qy(TGT[t])))
                rect(sx(t) - bw / 2.0, y0, bw, y1 - y0, C_CARRY, z=4)
            txt(sx(1.5), qy(0.068), "carry", size=FS_META, c=C_CARRY, ha="center")
            txt(sx(3.0), qy(0.375), "remainder", size=FS_META, c=C_CARRY, ha="center")

    # Flush-left bottom verdict (locked to column left axis)
    txt(l, 0.405, ENDS[i], size=FS_BODY, c=INK)

# ---- Footer Key (full width, flush-left with Col 1 content) ---------------
ky = 0.10
kx = X0 + PAD
txt(kx, ky + 0.005, "Key", size=FS_META, c=INK)
kx += 0.38
for col, label, dx in (
    (C_W4, "4-bit weight + FP8 scale", 1.78),
    (C_CARRY, "8-bit carry", 1.12),
    (C_FP32, "fp32 copy", 1.06),
    (C_MOM, "momentum (fp32 in fp32 copy, else 8-bit)", 0.0),
):
    rect(kx, ky, 0.115, 0.072, col, z=2)
    txt(kx + 0.165, ky + 0.005, label, size=FS_META, c=SLATE)
    kx += dx

# ---- save vector PDF + 300-DPI PNG ----------------------------------------
out_dir = os.path.join(ROOT, "paper", "figures_v2", "round8")
os.makedirs(out_dir, exist_ok=True)
pdf_path = os.path.join(out_dir, "r8_g1_swiss.pdf")
png_path = os.path.join(out_dir, "r8_g1_swiss.png")
fig.savefig(pdf_path)
fig.savefig(png_path, dpi=300)
plt.close(fig)
print(f"Saved {pdf_path} and {png_path}")
