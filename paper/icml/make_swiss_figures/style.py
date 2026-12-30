"""Shared styling, palette, and data helpers for the Masterless Muon v2 figure exploration.

Color system: 'Mature Prussian Cobalt + Matched Sharp Crimson + Cool Slate Ink'
  - Hero Blue (Ticker):    #1F4E8C  (H=214, S=64%, L=34%, 8.3:1 on white)
  - Sharp Red (ECO/OOM):   #A82438  (H=351, S=65%, L=40%, 6.8:1 on white, zero orange cast)
  - Cool Slate Neutrals:   #141923 -> #374151 -> #64748B -> #94A3B8 -> #D5DCE4 -> #EEF1F5
"""
import json
import math
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from PIL import Image, ImageDraw, ImageFont

ROOT = "/home/ubuntu/masterless"
V2_DIR = os.path.join(ROOT, "paper", "figures_v2")
OUT_DIR = os.path.join(V2_DIR, "variants")
ART_DIR = "/home/ubuntu/.gemini/antigravity/brain/c72a04d7-e09c-4acc-acc4-1792d1d301ad"
os.makedirs(OUT_DIR, exist_ok=True)

C = {
    # Mature Hero Blue ramp (Ticker, 8b -> 6b -> 4b, fused custom ops)
    "blue_dk": "#12315B",
    "blue": "#1F4E8C",
    "blue_md": "#4F78AD",
    "blue_lt": "#94B0D4",
    "blue_bg": "#EEF3F9",
    # Matched Sharp Crimson Red (ECO / failure / OOM / collapse)
    "red_dk": "#781726",
    "red": "#A82438",
    "red_md": "#C96B78",
    "red_lt": "#E4B2B9",
    "red_bg": "#FAF0F2",
    # Cool Ink & Slate neutrals (all non-failure baselines & unchanged compute)
    "ink": "#141923",
    "slate_dk": "#374151",
    "slate": "#64748B",
    "slate_lt": "#94A3B8",
    "slate_bar": "#D5DCE4",
    "grid": "#EEF1F5",
    "white": "#FFFFFF",
}

COL1 = 3.55   # ICML single column (with breathing room)
COL2 = 6.75   # ICML double column


def apply_style(mode="paper"):
    scale = 1.35 if mode == "poster" else 1.0
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Lato", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": 8.0 * scale,
        "axes.titlesize": 8.6 * scale,
        "axes.titleweight": "bold",
        "axes.titlecolor": C["ink"],
        "axes.titlepad": 8.0 * scale,
        "axes.labelsize": 7.9 * scale,
        "axes.labelcolor": C["slate_dk"],
        "axes.labelpad": 4.8 * scale,
        "xtick.labelsize": 7.3 * scale,
        "ytick.labelsize": 7.3 * scale,
        "xtick.color": C["slate"],
        "ytick.color": C["slate"],
        "xtick.major.size": 2.8 * scale,
        "ytick.major.size": 2.8 * scale,
        "xtick.major.width": 0.6 * scale,
        "ytick.major.width": 0.6 * scale,
        "xtick.major.pad": 3.8 * scale,
        "ytick.major.pad": 3.8 * scale,
        "axes.edgecolor": C["slate_lt"],
        "axes.linewidth": 0.65 * scale,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": C["white"],
        "figure.facecolor": C["white"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": C["white"],
    })


def load(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return json.load(f)


def mse(vals):
    vals = list(vals)
    return (st.mean(vals), st.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0)


def roll(xs, k=20):
    return [st.mean(xs[max(0, i - k + 1):i + 1]) for i in range(len(xs))]


def dedupe_curve(pts):
    """Deduplicate trailing or repeated steps (e.g. W3g seed 2 duplicate step 200)."""
    seen = {}
    for step, val in pts:
        seen[step] = val
    return sorted(seen.items())


def style_ax(ax, grid_axis="y", kill_minor=True):
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=C["grid"], linewidth=0.6, zorder=0)
    else:
        ax.grid(False)
    if kill_minor:
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())


def save_variant(fig, family, variant_idx, dpi=300):
    base = f"{family}_v{variant_idx}"
    png_path = os.path.join(OUT_DIR, f"{base}.png")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"saved {base}.png")
    return png_path


def build_triptych(family, title, subtitle, captions, out_name=None):
    """Stack or lay out 3 variant PNGs into one crisp labeled comparison sheet in ART_DIR."""
    paths = [os.path.join(OUT_DIR, f"{family}_v{i}.png") for i in (1, 2, 3)]
    imgs = [Image.open(p).convert("RGB") for p in paths]
    # Decide horizontal (for narrow 1-col plots) vs vertical stack (for wide 2-col plots)
    avg_ar = sum(im.width / im.height for im in imgs) / 3.0
    pad = 36
    header_h = 96
    cap_h = 44
    bg = (248, 250, 252)
    border = (213, 220, 228)

    try:
        f_title = ImageFont.truetype("/usr/share/fonts/truetype/lato/Lato-Bold.ttf", 34)
        f_sub = ImageFont.truetype("/usr/share/fonts/truetype/lato/Lato-Regular.ttf", 21)
        f_cap = ImageFont.truetype("/usr/share/fonts/truetype/lato/Lato-Bold.ttf", 23)
    except Exception:
        f_title = f_sub = f_cap = ImageFont.load_default()

    if avg_ar < 1.65:
        # 3-up horizontal grid (normalized height)
        target_h = 760
        resized = [im.resize((int(im.width * target_h / im.height), target_h), Image.Resampling.LANCZOS) for im in imgs]
        cw = max(im.width for im in resized) + 28
        ch = target_h + cap_h + 24
        W = pad * 4 + cw * 3
        H = header_h + ch + pad * 2
        canvas = Image.new("RGB", (W, H), bg)
        draw = ImageDraw.Draw(canvas)
        draw.text((pad, 24), title, fill=(20, 25, 35), font=f_title)
        draw.text((pad, 66), subtitle, fill=(100, 116, 139), font=f_sub)
        for i, (im, cap) in enumerate(zip(resized, captions)):
            x0 = pad + i * (cw + pad)
            y0 = header_h + pad // 2
            draw.rounded_rectangle([x0, y0, x0 + cw, y0 + ch], radius=10, fill=(255, 255, 255), outline=border, width=2)
            draw.text((x0 + 16, y0 + 11), cap, fill=(31, 78, 140), font=f_cap)
            px = x0 + (cw - im.width) // 2
            py = y0 + cap_h + 6
            canvas.paste(im, (px, py))
    else:
        # 3-up vertical stack (normalized width = 1850 px)
        target_w = 1860
        resized = [im.resize((target_w, int(im.height * target_w / im.width)), Image.Resampling.LANCZOS) for im in imgs]
        cw = target_w + 36
        W = cw + pad * 2
        H = header_h + sum(im.height + cap_h + 30 + pad for im in resized) + pad
        canvas = Image.new("RGB", (W, H), bg)
        draw = ImageDraw.Draw(canvas)
        draw.text((pad, 22), title, fill=(20, 25, 35), font=f_title)
        draw.text((pad, 64), subtitle, fill=(100, 116, 139), font=f_sub)
        y0 = header_h + pad // 2
        for im, cap in zip(resized, captions):
            ch = im.height + cap_h + 26
            draw.rounded_rectangle([pad, y0, pad + cw, y0 + ch], radius=10, fill=(255, 255, 255), outline=border, width=2)
            draw.text((pad + 18, y0 + 11), cap, fill=(31, 78, 140), font=f_cap)
            canvas.paste(im, (pad + 18, y0 + cap_h + 8))
            y0 += ch + pad

    fname = out_name or f"sheet_{family}.png"
    out_art = os.path.join(ART_DIR, fname)
    canvas.save(out_art)
    print(f"built triptych {out_art} ({canvas.size})")
    return out_art
