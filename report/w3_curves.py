"""Wave 3 training curves (Qwen3.5-4B, MATH, 200 RL steps, seeds 1-3): exam accuracy, training reward, share of
4-bit values changed per step, answer length. Reads every finished run in runs/s3/W3_dl (the attempt that reached
step 200) and the float arm's rounding results; writes runs/s3/W3/w3_curves.png (and .pdf).
Usage: python report/w3_curves.py"""
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

H = os.path.dirname(os.path.abspath(__file__))
DL = os.path.join(H, "..", "runs", "s3", "W3_dl")
OUT = os.path.join(H, "..", "runs", "s3", "W3")
COL = {"ticker": "#2a78d6", "copy4": "#eb6834", "float": "#eda100"}
NAME = {"ticker": "ticker (4-bit, no copy)", "copy4": "4-bit + fp32 master copy", "float": "16-bit RL"}
INK, MUTED = "#222222", "#777777"

runs = {}
for f in glob.glob(os.path.join(DL, "**", "s3e_*.json"), recursive=True):
    if f.endswith(("_profile.json", "_oom.json")):
        continue
    d = json.load(open(f))
    if d.get("steps_done") == 200:
        runs[(d["arm"], d["seed"])] = d
gptq = {}
for f in glob.glob(os.path.join(DL, "**", "round_float_s*.json"), recursive=True):
    s = int(re.search(r"round_float_s(\d)", f).group(1))
    gptq[s] = 100 * json.load(open(f))["gptq_f8"]["acc"]
assert len(runs) == 9 and len(gptq) == 3, (sorted(runs), sorted(gptq))


def mse(xs):
    m = sum(xs) / len(xs)
    se = (sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs)) ** 0.5
    return m, se


def roll(xs, k=20):
    return [sum(xs[max(0, i - k + 1):i + 1]) / len(xs[max(0, i - k + 1):i + 1]) for i in range(len(xs))]


plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(2, 2, figsize=(11, 7.6))
arms = ("ticker", "copy4", "float")

# (a) exam accuracy
a = ax[0, 0]
for arm in arms:
    steps = [e["step"] for e in runs[(arm, 1)]["evals"]]
    per = [[100 * e["acc"] for e in runs[(arm, s)]["evals"]] for s in (1, 2, 3)]
    for p in per:
        a.plot(steps, p, color=COL[arm], lw=0.8, alpha=0.35)
    mean = [mse([p[i] for p in per]) for i in range(len(steps))]
    a.errorbar(steps, [m for m, _ in mean], yerr=[e for _, e in mean], color=COL[arm], lw=2, marker="o", ms=5,
               capsize=3, label=NAME[arm] + (" (16-bit exam)" if arm == "float" else ""))
gm, ge = mse([gptq[s] for s in (1, 2, 3)])
a.errorbar([206], [gm], yerr=[ge], color=COL["float"], marker="D", ms=7, mfc="white", mew=2, capsize=3, lw=0,
           label="16-bit RL, then GPTQ to 4-bit")
for arm in ("ticker", "copy4"):
    m, _ = mse([100 * runs[(arm, s)]["acc_end"] for s in (1, 2, 3)])
    a.text(212, m, f"{m:.1f}", color=INK, va="center", fontsize=8)
a.text(212, gm, f"{gm:.1f}", color=INK, va="center", fontsize=8)
a.set_xlim(-8, 228)
a.set_xlabel("RL step")
a.set_ylabel("MATH-500 accuracy (%)")
a.set_title("(a) Exam accuracy: mean ± SE of 3 seeds (thin: each seed)", loc="left", fontsize=10)
a.legend(frameon=False, fontsize=8, loc="lower right")
a.grid(axis="y", color="#e6e6e6", lw=0.6)

# (b) training reward
a = ax[0, 1]
for arm in arms:
    per = [[r["reward"] for r in runs[(arm, s)]["train"]] for s in (1, 2, 3)]
    for p in per:
        a.plot(range(1, 201), roll(p), color=COL[arm], lw=0.7, alpha=0.35)
    a.plot(range(1, 201), roll([sum(x) / 3 for x in zip(*per)]), color=COL[arm], lw=2, label=NAME[arm])
a.set_xlabel("RL step")
a.set_ylabel("share of training answers correct")
a.set_title("(b) Training reward, 20-step rolling mean", loc="left", fontsize=10)
a.legend(frameon=False, fontsize=8, loc="lower right")
a.grid(axis="y", color="#e6e6e6", lw=0.6)

# (c) share of 4-bit values changed per step
a = ax[1, 0]
for arm in ("ticker", "copy4"):
    per = [[100 * (r["changed"] or 0) for r in runs[(arm, s)]["train"]] for s in (1, 2, 3)]
    a.plot(range(1, 201), roll([sum(x) / 3 for x in zip(*per)], 10), color=COL[arm], lw=2, label=NAME[arm])
    for p in per:
        a.plot(range(1, 201), roll(p, 10), color=COL[arm], lw=0.7, alpha=0.35)
a.set_yscale("log")
a.set_xlabel("RL step")
a.set_ylabel("4-bit values changed per step (%)")
a.set_title("(c) How many 4-bit values flip each step (10-step mean)", loc="left", fontsize=10)
a.legend(frameon=False, fontsize=8)
a.grid(axis="y", color="#e6e6e6", lw=0.6, which="both")

# (d) answer length
a = ax[1, 1]
for arm in arms:
    per = [[r["mean_len"] for r in runs[(arm, s)]["train"]] for s in (1, 2, 3)]
    a.plot(range(1, 201), roll([sum(x) / 3 for x in zip(*per)]), color=COL[arm], lw=2, label=NAME[arm])
    for p in per:
        a.plot(range(1, 201), roll(p), color=COL[arm], lw=0.7, alpha=0.35)
a.set_xlabel("RL step")
a.set_ylabel("mean answer length (tokens)")
a.set_title("(d) Training answer length, 20-step rolling mean", loc="left", fontsize=10)
a.legend(frameon=False, fontsize=8)
a.grid(axis="y", color="#e6e6e6", lw=0.6)

fig.suptitle("Wave 3: Qwen3.5-4B, RL on MATH, 200 steps, 3 seeds. \nTicker and fp32 copy start from the same "
             "round-to-nearest 4-bit model; 16-bit RL starts from the 16-bit model.", fontsize=10, color=INK, x=0.01,
             ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.94))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"w3_curves.{ext}"), dpi=160)
for arm in arms:
    st = mse([100 * runs[(arm, s)]["evals"][0]["acc"] for s in (1, 2, 3)])
    en = mse([100 * runs[(arm, s)]["acc_end"] for s in (1, 2, 3)])
    ch = sum(sum((r["changed"] or 0) for r in runs[(arm, s)]["train"]) / 200 for s in (1, 2, 3)) / 3
    print(f"{arm}: start {st[0]:.1f}, end {en[0]:.1f} ± {en[1]:.1f}, gain {en[0] - st[0]:+.1f}, "
          f"changed/step {100 * ch:.3f}%")
print(f"float -> GPTQ {gm:.1f} ± {ge:.1f}")
