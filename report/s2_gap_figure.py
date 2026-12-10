"""Figure: does the ticker's gap to the 4-bit float copy grow with training? (stage 2, 2026-12-04)

(a) GPT-2 small, continued training (P1 length, 100M tokens): gap to P1's 4-bit float copy (Muon, fp32 master,
    seed-matched) over training, for the 8-bit carry (P1, fp32 scales; W1c, FP8 scales), the tuned 6-bit carry and
    the tuned 4-bit carry (W1d, FP8 scales). FP8-scale arms carry about +0.001 from the scales themselves (W1c).
(b) 45M from scratch (P2, 0.9B tokens, about 20 tokens per parameter): ticker minus float copy over training.
Lines are means over seeds 1-3; bands span the lowest and highest seed. Intermediate evaluations have no per-window
errors stored, so the band is seed spread only.

    python report/s2_gap_figure.py  ->  paper/icml/figures/gap_over_training.pdf (+ .png preview in runs/s2/figs/)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper", "icml", "figures")
PREVIEW = os.path.join(ROOT, "runs", "s2", "figs")
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "figure.dpi": 150})
# the paper's fixed colours (paper/make_figures.py): ticker = orange; others by carry width
COL = {"t8": "#c2410c", "t8f8": "#ea580c", "t6": "#2563eb", "t4": "#7c3aed", "p2": "#c2410c"}


def evals(path):
    d = json.load(open(os.path.join(ROOT, path)))
    return d["tokens_per_step"], dict((int(s), v) for s, v in d["evals"])


def gap_curve(arm_fmt, ref_fmt, min_step):
    xs, per_seed = None, []
    for s in (1, 2, 3):
        tps, a = evals(arm_fmt.format(s=s))
        _, b = evals(ref_fmt.format(s=s))
        steps = sorted(k for k in a if k in b and k >= min_step)
        xs = [k * tps / 1e6 for k in steps]
        per_seed.append([a[k] - b[k] for k in steps])
    mean = [sum(v) / 3 for v in zip(*per_seed)]
    lo = [min(v) for v in zip(*per_seed)]
    hi = [max(v) for v in zip(*per_seed)]
    return xs, mean, lo, hi


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(PREVIEW, exist_ok=True)
    ref1 = "runs/paper/P1/q4_float_copy_lr0.001_s{s}.json"
    panel_a = [
        ("t4", "4-bit carry, tuned (2.09 B)", "runs/s2/W1d/q4_t4_m8_hysx0.5_f8_lr0.001_s{s}.json"),
        ("t6", "6-bit carry, tuned (2.34 B)", "runs/s2/W1d/q4_t6_m8_hysx1_soft50_f8_lr0.001_s{s}.json"),
        ("t8f8", "8-bit carry, FP8 scales (2.59 B)", "runs/s2/W1c/q4_t8_m8_f8_lr0.001_s{s}.json"),
        ("t8", "8-bit carry, fp32 scales (2.78 B)", "runs/paper/P1/q4_t8_m8_lr0.001_s{s}.json"),
    ]
    fig, axs = plt.subplots(2, 1, figsize=(3.25, 3.6), constrained_layout=True)
    ax = axs[0]
    summary = {"a": {}, "b": {}}
    for key, label, fmt in panel_a:
        xs, m, lo, hi = gap_curve(fmt, ref1, 200)
        ax.fill_between(xs, lo, hi, color=COL[key], alpha=0.15, lw=0)
        ax.plot(xs, m, color=COL[key], lw=1.1, label=label, ls="--" if key == "t8" else "-")
        summary["a"][label] = {"tokens_M": [round(x, 1) for x in xs], "mean_gap": [round(v, 5) for v in m]}
    ax.axhline(0, color="#6b7280", lw=0.5)
    ax.set_xlabel("tokens trained (millions)")
    ax.set_ylabel("loss gap to float copy")
    ax.set_title("(a) GPT-2 small, continued training")
    ax.legend(frameon=False, loc="upper left")

    ax = axs[1]
    xs, m, lo, hi = gap_curve("runs/paper/P2/q4_t8_m8_lr0.04_s{s}.json",
                              "runs/paper/P2/q4_float_copy_lr0.04_s{s}.json", 2000)
    xs = [x / 1000 for x in xs]
    ax.fill_between(xs, lo, hi, color=COL["p2"], alpha=0.15, lw=0)
    ax.plot(xs, m, color=COL["p2"], lw=1.1, label="8-bit carry, fp32 scales")
    summary["b"] = {"tokens_B": [round(x, 3) for x in xs], "mean_gap": [round(v, 5) for v in m]}
    ax.axhline(0, color="#6b7280", lw=0.5)
    ax.set_xlabel("tokens trained (billions)")
    ax.set_ylabel("loss gap to float copy")
    ax.set_title("(b) 45M from scratch, 20 tokens per parameter")
    ax.legend(frameon=False, loc="upper right")

    fig.savefig(os.path.join(OUT, "gap_over_training.pdf"))
    fig.savefig(os.path.join(PREVIEW, "gap_over_training.png"), dpi=200)
    json.dump(summary, open(os.path.join(PREVIEW, "gap_over_training.json"), "w"))
    for k, v in summary["a"].items():
        g = v["mean_gap"]
        print(f"(a) {k:34s} at 10M {g[next(i for i, x in enumerate(v['tokens_M']) if x >= 9.8)]:+.4f}  "
              f"at 50M {g[next(i for i, x in enumerate(v['tokens_M']) if x >= 49)]:+.4f}  end {g[-1]:+.4f}")
    g = summary["b"]["mean_gap"]
    t = summary["b"]["tokens_B"]
    for q in (0.1, 0.3, 0.6):
        print(f"(b) at {q}B {g[next(i for i, x in enumerate(t) if x >= q)]:+.4f}")
    print(f"(b) end {g[-1]:+.4f}")


if __name__ == "__main__":
    main()
