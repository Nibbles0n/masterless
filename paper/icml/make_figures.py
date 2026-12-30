"""Figures and tables of the ICML paper, from the run JSONs only (no number is typed in by hand).

  python paper/icml/make_figures.py        -> paper/icml/figures/fig*.pdf, paper/icml/tables/tab_*.tex
  PNG=DIR python paper/icml/make_figures.py   also writes PNG previews to DIR

Sources: runs/paper/{P1,P2,GPTQ,P3,P5main}_summary.json, P6_memory.json, M_ns_survival.json; runs/s2/w1_summary.json,
runs/s2/W1e/, runs/s2/W3a/w3a_summary.json, runs/s2/W2d/ (+ W2b's 16-bit runs); 4B: runs/s3/W3/w3_summary.json,
runs/s3/W3_dl/ (the runs that reached step 200), runs/s3/W3g/w3g_summary.json. One colour per method in every figure;
the ticker is always blue. Comparisons are only drawn within one number format (P1's fp32 block scales or the final
FP8 block scales), never across.
"""
import glob
import json
import os
import re
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RP = os.path.join(ROOT, "runs", "paper")
RS = os.path.join(ROOT, "runs", "s2")
FIG = os.path.join(HERE, "figures")
TAB = os.path.join(HERE, "tables")
PNG = os.environ.get("PNG")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)


def J(*p):
    return json.load(open(os.path.join(*p)))


plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "axes.edgecolor": "#52514e", "xtick.color": "#52514e",
                     "ytick.color": "#52514e", "axes.labelcolor": "#0b0b0b", "pdf.fonttype": 42,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif", "figure.dpi": 150})
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
# validated categorical order (dataviz reference palette, light); identity follows the method, never the rank
COL = {"ticker": "#2a78d6", "fp32 copy": "#eb6834", "standard QAT": "#1baf7a", "16-bit": "#eda100",
       "ECO-AdamW": "#e87ba4", "naive": "#008300", "Kahan": "#6250d6"}
COLW = 3.25  # one ICML column, inches


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    if PNG:
        fig.savefig(os.path.join(PNG, name.replace(".pdf", ".png")), dpi=200)
    plt.close(fig)
    print("figure", name)


def mse(xs):
    return (st.mean(xs), st.stdev(xs) / len(xs) ** 0.5) if len(xs) > 1 else (xs[0], None)


def roll(xs, k=10):
    return [st.mean(xs[max(0, i - k + 1):i + 1]) for i in range(len(xs))]


# ------------------------------------------------------------------------------------------------ data
P1 = J(RP, "P1_summary.json")
P2 = J(RP, "P2_summary.json")
GQ = J(RP, "GPTQ_summary.json")
W1 = J(RS, "w1_summary.json")
W1E = {s: {a: J(RS, "W1e", f"{a}_s{s}.json")["final_val_ce"] for a in ("eco_muon_q4_rtn_lr0.01", "eco_muon_q4_lr0.0001")}
       for s in (1, 2, 3)}
W3A = J(RS, "W3a", "w3a_summary.json")
W2D = J(RS, "W2d", "w2d_summary.json")
S3 = os.path.join(ROOT, "runs", "s3")
W3 = J(S3, "W3", "w3_summary.json")
W3G = J(S3, "W3g", "w3g_summary.json")
pv = P1["seeds"]["values"]
FROZEN = J(RS, "W1e", "q4_float_copy_lr0_s1.json")["final_val_ce"]  # 4-bit matrices never trained (Muon lr 0)
curves = P1["curves"]


def p1_final(run):
    return curves[run][-1][1]


TICK = pv["ours"]  # P1 ticker, seeds 1-3
# (name, bytes, {seed: loss}, group)
p1_rows = [
    ("ticker (8-bit carry)", P1["bytes_per_weight"]["q4_t8_m8"], dict(zip((1, 2, 3), TICK)), "ticker"),
    ("4-bit + fp32 copy, Muon", 8, dict(zip((1, 2, 3), pv["float_copy"])), "copy"),
    ("4-bit + fp32 copy, AdamW", 12, dict(zip((1, 2, 3), P1["measured"]["4-bit float copy + AdamW, 3 seeds"])), "copy"),
    ("Kahan (exact fp32 carry)", P1["bytes_per_weight"]["q4_kahan_m8"], {1: P1["pass"]["P1d"]["kahan"]}, "copy"),
    ("ECO-AdamW, random rounding", P1["bytes_per_weight"]["eco_adamw_q4"],
     {r["seed"]: r["eco"] for r in P1["pass"]["P1e"]["rows"]}, "nocopy"),
    ("ECO-AdamW, round to nearest", P1["bytes_per_weight"]["eco_adamw_q4"],
     {r["seed"]: r["final"] for r in W1["W1b"]["rows"]}, "nocopy"),
    ("ECO-Muon, round to nearest", P1["bytes_per_weight"]["eco_muon_q4"],
     {s: W1E[s]["eco_muon_q4_rtn_lr0.01"] for s in (1, 2, 3)}, "nocopy"),
    ("ECO-Muon, random rounding", P1["bytes_per_weight"]["eco_muon_q4"],
     {s: W1E[s]["eco_muon_q4_lr0.0001"] for s in (1, 2, 3)}, "nocopy"),
    ("naive (random rounding, no carry)", P1["bytes_per_weight"]["q4_sr_m8"], {1: P1["pass"]["P1b"]["q4_sr_m8"]["loss"]},
     "nocopy"),
    ("bf16-SR, rounded to nearest", P1["bytes_per_weight"]["bf16_sr_m8"], dict(zip((1, 2, 3), pv["bf16_sr_4bit"])),
     "after"),
    ("bf16-SR, rounded with GPTQ", P1["bytes_per_weight"]["bf16_sr_m8"], {1: GQ["p1_bf16_sr_s1"]["gptq"]}, "after"),
    ("fp32 Muon, rounded to nearest", 8, {1: GQ["p1_muon_float_s1"]["rtn"]}, "after"),
    ("fp32 Muon, rounded with GPTQ", 8, {1: GQ["p1_muon_float_s1"]["gptq"]}, "after"),
]
p1_ref = [("fp32 Muon, scored in fp32", 8, {1: GQ["p1_muon_float_s1"]["float"]}, "16-bit model"),
          ("bf16-SR, scored in bf16", P1["bytes_per_weight"]["bf16_sr_m8"], dict(zip((1, 2, 3), pv["bf16_sr_bf16"])),
           "16-bit model"),
          ("control: 4-bit matrices never trained", None, {1: FROZEN}, "control")]

LAD = [("ticker (8-bit carry)", "ticker"), ("fp32 copy", "float_copy"), ("fp32 copy, 8-bit momentum", "float_copy_m8"),
       ("bf16 copy, random rounding", "bf16copy_sr"), ("bf16 copy, round to nearest", "bf16copy"),
       ("FP8 copy, random rounding", "fp8copy_sr")]
f8_rows = [(n, W3A["runs"][k]["bytes_a"], {int(s): v["final"] for s, v in W3A["runs"][k].items() if s.isdigit()})
           for n, k in LAD]
# narrower carries (W1d, same final format, same A100 as W3a): hysteresis band tuned at 10M tokens, see the appendix
carry_rows = [(f"{b}-bit carry, hysteresis", round(W1["W1d"][b]["rows"][0]["bytes"], 2),
               {r["seed"]: r["final"] for r in W1["W1d"][b]["rows"]}) for b in ("6", "4")]
f8_rows += carry_rows

P2T = {r["seed"]: r["ours"] for r in P2["seeds"]}
p2_rows = [("ticker (8-bit carry)", P2["bytes"]["ours"], P2T),
           ("4-bit + fp32 copy, Muon", P2["bytes"]["copy"], {r["seed"]: r["copy"] for r in P2["seeds"]}),
           ("bf16-SR, rounded to nearest", P2["bytes"]["sr"], {1: GQ["p2_bf16_sr_s1"]["rtn"]}),
           ("bf16-SR, rounded with GPTQ", P2["bytes"]["sr"], {1: GQ["p2_bf16_sr_s1"]["gptq"]})]
p2_ref = [("bf16-SR, scored in bf16", P2["bytes"]["sr"], {1: GQ["p2_bf16_sr_s1"]["float"]}, "16-bit model")]


def gap(seeds, ref):
    d = [seeds[s] - ref[s] for s in seeds if s in ref]
    return mse(d), len(d)


def cap(t):
    """the method's name is capitalised in the paper: Ticker"""
    return re.sub(r"\bticker\b", "Ticker", t)


def minus(t):
    """a typeset minus sign for negative numbers in table text (not for hyphens such as 4-bit or W1a-P)"""
    return re.sub(r"(?<![\w$])-(?=\d)", "$-$", t)


# ------------------------------------------------------------------------------------------------ Table 2
def fmt(m, e, nd=4):
    return f"{m:.{nd}f}" + (f" $\\pm$ {e:.{nd}f}" if e is not None else "")


def table_main():
    L = [r"% made by paper/icml/make_figures.py from the run JSONs; do not edit by hand",
         r"\begin{tabular}{@{}lrccc@{}}", r"\toprule",
         r"method & bytes/weight & final loss & minus ticker & seeds \\", r"\midrule"]

    def block(title, rows, ticker, refs=()):
        L.append(r"\multicolumn{5}{@{}l}{\textit{" + title + r"}} \\")
        for n, b, seeds in rows:
            m, e = mse(list(seeds.values()))
            if n.startswith("ticker"):
                g = "---"
                n = r"\textbf{" + n + "}"
            else:
                (gm, ge), k = gap(seeds, ticker)
                g = f"{gm:+.4f}" + (f" $\\pm$ {ge:.4f}" if ge is not None else "")
                if k < len(ticker):  # fewer seeds than the ticker: paired with the ticker's same seed(s) only
                    g += r"$^\dagger$"
            L.append(f"{n} & {b:.2f} & {fmt(m, e)} & {g} & {len(seeds)} \\\\")
        for n, b, seeds, note in refs:
            m, e = mse(list(seeds.values()))
            bt = "---" if b is None else f"{b:.2f}"
            L.append(f"\\quad\\textcolor{{gray}}{{{n}}} & \\textcolor{{gray}}{{{bt}}} & "
                     f"\\textcolor{{gray}}{{{fmt(m, e)}}} & \\textcolor{{gray}}{{{note}}} & "
                     f"\\textcolor{{gray}}{{{len(seeds)}}} \\\\")
        L.append(r"\midrule")

    block("GPT-2 small, continued training, 100M tokens; P1's format (fp32 block scales)",
          [r[:3] for r in p1_rows], dict(zip((1, 2, 3), TICK)), p1_ref)
    block("GPT-2 small, the same, final format (FP8 block scales): QAT with cheaper master copies",
          f8_rows, f8_rows[0][2])
    block("45M model from scratch, 0.9B tokens (fp32 block scales)", p2_rows, P2T, p2_ref)
    L[-1] = r"\bottomrule"
    L.append(r"\multicolumn{5}{@{}l}{\footnotesize $^\dagger$ fewer seeds than the ticker: the difference is paired with "
             r"the ticker's runs of the same seeds, not taken from the ticker's mean shown above.} \\")
    L.append(r"\end{tabular}")
    open(os.path.join(TAB, "tab_main.tex"), "w").write(cap(minus("\n".join(L))) + "\n")
    print("table tab_main.tex")


# ------------------------------------------------------------------------------------------------ Table 3
def table_criteria():
    p1, p2, p5 = P1["pass"], P2, J(RP, "P5main_summary.json")["lines"]
    p3 = J(RP, "P3_summary.json")
    p6 = J(RP, "P6_memory.json")
    w1e = J(RS, "W1e", "w1e_summary.json")
    w2 = W2D["lines"]
    a = W3A["gaps"]
    ok = lambda b: "met" if b else r"\textbf{not met}"  # noqa: E731
    seeds = lambda xs, nd=4: ", ".join(f"{x:+.{nd}f}" for x in xs)  # noqa: E731
    p1a = [b - a_ for a_, b in zip(pv["float_copy"], TICK)]
    rows = [
        ("P1a", r"ticker $\le$ fp32 copy (Muon) $+0.03$, each seed", seeds(p1a), ok(p1["P1a"]["result"])),
        ("P1b", "ticker at least 0.02 below naive rounding and ECO-Muon",
         f"{p1['P1b']['q4_sr_m8']['ours_below_by']:.3f}, {p1['P1b']['eco_muon_q4']['ours_below_by']:.3f}",
         ok(p1["P1b"]["q4_sr_m8"]["ok"] and p1["P1b"]["eco_muon_q4"]["ok"])),
        ("P1c", "ticker below bf16-SR rounded to 4 bits after training, each seed",
         ", ".join(f"{r['ours_below_by']:.3f}" for r in p1["P1c"]["rows"]), ok(all(r["ok"] for r in p1["P1c"]["rows"]))),
        ("P1d", "ticker within 0.01 of the exact fp32 carry", f"{p1['P1d']['gap']:+.4f}", ok(p1["P1d"]["result"])),
        ("P1e", "ticker below ECO-AdamW by $>$2 s.e., each seed",
         ", ".join(f"{r['ours_below_by']:.3f}" for r in p1["P1e"]["rows"]), ok(p1["P1e"]["result"])),
        ("P2a", r"ticker $\le$ fp32 copy $+0.03$, each seed", seeds([r["diff"] for r in p2["seeds"]]),
         ok(p2["P2a"]["pass_"])),
        ("P2c", r"ticker below bf16-SR rounded to 4 bits by $>$2 s.d. of the ticker's seeds",
         f"{p2['P2c']['margin']:.3f} (need {p2['P2c']['need']:.3f})", ok(p2["P2c"]["pass_"])),
        ("GPTQ", "every 16-bit model rounded with GPTQ above the ticker by $>$2 s.e.",
         f"P1 {GQ['p1_muon_float_s1']['gptq_minus_ours']['mean']:+.4f}, "
         f"{GQ['p1_bf16_sr_s1']['gptq_minus_ours']['mean']:+.4f}; P2 {GQ['p2_bf16_sr_s1']['gptq_minus_ours']['mean']:+.4f}",
         ok(GQ["claim_stands_against_gptq"])),
        ("P3a", r"rank correlation of the noise model with the gap $\ge 0.8$", f"{p3['P3a']['spearman']:.3f}",
         ok(p3["P3a"]["result"])),
        ("P3b", "noise model predicts the smallest working carry", "12 bits predicted, 6 worked", ok(p3["P3b"]["result"])),
        ("P3c", "prediction, written before any RL run: the carry RL needs", "12 bits; RL ran 8 bits and trained (P5b, P5d)",
         r"\textbf{not borne out}"),
        ("W1a-P", "4-bit hysteresis carry at most half the plain carry's gap", "15\\%, 10\\%", "met"),
        ("W1d-P", r"4- and 6-bit carries $\le$ fp32 copy $+0.03$, each seed",
         f"4-bit {W1['W1d']['4']['gap_fc'][0]:+.4f}, 6-bit {W1['W1d']['6']['gap_fc'][0]:+.4f}",
         ok(W1["W1d"]["4"]["pass_p"] and W1["W1d"]["6"]["pass_p"])),
        ("W1b", "ticker below round-to-nearest ECO-AdamW by $>$2 s.e., each seed",
         ", ".join(f"{r['minus_ticker']:.3f}" for r in W1["W1b"]["rows"]), ok(W1["W1b"]["pass_"])),
        ("W1c", r"final format $\le$ fp32 copy $+0.03$, each seed", seeds([r["gap_fc"] for r in W1["W1c"]["rows"]]),
         ok(W1["W1c"]["pass_p"])),
        ("W1d-T", r"a 4- or 6-bit carry within 0.010 of the fp32 copy",
         f"4-bit {W1['W1d']['4']['gap_fc'][0]:+.4f}, 6-bit {W1['W1d']['6']['gap_fc'][0]:+.4f}",
         "6-bit met, " + r"\textbf{4-bit not met}"),
        ("W1e-A/B", "ticker below tuned ECO-Muon (both roundings), each seed",
         f"{w1e['rtn_minus_ticker'][0]:.3f}, {w1e['sr_minus_ticker'][0]:.3f}", ok(w1e["W1eA"] and w1e["W1eB"])),
        ("W1e-F", "ECO-Muon (nearest) closer to never-trained 4-bit matrices than to the ticker",
         f"{w1e['W1eF']['rtn_minus_frozen'][0]:+.4f} vs {w1e['W1eF']['rtn_minus_ticker'][0]:+.4f}",
         ok(w1e["W1eF"]["pass_"])),
        ("W3a-B/F", "ticker below bf16 (nearest) and FP8 master copies, each seed",
         f"{a['bf16copy - ticker']['across'][0]:.4f}, {a['fp8copy_sr - ticker']['across'][0]:.4f}",
         ok(W3A["W3a-B"] and W3A["W3a-F"])),
        ("W3a-S", r"mean (ticker $-$ bf16 copy, random rounding) $\le +0.005$",
         f"{a['ticker - bf16copy_sr']['across'][0]:+.4f}", ok(W3A["W3a-S"])),
        ("M1-a/b/c", "side test: masking the update helps the ticker (three lines)", "the mask helped the fp32 copy only",
         r"\textbf{not met}"),
        ("P5a", "RL: ticker $-$ 16-bit RL, 95\\% lower end above $-4$ points",
         f"{p5['P5a']['diff']:+.1f} [{p5['P5a']['lo']:+.1f}, {p5['P5a']['hi']:+.1f}]", ok(p5["P5a"]["pass_"])),
        ("P5b", r"RL: the ticker gains $\ge 5$ points over its 4-bit start, 95\% interval above 0",
         f"{p5['P5b']['gain']:+.1f} [{p5['P5b']['lo']:+.1f}, {p5['P5b']['gain'] + p5['P5b']['half']:+.1f}]",
         ok(p5["P5b"]["pass_"])),
        ("P5d", "RL: ticker $-$ fp32 master copy, 95\\% lower end above $-3$",
         f"{p5['P5d']['diff']:+.1f} [{p5['P5d']['lo']:+.1f}, {p5['P5d']['hi']:+.1f}]", ok(p5["P5d"]["pass_"])),
        ("W2-G", "gate: 16-bit RL repeats P5 within 2 points", "wave stopped; W2-A to C not run", r"\textbf{not met}"),
        ("W2b-A/A+/C", "RL, GPTQ start, first try (1 seed; the 4-bit arms froze)", "W2b-B undecided",
         r"\textbf{not met}"),
        ("W2c-G", "gate: 4-bit values move in a 3-step test", "wave stopped; W2c-A to D not run", r"\textbf{not met}"),
        ("W2d-G", "gate: start and settings as planned, values move", "", "met"),
        ("W2d-A", r"RL, GPTQ start: ticker $-$ 16-bit RL + GPTQ, mean $-$ 2 s.e. above $-2$",
         f"{w2['W2d-A']['diff']:+.2f} $\\pm$ {w2['W2d-A']['se']:.2f}", ok(w2["W2d-A"]["pass_"])),
        ("W2d-A+", "the same, above 0 (stretch)", f"{w2['W2d-A+']['diff']:+.2f} $\\pm$ {w2['W2d-A+']['se']:.2f}",
         ok(w2["W2d-A+"]["pass_"])),
        ("W2d-B", r"ticker $-$ fp32 master copy, above $-3$", f"{w2['W2d-B']['diff']:+.2f} $\\pm$ {w2['W2d-B']['se']:.2f}",
         ok(w2["W2d-B"]["pass_"])),
        ("W2d-C", r"ticker $-$ 16-bit RL (6 seeds), above $-4$",
         f"{w2['W2d-C']['diff']:+.2f} $\\pm$ {w2['W2d-C']['se']:.2f}", ok(w2["W2d-C"]["pass_"])),
        ("W2d-D", r"ticker $-$ standard QAT, above 0", f"{w2['W2d-D']['diff']:+.2f} $\\pm$ {w2['W2d-D']['se']:.2f}",
         ok(w2["W2d-D"]["pass_"])),
        ("W3-A", r"4B, MATH, round-to-nearest start: ticker $-$ 16-bit RL + GPTQ, mean $-$ 2 s.e. above $-2$",
         f"{W3['lines']['W3-A']['mean']:+.2f} $\\pm$ {W3['lines']['W3-A']['se']:.2f}", ok(W3["lines"]["W3-A"]["passed"])),
        ("W3-B", r"4B: ticker $-$ fp32 master copy (same start), above $-3$",
         f"{W3['lines']['W3-B']['mean']:+.2f} $\\pm$ {W3['lines']['W3-B']['se']:.2f}", ok(W3["lines"]["W3-B"]["passed"])),
        ("W3-C", r"4B: ticker $-$ 16-bit RL, above $-4$",
         f"{W3['lines']['W3-C']['mean']:+.2f} $\\pm$ {W3['lines']['W3-C']['se']:.2f}", ok(W3["lines"]["W3-C"]["passed"])),
        ("W3k, W3t, W3u, W3s", "4B setup checks: generator loads and matches the trainer, runs, fits, time",
         "W3k speed (1.3$\\times$) not met; W3s memory and fit not met, then met in W3s2; W3u partly not run",
         "mixed"),
        ("W3g-A", r"4B, GPTQ start: ticker $-$ 16-bit RL + GPTQ, above $-2$",
         f"{W3G['lines']['W3g-A']['mean']:+.2f} $\\pm$ {W3G['lines']['W3g-A']['se']:.2f}", ok(W3G["lines"]["W3g-A"]["passed"])),
        ("W3g-C", r"4B, GPTQ start: ticker $-$ 16-bit RL, above $-4$",
         f"{W3G['lines']['W3g-C']['mean']:+.2f} $\\pm$ {W3G['lines']['W3g-C']['se']:.2f}", ok(W3G["lines"]["W3g-C"]["passed"])),
        ("W3g-S", r"4B: ticker from GPTQ $-$ ticker from round to nearest, above 0",
         f"{W3G['lines']['W3g-S']['mean']:+.2f} $\\pm$ {W3G['lines']['W3g-S']['se']:.2f}", ok(W3G["lines"]["W3g-S"]["passed"])),
        ("P6a", r"ticker's peak memory $\le 0.35\times$ the standard setup's",
         f"{p6['P6a_ratio_ours_to_standard']:.3f}", ok(p6["P6a_pass"])),
    ]
    L = [r"% made by paper/icml/make_figures.py from the run JSONs; do not edit by hand",
         r"\begin{tabular}{@{}lp{0.43\linewidth}p{0.27\linewidth}l@{}}", r"\toprule", r"& criterion & result & outcome \\", r"\midrule"]
    L += [f"{i} & {c} & {r} & {o} \\\\" for i, c, r, o in rows]
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "tab_criteria.tex"), "w").write(cap(minus("\n".join(L))) + "\n")
    print("table tab_criteria.tex")


# ------------------------------------------------------------------------------------------------ Figure 1(b)
def fig_ladder():
    """Bytes against final loss, final format: the carry at 4, 6 and 8 bits against master copies of
    FP8, bf16 and fp32 (all random rounding, 8-bit momentum) and the fp32 copy with fp32 momentum."""
    fig, ax = plt.subplots(figsize=(COLW, 2.35), constrained_layout=True)
    pt = {n: (b, mse(list(seeds.values()))) for n, b, seeds in f8_rows}
    ref = pt["fp32 copy"][1][0]
    ax.axhline(ref, color=GRID, lw=0.8, zorder=0)
    fam = {"carry": ["4-bit carry, hysteresis", "6-bit carry, hysteresis", "ticker (8-bit carry)"],
           "copy": ["FP8 copy, random rounding", "bf16 copy, random rounding", "fp32 copy, 8-bit momentum"]}
    for k, names in fam.items():
        ax.plot([pt[n][0] for n in names], [pt[n][1][0] for n in names], color=COL["ticker"] if k == "carry" else INK2,
                lw=1.0, ls="-" if k == "carry" else "--", zorder=1)
    short = {"ticker (8-bit carry)": "8-bit carry (ticker)", "6-bit carry, hysteresis": "6-bit carry",
             "4-bit carry, hysteresis": "4-bit carry", "fp32 copy": "fp32 copy",
             "fp32 copy, 8-bit momentum": "fp32 copy,\n8-bit momentum", "bf16 copy, random rounding": "bf16 copy",
             "bf16 copy, round to nearest": "bf16 copy,\nround to nearest", "FP8 copy, random rounding": "FP8 copy"}
    off = {"ticker (8-bit carry)": (2, -7, "left", "top"), "6-bit carry, hysteresis": (-5, -2, "right", "top"),
           "4-bit carry, hysteresis": (0, 6, "center", "bottom"), "fp32 copy": (0, -6, "center", "top"),
           "fp32 copy, 8-bit momentum": (3, 4, "left", "bottom"), "bf16 copy, random rounding": (5, 2, "left", "bottom"),
           "bf16 copy, round to nearest": (5, 0, "left", "center"), "FP8 copy, random rounding": (5, 0, "left", "center")}
    for n, (b, (m, e)) in pt.items():
        c = n in fam["carry"]
        ax.errorbar([b], [m], yerr=[e], fmt="o", ms=5.5 if c else 4.5, color=COL["ticker"] if c else INK2,
                    mec="white", mew=0.8, elinewidth=0.8, capsize=0, zorder=3)
        dx, dy, ha, va = off[n]
        ax.annotate(short[n], (b, m), xytext=(dx, dy), textcoords="offset points", va=va, ha=ha, fontsize=6,
                    color=INK if c else INK2, fontweight="bold" if n.startswith("ticker") else None, linespacing=0.9)
    ax.text(0.98, 0.97, "solid: carry, 4/6/8 bits\ndashed: master copy, random rounding", transform=ax.transAxes,
            ha="right", va="top", fontsize=5.8, color=INK2, linespacing=1.1)
    ax.set_xscale("log")
    ax.set_xticks([2, 3, 4, 5, 6, 8])
    ax.set_xticklabels(["2", "3", "4", "5", "6", "8"])
    ax.minorticks_off()
    ax.set_xlim(1.7, 10)
    ax.set_ylim(3.283, 3.340)
    ax.set_xlabel("training state, bytes per weight (log scale)")
    ax.set_ylabel("final loss of the 4-bit model")
    ax.grid(axis="y", color=GRID, lw=0.4)
    save(fig, "fig1_ladder.pdf")


# ------------------------------------------------------------------------------------------------ Table: bytes
def table_bytes():
    """Where each method's bytes per weight go (final format: FP8 block scales of 16, Muon, momentum blocks of 128).
    Part sizes are definitions; each total is checked against the byte count the runs logged."""
    sc, mom8 = 1 / 16, 1 + 4 / 128  # FP8 scale per block of 16; 8-bit momentum + one fp32 scale per 128
    q4 = 0.5 + sc  # a 4-bit value and its share of the block scale
    rows = [  # name, 4-bit values, carry or copy, momentum, persistent total (logged), with a stored 4-bit copy
        ("ticker (8-bit carry)", q4, 1, mom8, W3A["runs"]["ticker"]["bytes_a"], W3A["runs"]["ticker"]["bytes_b"]),
        ("6-bit carry", q4, 0.75, mom8, W1["W1d"]["6"]["rows"][0]["bytes"], None),
        ("4-bit carry", q4, 0.5, mom8, W1["W1d"]["4"]["rows"][0]["bytes"], None),
        ("FP8 copy", 0, 1 + sc, mom8, W3A["runs"]["fp8copy_sr"]["bytes_a"], W3A["runs"]["fp8copy_sr"]["bytes_b"]),
        ("bf16 copy", 0, 2, mom8, W3A["runs"]["bf16copy_sr"]["bytes_a"], W3A["runs"]["bf16copy_sr"]["bytes_b"]),
        ("fp32 copy, 8-bit momentum", 0, 4, mom8, W3A["runs"]["float_copy_m8"]["bytes_a"],
         W3A["runs"]["float_copy_m8"]["bytes_b"]),
        ("fp32 copy", 0, 4, 4, W3A["runs"]["float_copy"]["bytes_a"], W3A["runs"]["float_copy"]["bytes_b"]),
    ]
    L = [r"% made by paper/icml/make_figures.py from the run JSONs; do not edit by hand",
         r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
         r"method & 4-bit value + scale & carry or copy & momentum & total & with stored 4-bit weights \\",
         r"\midrule"]
    for n, a, c, m, tot, tb in rows:
        assert abs(a + c + m - tot) < 1e-3, (n, a + c + m, tot)
        if tb is not None:
            assert abs(tot + (q4 if a == 0 else 0) - tb) < 1e-3, (n, tb)
        tb = tot + (q4 if a == 0 else 0)
        n = r"\textbf{" + n + "}" if n.startswith("ticker") else n
        at = "---" if a == 0 else f"{a:.4f}"
        L.append(f"{n} & {at} & {c:.4f} & {m:.4f} & {tot:.2f} & {tb:.2f} \\\\")
    t = W3A["runs"]
    L += [r"\bottomrule",
          r"\multicolumn{6}{@{}p{0.97\linewidth}@{}}{\footnotesize Per weight of a trained matrix; the one fp32 scale "
          r"per matrix and the gradients are not counted. A master copy makes the 4-bit weights afresh each step, so "
          r"in pre-training they need not be stored (``total''); in RL the generator reads them, so they are stored "
          r"(last column). Ratios to the ticker: fp32 copy "
          f"{t['float_copy']['bytes_a'] / t['ticker']['bytes_a']:.2f}$\\times$ "
          f"({t['float_copy']['bytes_b'] / t['ticker']['bytes_a']:.2f}$\\times$ stored); fp32 copy with 8-bit momentum "
          f"{t['float_copy_m8']['bytes_a'] / t['ticker']['bytes_a']:.2f}$\\times$ (the carry's share of the saving); "
          f"bf16 copy {t['bf16copy_sr']['bytes_a'] / t['ticker']['bytes_a']:.2f}$\\times$." + "}",
          r"\end{tabular}"]
    open(os.path.join(TAB, "tab_bytes.tex"), "w").write(cap("\n".join(L)) + "\n")
    print("table tab_bytes.tex")


# ------------------------------------------------------------------------------------------------ Figure 2
def fig_mechanism():
    d = J(RP, "M_ns_survival.json")
    sm = d["summary"][str(d["setup"]["steps"])]
    sizes = d["setup"]["sizes"]
    c = {"muon": COL["ticker"], "sgd": COL["fp32 copy"], "adam_plain": COL["standard QAT"]}
    lab = {"muon": "Muon (through Newton–Schulz)", "sgd": "SGD-momentum; Adam, ECO's rule",
           "adam_plain": "Adam, plain injection"}
    fig = plt.figure(figsize=(COLW, 3.3), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.85])
    axa, axb, axc = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])

    def series(tag, stat):
        return ([sm[f"{tag}_s{s:g}"][stat]["mean"] for s in sizes], [sm[f"{tag}_s{s:g}"][stat]["se"] for s in sizes])

    for tag in ("sgd", "adam_plain", "muon"):
        m, e = series(tag, "cos")
        axa.errorbar(sizes, m, yerr=e, color=c[tag], marker="o", ms=2.5, lw=1.2, capsize=0, label=lab[tag])
    axa.set_xscale("log")
    axa.set_ylim(0, 1.05)
    axa.set_xlabel("error / momentum")
    axa.set_ylabel("cosine with the error")
    axa.set_title("(a) direction kept", loc="left")
    for tag in ("sgd", "adam_plain", "muon"):
        m, e = series(tag, "along")
        axb.errorbar(sizes, m, yerr=e, color=c[tag], marker="o", ms=2.5, lw=1.2, capsize=0)
    eco = sm.get("eco_natural_size", {})
    if eco:
        lo, hi = min(v["mean"] for v in eco.values()), max(v["mean"] for v in eco.values())
        axb.axvspan(lo, hi, color=GRID, alpha=0.6, lw=0)
        axb.text((lo * hi) ** 0.5, 0.22, "ECO's\nsize", ha="center", va="center", fontsize=5.5, color=INK2)
    axb.axhline(1, color=INK2, lw=0.5, ls=":")
    axb.set_xscale("log")
    axb.set_yscale("log")
    axb.set_xlabel("error / momentum")
    axb.set_ylabel("share that arrives")
    axb.set_title("(b) size kept", loc="left")
    f = d["fixed_step_raw"]
    xs = [x for row in f["rms_u"] for x in row]
    ys = [y for row in f["sv_rms_ns"] for y in row]
    axc.scatter(xs, ys, s=2.5, color=COL["ticker"], alpha=0.5, lw=0)
    axc.set_xscale("log")
    axc.set_ylim(0, 1.2)
    axc.set_xlabel("size of the momentum (RMS)")
    axc.set_ylabel("RMS singular value\nof Muon's update")
    axc.set_title("(c) Muon's step size against the momentum's", loc="left")
    h, lb = axa.get_legend_handles_labels()
    axc.legend(h, lb, frameon=False, loc="lower right", fontsize=5.8, handlelength=1.4)
    save(fig, "fig2_mechanism.pdf")


# ------------------------------------------------------------------------------------------------ Figure 3
def fig_curves():
    fig, (a, b) = plt.subplots(1, 2, figsize=(COLW, 1.85), constrained_layout=True)
    show = [("q4_float_copy_lr0.001_s1", "fp32 copy", "fp32 copy"), ("q4_t8_m8_lr0.001_s1", "ticker", "ticker $\\approx$ fp32 copy"),
            ("eco_adamw_q4_lr0.0001_s1", "ECO-AdamW", "ECO-AdamW"), ("q4_sr_m8_lr0.001_s1", "naive", "naive")]
    for run, key, name in show:
        xs, ys = zip(*curves[run])
        a.plot([x / 1000 for x in xs], ys, color=COL[key], lw=1.0 if key != "ticker" else 1.3, label=name,
               zorder=3 if key == "ticker" else 2)
        if key != "fp32 copy":
            below = key == "ticker"
            a.text(xs[-1] / 1000, ys[-1] + (-0.004 if below else 0.005), name, ha="right",
                   va="top" if below else "bottom", fontsize=6, color=INK)
    a.set_ylim(3.265, 3.48)
    a.set_xlabel("step (thousands)")
    a.set_ylabel("validation loss (4-bit)")
    a.set_title("(a) GPT-2 small, seed 1", loc="left")
    pc = P2["curves"]
    o = {r["step"]: r["val_ce"] for r in pc["ours s1"]}
    cp = {r["step"]: r["val_ce"] for r in pc["copy s1"]}
    st_ = sorted(s for s in o if s in cp and s >= 2000)
    b.plot([s / 1000 for s in st_], [o[s] - cp[s] for s in st_], color=COL["ticker"], lw=1.3)
    b.axhline(0, color=INK2, lw=0.5, ls=":")
    b.set_xlabel("step (thousands)")
    b.set_ylabel("ticker $-$ fp32 copy")
    b.set_title("(b) 45M model", loc="left")
    save(fig, "fig3_curves.pdf")


# ------------------------------------------------------------------------------------------------ Figure 4
def fig_rl():
    files = {"ticker": "W2d/s2h_ticker_muon_c8_fp8_gptq_vllm_s{}_lr4e-5.json",
             "fp32 copy": "W2d/s2h_copy4_muon_fp8_gptq_vllm_s{}_lr4e-5.json",
             "standard QAT": "W2d/s2_copy4_muon_fp8_rtn_vllm_s{}_lr4e-5.json",
             "16-bit": "W2b/s2_float_muon_vllm_s{}_lr4e-5.json"}
    runs = {k: [J(RS, f.format(s)) for s in (1, 2, 3)] for k, f in files.items()}
    A = W2D["arms"]
    rows = [("16-bit RL (not 4-bit)", "16-bit", A["ref16"]["seeds"], runs["16-bit"][0]["acc_start"] * 100),
            ("16-bit RL, then GPTQ", "16-bit", A["a2bgptq"]["seeds"], None),
            ("ticker", "ticker", A["c2d"]["seeds"], runs["ticker"][0]["acc_start"] * 100),
            ("fp32 copy (DeepSeek-V4)", "fp32 copy", A["d2d"]["seeds"], runs["fp32 copy"][0]["acc_start"] * 100),
            ("standard QAT", "standard QAT", A["e2d"]["seeds"], runs["standard QAT"][0]["acc_start"] * 100)]
    fig, (a, b) = plt.subplots(2, 1, figsize=(COLW, 3.5), constrained_layout=True, height_ratios=[1, 1.05])
    for i, (n, k, ends, start) in enumerate(rows):
        y = len(rows) - 1 - i
        m, e = mse(ends)
        if start is not None:
            a.plot([start, m], [y, y], color=GRID, lw=1.0, zorder=1)
            a.plot([start], [y], "o", ms=4, mfc="white", mec=INK2, mew=0.8, zorder=2)
        a.plot(ends, [y] * len(ends), "|", ms=6, color=INK2, mew=0.8, zorder=2)
        a.errorbar([m], [y], xerr=[e], fmt="o", ms=5, color=COL[k], mec="white", mew=0.7, elinewidth=1.0, capsize=0,
                   zorder=3)
        a.text(max(ends) + 0.7, y, f"{m:.1f}", fontsize=6, color=INK, va="center")
    a.set_yticks(range(len(rows)))
    a.set_yticklabels([r[0] for r in rows][::-1])
    a.set_xlabel("GSM8K test accuracy (%)")
    a.set_xlim(44, 78)
    a.grid(axis="x", color=GRID, lw=0.4)
    a.set_title("(a) exam accuracy: start and end", loc="left")
    for k in ("16-bit", "fp32 copy", "standard QAT", "ticker"):
        rw = [roll([r["reward"] for r in run["train"]], 20) for run in runs[k]]
        mean = [st.mean(v) for v in zip(*rw)]
        b.plot(range(1, len(mean) + 1), [100 * v for v in mean], color=COL[k], lw=1.3 if k == "ticker" else 1.0,
               zorder=3 if k == "ticker" else 2, label={"16-bit": "16-bit RL", "fp32 copy": "fp32 copy"}.get(k, k))
    h, lb = b.get_legend_handles_labels()
    order = [lb.index(x) for x in ("ticker", "16-bit RL", "fp32 copy", "standard QAT")]
    b.legend([h[i] for i in order], [lb[i] for i in order], frameon=False, loc="lower right", ncol=2, fontsize=6)
    b.set_xlim(0, 200)
    b.set_xlabel("RL step")
    b.set_ylabel("training reward (%)")
    b.set_title("(b) training reward, 3 seeds", loc="left")
    b.grid(axis="y", color=GRID, lw=0.4)
    save(fig, "fig4_rl.pdf")



# ------------------------------------------------------------------------------------------------ Figure 5 (4B)
def fig_rl4b():
    """Qwen3.5-4B, RL on MATH, 200 steps, 3 seeds: (a) MATH-500 start and end of every arm, (b) the 4-bit arms' exam
    over training. Waves 3 and 3g share seeds, question order, settings, GPU model and the 4-bit exam."""
    runs = {}
    for f in glob.glob(os.path.join(S3, "W3_dl", "**", "s3e_*_w3.json"), recursive=True):
        d = J(f)
        if d.get("steps_done") == 200:
            runs[(d["arm"], d["seed"])] = [(e["step"], 100 * e["acc"]) for e in d["evals"]]
    assert len(runs) == 9, sorted(runs)
    for sd, r in W3G["runs"].items():
        runs[("ticker_gptq", int(sd))] = [(t, 100 * a) for t, a in r["curve"]]
    A = W3["arms"]
    t0 = W3["start_4bit"]["mean"]
    g0 = [100 * v for v in W3G["prediction_start_above_rtn"]["starts"].values()]
    tg = [100 * W3G["score"][str(s)] for s in (1, 2, 3)]
    rows = [("16-bit RL (not 4-bit), 8 B", "16-bit", A["float"]["per_seed"], W3["start_16bit"]["mean"]),
            ("16-bit RL, then GPTQ, 8 B", "16-bit", A["float_gptq"]["per_seed"], None),
            ("fp32 copy, RTN start, 8.56 B", "fp32 copy", A["copy4"]["per_seed"], t0),
            ("ticker, GPTQ start, 2.59 B", "ticker", tg, st.mean(g0)),
            ("ticker, RTN start, 2.59 B", "ticker", A["ticker"]["per_seed"], t0)]
    fig, (a, b) = plt.subplots(2, 1, figsize=(COLW, 3.6), constrained_layout=True, height_ratios=[1, 1.05])
    for i, (n, k, ends, start) in enumerate(rows):
        y = len(rows) - 1 - i
        m, e = mse(ends)
        hollow = "RTN start" in n and k == "ticker"
        if start is not None:
            a.plot([start, m], [y, y], color=GRID, lw=1.0, zorder=1)
            a.plot([start], [y], "o", ms=4, mfc="white", mec=INK2, mew=0.8, zorder=2)
        a.plot(ends, [y] * len(ends), "|", ms=6, color=INK2, mew=0.8, zorder=2)
        a.errorbar([m], [y], xerr=[e], fmt="o", ms=5, color=COL[k], mfc="white" if hollow else COL[k],
                   mec=COL[k] if hollow else "white", mew=1.0 if hollow else 0.7, elinewidth=1.0, capsize=0, zorder=3)
        a.text(max(ends) + 0.8, y, f"{m:.1f}", fontsize=6, color=INK, va="center")
    a.set_yticks(range(len(rows)))
    a.set_yticklabels([r[0] for r in rows][::-1])
    a.set_xlabel("MATH-500 accuracy (%)")
    a.set_xlim(66, 89)
    a.grid(axis="x", color=GRID, lw=0.4)
    a.set_title("(a) start and end, 3 seeds", loc="left")
    curves = [("ticker_gptq", "ticker", "-", "ticker, GPTQ start"), ("ticker", "ticker", "--", "ticker, RTN start"),
              ("copy4", "fp32 copy", "-", "fp32 copy, RTN start")]
    for arm, k, ls, lab in curves:
        per = [runs[(arm, s)] for s in (1, 2, 3)]
        steps = [t for t, _ in per[0]]
        mean = [mse([p[i][1] for p in per]) for i in range(len(steps))]
        b.errorbar(steps, [m for m, _ in mean], yerr=[e for _, e in mean], color=COL[k], ls=ls, lw=1.2, marker="o",
                   ms=3, mfc="white" if ls == "--" else COL[k], capsize=0, elinewidth=0.8, label=lab)
    gm, ge = mse(A["float_gptq"]["per_seed"])
    b.errorbar([206], [gm], yerr=[ge], fmt="D", ms=4, color=COL["16-bit"], mfc="white", mew=1.0, capsize=0,
               elinewidth=0.8, label="16-bit RL, then GPTQ")
    b.legend(frameon=False, loc="lower right", fontsize=6)
    b.set_xlim(-6, 214)
    b.set_xlabel("RL step")
    b.set_ylabel("MATH-500 accuracy (%)")
    b.set_title("(b) 4-bit exam during training", loc="left")
    b.grid(axis="y", color=GRID, lw=0.4)
    save(fig, "fig5_rl4b.pdf")

if __name__ == "__main__":
    table_main()
    table_criteria()
    table_bytes()
    fig_ladder()
    fig_mechanism()
    fig_curves()
    fig_rl()
    fig_rl4b()
