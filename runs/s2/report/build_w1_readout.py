"""Builds the Wave 1 readout page: injects chart data from w1_summary.json and w1_deep.json into the template.

Usage: python build_w1_readout.py W1_SUMMARY_JSON W1_DEEP_JSON TEMPLATE_HTML OUT_HTML
Also prints the one-constant growth rule (gap = k * sqrt(steps) / D, k fitted on the 4-bit long run only).
"""
import json
import math
import sys

SUM, DEEP, TPL, OUT = sys.argv[1:5]
S, D_ = json.load(open(SUM)), json.load(open(DEEP))


def Dof(b, r=None):
    L = 2 ** (b - 1) - 1
    return 2 * L if r is None else L / (0.5 + r / (2 * L - 2))


long = D_["long"]
tps = D_["rulers"]["tokens_per_step"]
pts = [  # name, steps, D, observed carry-only gap (seed 1), source
    ("4-bit band ½, 100M", 3050, Dof(4, 0.5), long["4-bit"]["gap_f8_s1"][-1]),
    ("4-bit band ½, 10M", 305, Dof(4, 0.5), D_["short"]["4-bit lr0.001"][-1][1]),
    ("6-bit band 1 soft ½, 100M", 3050, Dof(6, 1), long["6-bit"]["gap_f8_s1"][-1]),
    ("6-bit band 1 soft ½, 10M", 305, Dof(6, 1), D_["short"]["6-bit lr0.001"][-1][1]),
    ("8-bit plain, 100M", 3050, Dof(8), long["8-bit"]["gap_f8_s1"][-1]),
    ("8-bit plain, 10M (T4)", 305, Dof(8), 0.00010),  # W1a, runs/s2/W1a/RESULT.md
]
k = pts[0][3] * pts[0][2] / math.sqrt(pts[0][1])
rule = [dict(name=n, steps=s, D=d, obs=o, pred=k * math.sqrt(s) / d) for n, s, d, o in pts]
for r in rule:
    print(f"{r['name']:28s} D {r['D']:6.1f} observed {r['obs']:+.5f} predicted {r['pred']:+.5f}")
print("k", k)

data = dict(
    k=k, rule=rule,
    curves={n: dict(tokens=[s * tps / 1e6 for s in long[n]["steps"]], gap=long[n]["gap_f8_s1"], D=Dof(*a))
            for n, a in (("4-bit", (4, 0.5)), ("6-bit", (6, 1)), ("8-bit", (8,)))},
    lr=[[s * tps / 1e6, f] for s, f in D_["lr_frac"]],
    sweep=[dict(bits=x["bits"], band=x["band"], soft=x["soft"], lr=x["lr"], gap=x["gap"], flips=x["flips"])
           for x in D_["sweep"]],
    fc_flips={k2: v["flips"] for k2, v in S["sweep"]["fc"].items()},
    picks={"4": [0.5, 0], "6": [1.0, 50]},
)
html = open(TPL).read().replace("/*DATA*/null", json.dumps(data))
open(OUT, "w").write(html)
