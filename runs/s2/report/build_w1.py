"""Build the wave 1 visual report (runs/s2/report/w1_report.html): the W1a grid from its run JSONs and logs, plus
W1b-W1d from w1_summary.json (made by analyze_w1.py) and P1's finals.

Usage: python build_w1.py RUNS_W1A_DIR W1_SUMMARY_JSON RUNS_P1_DIR OUT_HTML
RUNS_W1A_DIR holds the W1a JSONs, the per-run .log files and gate/ (as jobL2.sh writes them).
"""
import glob
import json
import math
import os
import sys

D, SUMMARY, P1, OUT = sys.argv[1:5]


def load_runs():
    runs = {}
    for p in glob.glob(os.path.join(D, "*.json")) + [os.path.join(D, "gate", "q4_t8_m8_lr0.001_s1.json")]:
        if os.path.exists(p):
            d = json.load(open(p))
            runs[(d["arm"], d["muon_lr"])] = d
    return runs


def log_for(arm, lr):
    if arm == "q4_t8_m8" and lr == 0.001:
        return os.path.join(D, "gate", "gate_t8.log")
    tag = "fc" if arm == "q4_float_copy" else arm.replace("q4_", "").replace("_m8", "").replace("_", "")
    return os.path.join(D, f"{tag}_{lr:g}.log")


def mean_flips(arm, lr):
    f = log_for(arm, lr)
    if not os.path.exists(f):
        return None
    ch = []
    for line in open(f):
        if line.startswith("{") and '"changed4"' in line:
            v = json.loads(line).get("changed4")
            if v is not None:
                ch.append(v)
    return sum(ch) / len(ch) if ch else None


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    m = sum(d) / n
    return m, math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n)


runs = load_runs()
cells, fc = [], {}
for lr in (0.001, 0.0001):
    f = runs.get(("q4_float_copy", lr))
    if f is None:
        continue
    fc[str(lr)] = dict(final=f["final_val_ce"], flips=mean_flips("q4_float_copy", lr),
                       curve=[[s, v] for s, v in f["evals"]])
    for bits in (4, 6, 8):
        for var in ("", "_odd", "_hys"):
            arm = f"q4_t{bits}_m8{var}"
            d = runs.get((arm, lr))
            if d is None:
                cells.append(dict(bits=bits, var=var.strip("_") or "cur", lr=lr, done=False))
                continue
            g, se = paired(d["final_per_window"], f["final_per_window"])
            cells.append(dict(bits=bits, var=var.strip("_") or "cur", lr=lr, done=True, gap=round(g, 6),
                              se=round(se, 6), final=d["final_val_ce"], flips=mean_flips(arm, lr),
                              viol=d.get("carry_violations"),
                              curve=[[s, round(v - w, 6)] for (s, v), (_, w) in zip(d["evals"], f["evals"])]))

import datetime
data = dict(cells=cells, fc=fc, asof=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            gpu=next(iter(runs.values()))["gpu"], torch=next(iter(runs.values()))["torch"],
            gate=dict(s2=runs[("q4_t8_m8", 0.001)]["final_val_ce"]), w1=json.load(open(SUMMARY)),
            p1={k: [json.load(open(f"{P1}/{k}_s{s}.json"))["final_val_ce"] for s in (1, 2, 3)]
                for k in ("q4_float_copy_lr0.001", "q4_t8_m8_lr0.001", "eco_adamw_q4_lr0.0001", "q4_float_copy_adamw_lr0.0001")})
tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "w1_template.html")).read()
open(OUT, "w").write(tpl.replace("/*DATA*/null", json.dumps(data)))
done = sum(c["done"] for c in cells)
print(f"wrote {OUT}: {done} of {len(cells)} ticker cells, float copy at {sorted(fc)}")
