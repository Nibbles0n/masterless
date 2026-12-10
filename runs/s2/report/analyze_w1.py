"""Wave 1 numbers for the RESULT.md files and the report: pass lines W1b, W1c, W1d, the A100 check and the W1d sweep.

Usage: python analyze_w1.py RUNS_S2_DIR RUNS_P1_DIR OUT_JSON
Gaps are paired over the 256 validation windows (± paired standard error); across seeds, mean ± standard error.
"""
import glob
import json
import math
import os
import sys

S2, P1, OUT = sys.argv[1:4]


def load(p):
    return json.load(open(p))


def paired(a, b):
    d = [x - y for x, y in zip(a["final_per_window"], b["final_per_window"])]
    m = sum(d) / len(d)
    return m, math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))


def mse(v):
    m = sum(v) / len(v)
    return m, math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)) if len(v) > 1 else None


def flips(log):
    ch = [json.loads(l)["changed4"] for l in open(log) if l.startswith("{") and '"changed4"' in l]
    ch = [c for c in ch if c is not None]
    return sum(ch) / len(ch) if ch else None


p1 = {k: {s: load(f"{P1}/{k}_s{s}.json") for s in (1, 2, 3)}
      for k in ("q4_float_copy_lr0.001", "q4_t8_m8_lr0.001", "eco_adamw_q4_lr0.0001", "q4_float_copy_adamw_lr0.0001")}
fc, tk = p1["q4_float_copy_lr0.001"], p1["q4_t8_m8_lr0.001"]
R = {}

# W1b: P1's ticker must be below ECO-AdamW-RTN by more than 2 paired SE in each seed
rows = []
for s in (1, 2, 3):
    e = load(f"{S2}/W1b/eco_adamw_q4_rtn_lr0.0003_s{s}.json")
    g, se = paired(e, tk[s])
    ga, sa = paired(e, p1["q4_float_copy_adamw_lr0.0001"][s])
    gs, ss = paired(p1["eco_adamw_q4_lr0.0001"][s], e)
    rows.append(dict(seed=s, final=e["final_val_ce"], minus_ticker=g, se=se, ok=g > 2 * se,
                     minus_adamw_float_copy=ga, se_adamw=sa, sr_eco_minus_rtn_eco=gs, se_sr=ss))
R["W1b"] = dict(rows=rows, pass_=all(r["ok"] for r in rows), lr=3e-4,
                gap_to_ticker=mse([r["minus_ticker"] for r in rows]),
                gap_to_adamw_float_copy=mse([r["minus_adamw_float_copy"] for r in rows]),
                rounding_share=mse([r["sr_eco_minus_rtn_eco"] for r in rows]))


def long_format(pattern, name):
    rows = []
    for s in (1, 2, 3):
        f = glob.glob(f"{S2}/{pattern}_lr0.001_s{s}.json")
        if not f:
            continue
        d = load(f[0])
        g, se = paired(d, fc[s])
        gt, st = paired(d, tk[s])
        rows.append(dict(seed=s, arm=d["arm"], final=d["final_val_ce"], gap_fc=g, se=se,
                         ok_p=d["final_val_ce"] <= fc[s]["final_val_ce"] + 0.03, gap_ticker=gt, se_ticker=st,
                         viol=d["carry_violations"], floored=d.get("fp8_scales_floored"),
                         bytes=d["state_bytes_per_weight"], wall_s=d["wall_s"]))
    m = mse([r["gap_fc"] for r in rows])
    return dict(name=name, rows=rows, pass_p=all(r["ok_p"] for r in rows), gap_fc=m, gap_ticker=mse(
        [r["gap_ticker"] for r in rows]), pass_t=m[0] <= 0.010)


R["W1c"] = long_format("W1c/q4_t8_m8_f8", "8-bit carry + FP8")
f8 = load(f"{S2}/W1c/q4_float_copy_f8_lr0.001_s1.json")
R["W1c"]["float_copy_f8"] = dict(final=f8["final_val_ce"], minus_p1_fc=paired(f8, fc[1]),
                                 rounded_final=f8.get("final_val_ce_fp4"))
arms = load(f"{S2}/W1d/W1D_ARMS.json") if os.path.exists(f"{S2}/W1d/W1D_ARMS.json") else None
R["W1d"] = {b: long_format(f"W1d/q4_t{b}_m8_hysx*_f8", f"{b}-bit carry, tuned hysteresis + FP8") for b in (4, 6)}
chk = load(f"{S2}/base/q4_t8_m8_lr0.001_s1.json")
R["check"] = dict(final=chk["final_val_ce"], p1=tk[1]["final_val_ce"], diff=paired(chk, tk[1]), torch=chk["torch"])

# W1d sweep (A100, 10M tokens, seed 1)
SW = f"{S2}/W1d/sweep"
sfc = {lr: load(f"{SW}/q4_float_copy_lr{lr}_s1.json") for lr in ("0.001", "0.0001")}
sweep = []
for b, names in ((4, ["hysx0.5", "hysx1", "hysx2", "hysx3", "hysx1_soft25", "hysx1_soft50"]),
                 (6, ["hysx0", "hysx0.5", "hysx1", "hysx1_soft50"])):
    for n in names:
        for lr in ("0.001", "0.0001"):
            d = load(f"{SW}/q4_t{b}_m8_{n}_lr{lr}_s1.json")
            g, se = paired(d, sfc[lr])
            sweep.append(dict(bits=b, setting=n, lr=float(lr), gap=g, se=se, final=d["final_val_ce"],
                              flips=flips(f"{SW}/q4_t{b}_m8_{n}_{lr}.log"), viol=d["carry_violations"]))
fz = load(f"{SW}/q4_float_copy_lr0_s1.json")
R["sweep"] = dict(cells=sweep, fc={lr: dict(final=sfc[lr]["final_val_ce"], flips=flips(f"{SW}/q4_float_copy_{lr}.log"))
                                   for lr in sfc},
                  frozen=dict(final=fz["final_val_ce"], gap={lr: paired(fz, sfc[lr]) for lr in sfc}), chosen=arms)
pred = []
for lr in (0.001, 0.0001):
    c = [x for x in sweep if x["bits"] == 4 and x["lr"] == lr]
    best = min(c, key=lambda x: x["gap"])
    ratio = best["flips"] / R["sweep"]["fc"][f"{lr:g}" if lr == 0.001 else "0.0001"]["flips"]
    pred.append(dict(lr=lr, best=best["setting"], ratio=ratio, ok=1 / 3 <= ratio <= 3))
R["sweep"]["flip_prediction"] = dict(rows=pred, holds=all(p["ok"] for p in pred))
json.dump(R, open(OUT, "w"), indent=1)


def f(x):
    return f"{x:+.5f}"


print("W1b", "PASS" if R["W1b"]["pass_"] else "FAIL", [(r["final"], f(r["minus_ticker"]), round(r["se"], 5)) for r in rows])
print("  gap to ticker", R["W1b"]["gap_to_ticker"], "to AdamW float copy", R["W1b"]["gap_to_adamw_float_copy"],
      "SR minus RTN", R["W1b"]["rounding_share"])
for k, v in [("W1c", R["W1c"]), ("W1d4", R["W1d"][4]), ("W1d6", R["W1d"][6])]:
    print(k, v["name"], "P:", v["pass_p"], "T:", v["pass_t"], "gap fc", v["gap_fc"], "gap ticker", v["gap_ticker"])
    for r in v["rows"]:
        print("   ", r["seed"], r["arm"], r["final"], f(r["gap_fc"]), round(r["se"], 5), "viol", r["viol"], "floored",
              r["floored"], "bytes", r["bytes"])
print("fc_f8", R["W1c"]["float_copy_f8"])
print("check", R["check"])
print("sweep fc", R["sweep"]["fc"], "frozen", R["sweep"]["frozen"])
for c in sweep:
    print(f"  t{c['bits']} {c['setting']:14s} lr {c['lr']:g}: gap {f(c['gap'])} ± {c['se']:.5f} flips {c['flips']:.2e}")
print("flip prediction", R["sweep"]["flip_prediction"])
