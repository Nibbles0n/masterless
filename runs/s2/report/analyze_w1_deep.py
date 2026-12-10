"""Wave 1 follow-up analysis from the existing run files (no new runs): rulers for the extra loss, the gap over
training, token-equivalents, and the band sweep's shape.

Usage: python analyze_w1_deep.py RUNS_S2_DIR RUNS_P1_DIR OUT_JSON
"""
import glob
import json
import math
import sys

S2, P1, OUT = sys.argv[1:4]
load = lambda p: json.load(open(p))
R = {}


def mse(v):
    m = sum(v) / len(v)
    return m, (math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)) if len(v) > 1 else None)


fc = {s: load(f"{P1}/q4_float_copy_lr0.001_s{s}.json") for s in (1, 2, 3)}
tk = {s: load(f"{P1}/q4_t8_m8_lr0.001_s{s}.json") for s in (1, 2, 3)}
mf = load(f"{P1}/muon_float_lr0.001_s1.json")
R["rulers"] = dict(
    pretrained_fp=fc[1]["val_ce_start"], start_4bit=fc[1]["evals"][0][1],
    fc_final=mse([fc[s]["final_val_ce"] for s in (1, 2, 3)]), full_precision_final=mf["final_val_ce"],
    tokens_per_step=fc[1]["tokens_per_step"], steps=fc[1]["steps"])


def tokens_to_reach(curve, target, tps):
    """Tokens at which a (step, loss) curve first reaches target, by linear interpolation in log-tokens."""
    for (s0, l0), (s1, l1) in zip(curve, curve[1:]):
        if l1 <= target <= l0 and s1 > 0:
            if s0 == 0:
                return s1 * tps * (l0 - target) / (l0 - l1)  # first segment: linear
            a = (l0 - target) / (l0 - l1)
            return math.exp(math.log(s0 * tps) + a * (math.log(s1 * tps) - math.log(s0 * tps)))
    return None


ARMS = {"8-bit": "W1c/q4_t8_m8_f8", "6-bit": "W1d/q4_t6_m8_hysx1_soft50_f8", "4-bit": "W1d/q4_t4_m8_hysx0.5_f8",
        "P1 8-bit": None}
fcf8 = load(f"{S2}/W1c/q4_float_copy_f8_lr0.001_s1.json")
curves = {}
for name, pat in ARMS.items():
    runs = tk if pat is None else {s: load(f"{S2}/{pat}_lr0.001_s{s}.json") for s in (1, 2, 3)}
    steps = [e[0] for e in fc[1]["evals"]]
    gap = []
    for i, st in enumerate(steps):
        g = [runs[s]["evals"][i][1] - fc[s]["evals"][i][1] for s in (1, 2, 3)]
        assert all(runs[s]["evals"][i][0] == st for s in (1, 2, 3))
        gap.append(mse(g))
    # carry-only gap for seed 1: against the float copy with the same FP8 scales
    g8 = None if pat is None else [r[1] - f[1] for r, f in zip(runs[1]["evals"], fcf8["evals"])]
    tps = fc[1]["tokens_per_step"]
    teq = []
    for s in (1, 2, 3):
        teq.append(tokens_to_reach(fc[s]["evals"], runs[s]["final_val_ce"], tps) / (fc[s]["steps"] * tps))
    # token-equivalent along the run: tokens the float copy needed to reach the arm's loss at step t, over t*tps
    eff = []
    for i, st in enumerate(steps):
        if st < 200:
            continue
        v = [tokens_to_reach(fc[s]["evals"], runs[s]["evals"][i][1], tps) for s in (1, 2, 3)]
        eff.append([st, mse([x / (st * tps) for x in v if x])[0] if all(v) else None])
    curves[name] = dict(steps=steps, gap=[g[0] for g in gap], gap_se=[g[1] for g in gap], gap_f8_s1=g8,
                        final_token_fraction=mse(teq), token_fraction_over_time=eff)
R["long"] = curves
R["lr_frac"] = [[st, (st + 1) / 152 if st < 152 else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (st - 152) / (3050 - 152)))]
                for st in curves["4-bit"]["steps"]]

# short (10M) sweep curves for the picks, and the float copy references
SW = f"{S2}/W1d/sweep"
short = {}
for name, arm in (("4-bit", "q4_t4_m8_hysx0.5"), ("6-bit", "q4_t6_m8_hysx1_soft50")):
    for lr in ("0.001", "0.0001"):
        a, f = load(f"{SW}/{arm}_lr{lr}_s1.json"), load(f"{SW}/q4_float_copy_lr{lr}_s1.json")
        short[f"{name} lr{lr}"] = [[x[0], x[1] - y[1]] for x, y in zip(a["evals"], f["evals"])]
R["short"] = short

# sweep: per setting, gap and flips at both rates, plus the carry resolution 1/D (as a share of a code gap)
sweep = []
for f in sorted(glob.glob(f"{SW}/q4_t*_m8_*_lr*_s1.json")):
    d = load(f)
    if "lr0_" in f:
        continue
    b = int(d["arm"].split("_")[1][1:])
    L = 2 ** (b - 1) - 1
    rest = d["arm"].split("_m8_")[1]
    r = float(rest.split("_")[0][4:])
    soft = int(rest.split("soft")[1]) if "soft" in rest else 0
    delta = r / (2 * L - 2)
    D = L / (0.5 + delta)
    ref = load(f"{SW}/q4_float_copy_lr{d['muon_lr']:g}_s1.json")
    ch = [json.loads(l)["changed4"] for l in open(f.replace(".json", ".jsonl")) if '"changed4"' in l]
    ch = [c for c in ch if c is not None]
    sweep.append(dict(bits=b, band=r, soft=soft, lr=d["muon_lr"], D=D, carry_step=1 / D, band_gap=delta,
                      gap=d["final_val_ce"] - ref["final_val_ce"], flips=sum(ch) / len(ch)))
R["sweep"] = sweep

# ECO rows on the same rulers: gap to the Muon float copy (seed-matched) and token fraction
tps = fc[1]["tokens_per_step"]
eco = {}
for name, files in (("ECO-AdamW RTN", {s: f"{S2}/W1b/eco_adamw_q4_rtn_lr0.0003_s{s}.json" for s in (1, 2, 3)}),
                    ("ECO-AdamW SR (P1)", {s: f"{P1}/eco_adamw_q4_lr0.0001_s{s}.json" for s in (1, 2, 3)}),
                    ("ECO-Muon SR (P1, fp32 NS)", {1: f"{P1}/eco_muon_q4_lr0.001_s1_nsfp32.json"})):
    d = {s: load(p) for s, p in files.items()}
    eco[name] = dict(bytes=d[1]["state_bytes_per_weight"], seeds=len(d),
                     gap=mse([d[s]["final_val_ce"] - fc[s]["final_val_ce"] for s in d]),
                     token_fraction=mse([tokens_to_reach(fc[s]["evals"], d[s]["final_val_ce"], tps) / (3050 * tps)
                                         for s in d]))
R["eco"] = eco


# growth of the gap with steps: log-log slope between step 300 and the end (seed means, minus the step-0 offset)
def slope(steps, gap):
    pts = [(s, g) for s, g in zip(steps, gap) if s >= 300 and g > 0]
    xs, ys = [math.log(s) for s, _ in pts], [math.log(g) for _, g in pts]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


R["growth_exponent"] = {n: slope(c["steps"], [g - c["gap"][0] for g in c["gap"]]) for n, c in curves.items()}
json.dump(R, open(OUT, "w"), indent=1)
print("eco", eco)
print("growth exponents", R["growth_exponent"])

print("rulers", R["rulers"])
for n, c in curves.items():
    print(n, "final token fraction", c["final_token_fraction"])
    print("   gap@", [(s, round(g, 4)) for s, g in zip(c["steps"], c["gap"])][::3])
    print("   eff", [(s, round(e, 3)) for s, e in c["token_fraction_over_time"]][::3])
    if c["gap_f8_s1"]:
        print("   carry-only s1", [round(x, 4) for x in c["gap_f8_s1"]][::3])
for k, v in short.items():
    print("short", k, [(s, round(g, 4)) for s, g in v])
for x in sorted(sweep, key=lambda x: (x["bits"], x["lr"], x["band"], x["soft"])):
    print(f"t{x['bits']} band {x['band']:<4} soft {x['soft']:<3} lr {x['lr']:g}: D {x['D']:.1f} step {x['carry_step']:.3f} "
          f"gap {x['gap']:+.4f} flips {x['flips']:.2e}")
