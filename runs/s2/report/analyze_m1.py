"""M1 (STAGE2_PLAN.md): the masked update on the 4-bit ticker. Reads the 12 runs, applies the pass lines as written.

Usage: python analyze_m1.py RUNS_M1_DIR OUT_JSON
"""
import json
import math
import sys

M1, OUT = sys.argv[1:3]
SEEDS = (1, 2, 3)
ARMS = {"fc": "q4_float_copy", "t4": "q4_t4_m8_hysx0.5", "fc_m": "q4_float_copy_caut", "t4_m": "q4_t4_m8_hysx0.5_caut"}


def load(arm, s):
    d = json.load(open(f"{M1}/{arm}_lr0.001_s{s}.json"))
    ch = [json.loads(l).get("changed4") for l in open(f"{M1}/{arm}_lr0.001_s{s}.jsonl") if '"changed4"' in l]
    ch = [c for c in ch if c is not None]
    d["flips"] = sum(ch) / len(ch) if ch else None
    return d


def mse(v):
    m = sum(v) / len(v)
    return m, math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v))


def paired(a, b):
    """Mean and standard error of a - b over the 256 evaluation windows."""
    d = [x - y for x, y in zip(a["final_per_window"], b["final_per_window"])]
    return mse(d)


R = {s: {k: load(a, s) for k, a in ARMS.items()} for s in SEEDS}
out = dict(gpu=R[1]["fc"]["gpu"], torch=R[1]["fc"]["torch"], runs={}, per_seed={})
for s in SEEDS:
    r = R[s]
    out["runs"][s] = {k: dict(final=v["final_val_ce"], kept=v.get("kept_share"), flips=v["flips"],
                              viol=v.get("carry_violations"), wall_s=v["wall_s"]) for k, v in r.items()}
    out["per_seed"][s] = dict(gap=paired(r["t4"], r["fc"]), gap_m=paired(r["t4_m"], r["fc_m"]),
                              t4m_minus_t4=paired(r["t4_m"], r["t4"]), fcm_minus_fc=paired(r["fc_m"], r["fc"]),
                              t4m_minus_fc=paired(r["t4_m"], r["fc"]))
g = [out["per_seed"][s]["gap"][0] for s in SEEDS]
gm = [out["per_seed"][s]["gap_m"][0] for s in SEEDS]
drop = mse([a - b for a, b in zip(g, gm)])
out["gap"], out["gap_m"], out["drop"] = mse(g), mse(gm), drop
out["M1a"] = out["gap_m"][0] <= (2 / 3) * out["gap"][0] and drop[0] > 2 * drop[1]
out["M1b"] = all(R[s]["t4_m"]["final_val_ce"] < R[s]["t4"]["final_val_ce"] for s in SEEDS)
t4m, fc = mse([R[s]["t4_m"]["final_val_ce"] for s in SEEDS]), mse([R[s]["fc"]["final_val_ce"] for s in SEEDS])
out["M1c"] = t4m[0] <= fc[0]
out["fcm_minus_fc"] = mse([out["per_seed"][s]["fcm_minus_fc"][0] for s in SEEDS])
out["t4m_minus_t4"] = mse([out["per_seed"][s]["t4m_minus_t4"][0] for s in SEEDS])
out["t4m_minus_fc"] = mse([out["per_seed"][s]["t4m_minus_fc"][0] for s in SEEDS])
json.dump(out, open(OUT, "w"), indent=1)

print("gpu", out["gpu"])
for s in SEEDS:
    print(f"seed {s}: " + "  ".join(f"{k} {v['final']:.5f}" for k, v in out["runs"][s].items()))
    p = out["per_seed"][s]
    print("   " + "  ".join(f"{k} {v[0]:+.5f}±{v[1]:.5f}" for k, v in p.items()))
    print("   kept", {k: v["kept"] and round(v["kept"], 3) for k, v in out["runs"][s].items()},
          "flips", {k: v["flips"] and f"{v['flips']:.2e}" for k, v in out["runs"][s].items()})
for k in ("gap", "gap_m", "drop", "fcm_minus_fc", "t4m_minus_t4", "t4m_minus_fc"):
    print(f"{k:14s} {out[k][0]:+.5f} ± {out[k][1]:.5f}")
print("M1-a", "PASS" if out["M1a"] else "FAIL", "| M1-b", "PASS" if out["M1b"] else "FAIL",
      "| M1-c", "PASS" if out["M1c"] else "FAIL")
