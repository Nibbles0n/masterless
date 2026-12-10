"""W3a (STAGE2_PLAN.md): the QAT master-copy ladder on GPT-2. Reads the W3a runs and W1c's references and applies the
pass lines as written. Score: final_val_ce, the validation loss of the 4-bit forward model (E2M1, FP8 block scales),
as for W1c's ticker and q4_float_copy_f8. (final_val_ce_fp4 rounds the weights a second time with fp32 scales; it is
a diagnostic and is not used.)

Usage: python -I analyze_w3a.py RUNS_W3A_DIR RUNS_W1C_DIR OUT_JSON
"""
import json
import math
import os
import sys

W3A, W1C, OUT = sys.argv[1:4]
SEEDS = (1, 2, 3)
BYTES = {  # (a) persistent state, (b) plus a stored 4-bit copy; from the plan's amendment table
    "ticker": (2.59375, 2.59375), "fp8copy_sr": (2.09375, 2.65625), "bf16copy": (3.03125, 3.59375),
    "bf16copy_sr": (3.03125, 3.59375), "float_copy_m8": (5.03125, 5.59375), "float_copy": (8.0, 8.5625)}


def load(path):
    if not os.path.exists(path + ".json"):
        return None
    d = json.load(open(path + ".json"))
    rows = [json.loads(l) for l in open(path + ".jsonl")]
    ch = [r["changed4"] for r in rows if r.get("changed4") is not None]
    d["flips"] = sum(ch) / len(ch) if ch else None
    assert len(d["final_per_window"]) == 256 and d["final_step"] == 3050, path
    return d


def mse(v):
    m = sum(v) / len(v)
    return m, (math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)) if len(v) > 1 else None)


def paired(a, b):
    """Mean and standard error of a - b over the 256 evaluation windows."""
    return mse([x - y for x, y in zip(a["final_per_window"], b["final_per_window"])])


runs = {
    "ticker": {s: load(f"{W1C}/q4_t8_m8_f8_lr0.001_s{s}") for s in SEEDS},
    "bf16copy": {s: load(f"{W3A}/q4_bf16copy_m8_lr0.001_s{s}") for s in SEEDS},
    "bf16copy_sr": {s: load(f"{W3A}/q4_bf16copy_sr_m8_lr0.001_s{s}") for s in SEEDS},
    "fp8copy_sr": {s: load(f"{W3A}/q4_fp8copy_sr_m8_lr0.001_s{s}") for s in SEEDS},
    "float_copy_m8": {s: load(f"{W3A}/q4_float_copy_m8_f8_lr0.001_s{s}") for s in SEEDS},
    "float_copy": {1: load(f"{W1C}/q4_float_copy_f8_lr0.001_s1"),
                   **{s: load(f"{W3A}/q4_float_copy_f8_lr0.001_s{s}") for s in (2, 3)}},
}
out = dict(gpu=runs["bf16copy"][1]["gpu"], torch=runs["bf16copy"][1]["torch"], runs={}, missing=[], gaps={})
for arm, by in runs.items():
    out["runs"][arm] = {}
    for s, d in by.items():
        if d is None:
            out["missing"].append(f"{arm} seed {s}")
            continue
        out["runs"][arm][s] = dict(final=d["final_val_ce"], se=d["final_val_se"], diverged=d["diverged"],
                                   flips=d["flips"], wall_s=d["wall_s"], script=d["script"],
                                   bytes_logged=d["state_bytes_per_weight"], fp4_diag=d.get("final_val_ce_fp4"))
    fin = [out["runs"][arm][s]["final"] for s in out["runs"][arm]]
    out["runs"][arm]["mean"] = mse(fin)
    out["runs"][arm]["bytes_a"], out["runs"][arm]["bytes_b"] = BYTES[arm]


def gap(a, b):
    """Per seed paired a - b where both exist; and mean ± SE over those seeds."""
    per = {s: paired(runs[a][s], runs[b][s]) for s in SEEDS if runs[a].get(s) and runs[b].get(s)}
    return dict(per_seed=per, seeds=sorted(per), across=mse([v[0] for v in per.values()]))


for a, b in (("bf16copy", "ticker"), ("fp8copy_sr", "ticker"), ("ticker", "bf16copy_sr"),
             ("bf16copy_sr", "ticker"), ("ticker", "float_copy_m8"), ("float_copy_m8", "float_copy"),
             ("ticker", "float_copy"), ("bf16copy", "float_copy"), ("bf16copy_sr", "float_copy"),
             ("fp8copy_sr", "float_copy"), ("bf16copy", "bf16copy_sr")):
    out["gaps"][f"{a} - {b}"] = gap(a, b)

g = out["gaps"]
lost = lambda arm, s: runs[arm][s]["diverged"]  # noqa: E731  a diverged run counts as losing to the ticker
out["W3a-B"] = all(lost("bf16copy", s) or g["bf16copy - ticker"]["per_seed"][s][0]
                   > 2 * g["bf16copy - ticker"]["per_seed"][s][1] for s in SEEDS)
out["W3a-F"] = all(lost("fp8copy_sr", s) or g["fp8copy_sr - ticker"]["per_seed"][s][0]
                   > 2 * g["fp8copy_sr - ticker"]["per_seed"][s][1] for s in SEEDS)
out["W3a-S"] = g["ticker - bf16copy_sr"]["across"][0] <= 0.005
assert len(g["ticker - bf16copy_sr"]["seeds"]) == 3 and len(g["bf16copy - ticker"]["seeds"]) == 3
assert len(g["fp8copy_sr - ticker"]["seeds"]) == 3

json.dump(out, open(OUT, "w"), indent=1)
for arm, r in out["runs"].items():
    fs = "  ".join(f"s{s} {r[s]['final']:.5f}" for s in SEEDS if s in r)
    fl = [r[s]["flips"] for s in SEEDS if s in r and r[s]["flips"] is not None]
    print(f"{arm:14s} {fs}   mean {r['mean'][0]:.5f}" + (f" ± {r['mean'][1]:.5f}" if r["mean"][1] else "")
          + f"   flips/step {sum(fl) / len(fl):.2e}" * bool(fl) + f"   bytes {r['bytes_a']} / {r['bytes_b']}")
for k, v in g.items():
    ps = "  ".join(f"s{s} {m:+.5f}±{se:.5f}" for s, (m, se) in v["per_seed"].items())
    acr = v["across"]
    print(f"{k:30s} {ps}   across {acr[0]:+.5f}" + (f" ± {acr[1]:.5f}" if acr[1] else ""))
print("W3a-B", "PASS" if out["W3a-B"] else "FAIL", "| W3a-F", "PASS" if out["W3a-F"] else "FAIL",
      "| W3a-S", "PASS" if out["W3a-S"] else "FAIL", "| missing:", out["missing"])
