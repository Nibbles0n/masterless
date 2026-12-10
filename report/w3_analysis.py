"""Wave 3 analysis: Qwen3.5-4B, RL on MATH, 200 steps, 3 arms x 3 seeds, each scored as its final 4-bit model on
MATH-500 (vLLM NVFP4 kernel, greedy). Reads the downloaded run JSONs and the fleet state; writes
runs/s3/W3/w3_summary.json. Pass lines (STAGE2_PLAN.md, fixed before the runs): paired by seed, a line "above T"
passes if mean difference - 2*SE > T (points of accuracy), SE = sample std of the 3 differences / sqrt(3).
  W3-A  ticker - float-GPTQ above -2   (stretch W3-A+ above 0)
  W3-B  ticker - copy4 above -3        (stretch W3-B+ above 0)
  W3-C  ticker - float 16-bit above -4
Run: ~/.venvs/masterless/bin/python report/w3_analysis.py
"""
import glob, json, math, os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DL = os.path.join(ROOT, "runs/s3/W3_dl")
OUT = os.path.join(ROOT, "runs/s3/W3/w3_summary.json")
SEEDS = [1, 2, 3]


def one(pattern):
    f = sorted(glob.glob(os.path.join(DL, pattern)))
    assert len(f) == 1, (pattern, f)
    return f[0], json.load(open(f[0]))


def mean_se(xs):
    n = len(xs); m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else float("nan")
    return m, sd / math.sqrt(n)


def bits(s):
    return [c == "1" for c in s]


runs, curves, per_seed, problem_bits = {}, {}, {}, {}
for s in SEEDS:
    row = {}
    for arm, pat in [("ticker", f"ticker_s{s}_a*/ticker_s{s}/s3e_ticker_*_s{s}_w3.json"),
                     ("copy4", f"copy4_s{s}_a*/copy4_s{s}/s3e_copy4_*_s{s}_w3.json"),
                     ("float", f"float_s{s}_a*/float_s{s}/s3e_float_*_s{s}_w3.json")]:
        path, r = one(pat)
        ev = r["evals"]
        assert ev[-1]["step"] == 200 and ev[-1]["n"] == 500, (path, ev[-1]["step"])
        tr = r.get("train") or []
        ch = [t.get("changed") for t in tr if isinstance(t, dict) and t.get("changed") is not None]
        runs[f"{arm}_s{s}"] = dict(file=os.path.relpath(path, ROOT), steps_done=r.get("steps_done"),
                                   acc_start=ev[0]["acc"], acc_end=ev[-1]["acc"], se_end=ev[-1]["se"],
                                   resumes=r.get("resumes"), step_s=r.get("step_s"), peak_mem_gb=r.get("peak_mem_gb"),
                                   wall_h=round(r["wall_s"] / 3600, 2) if r.get("wall_s") else None,
                                   changed_mean=r.get("changed_mean"), gpu=r.get("gpu"),
                                   stopped_nonfinite=r.get("stopped_nonfinite"), tripped=r.get("tripped"))
        curves[f"{arm}_s{s}"] = [(e["step"], e["acc"]) for e in ev]
        row[arm] = ev[-1]["acc"]
        problem_bits[(arm, s)] = bits(ev[-1]["correct"])
    path, g = one(f"float_s{s}_a*/float_s{s}/round_float_s{s}.json")
    row["float_gptq"] = g["gptq_f8"]["acc"]; row["float_rtn"] = g["rtn_f8"]["acc"]
    runs[f"float_s{s}"].update(round_file=os.path.relpath(path, ROOT), gptq=g["gptq_f8"]["acc"],
                               rtn=g["rtn_f8"]["acc"], gptq_minus_rtn=g["gptq_minus_rtn_f8"])
    problem_bits[("float_gptq", s)] = bits(g["gptq_f8"]["correct"])
    per_seed[s] = row

lines = {}
for name, other, T, stretch in [("W3-A", "float_gptq", -2, 0), ("W3-B", "copy4", -3, 0), ("W3-C", "float", -4, None)]:
    d = [100 * (per_seed[s]["ticker"] - per_seed[s][other]) for s in SEEDS]
    m, se = mean_se(d)
    low = m - 2 * se
    lines[name] = dict(vs=other, diffs=[round(x, 2) for x in d], mean=round(m, 2), se=round(se, 2),
                       mean_minus_2se=round(low, 2), threshold=T, passed=low > T,
                       stretch=None if stretch is None else dict(threshold=stretch, passed=low > stretch))

# Measured, no line: per-problem paired view (pooled over the 1,500 seed-problem pairs), and arm means.
problem_view = {}
for other in ["float_gptq", "copy4", "float"]:
    wins = losses = 0
    for s in SEEDS:
        a, b = problem_bits[("ticker", s)], problem_bits[(other, s)]
        wins += sum(x and not y for x, y in zip(a, b)); losses += sum(y and not x for x, y in zip(a, b))
    problem_view[f"ticker_vs_{other}"] = dict(ticker_only_right=wins, other_only_right=losses)

arms = {}
for arm in ["ticker", "copy4", "float", "float_gptq", "float_rtn"]:
    m, se = mean_se([100 * per_seed[s][arm] for s in SEEDS])
    arms[arm] = dict(per_seed=[round(100 * per_seed[s][arm], 1) for s in SEEDS], mean=round(m, 2), se=round(se, 2))
start = mean_se([100 * runs[f"ticker_s{s}"]["acc_start"] for s in SEEDS])
fstart = mean_se([100 * runs[f"float_s{s}"]["acc_start"] for s in SEEDS])

# Money, from the fleet state (both fleets share it).
st = json.load(open(os.path.join(ROOT, "logs/w3fleet/state.json")))
money = {}
for k, R in st["runs"].items():
    money[k] = dict(attempts=[dict(cost=round(a.get("cost") or 0, 2), status=a.get("status") or a.get("result"),
                                   reason=a.get("reason")) for a in R.get("attempts", [])],
                    total=round(sum(a.get("cost") or 0 for a in R.get("attempts", [])), 2))
money_total = round(sum(v["total"] for v in money.values()), 2)

out = dict(study="W3", model="Qwen/Qwen3.5-4B", task="MATH (train) -> MATH-500 (exam), 200 RL steps",
           exam="vLLM NVFP4 W4A16 kernel, greedy, 500 problems", seeds=SEEDS, per_seed=per_seed, arms=arms,
           start_4bit=dict(mean=round(start[0], 2), se=round(start[1], 2)),
           start_16bit=dict(mean=round(fstart[0], 2), se=round(fstart[1], 2)),
           lines=lines, problem_view=problem_view, runs=runs, curves=curves, money=money, money_total=money_total)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(out, open(OUT, "w"), indent=1)

print("per seed (%):")
for s in SEEDS:
    print(" ", s, {k: round(100 * v, 1) for k, v in per_seed[s].items()})
print("arms:", {k: (v["mean"], v["se"]) for k, v in arms.items()})
print("start 4-bit", start, "start 16-bit", fstart)
for k, v in lines.items():
    print(k, v["diffs"], "mean", v["mean"], "se", v["se"], "low", v["mean_minus_2se"], ">", v["threshold"],
          "PASS" if v["passed"] else "FAIL", "" if not v["stretch"] else ("stretch " + ("PASS" if v["stretch"]["passed"] else "FAIL")))
print("problem view:", problem_view)
for k, r in runs.items():
    print(k, r["steps_done"], r["step_s"], r["peak_mem_gb"], r["changed_mean"], r["wall_h"],
          [x["step"] for x in (r["resumes"] or [])], r["gpu"][-25:] if r["gpu"] else None)
print("money", money_total, {k: v["total"] for k, v in money.items()})
