"""Wave 2c (STAGE2_PLAN.md): pass lines W2c-A, W2c-A+, W2c-B, W2c-C, W2c-D and the measured numbers.

usage: python report/w2c_analysis.py      (reads runs/s2/W2c/ and runs/s2/W2b/, writes runs/s2/W2c/w2c_summary.json)

A copy of report/w2b_analysis.py with Wave 2c's arms and lines; the rule is Wave 2b's. For a difference X - Y of arm
means over seeds, SE = sqrt(sd_X^2/n_X + sd_Y^2/n_Y) (sd over seeds, n - 1 in the denominator); a line "above T" passes
if (mean difference - 2 SE) > T. An arm with one seed has no spread: then SE counts only the arms with >= 2 seeds and
the verdict is "FAIL as run" if even that best case fails, else "not decided". P5's question-paired 95% interval is
reported beside each line; it does not decide.
Arms: c2c (ticker, GPTQ start, carry = corrected - GPTQ value), d2c (fp32 master copy = GPTQ's corrected values),
e2c (fp32 master copy = the original weights, round-to-nearest start; s2_rl.py); references from Wave 2b: a2b (16-bit
RL), a2bgptq ((a2b) GPTQ-rounded in the final format); ref16 = P5's (a) seeds 1-3 with (a2b) seeds 1-3.
"""
import json
import math
import os

W = "runs/s2/W2c"
WB = "runs/s2/W2b"
P5 = "runs/paper/P5"
SEEDS = (1, 2, 3)
rl_files = {"a2b": f"{WB}/s2_float_muon_vllm_s{{}}_lr4e-5.json",
            "c2b": f"{WB}/s2_ticker_muon_c8_fp8_gptq_vllm_s{{}}_lr4e-5.json",
            "d2b": f"{WB}/s2_copy4_muon_fp8_gptq_vllm_s{{}}_lr4e-5.json",
            "c2c": f"{W}/s2g_ticker_muon_c8_fp8_gptq_vllm_s{{}}_lr4e-5.json",
            "d2c": f"{W}/s2g_copy4_muon_fp8_gptq_vllm_s{{}}_lr4e-5.json",
            "e2c": f"{W}/s2_copy4_muon_fp8_rtn_vllm_s{{}}_lr4e-5.json"}
p5_files = {"a": "p5_float_muon_vllm_s{}_lr4e-5.json", "c": "p5_ticker_muon_c8_vllm_s{}_lr4e-5.json",
            "d": "p5_copy4_muon_vllm_s{}_lr4e-5.json"}


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


runs = {}  # (arm, seed) -> dict(start=[0/1] or None, end=[0/1], r=summary or None)
for arm, f in rl_files.items():
    for s in SEEDS:
        r = load(f.format(s))
        if r and len(r["evals"]) >= 2:
            runs[(arm, s)] = dict(start=[int(c) for c in r["evals"][0]["correct"]],
                                  end=[int(c) for c in r["evals"][-1]["correct"]], r=r)
for arm, f in p5_files.items():
    for s in SEEDS:
        r = load(f"{P5}/{f.format(s)}")
        runs[("P5" + arm, s)] = dict(start=[int(c) for c in r["evals"][0]["correct"]],
                                     end=[int(c) for c in r["evals"][-1]["correct"]], r=r)
rounds = {}
for s in SEEDS:
    r = load(f"{WB}/a2b_round_s{s}.json")
    if r:
        rounds[s] = r
        for key, arm in (("rtn_f8", "a2brtn"), ("gptq_f8", "a2bgptq")):
            runs[(arm, s)] = dict(end=[int(c) for c in r[key]["correct"]], start=None, r=None)
start = load(f"{W}/gptq_start.json")
noproj = None


def acc(v):
    return 100 * sum(v) / len(v)


def ends(arm):  # per-seed end accuracies (%), as (seed, value)
    if arm == "ref16":
        return ends("P5a") + ends("a2b")
    return [(s, acc(runs[(arm, s)]["end"])) for s in SEEDS if (arm, s) in runs]


def stats(vals):
    n = len(vals)
    m = sum(vals) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1)) if n > 1 else None
    return dict(mean=round(m, 3), sd=round(sd, 3) if sd is not None else None,
                se=round(sd / math.sqrt(n), 3) if sd is not None else None, n=n)


def seed_diff(x, y):
    X, Y = [v for _, v in ends(x)], [v for _, v in ends(y)]
    if len(X) < 2 or len(Y) < 2:
        return None
    sx, sy = stats(X), stats(Y)
    d = sx["mean"] - sy["mean"]
    se = math.sqrt(sx["sd"] ** 2 / sx["n"] + sy["sd"] ** 2 / sy["n"])
    return dict(diff=round(d, 3), se=round(se, 3), lo2se=round(d - 2 * se, 3), n=(sx["n"], sy["n"]))


def pooled(arm, which="end"):
    if arm == "ref16":
        rs = [runs[(a, s)][which] for a in ("P5a", "a2b") for s in SEEDS if (a, s) in runs]
    else:
        rs = [runs[(arm, s)][which] for s in SEEDS if (arm, s) in runs]
    return [sum(q) / len(rs) for q in zip(*rs)] if rs else None


def paired(x, y):
    d = [p - q for p, q in zip(x, y)]
    n = len(d)
    m = sum(d) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in d) / (n - 1))
    h = 1.96 * sd / math.sqrt(n)
    return dict(diff=round(100 * m, 3), lo=round(100 * (m - h), 3), hi=round(100 * (m + h), 3))


def as_run(x, y, T):  # an arm with one seed has no seed spread: SE from the arms that have >= 2 seeds only, so the
    X, Y = [v for _, v in ends(x)], [v for _, v in ends(y)]  # true lo2se can only be lower (for these means)
    if not X or not Y:
        return None
    sx, sy = stats(X), stats(Y)
    se = math.sqrt(sum(s["sd"] ** 2 / s["n"] for s in (sx, sy) if s["sd"] is not None))
    d = sx["mean"] - sy["mean"]
    return dict(diff=round(d, 3), se_known_arms_only=round(se, 3), lo2se_at_most=round(d - 2 * se, 3), n=(sx["n"], sy["n"]),
                threshold=T, verdict_as_run=None if T is None else ("FAIL" if d - 2 * se <= T else "not decided (one seed)"),
                P5_style_paired=paired(pooled(x), pooled(y)))


def line(x, y, T):
    sd = seed_diff(x, y)
    if sd is None:
        return as_run(x, y, T)
    return dict(sd, threshold=T, pass_=sd["lo2se"] > T, P5_style_paired=paired(pooled(x), pooled(y)))


res = dict(arms={}, lines={}, measured={}, per_seed=[], start=None, skipped=None)
for arm in ("c2c", "d2c", "e2c", "a2b", "a2brtn", "a2bgptq", "c2b", "d2b", "P5a", "P5c", "P5d", "ref16"):
    e = ends(arm)
    if e:
        res["arms"][arm] = dict(stats([v for _, v in e]), seeds=[round(v, 2) for _, v in e])
L = res["lines"]
L["W2c-A"] = line("c2c", "a2bgptq", -2)
L["W2c-A+"] = line("c2c", "a2bgptq", 0)
L["W2c-B"] = line("c2c", "d2c", -3)
L["W2c-C"] = line("c2c", "ref16", -4)
L["W2c-D"] = line("c2c", "e2c", 0)
L["prediction_d2c_within_2_of_c2c"] = seed_diff("d2c", "c2c") or as_run("d2c", "c2c", None)

M = res["measured"]
for arm in ("c2c", "d2c", "e2c", "P5c", "P5d"):
    if pooled(arm):
        M[f"{arm}_gain_over_start"] = paired(pooled(arm), pooled(arm, "start"))
L["prediction_c2c_gain_about_20"] = dict(c2c=M.get("c2c_gain_over_start"), P5c=M.get("P5c_gain_over_start"))
for x, y in (("d2c", "a2bgptq"), ("e2c", "a2bgptq"), ("d2c", "e2c"), ("c2c", "P5c"), ("d2c", "P5d"), ("c2c", "c2b"),
             ("d2c", "d2b")):
    M[f"{x}_minus_{y}"] = seed_diff(x, y) or as_run(x, y, None)
for (arm, s), x in sorted(runs.items()):
    if arm.startswith("P5") or arm in ("a2b", "a2brtn", "a2bgptq", "c2b", "d2b"):
        continue
    row = dict(arm=arm, seed=s, end=round(acc(x["end"]), 2), start=round(acc(x["start"]), 2) if x["start"] else None)
    r = x["r"]
    if r:
        t = r["train"]
        ch = [y["changed"] for y in t if y.get("changed") is not None]
        row.update(gain=round(row["end"] - row["start"], 2), peak_mem_gb=r.get("peak_mem_gb"), step_s=r.get("step_s"),
                   wall_s=r.get("wall_s"), gpu=r.get("gpu"), torch=r.get("torch"), fla=r.get("fla"),
                   changed_mean=sum(ch) / len(ch) if ch else None, carry_violations=r.get("carry_violations"),
                   fp8_floored_max=r.get("fp8_floored_max"), state_bytes_per_weight=r.get("state_bytes_per_weight"),
                   start_values_moved=r.get("start_values_moved"),
                   start_carry_violations=r.get("start_carry_violations"),
                   start_requant_codes_changed=r.get("start_requant_codes_changed"),
                   changed_steps_1_3=[y["changed"] for y in t[:3]], mean_len_end=r["evals"][-1]["mean_len"],
                   trunc_end=r["evals"][-1]["truncated"], reward_last50=sum(y["reward"] for y in t[-50:]) / 50)
    if arm in ("a2brtn", "a2bgptq"):
        k = "rtn_f8" if arm == "a2brtn" else "gptq_f8"
        rr = rounds[s]
        row.update(trunc_end=rr[k]["truncated"], a2b_float_rescored=rr.get("float", {}).get("acc"),
                   share_codes_changed_by_projection=rr.get("share_codes_changed_by_projection"))
    res["per_seed"].append(row)
if start:
    res["start"] = {k: start[k] for k in ("gptq_s", "rel_change_mean", "gptq_info", "share_moved_by_projection",
                                          "share_codes_changed_by_projection", "reproduced", "gptq_minus_rtn_f8",
                                          "float_minus_gptq_f8", "float_minus_rtn_f8", "gpu") if k in start}
    res["start"]["leftover"] = start.get("gptq_info", {}).get("leftover")
    for k in ("float", "rtn", "rtn_f8", "gptq_f8"):
        if k in start:
            res["start"][k] = {kk: v for kk, v in start[k].items() if kk != "correct"}
if noproj:
    res["start_noproject"] = {k: {kk: v for kk, v in noproj[k].items() if kk != "correct"} for k in ("rtn_f8", "gptq_f8")}
if os.path.exists(f"{W}/skipped.txt"):
    res["skipped"] = open(f"{W}/skipped.txt").read().splitlines()
os.makedirs(W, exist_ok=True)
json.dump(res, open(f"{W}/w2c_summary.json", "w"), indent=1)
print(json.dumps(dict(arms=res["arms"], lines=res["lines"], measured=res["measured"], skipped=res["skipped"]), indent=1))
