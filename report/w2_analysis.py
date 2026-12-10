"""Wave 2 (STAGE2_PLAN.md): pass lines W2-G, W2-A, W2-A+, W2-B, W2-C and the measured numbers.

usage: python report/w2_analysis.py      (reads runs/s2/W2/, writes runs/s2/W2/w2_summary.json)

As P5 (report/p5_analysis.py): each of the 1,319 GSM8K test questions is scored 0/1, seeds are pooled per question
(the mean over seeds), arms are paired question by question, and the 95% interval is 1.96 x the paired standard
error over the questions. Arms: a2 (16-bit RL), a2rtn / a2gptq ((a2)'s final weights rounded to 4 bits in the final
format, to nearest / with GPTQ), c2 (ticker from the GPTQ start), d2 (fp32 master copy from the GPTQ start).
P5's (a), (c), (d) are read from runs/paper/P5 for reference.
"""
import json
import math
import os

W = "runs/s2/W2"
P5 = "runs/paper/P5"
SEEDS = (1, 2, 3)
rl_files = {"a2": "s2_float_muon_vllm_s{}_lr4e-5.json",
            "c2": "s2_ticker_muon_c8_fp8_gptq_vllm_s{}_lr4e-5.json",
            "d2": "s2_copy4_muon_fp8_gptq_vllm_s{}_lr4e-5.json"}
p5_files = {"a": "p5_float_muon_vllm_s{}_lr4e-5.json", "c": "p5_ticker_muon_c8_vllm_s{}_lr4e-5.json",
            "d": "p5_copy4_muon_vllm_s{}_lr4e-5.json"}


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


runs = {}  # (arm, seed) -> dict(start=[0/1], end=[0/1], meta)
for arm, f in rl_files.items():
    for s in SEEDS:
        r = load(f"{W}/{f.format(s)}")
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
    r = load(f"{W}/a2_round_s{s}.json")
    if r:
        rounds[s] = r
        for key, arm in (("rtn_f8", "a2rtn"), ("gptq_f8", "a2gptq")):
            runs[(arm, s)] = dict(end=[int(c) for c in r[key]["correct"]], start=None, r=None)
start = load(f"{W}/gptq_start.json")
noproj = load(f"{W}/gptq_start_noproject.json")


def pooled(arm, which="end"):
    rs = [runs[(arm, s)][which] for s in SEEDS if (arm, s) in runs]
    return ([sum(q) / len(rs) for q in zip(*rs)], len(rs)) if rs else (None, 0)


def paired(x, y):
    d = [p - q for p, q in zip(x, y)]
    n = len(d)
    m = sum(d) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in d) / (n - 1))
    h = 1.96 * sd / math.sqrt(n)
    return dict(diff=round(100 * m, 3), half=round(100 * h, 3), lo=round(100 * (m - h), 3), hi=round(100 * (m + h), 3))


def acc(v):
    return 100 * sum(v) / len(v)


def seed_stats(vals):
    n = len(vals)
    m = sum(vals) / n
    se = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1) / n) if n > 1 else None
    return dict(mean=round(m, 3), se=round(se, 3) if se is not None else None, n=n)


res = dict(arms={}, lines={}, measured={}, per_seed=[], start=None)
for arm in ("a2", "a2rtn", "a2gptq", "c2", "d2", "P5a", "P5c", "P5d"):
    ends = [acc(runs[(arm, s)]["end"]) for s in SEEDS if (arm, s) in runs]
    if ends:
        res["arms"][arm] = dict(end=seed_stats(ends), seeds=[round(e, 2) for e in ends])
for (arm, s), x in sorted(runs.items()):
    if arm.startswith("P5"):
        continue
    row = dict(arm=arm, seed=s, end=round(acc(x["end"]), 2), start=round(acc(x["start"]), 2) if x["start"] else None)
    r = x["r"]
    if r:
        t = r["train"]
        ch = [y["changed"] for y in t if y.get("changed") is not None]
        row.update(gain=round(row["end"] - row["start"], 2), peak_mem_gb=r.get("peak_mem_gb"), step_s=r.get("step_s"),
                   wall_s=r.get("wall_s"), gpu=r.get("gpu"), torch=r.get("torch"),
                   changed_mean=sum(ch) / len(ch) if ch else None, carry_violations=r.get("carry_violations"),
                   fp8_floored_max=r.get("fp8_floored_max"), state_bytes_per_weight=r.get("state_bytes_per_weight"),
                   start_values_moved=r.get("start_values_moved"), trunc_end=r["evals"][-1]["truncated"],
                   reward=[y["reward"] for y in t])
    if arm in ("a2rtn", "a2gptq"):
        k = "rtn_f8" if arm == "a2rtn" else "gptq_f8"
        rr = rounds[s]
        row.update(trunc_end=rr[k]["truncated"], a2_float_rescored=rr.get("float", {}).get("acc"),
                   share_codes_changed_by_projection=rr.get("share_codes_changed_by_projection"))
    res["per_seed"].append(row)

A, nA = pooled("a2")
C, nC = pooled("c2")
D, nD = pooled("d2")
AR, nAR = pooled("a2rtn")
AG, nAG = pooled("a2gptq")
L = res["lines"]
if nA:
    m = res["arms"]["a2"]["end"]["mean"]
    L["W2-G"] = dict(a2_mean=m, P5a_mean=round(res["arms"]["P5a"]["end"]["mean"], 3),
                     diff=round(m - res["arms"]["P5a"]["end"]["mean"], 3), seeds=nA,
                     pass_=abs(m - 72.302) <= 2 if nA == 3 else None,
                     paired_vs_P5a=paired(A, pooled("P5a")[0]))
if nC and nAG:
    L["W2-A"] = dict(paired(C, AG), seeds=(nC, nAG))
    L["W2-A"]["pass_"] = L["W2-A"]["lo"] > -2
    L["W2-A+"] = dict(L["W2-A"], pass_=L["W2-A"]["lo"] > 0)
if nC and nD:
    L["W2-B"] = dict(paired(C, D), seeds=(nC, nD))
    L["W2-B"]["pass_"] = L["W2-B"]["lo"] > -3
if nC and nA:
    L["W2-C"] = dict(paired(C, A), seeds=(nC, nA))
    L["W2-C"]["pass_"] = L["W2-C"]["lo"] > -4
    L["prediction_gap_about_minus_2"] = dict(gap=L["W2-C"]["diff"], P5_gap=paired(pooled("P5c")[0], pooled("P5a")[0]))

M = res["measured"]
for arm, X in (("a2", A), ("c2", C), ("d2", D)):
    if X:
        M[f"{arm}_gain_over_start"] = paired(X, pooled(arm, "start")[0])
if AR and AG:
    M["a2gptq_minus_a2rtn"] = paired(AG, AR)
if AR and A:
    M["a2rtn_minus_a2"] = paired(AR, A)
if AG and A:
    M["a2gptq_minus_a2"] = paired(AG, A)
if C:
    M["c2_minus_P5c"] = paired(C, pooled("P5c")[0])
    M["c2_minus_P5d"] = paired(C, pooled("P5d")[0])
    if AR:
        M["c2_minus_a2rtn"] = paired(C, AR)
if D:
    M["d2_minus_P5d"] = paired(D, pooled("P5d")[0])
    M["d2_minus_a2"] = paired(D, A) if A else None
    if AG:
        M["d2_minus_a2gptq"] = paired(D, AG)
if start:
    res["start"] = {k: start[k] for k in ("gptq_s", "rel_change_mean", "gptq_info", "share_moved_by_projection",
                                          "share_codes_changed_by_projection", "reproduced", "gptq_minus_rtn_f8",
                                          "float_minus_gptq_f8", "float_minus_rtn_f8", "gpu") if k in start}
    for k in ("float", "rtn", "rtn_f8", "gptq_f8"):
        if k in start:
            res["start"][k] = {kk: v for kk, v in start[k].items() if kk != "correct"}
if noproj:
    res["start_noproject"] = {k: {kk: v for kk, v in noproj[k].items() if kk != "correct"} for k in ("rtn_f8", "gptq_f8")}
json.dump(res, open(f"{W}/w2_summary.json", "w"), indent=1)
print(json.dumps(dict(arms=res["arms"], lines=res["lines"], measured=res["measured"]), indent=1))
