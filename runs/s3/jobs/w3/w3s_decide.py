"""W3s (STAGE2_PLAN.md, W3s): read the smoke test's outputs, judge its lines, and propose Wave 3's settings.

    python w3s_decide.py OUT_DIR        (OUT_DIR = runs/s3/W3s; runs on the machine and again here after download)

Writes OUT_DIR/decision.json (every line PASS or FAIL with its numbers, go = all lines pass) and
OUT_DIR/settings_proposed.sh (the w3_settings.sh the 9 runs would use). Exit 0 if go, 1 if not.
The rules are the plan's (W3s, written before the run); this file only applies them.
"""
import glob
import json
import math
import os
import sys

O = sys.argv[1]
TOTAL_STEPS, EXAMS, MATH500 = 200, 5, 500


def summary(d):
    """The s3d summary JSON in folder d (None if the run wrote none)."""
    fs = [f for f in glob.glob(os.path.join(O, d, "s3d_*.json")) if not f.endswith(("_oom.json", "_profile.json"))]
    return json.load(open(fs[0])) if fs else None


def parts():
    res = {}
    if os.path.isfile(os.path.join(O, "parts.txt")):
        for line in open(os.path.join(O, "parts.txt")):
            f = line.split()
            if len(f) >= 3:
                res[f[0]] = dict(exit=int(f[1]), seconds=int(f[2]))
    return res


def gpu_peak(name):
    """Largest memory.used (GB) and memory.total from the part's nvidia-smi samples."""
    p = os.path.join(O, f"gpu_{name}.csv")
    used, total = [], None
    if os.path.isfile(p):
        for line in open(p):
            f = [x.strip() for x in line.split(",")]
            try:
                used.append(float(f[2]) / 1024)
                total = float(f[3]) / 1024
            except (IndexError, ValueError):
                pass
    return (round(max(used), 2) if used else None), (round(total, 2) if total else None)


def finite_rows(s):
    return bool(s) and all(r.get("loss") is not None and math.isfinite(r["loss"]) for r in s["train"])


def gaps_ok(s, line=0.01):
    g = [r.get("prob_gap_mean") for r in (s or {}).get("train", [])]
    return bool(g) and all(x is not None and x <= line for x in g), (max(g) if g and None not in g else None)


P = parts()
lines, notes = {}, {}

# W3s-E: the environment
gpu_txt = open(os.path.join(O, "gpu.txt")).read().strip() if os.path.isfile(os.path.join(O, "gpu.txt")) else ""
gpu_name = gpu_txt.split(",")[0].strip() if gpu_txt else None
lines["W3s-E"] = dict(ok=P.get("env", {}).get("exit") == 0, gpu=gpu_txt,
                      env_s=P.get("env", {}).get("seconds"))

# W3s-A: ticker, s3b batching, exams
A = summary("A")
a_gap_ok, a_gap = gaps_ok(A)
a_changed = None
if A:
    ch = [r["changed"] for r in A["train"][1:] if r.get("changed") is not None]
    a_changed = sum(ch) / len(ch) if ch else None
a_ok = (P.get("A", {}).get("exit") == 0 and bool(A) and A["steps_done"] == 6 and finite_rows(A) and a_gap_ok
        and A.get("carry_violations") == 0 and A.get("fused_g_equal") is True
        and a_changed is not None and 1e-4 <= a_changed <= 1e-2
        and len(A.get("evals", [])) == 2 and all(e.get("acc") is not None for e in A["evals"]))
lines["W3s-A"] = dict(ok=a_ok, exit=P.get("A", {}).get("exit"), steps=A and A["steps_done"], gap_max=a_gap,
                      changed_mean_2_6=a_changed, carry_violations=A and A.get("carry_violations"),
                      fused_g_equal=A and A.get("fused_g_equal"), step_s=A and A.get("step_s"),
                      exams=A and [dict(acc=e.get("acc"), n=e.get("n"), eval_s=e.get("eval_s")) for e in A["evals"]],
                      peak_gpu_gb=gpu_peak("A")[0])


def ladder(prefix):
    """The first rung that ran without running out of memory: (rung, its summary, exit codes)."""
    for r in range(3):
        name = f"{prefix}_r{r}"
        if name not in P:
            continue
        if P[name]["exit"] == 3:
            continue
        return r, name
    return None, None


RUNG = ["--micro-tokens 16384 --vllm-mem 0.35", "--micro-tokens 8192 --vllm-mem 0.35",
        "--micro-tokens 8192 --vllm-mem 0.25"]

# W3s-C: copy4 fits, and a killed run resumes
cr, cname = ladder("C")
C = summary(cname) if cname else None
c_gap_ok, c_gap = gaps_ok(C)
res = (C or {}).get("resumes") or []
c_ok = (cname is not None and P[cname]["exit"] == 17 and P.get(cname + "_resume", {}).get("exit") == 0
        and bool(C) and C["steps_done"] == 3 and finite_rows(C) and c_gap_ok
        and len(res) == 1 and res[0].get("step") == 1 and [r["step"] for r in C["train"]] == [1, 2, 3])
c_peak, total = gpu_peak(cname + "_resume") if cname else (None, None)
lines["W3s-C"] = dict(ok=c_ok, rung=cr, exits={k: v["exit"] for k, v in P.items() if k.startswith("C_")},
                      resumes=res, gap_max=c_gap, step_s=C and C.get("step_s"), peak_gpu_gb=c_peak)

# W3s-F: float fits, saves, and the rounding script scores both roundings
fr, fname = ladder("F")
F = summary(fname) if fname else None
f_gap_ok, f_gap = gaps_ok(F)
R = None
rp = os.path.join(O, "R", "round_W3s.json")
if os.path.isfile(rp):
    R = json.load(open(rp))
f_ok = (fname is not None and P[fname]["exit"] == 0 and bool(F) and F["steps_done"] == 3 and finite_rows(F)
        and f_gap_ok and P.get("R", {}).get("exit") == 0 and bool(R)
        and all(R.get(k, {}).get("acc") is not None for k in ("rtn_f8", "gptq_f8"))
        and all(R.get(k + "_check", {}).get("one_g_per_group") is True for k in ("rtn_f8", "gptq_f8")))
lines["W3s-F"] = dict(ok=f_ok, rung=fr, exits={k: v["exit"] for k, v in P.items() if k.startswith("F_")},
                      gap_max=f_gap, step_s=F and F.get("step_s"), peak_gpu_gb=gpu_peak(fname)[0] if fname else None,
                      round_exit=P.get("R", {}).get("exit"), round_s=P.get("R", {}).get("seconds"),
                      gptq_s=R and R.get("gptq_s"),
                      rtn_acc=R and R.get("rtn_f8", {}).get("acc"), gptq_acc=R and R.get("gptq_f8", {}).get("acc"))

# W3s-M: memory headroom of every rung chosen (device peak at most 95% of the card)
peaks = {"A": gpu_peak("A")[0], "C": c_peak, "F": gpu_peak(fname)[0] if fname else None}
total = total or gpu_peak("A")[1]
m_ok = bool(total) and all(v is not None and v <= 0.95 * total for v in peaks.values())
lines["W3s-M"] = dict(ok=m_ok, peaks_gb=peaks, card_gb=total, limit_gb=total and round(0.95 * total, 2))

# Bucket (not a line): s3c's fixed shapes if B is clean and at least 5% faster than A
B = summary("B")
b_gap_ok, b_gap = gaps_ok(B)
b_clean = (P.get("B", {}).get("exit") == 0 and bool(B) and B["steps_done"] == 6 and finite_rows(B) and b_gap_ok
           and B.get("carry_violations") == 0)
bucket = 256 if (b_clean and A and B.get("step_s") and A.get("step_s") and B["step_s"] <= 0.95 * A["step_s"]) else 0
notes["bucket"] = dict(chosen=bucket, A_step_s=A and A.get("step_s"), B_step_s=B and B.get("step_s"),
                       B_clean=b_clean, B_gap_max=b_gap)

# Time per run (W3s-T): projected hours of one run at the chosen settings
step_s = (B["step_s"] if bucket == 256 else (A or {}).get("step_s")) or None
setup_s = None
if A:
    setup_s = (A.get("nvfp4_write_s") or 0) + (A.get("vllm_load_s") or 0) + 120  # + model load, as W3t
exam_full = None
if A and A.get("evals"):
    e = A["evals"][-1]
    exam_full = e["eval_s"] * MATH500 / max(1, e["n"])
env_s = P.get("env", {}).get("seconds") or 900
proj_h = None
if step_s and setup_s is not None and exam_full is not None:
    slow = max(step_s, (C or {}).get("step_s") or 0)  # the slower 4-bit arm sets the limit
    proj_h = (env_s + setup_s + TOTAL_STEPS * slow + EXAMS * exam_full) / 3600
run_hours = None if proj_h is None else max(5.0, math.ceil(1.25 * proj_h * 4) / 4)
round_s = P.get("R", {}).get("seconds")
round_full_s = None if round_s is None or not R else round_s + 2 * (exam_full or 0) * (1 - 40 / MATH500)
lines["W3s-T"] = dict(ok=proj_h is not None and proj_h <= 6.5 and round_full_s is not None and round_full_s <= 2700,
                      projected_run_hours=proj_h and round(proj_h, 2), step_s_used=step_s, slower_arm_step_s=slow
                      if proj_h else None, exam_full_s=exam_full and round(exam_full, 1), setup_s=setup_s,
                      env_s=env_s, round_full_s=round_full_s and round(round_full_s), line_hours=6.5,
                      line_round_s=2700)

go = all(v["ok"] for v in lines.values())
settings = dict(
    EXPECT_GPU=gpu_name, BUCKET=bucket,
    TICKER_OPTS="--micro-tokens 16384 --vllm-mem 0.35",
    COPY4_OPTS=RUNG[cr] if cr is not None else None,
    FLOAT_OPTS=RUNG[fr] if fr is not None else None,
    RUN_HOURS=run_hours)
out = dict(go=go, lines={k: ("PASS" if v["ok"] else "FAIL") for k, v in lines.items()}, detail=lines, notes=notes,
           settings=settings)
json.dump(out, open(os.path.join(O, "decision.json"), "w"), indent=1)
if go:
    with open(os.path.join(O, "settings_proposed.sh"), "w") as f:
        f.write(f'''# Wave 3 settings, decided by the smoke test W3s (runs/s3/W3s/decision.json) by the plan's rules. Final for
# the 9 runs.
DECIDED_BY="W3s decision.json"
EXPECT_GPU="{gpu_name}"   # all 9 runs on this one GPU variant
BUCKET={bucket}               # 0 = s3b's batching (W3t); 256 = s3c's fixed shapes and warm-up
TICKER_OPTS="{settings['TICKER_OPTS']}"
COPY4_OPTS="{settings['COPY4_OPTS']}"
FLOAT_OPTS="{settings['FLOAT_OPTS']}"
RUN_HOURS={run_hours}          # time limit of one run's training and exams (the job adds the float arm's rounding)
''')
print(json.dumps(dict(go=go, lines=out["lines"], settings=settings), indent=1))
sys.exit(0 if go else 1)
