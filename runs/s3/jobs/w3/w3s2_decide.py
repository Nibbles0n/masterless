"""W3s2 (STAGE2_PLAN.md, W3s2): read the shorter smoke test's outputs, judge its lines, and propose Wave 3's settings.

    python w3s2_decide.py OUT_DIR        (OUT_DIR = runs/s3/W3s2; runs on the machine and again here after download)

Writes OUT_DIR/decision.json (every line PASS or FAIL with its numbers, go = all lines pass) and
OUT_DIR/settings_proposed.sh (the w3_settings.sh the 9 runs would use). Exit 0 if go, 1 if not.
The rules are the plan's (W3s2, written before the run); this file only applies them. Carried from W3s (measured
there, not repeated): the bucket (256), the rounding's time and its pass (W3s-F).
"""
import glob
import json
import math
import os
import sys

O = sys.argv[1]
TOTAL_STEPS, EXAMS, MATH500 = 200, 5, 500
W3S_BUCKET, W3S_ROUND_FULL_S, W3S_EXAM_FULL_S = 256, 840, 126.2  # runs/s3/W3s_dl/a3/W3s/decision.json
RUNG = ["--micro-tokens 16384 --vllm-mem 0.35", "--micro-tokens 8192 --vllm-mem 0.35",
        "--micro-tokens 8192 --vllm-mem 0.25", "--micro-tokens 4096 --vllm-mem 0.25",
        "--micro-tokens 4096 --vllm-mem 0.20"]


def summary(d):
    """The s3e summary JSON in folder d (None if the run wrote none)."""
    fs = [f for f in glob.glob(os.path.join(O, d, "s3e_*.json")) if not f.endswith(("_oom.json", "_profile.json"))]
    return json.load(open(fs[0])) if fs else None


def parts():
    res = {}
    if os.path.isfile(os.path.join(O, "parts.txt")):
        for line in open(os.path.join(O, "parts.txt")):
            f = line.split()
            if len(f) >= 3:
                res[f[0]] = dict(exit=int(f[1]), seconds=int(f[2]))
    return res


def gpu_peak(*names):
    """Largest memory.used (GB) over the parts' nvidia-smi samples, and memory.total."""
    used, total = [], None
    for name in names:
        p = os.path.join(O, f"gpu_{name}.csv")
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
taken = {}
if os.path.isfile(os.path.join(O, "rungs.txt")):
    for line in open(os.path.join(O, "rungs.txt")):
        f = line.split()
        if len(f) == 2:
            taken[f[0]] = int(f[1])
lines = {}


def arm(prefix):
    """The rung the ladder took, its summary, and the checks every arm shares: killed after step 2 (exit 17), resumed
    once at step 2 (exit 0), steps 1-3 logged, finite losses, generator gap at most 0.01, peak at most 95%."""
    r = taken.get(prefix)
    if r is None:
        return None, None, dict(ok=False, rung=None, exits={k: v["exit"] for k, v in P.items() if k.startswith(prefix + "_")})
    name = f"{prefix}_r{r}"
    S = summary(name)
    ok_gap, gap = gaps_ok(S)
    res = (S or {}).get("resumes") or []
    peak, total = gpu_peak(name, name + "_resume")
    ok = (P.get(name, {}).get("exit") == 17 and P.get(name + "_resume", {}).get("exit") == 0 and bool(S)
          and S["steps_done"] == 3 and [x["step"] for x in S["train"]] == [1, 2, 3] and finite_rows(S) and ok_gap
          and len(res) == 1 and res[0].get("step") == 2 and res[0].get("order_same") is True
          and peak is not None and total is not None and peak <= 0.95 * total)
    ram = []
    for n in (name, name + "_resume"):
        pth = os.path.join(O, f"ram_{n}.csv")
        if os.path.isfile(pth):
            ram += [float(x) / 1024 for x in open(pth).read().split() if x.replace(".", "").isdigit()]
    return r, S, dict(ok=ok, rung=r, peak_ram_gb=round(max(ram), 1) if ram else None, exits={k: v["exit"] for k, v in P.items() if k.startswith(prefix + "_")},
                      resumes=res, gap_max=gap, step_s=S and S.get("step_s"), peak_gpu_gb=peak, card_gb=total)


# W3s2-E: the environment
gpu_txt = open(os.path.join(O, "gpu.txt")).read().strip() if os.path.isfile(os.path.join(O, "gpu.txt")) else ""
gpu_name = gpu_txt.split(",")[0].strip() if gpu_txt else None
lines["W3s2-E"] = dict(ok=P.get("env", {}).get("exit") == 0, gpu=gpu_txt, env_s=P.get("env", {}).get("seconds"))

# W3s2-U: --offload on the optimizer alone, on the GPU (offload_unit.py): equal bits, pinned main memory
pu = os.path.join(O, "offload_unit_gpu.json")
U = json.load(open(pu)) if os.path.isfile(pu) else {}
lines["W3s2-U"] = dict(ok=U.get("all_pass") is True and U.get("device") == "cuda", **{k: U.get(k) for k in (
    "codes_equal", "master_equal", "momentum_equal", "pinned", "codes_changed_share", "seconds")})

# W3s2-A: ticker clean, resumes, fits; exams at start and end
ar, A, la = arm("A")
a_changed = None
if A:
    ch = [x["changed"] for x in A["train"][1:] if x.get("changed") is not None]
    a_changed = sum(ch) / len(ch) if ch else None
la.update(carry_violations=A and A.get("carry_violations"), fused_g_equal=A and A.get("fused_g_equal"),
          changed_mean_2_3=a_changed,
          exams=A and [dict(acc=e.get("acc"), n=e.get("n"), eval_s=e.get("eval_s")) for e in A.get("evals", [])])
la["ok"] = bool(la["ok"] and A.get("carry_violations") == 0 and A.get("fused_g_equal") is True
                and a_changed is not None and 1e-4 <= a_changed <= 1e-2
                and len(A.get("evals", [])) == 2 and all(e.get("acc") is not None for e in A["evals"]))
lines["W3s2-A"] = la

# W3s2-C: copy4 with its master copy and momentum in main memory fits, and resumes
cr, C, lc = arm("C")
lc.update(offload=C and C.get("offload"), state_bytes_held_end=C and C.get("state_bytes_held_end"),
          state_bytes_on_gpu=C and C.get("state_bytes_on_gpu"), fused_g_equal=C and C.get("fused_g_equal"))
lc["ok"] = bool(lc["ok"] and C.get("offload") is True and C.get("fused_g_equal") is True
                and C.get("state_bytes_on_gpu") is not None and C["state_bytes_on_gpu"] < 1.0)
lines["W3s2-C"] = lc

# W3s2-F: float fits, resumes, and saves its weights for the rounding (the rounding itself passed in W3s-F)
fr, F, lf = arm("F")
saved = []
if fr is not None and os.path.isfile(os.path.join(O, "state_ls.txt")):
    saved = [l.split()[-1] for l in open(os.path.join(O, "state_ls.txt")) if "s3e_float_" in l and l.rstrip().endswith("_w3s2.pt")]
lf.update(saved=saved)
lf["ok"] = bool(lf["ok"] and saved)
lines["W3s2-F"] = lf

# W3s2-M: memory headroom of every rung taken (both processes, device peak at most 95% of the card)
peaks = {k: v.get("peak_gpu_gb") for k, v in (("A", la), ("C", lc), ("F", lf))}
cards = [v.get("card_gb") for v in (la, lc, lf) if v.get("card_gb")]
total = cards[0] if cards else None
lines["W3s2-M"] = dict(ok=bool(total) and all(p is not None and p <= 0.95 * total for p in peaks.values()),
                       peaks_gb=peaks, card_gb=total, limit_gb=total and round(0.95 * total, 2))

# W3s2-T: projected hours of one run at the rungs taken (the slowest arm sets it)
setup_s = None
if A:
    setup_s = (A.get("nvfp4_write_s") or 0) + (A.get("vllm_load_s") or 0) + 120  # + model load, as W3s
exam_full = W3S_EXAM_FULL_S
if A and len(A.get("evals", [])) == 2 and A["evals"][-1].get("eval_s"):
    e = A["evals"][-1]
    exam_full = e["eval_s"] * MATH500 / max(1, e["n"])
env_s = P.get("env", {}).get("seconds") or 900
steps = [x for x in ((A or {}).get("step_s"), (C or {}).get("step_s"), (F or {}).get("step_s")) if x]
slow = max(steps) if steps else None
proj_h = None
if slow and setup_s is not None:
    proj_h = (env_s + setup_s + TOTAL_STEPS * slow + EXAMS * exam_full) / 3600
run_hours = None if proj_h is None else max(5.0, math.ceil(1.25 * proj_h * 4) / 4)
lines["W3s2-T"] = dict(ok=proj_h is not None and proj_h <= 6.5, projected_run_hours=proj_h and round(proj_h, 2),
                       step_s=dict(A=A and A.get("step_s"), C=C and C.get("step_s"), F=F and F.get("step_s")),
                       slowest_step_s=slow, exam_full_s=round(exam_full, 1), setup_s=setup_s, env_s=env_s,
                       round_full_s_from_W3s=W3S_ROUND_FULL_S, line_hours=6.5)

go = all(v["ok"] for v in lines.values())
settings = dict(
    EXPECT_GPU=gpu_name, BUCKET=W3S_BUCKET,
    TICKER_OPTS=RUNG[ar] if ar is not None else None,
    COPY4_OPTS=("--offload " + RUNG[cr]) if cr is not None else None,
    FLOAT_OPTS=RUNG[fr] if fr is not None else None,
    RUN_HOURS=run_hours)
out = dict(go=go, lines={k: ("PASS" if v["ok"] else "FAIL") for k, v in lines.items()}, detail=lines,
           settings=settings)
json.dump(out, open(os.path.join(O, "decision.json"), "w"), indent=1)
if go:
    with open(os.path.join(O, "settings_proposed.sh"), "w") as f:
        f.write(f'''# Wave 3 settings, decided by the smoke tests W3s (bucket) and W3s2 (runs/s3/W3s2/decision.json) by the plan's
# rules. Final for the 9 runs.
DECIDED_BY="W3s2 decision.json"
EXPECT_GPU="{gpu_name}"   # all 9 runs on this one GPU variant
BUCKET={W3S_BUCKET}               # 256 = s3c's fixed shapes and warm-up (W3s: 7% faster, clean)
TICKER_OPTS="{settings['TICKER_OPTS']}"
COPY4_OPTS="{settings['COPY4_OPTS']}"
FLOAT_OPTS="{settings['FLOAT_OPTS']}"
RUN_HOURS={run_hours}          # time limit of one run's training and exams (the job adds the float arm's rounding)
''')
print(json.dumps(dict(go=go, lines=out["lines"], settings=settings), indent=1))
sys.exit(0 if go else 1)
