"""Wave 3g analysis (STAGE2_PLAN.md, Wave 3g): the ticker at 4B from a GPTQ start, seeds 1-3, against Wave 3's runs
of the same seeds (same questions, GPU variant, environment). Written 2026-12-10, before any Wave 3g run.

Reads runs/s3/W3g_dl/ticker_s<seed>_a<k>/ticker_s<seed>/ (the fleet's downloads; the last attempt of each seed counts)
and Wave 3's runs/s3/W3_dl (the ticker from round to nearest, its step-0 exam) and runs/s3/W3/w3_summary.json (per-seed
final exams of 16-bit RL, 16-bit RL then GPTQ, the fp32 copy). Writes runs/s3/W3g/w3g_summary.json.

Pass lines (fixed before the runs; paired by seed; "above T" passes if mean difference - 2*SE > T, in points of
MATH-500 accuracy; SE = sample std of the 3 differences / sqrt(3)):
  W3g-A  ticker (GPTQ start) - 16-bit RL then GPTQ above -2     (stretch W3g-A+ above 0)
  W3g-C  ticker (GPTQ start) - 16-bit RL, unrounded above -4
  W3g-S  ticker (GPTQ start) - ticker (round-to-nearest start, Wave 3) above 0
Prediction, no line: the GPTQ start's step-0 exam is above the round-to-nearest start's 68.8%.
Decision rule: the ticker's mean at least 83.7 -> propose the fp32 copy from the same GPTQ start (a separate plan);
lower -> 4B is reported as it is.
A run that stops before step 200 (in-run check, tripwire, crash, time limit) counts as not learning: it is scored at
its step-0 exam. A run with no step-0 exam (its start never built) takes another seed's GPTQ-start exam (the starts are
identical by hash); if no seed has one, the seed is missing and no line is judged.

Usage: python report/w3g_analysis.py [--dl DIR] [--out FILE]
"""
import argparse
import glob
import json
import math
import os
import re

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SEEDS = [1, 2, 3]
RTN_START = 0.688
DECIDE_AT = 0.837


def mean_se(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else float("nan")
    return m, sd / math.sqrt(n)


def read_jsonl(path):
    out = []
    for line in open(path, errors="replace"):
        line = line.strip()
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def load_w3g(dl, s):
    """The last attempt of seed s: dict with status, step-0 and final exams, start hash, flips."""
    atts = sorted(glob.glob(os.path.join(dl, f"ticker_s{s}_a*")), key=lambda p: int(re.search(r"_a(\d+)$", p).group(1)))
    if not atts:
        return dict(seed=s, status="not run")
    d = os.path.join(atts[-1], f"ticker_s{s}")
    summ = [f for f in glob.glob(os.path.join(d, "s3e_ticker_*_w3g.json")) if not f.endswith(("_profile.json", "_oom.json"))]
    jl = glob.glob(os.path.join(d, "s3e_ticker_*_w3g.jsonl"))
    r = json.load(open(summ[0])) if summ else None
    rows = read_jsonl(jl[0]) if jl else []
    evals = r["evals"] if r else [x for x in rows if x.get("kind") == "eval"]
    train = r["train"] if r else [x for x in rows if x.get("reward") is not None and x.get("kind") is None]
    e0 = next((e for e in evals if e.get("step") == 0), None)
    done = bool(r) and r.get("steps_done") == 200 and evals and evals[-1].get("step") == 200 and evals[-1].get("n") == 500
    # 2026-12-10, after seed 2 ended (exit 7): s3e_rl.py crashed while writing its summary file, after step 200 and the
    # step-200 exam (a step with no update, 160, had no refresh time, and the timing mean added None). The plan scores
    # "a run that stops before step 200" as not learning; a run whose log has all 200 steps and a full step-200 exam
    # did not stop before step 200, so it counts as done with that exam, summary file or not.
    log_complete = (not r and len({t.get("step") for t in train}) == 200 and max(t.get("step") for t in train) == 200
                    and any(e.get("step") == 200 and e.get("n") == 500 for e in evals))
    done = done or log_complete
    fail = os.path.join(d, "check_fail.json")
    hf = os.path.join(d, "start_sha256.txt")
    ev = os.path.join(d, "job_events.txt")
    last_event = open(ev).read().strip().splitlines()[-1] if os.path.exists(ev) else None
    ch = [t.get("changed") for t in train if t.get("changed") is not None]
    return dict(seed=s, attempts=len(atts), folder=os.path.relpath(d, ROOT), status="done" if done else "stopped",
                summary_missing_log_complete=log_complete,
                acc0=e0["acc"] if e0 else None, acc_end=evals[-1]["acc"] if done else None,
                curve=[(e["step"], e["acc"]) for e in evals if e.get("n") == 500],
                steps_done=(r or {}).get("steps_done", len({t.get("step") for t in train})), tripped=(r or {}).get("tripped"),
                check_fail=json.load(open(fail)) if os.path.exists(fail) else None,
                start_sha256=open(hf).read().strip() if os.path.exists(hf) else None,
                start_values_moved=(r or {}).get("start_values_moved"),
                start_carry_violations=(r or {}).get("start_carry_violations"),
                start_leftover_trimmed=(r or {}).get("start_leftover_trimmed"),
                changed_step1=ch[0] if ch else None, changed_mean=sum(ch) / len(ch) if ch else None,
                resumes=(r or {}).get("resumes"), last_event=last_event)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dl", default=os.path.join(ROOT, "runs/s3/W3g_dl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/s3/W3g/w3g_summary.json"))
    a = ap.parse_args()

    w3 = json.load(open(os.path.join(ROOT, "runs/s3/W3/w3_summary.json")))
    ref = {s: w3["per_seed"][str(s)] for s in SEEDS}
    for s in SEEDS:  # Wave 3's ticker curve and start, from its own run file
        f = glob.glob(os.path.join(ROOT, f"runs/s3/W3_dl/ticker_s{s}_a*/ticker_s{s}/s3e_ticker_*_s{s}_w3.json"))
        assert len(f) == 1, f
        r = json.load(open(f[0]))
        assert abs(r["evals"][-1]["acc"] - ref[s]["ticker"]) < 1e-9
        ref[s]["ticker_rtn_curve"] = [(e["step"], e["acc"]) for e in r["evals"]]
        ref[s]["ticker_rtn_start"] = r["evals"][0]["acc"]

    runs = {s: load_w3g(a.dl, s) for s in SEEDS}
    starts = {s: runs[s]["acc0"] for s in SEEDS if runs[s].get("acc0") is not None}
    score, scored_as = {}, {}
    for s in SEEDS:
        R = runs[s]
        if R["status"] == "done":
            score[s], scored_as[s] = R["acc_end"], "final exam"
        elif R["status"] == "stopped" and R.get("acc0") is not None:
            score[s], scored_as[s] = R["acc0"], "not learning: its step-0 exam"
        elif R["status"] == "stopped" and starts:
            o = min(starts)
            score[s], scored_as[s] = starts[o], f"not learning: seed {o}'s step-0 exam (same start by hash)"
        else:
            scored_as[s] = "missing"

    out = dict(study="W3g", seeds=SEEDS, runs=runs, scored_as=scored_as,
               score={s: score.get(s) for s in SEEDS},
               hashes_equal=len({runs[s].get("start_sha256") for s in SEEDS if runs[s].get("start_sha256")}) <= 1,
               references={s: {k: ref[s][k] for k in ("float_gptq", "float", "ticker", "copy4", "ticker_rtn_start")}
                           for s in SEEDS})
    lines = {}
    if len(score) == len(SEEDS):
        for name, other, T, stretch in [("W3g-A", "float_gptq", -2, 0), ("W3g-C", "float", -4, None),
                                        ("W3g-S", "ticker", 0, None)]:
            d = [100 * (score[s] - ref[s][other]) for s in SEEDS]
            m, se = mean_se(d)
            low = m - 2 * se
            lines[name] = dict(vs={"float_gptq": "16-bit RL then GPTQ", "float": "16-bit RL, unrounded",
                                   "ticker": "ticker from round to nearest (Wave 3)"}[other],
                               diffs=[round(x, 2) for x in d], mean=round(m, 2), se=round(se, 2),
                               mean_minus_2se=round(low, 2), threshold=T, passed=low > T,
                               stretch=None if stretch is None else dict(threshold=stretch, passed=low > stretch))
        m, se = mean_se([100 * score[s] for s in SEEDS])
        out["ticker_gptq_mean"] = dict(mean=round(m, 2), se=round(se, 2))
        out["decision"] = ("propose the fp32 copy from the same GPTQ start" if m >= 100 * DECIDE_AT - 1e-9
                           else "report 4B as it is; the fp32 copy is not rerun")
    else:
        out["decision"] = "not judged: a seed is missing"
    out["lines"] = lines
    if starts:
        out["prediction_start_above_rtn"] = dict(starts={s: starts[s] for s in starts}, rtn_start=RTN_START,
                                                 held=all(v > RTN_START for v in starts.values()))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: out[k] for k in ("scored_as", "score", "hashes_equal", "lines", "decision")}, indent=1,
                     default=str))
    print("prediction:", json.dumps(out.get("prediction_start_above_rtn")))


if __name__ == "__main__":
    main()
