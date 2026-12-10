"""Test of report/w3g_analysis.py on fake Wave 3g downloads (written before any Wave 3g run).

    python runs/s3/W3g/check/analysis_test.py SCRATCH_DIR   -> runs/s3/W3g/check/analysis_test.json, exit 1 on failure

  same_as_w3   Wave 3's three ticker runs posing as Wave 3g's: W3g-S differences 0 and not passed; W3g-A and W3g-C
               equal Wave 3's W3-A and W3-C (-3.00 and -3.07); decision "report as it is".
  stopped      seed 1 done at 86.0; seed 2 stopped by the step-1 check (scored at its step-0 exam, 72.0); seed 3's
               start never built (no exam: takes seed 1's step-0 exam, 73.0); the prediction holds.
  high         all three at 86.0: W3g-S passes, decision "propose the fp32 copy".
  missing      seed 3 never ran: no line judged.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
SCR = Path(sys.argv[1]).resolve()
shutil.rmtree(SCR, ignore_errors=True)
SCR.mkdir(parents=True)
PY = sys.executable


def w3_ticker(s):
    f = glob.glob(str(REPO / f"runs/s3/W3_dl/ticker_s{s}_a*/ticker_s{s}/s3e_ticker_*_s{s}_w3.json"))
    return json.load(open(f[0]))


def put(dl, s, k, summ=None, rows=None, extra=None):
    d = dl / f"ticker_s{s}_a{k}" / f"ticker_s{s}"
    d.mkdir(parents=True)
    if summ is not None:
        (d / f"s3e_ticker_muon_c8_fp8_gptq_vllm4_math_s{s}_w3g.json").write_text(json.dumps(summ))
    if rows is not None:
        (d / f"s3e_ticker_muon_c8_fp8_gptq_vllm4_math_s{s}_w3g.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n")
    for name, val in (extra or {}).items():
        (d / name).write_text(val if isinstance(val, str) else json.dumps(val))
    (d / "start_sha256.txt").write_text("h1\n")


def done_run(acc_end, acc0=0.73):
    ev = [dict(step=st, acc=acc0 if st == 0 else acc_end, n=500) for st in (0, 50, 100, 150, 200)]
    return dict(steps_done=200, evals=ev, train=[dict(step=1, reward=0.6, changed=0.002)], start_values_moved=0,
                start_carry_violations=0)


def run(tag, dl):
    out = SCR / f"{tag}.json"
    p = subprocess.run([PY, str(REPO / "report/w3g_analysis.py"), "--dl", str(dl), "--out", str(out)],
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.load(open(out))


checks, res = {}, {}
# same_as_w3
dl = SCR / "same_as_w3"
for s in (1, 2, 3):
    put(dl, s, 1, summ=w3_ticker(s))
r = res["same_as_w3"] = run("same_as_w3", dl)
checks["same_as_w3"] = (r["lines"]["W3g-S"]["diffs"] == [0.0, 0.0, 0.0] and not r["lines"]["W3g-S"]["passed"]
                        and r["lines"]["W3g-A"]["mean"] == -3.0 and r["lines"]["W3g-C"]["mean"] == -3.07
                        and r["decision"].startswith("report"))
# stopped
dl = SCR / "stopped"
put(dl, 1, 1, summ=done_run(0.86))
put(dl, 2, 1, rows=[dict(study="W3", arm="ticker"), dict(kind="eval", step=0, acc=0.72, n=500),
                    dict(step=1, reward=0.6, changed=0.0001, prob_gap_mean=0.002)],
    extra={"check_fail.json": dict(check="step1")})
put(dl, 3, 1, extra={"job_events.txt": "x ALL DONE exit 11 (start build failed)\n"})
r = res["stopped"] = run("stopped", dl)
checks["stopped"] = (r["score"]["1"] == 0.86 and r["score"]["2"] == 0.72 and r["score"]["3"] == 0.73
                     and "step-0" in r["scored_as"]["2"] and "seed 1" in r["scored_as"]["3"]
                     and r["prediction_start_above_rtn"]["held"] is True and len(r["lines"]) == 3)
# high
dl = SCR / "high"
for s in (1, 2, 3):
    put(dl, s, 1, summ=done_run(0.86))
r = res["high"] = run("high", dl)
checks["high"] = r["lines"]["W3g-S"]["passed"] and r["decision"].startswith("propose")
# missing
dl = SCR / "missing"
for s in (1, 2):
    put(dl, s, 1, summ=done_run(0.86))
r = res["missing"] = run("missing", dl)
checks["missing"] = r["lines"] == {} and r["decision"].startswith("not judged")
checks["all_pass"] = all(checks.values())
json.dump(dict(checks=checks, results={k: {kk: v[kk] for kk in ("score", "scored_as", "lines", "decision")}
                                       for k, v in res.items()}),
          open(REPO / "runs/s3/W3g/check/analysis_test.json", "w"), indent=1)
print(json.dumps(checks, indent=1))
sys.exit(0 if checks["all_pass"] else 1)
