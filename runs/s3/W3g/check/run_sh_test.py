"""Wave 3g: a test of runs/s3/jobs/w3/w3g_run.sh and w3g_check.py on this computer, with a stand-in for Python.

    python runs/s3/W3g/check/run_sh_test.py SCRATCH_DIR      -> runs/s3/W3g/check/run_sh_test.json, exit 1 on failure

The stand-in (fake_py.sh) runs w3g_check.py with the real Python, and fakes s3f_gptq_start.py (writes a start file
and its .sha256) and s3e_rl.py (prints a header and training rows, as the trainer does, per scenario):
  good         start ok, step 1 ok: trains to the end, exit 0, the check passes and leaves its marker
  bad_start    start_values_moved = 3: stopped by the check, exit 9
  bad_changed  step 1 changed 0.0001 (below 0.000172): stopped, exit 10
  bad_gap      step 1 gap 0.02: stopped, exit 10
  none_then_ok step 1 changed = None, step 2 ok: passes (the first row with an update is judged)
  crash_resume the trainer crashes after step 2 once (exit 1), then runs again: the check is not repeated (marker),
               exit 0, 2 attempts
  reuse_start  a start file and .sha256 already on disk (a machine that ran again after a pause): no build
  build_fails  the builder exits 1: exit 11, no training
"""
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

FAKE = r'''#!/bin/bash
# stand-in for Python in the w3g_run.sh test
case "$1" in
  s3f_gptq_start.py)
    echo "build $*" >> "$W3G_ROOT/calls.txt"
    [ "$SCENARIO" = build_fails ] && { echo "boom"; exit 1; }
    while [ $# -gt 0 ]; do [ "$1" = --save-start ] && F=$2; shift; done
    echo start > "$F"; echo abc123 > "$F.sha256"; echo "start sha256 abc123"; exit 0 ;;
  s3e_rl.py)
    echo "train $*" >> "$W3G_ROOT/calls.txt"
    n=$(grep -c '^train' "$W3G_ROOT/calls.txt")
    mv=0; ch1=0.0021; gap1=0.002
    case "$SCENARIO" in
      bad_start) mv=3 ;;
      bad_changed) ch1=0.0001 ;;
      bad_gap) gap1=0.02 ;;
      none_then_ok) ch1=null ;;
    esac
    echo '{"study": "W3", "arm": "ticker", "start": "gptq", "start_values_moved": '$mv', "start_carry_violations": 0}'
    echo '{"kind": "eval", "step": 0, "acc": 0.70}'
    sleep 1
    echo '{"step": 1, "reward": 0.6, "changed": '$ch1', "prob_gap_mean": '$gap1'}'
    sleep 1
    echo '{"step": 2, "reward": 0.6, "changed": 0.0019, "prob_gap_mean": 0.002}'
    if [ "$SCENARIO" = crash_resume ] && [ $n = 1 ]; then echo "Traceback: crash"; exit 1; fi
    sleep 1
    echo '{"step": 3, "reward": 0.6, "changed": 0.0018, "prob_gap_mean": 0.002}'
    echo "done"; exit 0 ;;
  *) exec ''' + PY + r''' "$@" ;;
esac
'''

results = {}
for sc in ("good", "bad_start", "bad_changed", "bad_gap", "none_then_ok", "crash_resume", "reuse_start", "build_fails"):
    root = SCR / sc
    (root / "ml/runs/s3").mkdir(parents=True)
    os.symlink(REPO / "runs/s3/jobs", root / "ml/runs/s3/jobs")
    fake = root / "fake_py.sh"
    fake.write_text(FAKE)
    fake.chmod(0o755)
    (root / "calls.txt").write_text("")
    if sc == "reuse_start":
        (root / "start").mkdir()
        (root / "start/gptq_start.pt").write_text("start")
        (root / "start/gptq_start.pt.sha256").write_text("abc123\n")
    env = dict(os.environ, W3G_ROOT=str(root), W3G_TEST="1", W3PY=str(fake), SCENARIO=sc, W3G_SLEEP="0",
               SEED="1", TRIP="0.000143")
    p = subprocess.run(["bash", "-c", f"source {REPO}/runs/s3/jobs/w3/w3g_run.sh"], env=env, capture_output=True,
                       text=True, timeout=120)
    out = root / "ml/runs/s3/W3g/ticker_s1"
    calls = (root / "calls.txt").read_text().splitlines()
    trains = [c for c in calls if c.startswith("train")]
    builds = [c for c in calls if c.startswith("build")]
    fail = json.loads((out / "check_fail.json").read_text()) if (out / "check_fail.json").exists() else None
    results[sc] = dict(rc=p.returncode, builds=len(builds), trains=len(trains), check_fail=fail,
                       check_ok=(out / "check_ok.json").exists(), marker=(root / "state/w3g_checks_ok").exists(),
                       sha_copied=(out / "start_sha256.txt").read_text().strip() if (out / "start_sha256.txt").exists() else None,
                       train_args_ok=bool(trains) and all(a in trains[0] for a in (
                           "--start gptq", f"--start-file {root}/start/gptq_start.pt", "--leftover trim",
                           "--tripwire5 0.000143", "--arm ticker", "--gen vllm4", "--seed 1", "--steps 200")),
                       events=(out / "job_events.txt").read_text().splitlines()[-2:] if (out / "job_events.txt").exists() else None)
r = results
checks = dict(
    good=r["good"]["rc"] == 0 and r["good"]["check_ok"] and r["good"]["marker"] and r["good"]["builds"] == 1
    and r["good"]["sha_copied"] == "abc123" and r["good"]["train_args_ok"],
    bad_start_exit9=r["bad_start"]["rc"] == 9 and r["bad_start"]["check_fail"]["check"] == "start"
    and r["bad_start"]["trains"] == 1,
    bad_changed_exit10=r["bad_changed"]["rc"] == 10 and r["bad_changed"]["check_fail"]["check"] == "step1"
    and r["bad_changed"]["trains"] == 1,
    bad_gap_exit10=r["bad_gap"]["rc"] == 10 and r["bad_gap"]["check_fail"]["check"] == "step1",
    none_then_ok=r["none_then_ok"]["rc"] == 0 and r["none_then_ok"]["check_ok"],
    crash_resume=r["crash_resume"]["rc"] == 0 and r["crash_resume"]["trains"] == 2 and r["crash_resume"]["builds"] == 1,
    reuse_start=r["reuse_start"]["rc"] == 0 and r["reuse_start"]["builds"] == 0 and r["reuse_start"]["sha_copied"] == "abc123",
    build_fails_exit11=r["build_fails"]["rc"] == 11 and r["build_fails"]["trains"] == 0,
)
checks["all_pass"] = all(checks.values())
json.dump(dict(checks=checks, results=results), open(REPO / "runs/s3/W3g/check/run_sh_test.json", "w"), indent=1)
print(json.dumps(checks, indent=1))
sys.exit(0 if checks["all_pass"] else 1)
