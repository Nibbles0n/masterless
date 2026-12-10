"""Judge Wave 3g's CPU check (cpu_runs_g.sh) and write runs/s3/W3g/check/cpu_check.json, which tools/w3g_fleet.py
requires (all_pass, and code_hash equal to the code it ships).

    ~/.venvs/masterless/bin/python runs/s3/W3g/check/cpu_check_g.py SCRATCH

Pass conditions (STAGE2_PLAN.md, Wave 3g, "Checks"):
  builder   two builds give equal start hashes; the rounded parts are on the format's grid with one g per fused group
            (gptq_f8_check); the start holds every decoder matrix.
  trainer   from the start, 2 steps: start_values_moved 0, start_carry_violations 0, one g per fused group, finite losses.
  negative  a start with one q value moved off the grid: its hash differs, and the trainer counts the moved value
            (start_values_moved > 0), which the in-run check (w3g_check.py) stops on.
  in-run    w3g_check.py: on the good run's real log it stops at "step1", since the CPU generator (--gen hf) measures
            no generator-vs-trainer gap and a missing gap counts as a failure; on the same log with Wave 3 seed 1's
            real step-1 gap (0.00204, the 4-bit GPU generator, which reported a gap on all 600 Wave 3 ticker steps)
            filled in, it passes; on the bad run's real log it fails at "start".
"""
import glob
import json
import math
import os
import subprocess
import sys
import tempfile

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
O = os.path.join(R, "runs/s3/W3g/check")
S = sys.argv[1]
sys.path.insert(0, os.path.join(R, "tools"))
os.environ.setdefault("VAST_AI_BIN", "/bin/false")
import w3g_fleet  # noqa: E402


def summ(d):
    f = [x for x in glob.glob(os.path.join(d, "s3e_ticker_*.json")) if not x.endswith(("_profile.json", "_oom.json"))]
    return json.load(open(f[0])) if f else None


def in_run_check(log):
    """w3g_check.py on a finished log (the trainer is gone: pid 999999999)."""
    with tempfile.TemporaryDirectory() as d:
        p = subprocess.run([sys.executable, os.path.join(R, "runs/s3/jobs/w3/w3g_check.py"), log, "999999999", d,
                            os.path.join(d, "marker")], capture_output=True, text=True, timeout=60)
        fail = json.load(open(os.path.join(d, "check_fail.json"))) if os.path.exists(os.path.join(d, "check_fail.json")) else None
        return dict(rc=p.returncode, ok=os.path.exists(os.path.join(d, "check_ok.json")), fail=fail,
                    out=p.stdout.strip()[-300:])


b = [json.load(open(os.path.join(O, f"builder_{i}.json"))) for i in (1, 2)]
good, bad = summ(os.path.join(S, "t_good")), summ(os.path.join(S, "t_bad"))
bad_info = eval(open(os.path.join(O, "bad_start.log")).read().strip().splitlines()[-1])  # a dict printed by mk_bad_start.py
chk_good_cpu = in_run_check(os.path.join(O, "trainer_good.log"))  # --gen hf measures no gap: must stop at step 1
gap_log = os.path.join(S, "trainer_good_gap.log")  # the same log with Wave 3 seed 1's step-1 gap (vllm4) filled in
with open(gap_log, "w") as fo:
    for line in open(os.path.join(O, "trainer_good.log"), errors="replace"):
        if line.startswith("{"):
            try:
                r = json.loads(line)
            except ValueError:
                r = None
            if isinstance(r, dict) and r.get("reward") is not None and "step" in r and "kind" not in r:
                r["prob_gap_mean"] = 0.00204
                line = json.dumps(r) + "\n"
        fo.write(line)
chk_good = in_run_check(gap_log)
chk_bad = in_run_check(os.path.join(O, "trainer_bad.log"))
losses = [r.get("loss") for r in (good or {}).get("train", [])]
c = dict(
    builder_hashes_equal=b[0]["start_sha256"] == b[1]["start_sha256"],
    builder_on_grid_one_g=all(x["gptq_f8_check"]["one_g_per_group"] and x["gptq_f8_check"]["modelopt_readback_max_err"] == 0.0
                              for x in b),
    builder_all_matrices=all(x["start_matrices"] == x["decoder_matrices"] for x in b),
    trainer_ran_2_steps=bool(good) and good.get("steps_done") == 2,
    trainer_start_values_moved_0=bool(good) and good.get("start_values_moved") == 0,
    trainer_carry_violations_0=bool(good) and good.get("start_carry_violations") == 0,
    trainer_fused_g_equal=bool(good) and good.get("fused_g_equal") is True,
    trainer_losses_finite=bool(losses) and all(x is not None and math.isfinite(x) for x in losses),
    negative_hash_differs=bad_info["good_sha"] != bad_info["bad_sha"] and bad_info["good_sha"] == b[0]["start_sha256"],
    negative_trainer_counts_moved=bool(bad) and (bad.get("start_values_moved") or 0) > 0,
    in_run_check_stops_on_missing_gap=bool(chk_good_cpu["fail"]) and chk_good_cpu["fail"].get("check") == "step1",
    in_run_check_passes_good_with_gap=chk_good["ok"] and chk_good["rc"] == 0,
    in_run_check_stops_bad=bool(chk_bad["fail"]) and chk_bad["fail"].get("check") == "start",
)
c["all_pass"] = all(c.values())
out = dict(checks=c, all_pass=c["all_pass"], code_hash=w3g_fleet.code_hash(), code_files=w3g_fleet.CODE,
           builder=dict(sha256=b[0]["start_sha256"], matrices=b[0]["start_matrices"], values=b[0]["start_values"],
                        gptq_info=b[0]["gptq_info"], wall_s=[x["wall_s"] for x in b]),
           trainer_good={k: (good or {}).get(k) for k in ("start_values_moved", "start_values", "start_carry_violations",
                                                          "start_carry_ties", "start_leftover_trimmed",
                                                          "start_requant_codes_changed", "fused_g_equal", "steps_done",
                                                          "carry_violations")},
           trainer_good_rows=[{k: r.get(k) for k in ("step", "loss", "changed", "prob_gap_mean")}
                              for r in (good or {}).get("train", [])],
           trainer_bad={k: (bad or {}).get(k) for k in ("start_values_moved", "start_values", "start_carry_violations")},
           bad_start=bad_info, in_run_good_cpu_log=chk_good_cpu, in_run_good_with_gap=chk_good, in_run_bad=chk_bad,
           note="tiny random Qwen3.5 (logs/w3cpu/tiny), 4 layers, CPU, --gen hf; the 4B GPU path is not tested here")
json.dump(out, open(os.path.join(O, "cpu_check.json"), "w"), indent=1)
print(json.dumps(out, indent=1)[:4000])
sys.exit(0 if c["all_pass"] else 1)
