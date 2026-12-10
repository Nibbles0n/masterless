"""Dry run of tools/w3g_fleet.py (Wave 3g) against a fake Vast. A copy of runs/s3/W3/check/fleet_dryrun_e.py, cut to
the 3 ticker runs and without the smoke test.

    /home/ubuntu/base/bin/python3 runs/s3/W3g/check/fleet_dryrun_g.py SCRATCH_DIR
    -> runs/s3/W3g/check/fleet_dryrun_g.json; exit 1 on failure

Part 1 (equal start hashes): ticker_s1's first machine is lost mid-run (relaunch on another host), ticker_s2 is
stopped by its step-1 check (exit 10: no relaunch), ticker_s3 finishes. No STOP file.
Part 2 (fresh state): ticker_s2's start hash differs from the others: the STOP file is written and every live job
is stopped.
Part 3: the code differs from the one the CPU check passed on: the fleet refuses.
Part 4: at Wave 3's on-demand prices ($1.36-1.43 an hour) and a $20 cap, how many runs launch at once (reported).
Every launch ships s3f_gptq_start.py and uses jobW3g_ticker_s<seed>.sh; a low-memory host is never used.
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "tools"))
SCR = Path(sys.argv[1]).resolve()
shutil.rmtree(SCR, ignore_errors=True)
SCR.mkdir(parents=True)
os.environ.setdefault("VAST_AI_BIN", "/bin/false")
import vast_mcp as v  # noqa: E402
import w3g_fleet as f  # noqa: E402

REAL_CHECK, REAL_HASH = f.cpu_checks_ok, f.code_hash
time.sleep = lambda s: None
f.MIRROR_S = 0


def isolate(tag):
    d = SCR / tag
    f.REPO = d
    f.STATE_DIR = d / "w3gfleet"
    f.STATE, f.STOP, f.LOG = f.STATE_DIR / "state.json", f.STATE_DIR / "STOP", f.STATE_DIR / "fleet.log"
    f.LIVE = d / "W3g_live"
    f.SETTINGS = d / "w3_settings.sh"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / "runs/s3/jobs/w3/w3_settings.sh", f.SETTINGS)
    f.cpu_checks_ok = lambda: None
    JOBS.clear()
    return d


f.INTERRUPTIBLE = True
OFFERS = [dict(offer_id=1000 + i, host_id=500 + i, dph_total=0.6 + 0.05 * i, min_bid=0.5 + 0.05 * i, cpu_ram_gb=256,
               location=f"X{i}", reliability=0.99, driver="595", inet_down_usd_per_gb=0.003) for i in range(7)]
OFFERS.insert(0, dict(offer_id=999, host_id=499, dph_total=0.3, min_bid=0.2, cpu_ram_gb=64, location="LOWRAM",
                      reliability=0.99, driver="595", inet_down_usd_per_gb=0.003))
JOBS = {}
PLAN = {}      # run name -> list of plans for its attempts
HASHES = {}    # run name -> start hash its machine reports
SHIPPED = []


def fake_search(classes, **kw):
    live = {j["offer_id"] for j in JOBS.values() if j["status"] not in v._TERMINAL}
    return {"classes": {classes[0]: [o for o in OFFERS if o["offer_id"] not in live]}}


def fake_run_job(job_script, files, remote_outputs, offer_id, fallback_offer_ids, max_hours, max_usd, local_dir,
                 disk_gb, image=None, boot_max_s=None, relaunch_cmd=None):
    assert image and "devel" in image and boot_max_s, (image, boot_max_s)
    assert relaunch_cmd and remote_outputs[0] in relaunch_cmd, relaunch_cmd
    pf = v._preflight(job_script, list(files), v._RUNS_DIR / "s3/W3g_dl/__never_created__", "/content/ml")
    assert pf["ok"], pf["errors"]
    SHIPPED.append(dict(script=job_script, files=list(files), max_hours=max_hours, max_usd=max_usd, disk_gb=disk_gb,
                        remote=remote_outputs[0]))
    name = Path(job_script).stem.replace("jobW3g_", "")
    n_same = sum(1 for j in JOBS.values() if j["name"] == name)
    plans = PLAN.get(name, ["ok"])
    plan = plans[min(n_same, len(plans) - 1)]
    jid = f"{Path(job_script).stem}_{len(JOBS)}"
    o = next(x for x in OFFERS if x["offer_id"] == offer_id)
    JOBS[jid] = dict(job_id=jid, name=name, status="launching", phase="provision", offer_id=offer_id,
                     dph=o["dph_total"], plan=plan, t=0, local_dir=str(f.REPO / "runs" / local_dir),
                     max_usd=max_usd, remote_root="/content/ml")
    return {"status": "launched", "job_id": jid, "local_dir": JOBS[jid]["local_dir"]}


def fake_read_job(jid):
    j = JOBS.get(jid)
    if j is None:
        return None
    if j["status"] in v._TERMINAL:
        return dict(j)
    j["t"] += 1
    t, plan = j["t"], j["plan"]
    if t == 1:
        j.setdefault("created_ts", time.time() - 3600)
    if t >= 2 and j["status"] == "launching":
        j.update(status="running", phase="job", launched_ts=time.time(), ssh_host=j["name"], ssh_port=22,
                 attempts=[dict(offer_id=j["offer_id"], status="ready")], hard_deadline_ts=time.time() + 6 * 3600)
    if t >= 8:
        if plan == "ok":
            Path(j["local_dir"], j["name"]).mkdir(parents=True, exist_ok=True)
            j.update(status="succeeded", rc=0, finish_reason="exit_code", est_cost_usd=round(j["dph"] * 4, 2),
                     destroy_confirmed=True)
        elif plan == "lost":
            j.update(status="failed", rc=None, finish_reason="ssh unreachable", est_cost_usd=1.0, destroy_confirmed=True)
        elif plan == "step1":
            j.update(status="failed", rc=10, finish_reason="exit_code", est_cost_usd=0.4, destroy_confirmed=True)
    return dict(j)


def fake_pull(host, port, remote, local_dir, excludes, rename=None):
    name = remote.rstrip("/").split("/")[-1]
    (local_dir / name).mkdir(parents=True, exist_ok=True)
    (local_dir / name / "s3e_x.jsonl").write_text(json.dumps(dict(step=3, reward=0.6, step_s=60)) + "\n")
    (local_dir / name / "start_sha256.txt").write_text(HASHES.get(name, "h-same") + "\n")
    return {"status": "ok"}


def fake_stop(j, pull=True):
    JOBS[j].update(status="failed", rc=None, finish_reason="stopped", est_cost_usd=0.2)
    return {}


v.search_gpus = fake_search
v.run_job = fake_run_job
v._read_job = fake_read_job
v._pull_path = fake_pull
v.poll_job = lambda j, tail_lines=3: {"job_min": 1}
v.stop_job = fake_stop
v.account_balance = lambda: {"status": "ok", "credit": 200.0}
v.list_active_instances = lambda: {"count": 0, "instances": []}
v.teardown_gpu_instance = lambda c: {}
v._pid_alive = lambda p: False


class A:
    variant, fleet_usd, reruns, only, yes_owner_approved = "WS", 20.0, 2, "", True


checks = {}
# ---- part 1
isolate("p1")
PLAN.update(ticker_s1=["lost", "ok"], ticker_s2=["step1"], ticker_s3=["ok"])
HASHES.clear()
f.cmd_go(A, False)
st = f.load_state()
res = {r: R["result"] for r, R in st["runs"].items()}
n_att = {r: len(R["attempts"]) for r, R in st["runs"].items()}
checks.update(
    p1_three_runs=sorted(res) == ["ticker_s1", "ticker_s2", "ticker_s3"],
    p1_lost_relaunched=n_att["ticker_s1"] == 2 and res["ticker_s1"] == "done",
    p1_step1_not_relaunched=n_att["ticker_s2"] == 1 and res["ticker_s2"] == "failed_rc10",
    p1_s3_done=res["ticker_s3"] == "done",
    p1_hashes_seen=len(st.get("start_hashes", {})) >= 3 and set(st["start_hashes"].values()) == {"h-same"},
    p1_no_stop=not f.STOP.exists() and not st.get("hash_mismatch"),
    p1_scripts=all(Path(s["script"]).name.startswith("jobW3g_ticker_s") for s in SHIPPED),
    p1_ships_builder=all("s3f_gptq_start.py" in s["files"] for s in SHIPPED),
    p1_remote_out=all(s["remote"].startswith("runs/s3/W3g/") for s in SHIPPED),
    p1_hours=all(abs(s["max_hours"] - (float(f.read_settings()["RUN_HOURS"]) + 0.75)) < 1e-9 for s in SHIPPED),
    p1_disk=all(s["disk_gb"] >= 150 for s in SHIPPED),
    p1_low_ram_never=all(j["offer_id"] != 999 for j in JOBS.values()),
    p1_summary=(f.REPO / "runs/s3/W3g/fleet_summary.json").is_file(),
)
part1_max_usd = [s["max_usd"] for s in SHIPPED]
# ---- part 2: one start differs
isolate("p2")
PLAN.clear()
PLAN.update(ticker_s1=["ok"], ticker_s2=["ok"], ticker_s3=["ok"])
HASHES.update(ticker_s1="h-A", ticker_s2="h-B", ticker_s3="h-A")
f.cmd_go(A, False)
st2 = f.load_state()
checks.update(
    p2_stop_file=f.STOP.exists() and "start hashes differ" in f.STOP.read_text(),
    p2_mismatch_recorded=bool(st2.get("hash_mismatch")),
    p2_all_stopped=all(j["status"] in v._TERMINAL for j in JOBS.values())
    and any(j.get("finish_reason") == "stopped" for j in JOBS.values()),
    p2_no_relaunch_after_stop=all(len(R["attempts"]) == 1 for R in st2["runs"].values()),
)
# ---- part 3: code changed after the CPU check
d3 = isolate("p3")
f.cpu_checks_ok = REAL_CHECK
f.REPO = REPO  # code_hash() reads the real scripts; state and logs stay isolated
f.CHECK = d3 / "cpu_check.json"
f.CHECK.write_text(json.dumps(dict(all_pass=True, code_hash="not-this-code")))
checks["p3_changed_code_refused"] = f.runs(f.load_state(), "WS", 20.0, 2, None) is False
f.CHECK.write_text(json.dumps(dict(all_pass=False, code_hash=REAL_HASH())))
checks["p3_failed_check_refused"] = f.runs(f.load_state(), "WS", 20.0, 2, None) is False
# ---- part 4: on-demand prices, $20 cap: how many launch at once
isolate("p4")
f.INTERRUPTIBLE = False
OFFERS[:] = [dict(offer_id=2000 + i, host_id=600 + i, dph_total=1.36 + 0.01 * i, cpu_ram_gb=256, location=f"Y{i}",
                  reliability=0.99, driver="595", inet_down_usd_per_gb=0.003) for i in range(6)]
PLAN.clear()
HASHES.clear()
SHIPPED.clear()
st4 = f.load_state()
for r in f.RUNS:
    st4["runs"].setdefault(r, dict(attempts=[], result=None))
launched, reserved = 0, set()
for r in f.RUNS:
    att = f.launch(st4, r, f"runs/s3/jobs/w3/jobW3g_{r}.sh", f"runs/s3/W3g/{r}", f"s3/W3g_dl/{r}_a1",
                   float(f.read_settings()["RUN_HOURS"]) + 0.75, "WS", 20.0, reserved)
    if att is None:
        break
    st4["runs"][r]["attempts"].append(att)
    launched += 1
info4 = dict(on_demand_launched_at_once_under_20=launched, per_job_cap_usd=[s["max_usd"] for s in SHIPPED])
checks["all_pass"] = all(val is True for val in checks.values())
out = dict(checks=checks, part1=dict(results=res, attempts=n_att, max_usd=part1_max_usd), part4=info4)
(REPO / "runs/s3/W3g/check/fleet_dryrun_g.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
sys.exit(0 if checks["all_pass"] else 1)
