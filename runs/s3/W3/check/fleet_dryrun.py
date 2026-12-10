"""Dry run of tools/w3_fleet.py with a fake Vast (nothing is rented, no network).

    /home/ubuntu/base/bin/python3 runs/s3/W3/check/fleet_dryrun.py SCRATCH_DIR

Fake world: 7 Workstation offers on 7 hosts. The smoke test "runs" and leaves a synthetic W3s folder that
w3s_decide.py judges. Then the 9 runs, with: ticker_s1's first machine lost mid-run (ssh unreachable: relaunch on
another host), copy4_s1 out of memory (rc 3: no relaunch), float_s2's first machine never boots (relaunch, no rerun
used), the rest finish. Checks the fleet's state, summary and logs; writes SCRATCH_DIR/dryrun.json; exit 1 on failure.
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
import w3_fleet as f  # noqa: E402

# ---- isolate every path the fleet writes
f.REPO = SCR
f.STATE_DIR = SCR / "w3fleet"
f.STATE, f.STOP, f.LOG = f.STATE_DIR / "state.json", f.STATE_DIR / "STOP", f.STATE_DIR / "fleet.log"
f.LIVE = SCR / "W3_live"
f.SETTINGS = SCR / "w3_settings.sh"
shutil.copy(REPO / "runs/s3/jobs/w3/w3_settings.sh", f.SETTINGS)
time.sleep = lambda s: None
f.MIRROR_S = 0
f.cpu_checks_ok = lambda: None  # the real CPU check is separate (cpu_runs.sh)
f.code_hash = lambda: "code-A"

OFFERS = [dict(offer_id=1000 + i, host_id=500 + i, dph_total=1.5 + 0.05 * i, location=f"X{i}", reliability=0.99,
               driver="595", inet_down_usd_per_gb=0.003) for i in range(7)]
JOBS = {}
TICK = [0]
rented = set()


def fake_search(classes, **kw):
    live = {j["offer_id"] for j in JOBS.values() if j["status"] not in v._TERMINAL}
    return {"classes": {classes[0]: [o for o in OFFERS if o["offer_id"] not in live]}}


def smoke_fixture(d):
    o = d / "W3s"
    o.mkdir(parents=True)
    (o / "gpu.txt").write_text("NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 595.99, 97887 MiB, 600 W\n")
    (o / "parts.txt").write_text("env 0 600\nA 0 1100\nC_r0 17 400\nC_r0_resume 0 500\nF_r0 0 600\nR 0 1500\nB 0 900\n")
    for p in ("A", "C_r0_resume", "F_r0"):
        (o / f"gpu_{p}.csv").write_text("t, 90, 80000, 97887, 500, 60, 2000\n")
    row = lambda k: dict(step=k, loss=-0.01, prob_gap_mean=0.002, changed=0.0016, reward=0.6, step_s=80)  # noqa
    A = dict(steps_done=6, train=[row(k) for k in range(1, 7)], carry_violations=0, fused_g_equal=True, step_s=80.0,
             evals=[dict(acc=0.5, n=40, eval_s=12.0), dict(acc=0.52, n=40, eval_s=12.0)], nvfp4_write_s=41,
             vllm_load_s=171)
    B = dict(A, step_s=74.0, evals=[])
    C = dict(steps_done=3, train=[row(k) for k in (1, 2, 3)], resumes=[dict(step=1, load_s=30)], step_s=85.0)
    F = dict(steps_done=3, train=[row(k) for k in (1, 2, 3)], step_s=70.0)
    for name, s in (("A", A), ("B", B), ("C_r0", C), ("F_r0", F)):
        (o / name).mkdir()
        (o / name / "s3d_x_w3s.json").write_text(json.dumps(s))
    (o / "R").mkdir()
    (o / "R" / "round_W3s.json").write_text(json.dumps(dict(
        rtn_f8=dict(acc=0.4), gptq_f8=dict(acc=0.45), rtn_f8_check=dict(one_g_per_group=True),
        gptq_f8_check=dict(one_g_per_group=True), gptq_s=600)))


def fake_run_job(job_script, files, remote_outputs, offer_id, fallback_offer_ids, max_hours, max_usd, local_dir,
                 disk_gb, image=None, boot_max_s=None):
    assert image and "devel" in image and boot_max_s, (image, boot_max_s)
    pf = v._preflight(job_script, list(files), v._RUNS_DIR / "s3/W3_dl/__never_created__", "/content/ml")
    assert pf["ok"], pf["errors"]
    jid = f"{Path(job_script).stem}_{len(JOBS)}"
    name = Path(job_script).stem.replace("jobW3_", "")
    n_same = sum(1 for j in JOBS.values() if j["name"] == name)
    plan = "ok"
    if name == "ticker_s1" and n_same == 0:
        plan = "lost"
    if name == "copy4_s1":
        plan = "oom"
    if name == "float_s2" and n_same == 0:
        plan = "noboot"
    o = next(x for x in OFFERS if x["offer_id"] == offer_id)
    JOBS[jid] = dict(job_id=jid, name=name, status="launching", phase="provision", offer_id=offer_id, dph=o["dph_total"],
                     plan=plan, t=0, local_dir=str(SCR / "runs" / local_dir), max_usd=max_usd, max_hours=max_hours,
                     remote_root="/content/ml", files=pf["bundle_files"])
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
    if plan == "noboot" and t >= 2:
        j.update(status="failed", phase="provision_failed", attempts=[dict(offer_id=j["offer_id"], status="boot_failed")],
                 rc=None, est_cost_usd=0.0)
        return dict(j)
    if t >= 2 and j["status"] == "launching":
        j.update(status="running", phase="job", launched_ts=time.time(), ssh_host="h", ssh_port=22,
                 attempts=[dict(offer_id=j["offer_id"], status="ready")], hard_deadline_ts=time.time() + 7 * 3600)
    if t >= 6:
        d = Path(j["local_dir"])
        if plan == "ok":
            if j["name"].startswith("jobW3s") or j["name"] == "W3s":
                pass
            if "W3s" in jid:
                smoke_fixture(d)
            else:
                (d / j["name"]).mkdir(parents=True, exist_ok=True)
            j.update(status="succeeded", rc=0, finish_reason="exit_code", est_cost_usd=round(j["dph"] * 5, 2),
                     destroy_confirmed=True)
        elif plan == "lost":
            j.update(status="failed", rc=None, finish_reason="ssh unreachable", est_cost_usd=3.0, destroy_confirmed=True)
        elif plan == "oom":
            j.update(status="failed", rc=3, finish_reason="exit_code", est_cost_usd=0.5, destroy_confirmed=True)
    return dict(j)


def fake_pull(host, port, remote, local_dir, excludes, rename=None):
    name = remote.rstrip("/").split("/")[-1]
    (local_dir / name).mkdir(parents=True, exist_ok=True)
    (local_dir / name / "s3d_x.jsonl").write_text(json.dumps(dict(step=3, reward=0.6, step_s=80)) + "\n")
    return {"status": "ok"}


v.search_gpus = fake_search
v.run_job = fake_run_job
v._read_job = fake_read_job
v._pull_path = fake_pull
v.poll_job = lambda j, tail_lines=3: {"job_min": 1}
v.stop_job = lambda j, pull=True: JOBS[j].update(status="failed", rc=None, finish_reason="stopped") or {}
v.account_balance = lambda: {"status": "ok", "credit": 200.0}
v.list_active_instances = lambda: {"count": 0, "instances": []}
v.teardown_gpu_instance = lambda c: {}
v._pid_alive = lambda p: False


class A:
    variant, fleet_usd, reruns, only, yes_owner_approved = "WS", 140.0, 2, "", True


f.cmd_go(A, True)
st = f.load_state()
summ = json.loads((SCR / "runs/s3/W3/fleet_summary.json").read_text())
res = {r: R["result"] for r, R in st["runs"].items()}
n_att = {r: len(R["attempts"]) for r, R in st["runs"].items()}
checks = dict(
    smoke_go=st["smoke"]["result"] == "go",
    settings_written=f.read_settings().get("DECIDED_BY") == "W3s decision.json" and f.read_settings().get("BUCKET") == "256",
    run_hours=f.read_settings().get("RUN_HOURS"),
    ticker_s1_relaunched=n_att["ticker_s1"] == 2 and res["ticker_s1"] == "done",
    copy4_s1_oom_not_relaunched=n_att["copy4_s1"] == 1 and res["copy4_s1"] == "failed_rc3",
    float_s2_boot_relaunched=n_att["float_s2"] == 2 and res["float_s2"] == "done",
    reruns_used=st["reruns"] == 1,
    lost_host_marked_bad=501 in st["bad_hosts"] or 500 in st["bad_hosts"],
    others_done=all(res[r] == "done" for r in res if r not in ("copy4_s1",)),
    nine_runs=len(res) == 9,
    summary_written=summ["instances_after"]["count"] == 0,
    no_stop_file=not f.STOP.exists(),
)
# ---- part 2: the short GPU test (test mode) after the smoke test: 3 W3x jobs, own state and folders
main_state = f.STATE
f.set_test_mode()
f.cmd_go(A, False, "test")
tst = f.load_state()
checks["test_three_done"] = sorted(tst["runs"]) == ["copy4_s1", "float_s1", "ticker_s1"] and all(
    R["result"] == "done" for R in tst["runs"].values())
checks["test_scripts_used"] = all(j["name"].startswith("jobW3x_") for j in list(JOBS.values())[-3:])
checks["test_state_separate"] = f.STATE != main_state and "smoke" not in tst and \
    json.loads(main_state.read_text())["smoke"]["result"] == "go"
checks["test_summary"] = (SCR / "runs/s3/W3x/fleet_summary.json").is_file()
# ---- part 3: code changed after the smoke test: the real runs must refuse
f.code_hash = lambda: "code-B"
checks["changed_code_refused"] = f.runs(json.loads(main_state.read_text()), "WS", 140.0, 2, None) is False
checks["all_pass"] = all(v_ is True for k, v_ in checks.items() if k != "run_hours")
(SCR / "dryrun.json").write_text(json.dumps(dict(checks=checks, results=res, attempts=n_att, bad_hosts=st["bad_hosts"]),
                                            indent=1))
print(json.dumps(checks, indent=1))
sys.exit(0 if checks["all_pass"] else 1)
