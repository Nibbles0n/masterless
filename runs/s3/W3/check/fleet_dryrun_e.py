"""Dry run of tools/w3_fleet.py after W3s2's changes (a copy of fleet_dryrun.py): the smoke test is W3s2 (s3e
outputs, rungs.txt, w3s2_decide.py), and machines are rented interruptible at a bid. Extra checks: a host with too
little main memory is never used, every launch has a bid registered (min bid x BID_OVER_MIN, 1.1 since 2026-12-09), the bid sets the price.

    /home/ubuntu/base/bin/python3 runs/s3/W3/check/fleet_dryrun_e.py SCRATCH_DIR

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

f.INTERRUPTIBLE = True
OFFERS = [dict(offer_id=1000 + i, host_id=500 + i, dph_total=0.6 + 0.05 * i, min_bid=0.5 + 0.05 * i, cpu_ram_gb=256,
               location=f"X{i}", reliability=0.99, driver="595", inet_down_usd_per_gb=0.003) for i in range(7)]
OFFERS.insert(0, dict(offer_id=999, host_id=499, dph_total=0.3, min_bid=0.2, cpu_ram_gb=64, location="LOWRAM",
                      reliability=0.99, driver="595", inet_down_usd_per_gb=0.003))
SEARCH_KW = []
JOBS = {}
TICK = [0]
rented = set()


def fake_search(classes, **kw):
    SEARCH_KW.append(kw)
    live = {j["offer_id"] for j in JOBS.values() if j["status"] not in v._TERMINAL}
    return {"classes": {classes[0]: [o for o in OFFERS if o["offer_id"] not in live]}}


def smoke_fixture(d):
    o = d / "W3s2"
    o.mkdir(parents=True)
    (o / "gpu.txt").write_text("NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 595.99, 97887 MiB, 600 W\n")
    (o / "parts.txt").write_text("env 0 600\nA_r1 17 600\nA_r1_resume 0 500\nC_r1 17 400\nC_r1_resume 0 500\n"
                                 "F_r2 17 600\nF_r2_resume 0 500\n")
    (o / "rungs.txt").write_text("A 1\nC 1\nF 2\n")
    (o / "state_ls.txt").write_text("-rw 1 r r 8 Dec 9 /content/ml/runs/s3/W3s2/F_r2/s3e_float_x_w3s2.pt\n")
    for p in ("A_r1", "A_r1_resume", "C_r1", "C_r1_resume", "F_r2", "F_r2_resume"):
        (o / f"gpu_{p}.csv").write_text("t, 90, 80000, 97887, 500, 60, 2000\n")
    row = lambda k: dict(step=k, loss=-0.01, prob_gap_mean=0.002, changed=0.0016, reward=0.6, step_s=80)  # noqa
    res = [dict(step=2, order_same=True, load_s=30)]
    (o / "offload_unit_gpu.json").write_text(json.dumps(dict(device="cuda", all_pass=True, codes_equal=True)))
    (o / "ram_C_r1.csv").write_text("60000\n71000\n")
    A = dict(steps_done=3, train=[row(k) for k in (1, 2, 3)], carry_violations=0, fused_g_equal=True, step_s=80.0,
             evals=[dict(acc=0.5, n=40, eval_s=12.0), dict(acc=0.52, n=40, eval_s=12.0)], nvfp4_write_s=41,
             vllm_load_s=171, resumes=res)
    C = dict(steps_done=3, train=[row(k) for k in (1, 2, 3)], resumes=res, step_s=85.0, offload=True,
             fused_g_equal=True, state_bytes_on_gpu=0.56)
    F = dict(steps_done=3, train=[row(k) for k in (1, 2, 3)], resumes=res, step_s=70.0)
    for name, s in (("A_r1", A), ("C_r1", C), ("F_r2", F)):
        (o / name).mkdir()
        (o / name / "s3e_x_w3s2.json").write_text(json.dumps(s))


RELAUNCH_CMDS = []


def fake_run_job(job_script, files, remote_outputs, offer_id, fallback_offer_ids, max_hours, max_usd, local_dir,
                 disk_gb, image=None, boot_max_s=None, relaunch_cmd=None):
    assert image and "devel" in image and boot_max_s, (image, boot_max_s)
    assert relaunch_cmd and remote_outputs[0] in relaunch_cmd and "train_a" in relaunch_cmd, relaunch_cmd  # 2026-12-09
    RELAUNCH_CMDS.append(relaunch_cmd)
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
            if "W3s2" in jid:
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
    (local_dir / name / "s3e_x.jsonl").write_text(json.dumps(dict(step=3, reward=0.6, step_s=80)) + "\n")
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
    settings_written=f.read_settings().get("DECIDED_BY") == "W3s2 decision.json" and
    "--offload" in f.read_settings().get("COPY4_OPTS", "") and f.read_settings().get("BUCKET") == "256",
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
    low_ram_host_never_used=all(j["offer_id"] != 999 for j in JOBS.values()),
    every_launch_has_bid=all(j["offer_id"] in v.BID_PRICES for j in JOBS.values()),
    bid_is_min_x_bid_over_min=all(abs(v.BID_PRICES[o["offer_id"]] - round(o["min_bid"] * f.BID_OVER_MIN + 0.005, 3)) < 1e-9
                         for o in OFFERS if o["offer_id"] in v.BID_PRICES),
    searched_interruptible=bool(SEARCH_KW) and all(k.get("interruptible") is True for k in SEARCH_KW),
    smoke_job_is_w3s2=any(j["name"] == "jobW3s2" for j in JOBS.values()),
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
