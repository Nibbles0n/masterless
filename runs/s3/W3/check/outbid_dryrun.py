# Wave 3 (STAGE2_PLAN.md, interruptible machines, 2026-12-09): the finisher of tools/vast_mcp.py against a fake Vast
# and a fake clock. Each case runs the real _finisher_main loop (and its _relaunch, _begin_pause, _paused_step, _finish)
# on one job; only Vast's listing, ssh and the clock are fakes. The fake machine runs the job for JOB_S seconds of
# its own running time; a pause stops the container (the runner dies with it; the disk stays).
#   python runs/s3/W3/check/outbid_dryrun.py [OUT_JSON]
import json, os, sys, tempfile, time as _time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))
import vast_mcp as v  # noqa: E402

H = 3600
JOB_S = 3 * H  # running time the fake job needs


class Clock:
    t = 1.8e9

    def time(self):
        return self.t

    def sleep(self, s):
        W.advance(s)


CLK = Clock()


class World:
    def __init__(self, pauses=(), gone_at=None, vanish_at=None, hiccup=None, alive_when_paused=False):
        self.t0 = CLK.t
        self.pauses = [(self.t0 + a, self.t0 + b) for a, b in pauses]
        self.gone_at = None if gone_at is None else self.t0 + gone_at
        self.vanish_at = None if vanish_at is None else self.t0 + vanish_at
        self.hiccup = None if hiccup is None else (self.t0 + hiccup[0], self.t0 + hiccup[1])
        self.runner, self.done, self.exit_code = True, 0.0, None
        self.launches, self.starts, self.destroys, self.hooks, self.runners = 1, 0, 0, 0, []
        self.alive_when_paused = alive_when_paused

    def state(self):
        if self.gone_at is not None and CLK.t >= self.gone_at:
            return "gone"
        if self.hiccup and self.hiccup[0] <= CLK.t < self.hiccup[1]:
            return "paused"  # Vast lists it stopped, but the container never stopped
        return "paused" if any(a <= CLK.t < b for a, b in self.pauses) else "running"

    def advance(self, s):
        step = 10.0
        while s > 0:
            d = min(step, s)
            st = self.state()
            if st == "paused" and not (self.hiccup and self.hiccup[0] <= CLK.t < self.hiccup[1]):
                self.runner = False  # the container stopped: the runner is gone
            if self.vanish_at is not None and CLK.t >= self.vanish_at:
                self.runner, self.vanish_at = False, None
            if st == "running" and self.runner and self.exit_code is None:
                self.done += d
                if self.done >= JOB_S:
                    self.exit_code = 0
            CLK.t += d
            s -= d


W = World()


def fake_state(cid):
    st = W.state()
    return st, ({} if st == "gone" else dict(id=cid, actual_status="running" if st == "running" else "exited",
                                             cur_state="running" if st == "running" else "stopped",
                                             ssh_host="ssh9.vast.ai", ssh_port=40001))


def fake_alive(cid):
    return W.state() == "running"


def fake_probe(rec):
    if W.state() != "running":
        return None, False, None
    if W.exit_code is not None:
        return W.exit_code, True, None
    return None, True, W.runner


class P:
    def __init__(self, out):
        self.stdout, self.stderr, self.returncode = out, "", 0


def fake_run(cmd, input=None, **kw):  # only _relaunch's runner write goes through subprocess.run here
    W.runners.append(input)
    return P("WROTE")


def fake_ssh_exec(host, port, command, timeout, label, **kw):
    if "LAUNCHED" in command or "setsid nohup" in command:
        if W.state() != "running":
            return dict(exit_code=255, stdout="", stderr="down")
        if "keep-hook" in command:
            W.hooks += 1
        W.runner, W.launches = True, W.launches + 1
        return dict(exit_code=0, stdout="LAUNCHED", stderr="")
    return dict(exit_code=0, stdout="", stderr="")


def fake_ssh_quick(host, port, command, timeout=60, full_output=False, check_fatal=True):
    return 0, ("RUNNER_OK" if W.runner else "")


def fake_vast(*args, **kw):
    if args[:2] == ("start", "instance"):
        W.starts += 1
    return 0, "", ""


def fake_destroy(cid, attempts=4):
    W.destroys += 1
    W.gone_at = CLK.t
    return True


tmp = Path(tempfile.mkdtemp(prefix="outbid_"))
v._JOBS_DIR, v._STATE_DIR, v.LOG_DIR = tmp / "jobs", tmp / "state", tmp / "logs"
v._ACTIVE_INSTANCE_PATH = tmp / "active.json"
v.time.time, v.time.sleep = CLK.time, CLK.sleep
v._instance_state, v._instance_alive, v._probe_job = fake_state, fake_alive, fake_probe
v._ssh_auth_ready = lambda h, p: True
v._ssh_exec, v._ssh_quick, v._run_vast, v._destroy_confirmed = fake_ssh_exec, fake_ssh_quick, fake_vast, fake_destroy
v._pull_outputs = lambda rec: [dict(status="ok")]
v._spawn_ttl_watchdog = lambda cid, ttl: 4242
v._kill_watchdog_pid = lambda pid, cid: True
v._cancel_ttl_watchdog = lambda cid: False
v.subprocess.run = fake_run


def case(name, interruptible=True, **world):
    global W
    W = World(**world)
    jid = f"job_{name}"
    now = CLK.t
    hard = now + 5.25 * H + 1200 + 600
    v._write_job(dict(job_id=jid, job_script="runs/s3/jobs/w3/jobW3_ticker_s1.sh", remote_root="/content/ml",
                      remote_outputs=["runs/s3/W3/ticker_s1"], local_dir=str(tmp / "dl" / name), max_hours=5.25,
                      max_usd=4.0, status="running", phase="job", contract_id=777, ssh_host="ssh8.vast.ai",
                      ssh_port=39922, dph=0.5, created_ts=now - 600, ready_ts=now - 300, launched_ts=now,
                      run_start_ts=now, job_timeout_s=int(5.25 * H), hard_deadline_ts=hard,
                      finisher_deadline_ts=hard - 600, watchdog_pid=1, interruptible=interruptible,
                      relaunch_cmd="echo keep-hook"))
    v._finisher_main(jid)
    rec = v._read_job(jid)
    return dict(status=rec.get("status"), rc=rec.get("rc"), reason=rec.get("finish_reason"),
                relaunches=rec.get("relaunches", 0), paused_h=round(float(rec.get("paused_total_s") or 0) / H, 2),
                cost=rec.get("est_cost_usd"), deadline_moved_h=round((rec["hard_deadline_ts"] - hard) / H, 2),
                hooks=W.hooks, starts=W.starts, destroys=W.destroys, job_done_h=round(W.done / H, 2),
                wall_h=round((CLK.t - now) / H, 2),
                runner_job_s=[int(r.split("timeout --kill-after=60 ")[1].split()[0]) for r in W.runners])


R = {}
R["A_pause_20min_resumes"] = a = case("A", pauses=[(1 * H, 1 * H + 1200)])
R["B_never_back"] = b = case("B", pauses=[(1 * H, 50 * H)])
R["C_runner_vanished"] = c = case("C", vanish_at=1.5 * H)
R["D_ondemand_stopped"] = d = case("D", interruptible=False, pauses=[(1 * H, 50 * H)])
R["D2_ondemand_runner_vanished"] = d2 = case("D2", interruptible=False, vanish_at=1.5 * H)
R["E_destroyed_while_paused"] = e = case("E", pauses=[(1 * H, 50 * H)], gone_at=1.3 * H)
R["F_five_pauses"] = f = case("F", pauses=[(k * 0.5 * H, k * 0.5 * H + 600) for k in range(1, 6)])
R["G_listing_hiccup"] = g = case("G", hiccup=(1 * H, 1 * H + 130))
R["H_two_pauses"] = h = case("H", pauses=[(0.5 * H, 0.5 * H + 900), (2 * H, 2 * H + 1800)])

checks = dict(
    A_succeeds=a["status"] == "succeeded" and a["rc"] == 0 and a["relaunches"] == 1 and a["destroys"] == 1,
    A_job_finished_its_hours=a["job_done_h"] >= 3.0,
    A_deadline_moved_by_pause=abs(a["deadline_moved_h"] - a["paused_h"]) < 0.02 and 0.3 <= a["paused_h"] <= 0.4,
    A_time_left_is_limit_minus_used=len(a["runner_job_s"]) == 1 and abs(a["runner_job_s"][0] - (5.25 * H - 1 * H)) < 300,
    A_hook_ran_and_start_asked=a["hooks"] == 1 and a["starts"] >= 1,
    A_paused_time_not_billed_as_gpu=a["cost"] is not None and a["cost"] < 0.5 * (a["wall_h"] + 600 / H) - 0.1,
    B_destroyed_after_an_hour=b["status"] == "failed" and "instance gone" in (b["reason"] or "") and b["destroys"] == 1
    and 1.95 <= b["wall_h"] <= 2.1,
    C_relaunched_and_succeeds=c["status"] == "succeeded" and c["relaunches"] == 1 and c["hooks"] == 1,
    D_ondemand_unchanged=d["status"] == "failed" and "instance gone" in (d["reason"] or "") and d["relaunches"] == 0,
    D2_ondemand_vanished_ends=d2["status"] == "failed" and "runner vanished" in (d2["reason"] or ""),
    E_gone_while_paused=e["status"] == "failed" and "instance gone" in (e["reason"] or ""),
    F_gives_up_after_4_restarts=f["status"] == "failed" and f["relaunches"] == 4 and "4 times" in (f["reason"] or ""),
    G_no_restart_on_hiccup=g["status"] == "succeeded" and g["relaunches"] == 0,
    H_two_pauses=h["status"] == "succeeded" and h["relaunches"] == 2 and abs(h["paused_h"] - 0.75) < 0.05
    and abs(h["deadline_moved_h"] - h["paused_h"]) < 0.02,
)
out = dict(cases=R, checks=checks, all_pass=all(checks.values()))
print(json.dumps(out, indent=1))
if len(sys.argv) > 1:
    json.dump(out, open(sys.argv[1], "w"), indent=1)
sys.exit(0 if out["all_pass"] else 1)
