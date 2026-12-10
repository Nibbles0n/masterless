#!/usr/bin/env python3
"""Wave 3g on Vast.ai (STAGE2_PLAN.md, Wave 3g): the ticker from a GPTQ start, seeds 1-3, under one dollar cap.
A copy of tools/w3_fleet.py; the changes are:
  - 3 runs (ticker_s1..3), job scripts runs/s3/jobs/w3/jobW3g_ticker_s<seed>.sh (w3g_run.sh), outputs runs/s3/W3g/,
    mirror runs/s3/W3g_live/, downloads runs/s3/W3g_dl/, state logs/w3gfleet/.
  - No smoke test (owner, 2026-12-10). Instead the fleet refuses unless runs/s3/W3g/check/cpu_check.json passed on
    exactly the code it would ship (its code_hash equals this file's code_hash()), and the settings file is Wave 3's
    final one (DECIDED_BY "W3s2 decision.json").
  - The start hash check: each run writes start_sha256.txt (the GPTQ start built on its machine); the fleet mirrors
    every run every 10 minutes and, once two or more hashes are in, compares them. Any difference: the STOP file and
    every live job stopped (outputs downloaded first); the owner decides.
  - w3g_run.sh's new exit codes 9 (start check), 10 (step-1 check), 11 (start build failed) are results: no relaunch.
  - Time per job: RUN_HOURS + 0.5 h (the build) + 0.25 h.
Usage as w3_fleet.py, with `tools/w3g_fleet.py`; `go` and `runs` both mean the 3 runs (there is no smoke test).
The rest of this docstring is w3_fleet.py's.

Wave 3 on Vast.ai: the smoke test (W3s), then the 9 runs, on one GPU variant, under one dollar cap.

Run with the Vast tool's Python:
    export VAST_AI_BIN=/home/ubuntu/base/bin/vastai; PY=/home/ubuntu/base/bin/python3
    $PY tools/w3_fleet.py plan [--variant WS]          read-only: offers now, cost table, balance. Rents nothing.
    $PY tools/w3_fleet.py go --variant WS --fleet-usd 100 --yes-owner-approved
                                                      smoke test, then (only if every W3s line passes) the 9 runs.
                                                      Blocks for hours: start it with setsid nohup (see VAST_README).
    $PY tools/w3_fleet.py runs ...same flags...        the 9 runs only (W3s already passed; adopts live jobs).
    $PY tools/w3_fleet.py status                       no ssh: each run's phase, cost so far, last step mirrored.
    $PY tools/w3_fleet.py stop-all                     stop launching, end every live job (download first), confirm.

Everything that rents goes through tools/vast_mcp.py's run_job (preflight, fallback offers, the finisher that
downloads and destroys, the machine's own self-destroy at its deadline, the two-failure rules). This file adds:
  - one GPU variant for every machine (--variant, the smoke test's own GPU for the 9 runs);
  - launches 3 at a time, seed by seed (s1's three arms first), so a shortage leaves whole seeds together;
  - a fleet dollar cap: no launch whose worst case would cross it; every job stopped if the spend reaches it;
  - a mirror of each run's output folder every 10 minutes into runs/s3/W3_live/<run> (no *.pt);
  - relaunch on a fresh host (at most --reruns in all) after a host or environment failure, never after out of
    memory, a generator gap, repeated crashes or the time limit (those would happen again: they go to the owner);
  - two environment failures on two hosts stop all launching (it is our bug, not the hosts');
  - a STOP file (logs/w3fleet/STOP, written by stop-all) ends launching at once;
  - at the end: runs/s3/W3/fleet_summary.json and Vast's instance list, which must be empty.
"""
import argparse
import json
import shlex
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The vastai program lives in /home/ubuntu/base/bin, which is not on a shell's PATH; .mcp.json sets this for the
# MCP server only. Without it every Vast call from the fleet fails (found by `plan` on 2026-12-08). The finisher
# processes run_job starts inherit this environment.
if not os.environ.get("VAST_AI_BIN") and not shutil.which("vastai"):
    os.environ["VAST_AI_BIN"] = "/home/ubuntu/base/bin/vastai"
import vast_mcp as v  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
STATE_DIR = REPO / "logs" / "w3gfleet"
STATE = STATE_DIR / "state.json"
STOP = STATE_DIR / "STOP"
LOG = STATE_DIR / "fleet.log"
JOBS = REPO / "runs" / "s3" / "jobs" / "w3"
LIVE = REPO / "runs" / "s3" / "W3g_live"
SETTINGS = JOBS / "w3_settings.sh"
FILES = ["s3e_rl.py", "s3d_rl.py", "s3_gptq_math.py", "s3f_gptq_start.py", "runs/s3/jobs/w3", "data/math_train.parquet",
         "data/math500_test.jsonl", "runs/s3/W3/check/offload_unit.py"]  # the last: named by jobW3s2.sh (preflight)
VARIANTS = {"S": "RTX_PRO_6000_S", "WS": "RTX_PRO_6000_WS"}
GPU_WORDS = {"S": "Server Edition", "WS": "Workstation Edition"}   # nvidia-smi's name must contain this, and no
                                                                    # "Max-Q" (the 300 W card Vast may list as WS)


def variant_ok(name, variant):
    return bool(name) and "RTX PRO 6000" in name and GPU_WORDS[variant] in name and "Max-Q" not in name
RUNS = [f"ticker_s{s}" for s in (1, 2, 3)]
DISK_GB = 150             # 2026-12-09: copy4 and float need about 110-120 GB at worst (image, packages, model, state x2)
MAX_DPH = 2.10            # no machine above this price ($/h, disk included)
MAX_INET_USD_GB = 0.01    # (2026-12-09, owner: watch download costs) no host whose downloads cost more than this per GB (pip and model: about 25 GB)
MARGIN_H = (v._SETUP_MARGIN_S + v._PULL_MARGIN_S) / 3600   # run_job's lifetime adds this to max_hours
SMOKE_HOURS, SMOKE_USD = 1.25, 6.0
# The smoke test since 9 Dec 2026: W3s2 (STAGE2_PLAN.md), the shorter re-test after W3s failed W3s-C and W3s-M.
SMOKE = dict(name="W3s2", job="runs/s3/jobs/w3/jobW3s2.sh", remote="runs/s3/W3s2", dl="s3/W3s2_dl",
             decide="w3s2_decide.py")
# Interruptible (bid) rentals, owner's question of 9 Dec 2026: bid this much above the current minimum bid. An outbid
# machine is stopped by Vast and keeps its disk; the finisher (tools/vast_mcp.py) waits up to an hour for it to run
# again, then starts the job again there, and the run resumes from its saved state (every 25 steps). Not back within
# the hour: destroyed, and the run starts from scratch on another host (one of --reruns). Hosts with less main memory than MIN_RAM_GB
# are skipped (copy4 --offload keeps about 29 GB of master copy and momentum there).
MIN_DOWN_MBPS = 300       # 2026-12-09: ~14-27 GB per machine; 300 Mbit/s is about 10 minutes at worst
INTERRUPTIBLE, BID_OVER_MIN, MIN_RAM_GB = False, 1.1, 90  # 2026-12-09: 1.1 x min bid; 90 GB main memory (copy4 offload)
# The devel image has the CUDA compiler that FlashInfer needs to build vLLM's sampler (the runtime image has none:
# W3s's first try failed there). 12.2 GB against 3.0 GB. Boot (image pull) limit: 25 minutes until 9 Dec 2026, when a
# machine that never started cost W3s2 25 minutes while the one that worked started in 6: now 12 minutes per offer.
IMAGE, BOOT_MAX_S = "pytorch/pytorch:2.13.0-cuda13.0-cudnn9-devel", 720
# Before the runner starts again on a machine that ran again after a pause: keep the first try's training logs and GPU
# samples under new names (w3_run.sh numbers its tries from 1 again and would write over them).
RELAUNCH_KEEP = ('cd {out} 2>/dev/null && s=$(date +%s) && for f in train_a*.log gpu_samples.csv; do '
                 '[ -e "$f" ] && mv "$f" "pre${{s}}_$f"; done; true')
MIRROR_S, LOOP_S, BATCH = 600, 60, 3
PREFIX, JOB_PREFIX = "W3g", "jobW3g_"
TEST_RUNS, TEST_HOURS = ["ticker_s1", "copy4_s1", "float_s1"], 1.25
# The code the CPU check must have passed on (pinned by its hash in runs/s3/W3g/check/cpu_check.json).
CODE = ["s3e_rl.py", "s3d_rl.py", "s3f_gptq_start.py", "runs/s3/jobs/w3/w3g_run.sh", "runs/s3/jobs/w3/w3g_check.py",
        "runs/s3/jobs/w3/w3_env.sh", "runs/s3/jobs/w3/w3_lock.txt", "runs/s3/jobs/w3/w3_settings.sh",
        "runs/s3/jobs/w3/jobW3g_ticker_s1.sh", "runs/s3/jobs/w3/jobW3g_ticker_s2.sh", "runs/s3/jobs/w3/jobW3g_ticker_s3.sh"]
CHECK = REPO / "runs" / "s3" / "W3g" / "check" / "cpu_check.json"


def code_hash():
    import hashlib
    h = hashlib.sha256()
    for f in CODE:
        h.update(f.encode() + b"\0" + (REPO / f).read_bytes())
    return h.hexdigest()[:16]


def set_test_mode():
    global STATE, LIVE, PREFIX, JOB_PREFIX, RUNS
    STATE = STATE_DIR / "test_state.json"
    LIVE = REPO / "runs" / "s3" / "W3x_live"
    PREFIX, JOB_PREFIX, RUNS = "W3x", "jobW3x_", list(TEST_RUNS)
NO_RELAUNCH_RC = {0, 3, 4, 5, 7, 8, 9, 10, 11, 124, 137}   # w3g_run.sh's codes that are results or would recur
HOST_RC = {2, 6}          # environment or wrong GPU / driver: try another host


def now():
    return time.time()


def log(msg):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def load_state():
    if STATE.is_file():
        return json.loads(STATE.read_text())
    return dict(runs={}, bad_hosts=[], env_failures=0, reruns=0, boot_fails=0, events=[])


def save_state(st):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    os.replace(tmp, STATE)


def read_settings():
    vals = {}
    for line in SETTINGS.read_text().splitlines():
        line = line.split("#")[0].strip()
        if "=" in line:
            k, val = line.split("=", 1)
            vals[k.strip()] = val.strip().strip('"')
    return vals


# ---------------------------------------------------------------- offers and money

def offers(variant, exclude_hosts=(), exclude_offers=()):
    """Fresh offers of one variant, cheapest first, usable hosts only."""
    r = v.search_gpus([VARIANTS[variant]], max_dph=MAX_DPH, min_disk_gb=DISK_GB, per_class=60,
                      interruptible=INTERRUPTIBLE, min_inet_down_mbps=MIN_DOWN_MBPS)
    rows = r.get("classes", {}).get(VARIANTS[variant], [])
    out = []
    for o in rows:
        if o["host_id"] in exclude_hosts or o["offer_id"] in exclude_offers or o["dph_total"] > MAX_DPH:
            continue
        if (o.get("cpu_ram_gb") or 0) < MIN_RAM_GB:
            continue
        if INTERRUPTIBLE:  # price it at our bid (bid + storage), cheapest first
            bid = round(float(o.get("min_bid") or 0) * BID_OVER_MIN + 0.005, 3)
            if bid <= 0:
                continue
            o = dict(o, bid=bid, dph_total=round(o["dph_total"] - float(o["min_bid"]) + bid, 4))
        if o.get("inet_down_usd_per_gb") is not None and float(o["inet_down_usd_per_gb"]) > MAX_INET_USD_GB:
            continue
        out.append(o)
    return sorted(out, key=lambda o: o["dph_total"])


def job_cost(rec):
    """Dollars spent by one job so far (or in all, when it has ended)."""
    if not rec or not rec.get("created_ts"):
        return 0.0
    if rec.get("est_cost_usd") is not None and rec.get("status") in v._TERMINAL:
        return float(rec["est_cost_usd"])
    return (rec.get("dph") or 0) * (now() - rec["created_ts"]) / 3600


def job_worst_left(rec):
    """Most dollars one live job can still cost: its price until its hard deadline."""
    if not rec or rec.get("status") in v._TERMINAL:
        return 0.0
    if not rec.get("hard_deadline_ts"):  # still provisioning: its whole cap
        return float(rec.get("max_usd") or 0)
    return (rec.get("dph") or 0) * max(0.0, rec["hard_deadline_ts"] - now()) / 3600 + 0.05


def all_job_ids(st):
    ids = [a["job_id"] for r in st["runs"].values() for a in r["attempts"]]
    if st.get("smoke"):
        ids += [a["job_id"] for a in st["smoke"]["attempts"]]
    return ids


def spend(st):
    return sum(job_cost(v._read_job(j)) for j in all_job_ids(st))


def committed(st):
    """Spent so far plus the worst case of every live job."""
    return spend(st) + sum(job_worst_left(v._read_job(j)) for j in all_job_ids(st))


# ---------------------------------------------------------------- launching

def launch(st, name, script, remote_out, local_dir, max_hours, variant, fleet_usd, reserved=None):
    """One run_job on the cheapest usable offer (+2 fallbacks). Returns the attempt dict or None.
    reserved: offers already handed to other jobs of this batch (they may still be listed while those boot)."""
    if STOP.exists():
        log(f"{name}: STOP file present, not launching")
        return None
    reserved = set() if reserved is None else reserved
    cand = offers(variant, set(st["bad_hosts"]), reserved)
    if not cand:
        log(f"{name}: no {variant} offer under ${MAX_DPH}/h on a usable host right now")
        return None
    pick = cand[:3]
    max_usd = round(max(o["dph_total"] for o in pick) * (max_hours + MARGIN_H) + 0.5, 2)
    worst = committed(st) + max_usd
    if worst > fleet_usd:
        log(f"{name}: not launched: worst case ${worst:.2f} would pass the fleet cap ${fleet_usd:.2f}")
        st["events"].append(dict(t=now(), run=name, event="skipped_budget", worst=round(worst, 2)))
        return None
    for o in pick:
        if o.get("bid"):
            v.BID_PRICES[int(o["offer_id"])] = o["bid"]
    res = v.run_job(job_script=script, files=FILES, remote_outputs=[remote_out],
                    offer_id=pick[0]["offer_id"], fallback_offer_ids=[o["offer_id"] for o in pick[1:]],
                    max_hours=max_hours, max_usd=max_usd, local_dir=local_dir, disk_gb=DISK_GB, image=IMAGE,
                    boot_max_s=BOOT_MAX_S, relaunch_cmd=RELAUNCH_KEEP.format(out=shlex.quote(remote_out)))
    reserved.update(o["offer_id"] for o in pick)
    if res.get("status") != "launched":
        log(f"{name}: run_job refused: {json.dumps(res)[:400]}")
        st["events"].append(dict(t=now(), run=name, event="refused", res=res))
        if res.get("status") in ("refused_two_failures", "preflight_failed"):
            STOP.write_text(f"run_job refused {name}: {res.get('status')}\n")
            log(f"STOP: {res.get('status')} needs the owner (or a code fix)")
        return None
    log(f"{name}: launched {res['job_id']} on offer {pick[0]['offer_id']} (${pick[0]['dph_total']}/h, "
        f"{pick[0]['location']}{', interruptible, bid $' + str(pick[0]['bid']) if pick[0].get('bid') else ''}), "
        f"cap ${max_usd}, {max_hours} h")
    return dict(job_id=res["job_id"], local_dir=res["local_dir"], max_usd=max_usd, max_hours=max_hours,
                offers=[o["offer_id"] for o in pick], hosts={o["offer_id"]: o["host_id"] for o in pick},
                launched=now())


def wait_provisioned(job_ids, timeout_s=2700):
    """Block until each job is running or terminal (so the provisioning two-failure rule sees each batch)."""
    t = now()
    while now() - t < timeout_s:
        recs = [v._read_job(j) or {} for j in job_ids]
        if all(r.get("status") in ("running", *v._TERMINAL) for r in recs):
            return
        if STOP.exists():
            return
        time.sleep(20)


def hosts_of(att, failed_only=False):
    """Hosts this attempt ran on (the offer provisioning reported ready) or, failed_only, every host it tried and
    could not boot. run_job keeps the first offer as offer_id; the attempts list says which one came up."""
    rec = v._read_job(att["job_id"]) or {}
    tried = rec.get("attempts") or (rec.get("provision") or {}).get("attempts") or []
    hosts = att["hosts"]
    pick = [a.get("offer_id") for a in tried if (a.get("status") != "ready") == failed_only]
    return [hosts.get(str(o), hosts.get(o)) for o in pick if hosts.get(str(o), hosts.get(o)) is not None]


# ---------------------------------------------------------------- mirroring

def mirror(name, rec):
    """Copy the run's output folder (no *.pt) into runs/s3/W3_live/<name> (replace atomically)."""
    host, port = rec.get("ssh_host"), rec.get("ssh_port")
    if not host or not rec.get("launched_ts"):
        return None
    tmp = LIVE / f".tmp_{name}"
    shutil.rmtree(tmp, ignore_errors=True)
    r = v._pull_path(host, int(port), f"{rec['remote_root'].rstrip('/')}/runs/s3/{PREFIX}/{name}", tmp, ["*.pt"])
    if r.get("status") == "ok" and (tmp / name).is_dir():
        dst = LIVE / name
        old = LIVE / f".old_{name}"
        shutil.rmtree(old, ignore_errors=True)
        if dst.exists():
            dst.rename(old)
        (tmp / name).rename(dst)
        shutil.rmtree(old, ignore_errors=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return r.get("status")


def last_step(name):
    d = LIVE / name
    best = None
    for f in d.glob("s3e_*.jsonl"):
        for line in f.read_text(errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("step") is not None and row.get("reward") is not None:
                best = dict(step=row["step"], reward=row["reward"], step_s=row.get("step_s"))
    return best


# ---------------------------------------------------------------- the smoke test

def smoke(st, variant, fleet_usd):
    if st.get("smoke", {}).get("result") == "go" and st["smoke"].get("code") == code_hash():
        log("smoke: already passed on this code")
        return True
    if st.get("smoke", {}).get("result"):
        log(f"smoke: earlier result {st['smoke']['result']!r} was on other code or did not pass: running it again")
        st.setdefault("smoke_history", []).append(st.pop("smoke"))
    sm = st.setdefault("smoke", dict(attempts=[], code=code_hash()))
    for k in range(2):  # a second machine only if the first never ran the job (host or boot failure)
        n_before = sum(len(h.get("attempts", [])) for h in st.get("smoke_history", []))  # never reuse a folder
        ld = f"{SMOKE['dl']}/a{n_before + len(sm['attempts']) + 1}"
        att = launch(st, SMOKE["name"], SMOKE["job"], SMOKE["remote"], ld, SMOKE_HOURS, variant, fleet_usd)
        save_state(st)
        if att is None:
            return False
        sm["attempts"].append(att)
        save_state(st)
        while True:
            rec = v._read_job(att["job_id"]) or {}
            if rec.get("status") in v._TERMINAL:
                break
            if STOP.exists():
                v.stop_job(att["job_id"])
            time.sleep(LOOP_S)
        rc = rec.get("rc")
        log(f"smoke: {att['job_id']} ended status={rec.get('status')} rc={rc} reason={rec.get('finish_reason')} "
            f"cost ${job_cost(rec):.2f} destroyed={rec.get('destroy_confirmed')}")
        out = Path(att["local_dir"]) / SMOKE["name"]
        if rec.get("launched_ts") and out.is_dir() and rc not in (2, 6):
            break
        st["bad_hosts"] += hosts_of(att) + hosts_of(att, failed_only=True)
        save_state(st)
    if not out.is_dir():
        log("smoke: nothing downloaded; stop")
        sm["result"] = "no_output"
        save_state(st)
        return False
    # The decision is made again here from the downloaded files (the machine's own copy is in decision.json too).
    p = subprocess.run([sys.executable, str(JOBS / SMOKE["decide"]), str(out)], capture_output=True, text=True,
                       timeout=120)
    log("smoke decision: " + p.stdout[-1500:].replace("\n", " "))
    dec = json.loads((out / "decision.json").read_text())
    sm["decision"] = dec
    if not dec["go"] or rc != 0:
        sm["result"] = "stop"
        save_state(st)
        log("smoke: a W3s line failed: the 9 runs are NOT started. Report to the owner.")
        return False
    if not variant_ok(dec["settings"]["EXPECT_GPU"], variant):
        sm["result"] = "stop"
        save_state(st)
        log(f"smoke: ran on {dec['settings']['EXPECT_GPU']!r}, not the {variant} variant: stop, ask the owner")
        return False
    shutil.copy(out / "settings_proposed.sh", SETTINGS)
    sm["result"] = "go"
    save_state(st)
    log(f"smoke: PASS; w3_settings.sh written from the decision: {dec['settings']}")
    return True


# ---------------------------------------------------------------- the 9 runs

def runs(st, variant, fleet_usd, max_reruns, only):
    sets = read_settings()
    if sets.get("DECIDED_BY", "").startswith("draft"):
        log("runs: w3_settings.sh is still the draft (the smoke test has not passed): refusing")
        return False
    if not variant_ok(sets.get("EXPECT_GPU"), variant):
        log(f"runs: settings expect {sets.get('EXPECT_GPU')!r} but --variant {variant}: refusing")
        return False
    bad = cpu_checks_ok()
    if bad:
        log(f"runs: {bad}: refusing")
        return False
    run_h = float(sets["RUN_HOURS"])
    todo = [r for r in RUNS if not only or r in only]
    for r in todo:
        st["runs"].setdefault(r, dict(attempts=[], result=None))
    save_state(st)
    last_mirror = {}
    while True:
        if STOP.exists():
            log("runs: STOP file: no more launches")
        # 1. settle finished attempts
        for r in todo:
            R = st["runs"][r]
            if R["result"] or not R["attempts"]:
                continue
            att = R["attempts"][-1]
            rec = v._read_job(att["job_id"]) or {}
            if rec.get("status") not in v._TERMINAL:
                continue
            if att.get("settled"):
                continue
            att["settled"] = True
            rc, reason = rec.get("rc"), str(rec.get("finish_reason") or "")
            att.update(rc=rc, reason=reason, cost=round(job_cost(rec), 3), destroyed=rec.get("destroy_confirmed"))
            log(f"{r}: attempt {len(R['attempts'])} ended rc={rc} reason={reason!r} cost ${att['cost']} "
                f"destroyed={att['destroyed']}")
            st["bad_hosts"] += hosts_of(att, failed_only=True)
            if rc == 0:
                R["result"] = "done"
            elif rc in NO_RELAUNCH_RC:
                R["result"] = f"failed_rc{rc}"
            else:
                host_fault = (rc in HOST_RC or rec.get("phase") in ("provision_failed", "setup_failed")
                              or "unreachable" in reason or "instance gone" in reason or "stalled" in reason
                              or (rc is None and not rec.get("launched_ts")))
                if rc == 2:
                    st["env_failures"] += 1
                if rc in HOST_RC or "unreachable" in reason or "instance gone" in reason:
                    st["bad_hosts"] += hosts_of(att)
                never_ran = not rec.get("launched_ts")
                if never_ran:
                    st["boot_fails"] += 1
                if st["env_failures"] >= 2:
                    R["result"] = f"failed_rc{rc}"
                    log("runs: two environment failures on two hosts: no more launches (our bug, not theirs)")
                    STOP.write_text("two environment failures\n")
                elif not host_fault:
                    R["result"] = f"failed_rc{rc}"
                elif never_ran and st["boot_fails"] > 6:
                    R["result"] = "failed_boot"
                    STOP.write_text("more than 6 machines failed to boot\n")
                    log("runs: more than 6 machines failed to boot: no more launches")
                elif not never_ran and st["reruns"] >= max_reruns:
                    R["result"] = f"failed_rc{rc}_no_reruns_left"
                else:
                    if not never_ran:
                        st["reruns"] += 1
                    R["relaunch"] = True
                    log(f"{r}: will relaunch on another host (reruns used {st['reruns']} of {max_reruns})")
            save_state(st)
        # 2. budget: stop everything if the spend reached the cap
        sp = spend(st)
        if sp >= fleet_usd:
            log(f"runs: spend ${sp:.2f} reached the fleet cap ${fleet_usd}: stopping every job")
            STOP.write_text("fleet cap reached\n")
            for j in all_job_ids(st):
                if (v._read_job(j) or {}).get("status") not in v._TERMINAL:
                    v.stop_job(j)
        # 3. launch: up to BATCH new jobs, in RUNS order, then wait for them to be up
        if not STOP.exists():
            want = [r for r in todo if not st["runs"][r]["result"]
                    and (not st["runs"][r]["attempts"] or st["runs"][r].get("relaunch"))]
            batch, reserved = [], set()
            for r in want[:BATCH]:
                k = len(st["runs"][r]["attempts"]) + 1
                h = run_h + 0.5 + 0.25  # w3g_run.sh's limit is RUN_HOURS + 0.5 h (the start build)
                att = launch(st, r, f"runs/s3/jobs/w3/{JOB_PREFIX}{r}.sh", f"runs/s3/{PREFIX}/{r}",
                             f"s3/{PREFIX}_dl/{r}_a{k}", h, variant, fleet_usd, reserved)
                if att is None:
                    break  # no offer or over the cap now: try again next loop
                st["runs"][r].pop("relaunch", None)
                st["runs"][r]["attempts"].append(att)
                batch.append(att["job_id"])
                save_state(st)
            if want and not batch:
                st.setdefault("waiting_since", now())
            else:
                st.pop("waiting_since", None)
            if batch:
                wait_provisioned(batch)
                save_state(st)
                continue
        # 4. mirror live runs every 10 minutes; poll_job restarts a dead finisher
        for r in todo:
            R = st["runs"][r]
            if R["result"] or not R["attempts"]:
                continue
            j = R["attempts"][-1]["job_id"]
            rec = v._read_job(j) or {}
            if rec.get("status") == "running" and now() - last_mirror.get(r, 0) > MIRROR_S:
                last_mirror[r] = now()
                ms = mirror(r, rec)
                pj = v.poll_job(j, tail_lines=3)
                ls = last_step(r)
                log(f"{r}: mirror {ms}, {ls}, ${job_cost(rec):.2f} so far, job {pj.get('job_min')} min")
                hf = LIVE / r / "start_sha256.txt"
                if hf.is_file() and hf.read_text().strip():
                    key = f"{r}_a{len(R['attempts'])}"
                    if st.setdefault("start_hashes", {}).get(key) != hf.read_text().strip():
                        st["start_hashes"][key] = hf.read_text().strip()
                        log(f"{r}: start sha256 {st['start_hashes'][key]}")
                        save_state(st)
        # 4b. the three starts must be identical (owner, 2026-12-10)
        hs = st.get("start_hashes", {})
        if len(set(hs.values())) > 1 and not st.get("hash_mismatch"):
            st["hash_mismatch"] = dict(t=now(), hashes=hs)
            STOP.write_text(f"start hashes differ: {json.dumps(hs)}\n")
            log(f"STOP: the GPTQ starts differ between machines {hs}: stopping every job; the owner decides")
            for j in all_job_ids(st):
                if (v._read_job(j) or {}).get("status") not in v._TERMINAL:
                    v.stop_job(j, pull=True)
            save_state(st)
        # 5. done?
        live = [j for j in all_job_ids(st) if (v._read_job(j) or {}).get("status") not in v._TERMINAL]
        pending = [r for r in todo if not st["runs"][r]["result"]]
        if not live and (not pending or STOP.exists()):
            break
        if not live and pending and now() - st.get("waiting_since", now()) > 2 * 3600:
            log("runs: nothing live and no launch possible for 2 hours (no offers, or the cap): stop")
            break
        time.sleep(LOOP_S)
    return True


def finish_report(st):
    summ = dict(written=datetime.now(timezone.utc).isoformat(timespec="seconds"), spend_usd=round(spend(st), 2),
                reruns=st["reruns"], env_failures=st["env_failures"], bad_hosts=st["bad_hosts"],
                smoke=st.get("smoke"), runs=st["runs"])
    try:
        inst = v.list_active_instances()
    except Exception as exc:  # noqa: BLE001
        inst = dict(error=str(exc)[:200])
    summ["instances_after"] = inst
    out = REPO / "runs" / "s3" / PREFIX / "fleet_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summ, indent=1, default=str))
    log(f"fleet summary written; spend ${summ['spend_usd']}; live instances: {inst.get('count')}")
    mine = [i for i in inst.get("instances", []) if str(i.get("label") or "").startswith("masterless:jobW3g")]
    for i in mine:  # a job's own finisher should have ended these; never leave one billing
        log(f"instance {i['contract_id']} still listed ({i.get('status')}): destroying")
        v.teardown_gpu_instance(int(i["contract_id"]))


# ---------------------------------------------------------------- commands

def cmd_plan(a):
    bal = v.account_balance()
    print("balance:", {k: bal.get(k) for k in ("credit", "balance")})
    for var in (["S", "WS"] if not a.variant else [a.variant]):
        o = offers(var)
        print(f"\n{var}: {len(o)} usable offers (<= ${MAX_DPH}/h, {DISK_GB} GB, reliability >= 0.98, CUDA >= 13, "
              f"verified, not CN, downloads <= ${MAX_INET_USD_GB}/GB), {len({x['host_id'] for x in o})} hosts")
        for x in o[:14]:
            print(f"  {x['offer_id']:>9} ${x['dph_total']:.3f}/h  rel {x['reliability']}  {x['location']:<22} "
                  f"host {x['host_id']}  driver {x['driver']}")
        if len(o) >= 1:
            p9 = [x["dph_total"] for x in o[:9]]
            p9 += [p9[-1]] * (9 - len(p9))
            print(f"  9 cheapest: mean ${sum(p9) / 9:.3f}/h; {'enough for 9 at once' if len(o) >= 9 else 'NOT enough for 9 at once: the fleet queues the rest'}")
    inst = v.list_active_instances()
    print("\nlive instances now:", inst.get("count"))


def cmd_status(a):
    st = load_state()
    print("STOP file:", STOP.read_text().strip() if STOP.exists() else "no")
    pid = st.get("pid")
    alive = bool(pid) and v._pid_alive(pid)
    print(f"fleet process: {pid} {'alive' if alive else 'NOT running'}")
    print(f"spend so far ${spend(st):.2f}; worst case committed ${committed(st):.2f}; reruns {st['reruns']}; "
          f"bad hosts {st['bad_hosts']}")
    if st.get("smoke"):
        for att in st["smoke"]["attempts"]:
            rec = v._read_job(att["job_id"]) or {}
            print(f"  W3s       {rec.get('status'):<10} {rec.get('phase'):<16} ${job_cost(rec):6.2f}  "
                  f"{rec.get('gpu_name')}  rc={rec.get('rc')}")
        print("  smoke result:", st["smoke"].get("result"))
    for r, R in st["runs"].items():
        for i, att in enumerate(R["attempts"], 1):
            rec = v._read_job(att["job_id"]) or {}
            print(f"  {r:<10} a{i} {str(rec.get('status')):<10} {str(rec.get('phase')):<16} ${job_cost(rec):6.2f}  "
                  f"rc={rec.get('rc')}  last {last_step(r)}")
        if not R["attempts"]:
            print(f"  {r:<10} not launched")
        print(f"  {'':<10} result: {R['result']}")


def cmd_stop_all(a):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    STOP.write_text("stop-all\n")
    ids = []
    for f in (STATE, STATE_DIR / "test_state.json"):
        if f.is_file():
            ids += all_job_ids(json.loads(f.read_text()))
    for j in ids:
        rec = v._read_job(j) or {}
        if rec.get("status") not in v._TERMINAL:
            print(j, v.stop_job(j, pull=True))
    print(v.list_active_instances())


def cpu_checks_ok():
    """Wave 3g's CPU check must have passed on exactly the code the fleet ships (STAGE2_PLAN.md, Wave 3g)."""
    try:
        c = json.loads(CHECK.read_text())
    except (OSError, ValueError) as e:
        return f"CPU check result missing ({e})"
    if not c.get("all_pass"):
        return "cpu_check.json: not all_pass"
    if c.get("code_hash") != code_hash():
        return f"the code changed after the CPU check (checked {c.get('code_hash')}, now {code_hash()}): run it again"
    if not read_settings().get("DECIDED_BY", "").startswith("W3s2"):
        return "w3_settings.sh is not Wave 3's final settings"
    return None


def cmd_go(a, smoke_first, mode="runs"):
    """mode "runs": the 9 runs (after the smoke test when smoke_first); "smoke": the smoke test only;
    "test": the short W3x jobs through the real run path (needs a passed smoke test, rents 3 machines)."""
    if not a.yes_owner_approved:
        sys.exit("refused: pass --yes-owner-approved only after the owner said yes in the conversation")
    bad = cpu_checks_ok()
    if bad:
        sys.exit(f"refused: {bad}")
    if STOP.exists():
        sys.exit(f"refused: {STOP} exists ({STOP.read_text().strip()}); remove it deliberately to go on")
    st = load_state()
    if st.get("pid") and st["pid"] != os.getpid() and v._pid_alive(st["pid"]):
        sys.exit(f"refused: another fleet process ({st['pid']}) is running")
    st["pid"] = os.getpid()
    for j in all_job_ids(st):  # booting jobs of a dead fleet process have no worker thread left: end them
        rec = v._read_job(j) or {}
        if rec.get("status") not in v._TERMINAL and not rec.get("launched_ts"):
            log(f"{j}: left booting by an earlier fleet process: stopping it (it is relaunched)")
            v.stop_job(j, pull=False)
    save_state(st)
    inst = v.list_active_instances()
    if inst.get("count"):
        log(f"note: {inst['count']} instance(s) already live before the fleet: {inst}")
    bal = v.account_balance()
    credit = bal.get("credit")
    log(f"go: variant {a.variant}, fleet cap ${a.fleet_usd}, reruns {a.reruns}, balance {credit}")
    # 2026-12-09: the cap counts this fleet's past spend too, which has already left the credit; so the credit must
    # cover only what the cap still allows (cap minus spend so far), not the whole cap.
    left = a.fleet_usd - spend(st)
    if isinstance(credit, (int, float)) and credit < left and a.credit_override:
        log(f"credit ${credit} is below what the fleet cap still allows (${left:.2f}): going on at the owner's word "
            f"(2026-12-10: \"No, I overide just launch it bro. We have the money to do this. Just go\"); expected "
            f"spend about $15.3, so credit runs out only in the worst case")
    elif isinstance(credit, (int, float)) and credit < left:
        log(f"refused: credit ${credit} is below what the fleet cap still allows (${a.fleet_usd} - "
            f"${spend(st):.2f} spent = ${left:.2f}; a machine stops when credit runs out, and its results with it)")
        sys.exit(3)
    try:
        if mode == "test":
            main_st = json.loads((STATE_DIR / "state.json").read_text()) if (STATE_DIR / "state.json").is_file() else {}
            st["smoke"] = main_st.get("smoke")  # runs() checks it passed on this code; never written back
        if smoke_first and not smoke(st, a.variant, a.fleet_usd):
            return
        if mode == "smoke":
            return
        runs(st, a.variant, a.fleet_usd, a.reruns, set(a.only.split(",")) if a.only else None)
    finally:
        if mode == "test":
            st.pop("smoke", None)
            save_state(st)
        finish_report(st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "go", "runs", "status", "stop-all"])  # w3g: no smoke test, no test mode
    ap.add_argument("--variant", choices=sorted(VARIANTS), default=None)
    ap.add_argument("--fleet-usd", type=float, default=0.0, help="dollar cap for everything this fleet rents")
    ap.add_argument("--reruns", type=int, default=2, help="relaunches after host failures, in all")
    ap.add_argument("--only", default="", help="comma-separated runs (default all 3)")
    ap.add_argument("--yes-owner-approved", action="store_true")
    ap.add_argument("--credit-override", action="store_true",
                    help="launch although the credit is below the cap (only at the owner's word in the conversation)")
    ap.add_argument("--test", action="store_true", help="status: show the W3x test jobs")
    ap.add_argument("--interruptible", action="store_true",
                    help="rent interruptible machines at a bid (min bid x BID_OVER_MIN); an outbid machine is waited for (1 h) and the run resumes there")
    a = ap.parse_args()
    global INTERRUPTIBLE
    INTERRUPTIBLE = a.interruptible
    if a.cmd in ("go", "runs") and (not a.variant or a.fleet_usd <= 0):
        sys.exit("go/runs need --variant and --fleet-usd")
    {"plan": cmd_plan, "status": cmd_status, "stop-all": cmd_stop_all,
     "go": lambda a: cmd_go(a, False), "runs": lambda a: cmd_go(a, False)}[a.cmd](a)


if __name__ == "__main__":
    main()
