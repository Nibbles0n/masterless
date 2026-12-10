"""Wave 3g run watcher (read-only): reads the launcher log and the mirrored run files, prints one line per new event,
exits when something needs a look or after --max-seconds. Rents, stops, edits and connects to nothing.

    python3 runs/s3/W3g/check/watch_g.py [--max-seconds 540] [--state FILE]

Exit codes: 0 quiet (nothing new), 1 info only (new exam scores), 2 needs attention, 3 all three runs ended.
Attention: a check failed (check_fail.json); STOP / hashes differ / Traceback / refused / nonzero exit in the
launcher log; a run attempt ended with rc other than 0; a relaunch; no new mirrored step for 25 min on a live run;
a step slower than 150 s; a non-finite loss or a tripped tripwire; the launcher process gone before all ended; total
spend above $25.
"""
import argparse
import glob
import json
import math
import os
import re
import subprocess
import time

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
LOG = os.path.join(R, "logs/w3gfleet/runs_w3g.log")
LIVE = os.path.join(R, "runs/s3/W3g_live")
RUNS = ["ticker_s1", "ticker_s2", "ticker_s3"]
BAD = re.compile(r"STOP|differ|Traceback|refused|relaunch|rc=[1-9]|rc=None|not launched")


def log_lines():
    try:
        return [l.rstrip() for l in open(LOG, errors="replace") if l[:4] == "2026"]
    except OSError:
        return []


def run_rows(r):
    f = glob.glob(os.path.join(LIVE, r, "*.jsonl"))
    rows = []
    if f:
        for l in open(f[0], errors="replace"):
            if l.startswith("{"):
                try:
                    rows.append(json.loads(l))
                except ValueError:
                    pass
    return rows


def snapshot():
    lines = log_lines()
    ended = {r: any(f"{r}: attempt" in l and " ended " in l for l in lines) for r in RUNS}
    spend = {}
    last_mirror = {}
    for l in lines:
        m = re.match(r"(\S+) (ticker_s\d): mirror ok, (.*?), \$([\d.]+) so far", l)
        if m:
            spend[m.group(2)] = float(m.group(4))
            st = re.search(r"'step': (\d+)", m.group(3))
            if st:
                last_mirror[m.group(2)] = (int(st.group(1)), m.group(1))
        m = re.match(r"\S+ (ticker_s\d): attempt \d+ ended .*cost \$([\d.]+)", l)
        if m:
            spend[m.group(1)] = float(m.group(2))
    runs = {}
    for r in RUNS:
        rows = run_rows(r)
        tr = [x for x in rows if x.get("reward") is not None and x.get("kind") is None]
        ev = [(x["step"], x["acc"]) for x in rows if x.get("kind") == "eval"]
        runs[r] = dict(step=tr[-1]["step"] if tr else None, step_s=tr[-1].get("step_s") if tr else None,
                       exams=ev, nonfinite=any(x.get("loss") is not None and not math.isfinite(x["loss"]) for x in tr)
                       or any(x.get("stopped_nonfinite") or x.get("tripped") for x in rows),
                       check_fail=os.path.exists(os.path.join(LIVE, r, "check_fail.json")))
    alive = subprocess.run(["pgrep", "-f", "w3g_fleet.py go"], capture_output=True).returncode == 0
    return lines, ended, spend, last_mirror, runs, alive


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seconds", type=int, default=540)
    ap.add_argument("--state", default=os.path.join(R, "logs/w3gfleet/watch_state.json"))
    a = ap.parse_args()
    try:
        seen = json.load(open(a.state))
    except (OSError, ValueError):
        seen = dict(log_n=len(log_lines()), exams={}, ended=[])
    t0 = time.time()
    while True:
        lines, ended, spend, last_mirror, runs, alive = snapshot()
        attn, info = [], []
        for l in lines[seen["log_n"]:]:
            if BAD.search(l):
                attn.append("launcher log: " + l[:200])
        seen["log_n"] = len(lines)
        for r in RUNS:
            R_ = runs[r]
            if R_["check_fail"]:
                attn.append(f"{r}: check_fail.json present")
            if R_["nonfinite"]:
                attn.append(f"{r}: non-finite loss or tripwire")
            if R_["step_s"] and R_["step_s"] > 150 and not ended[r]:
                attn.append(f"{r}: step {R_['step']} took {R_['step_s']} s")
            for st, acc in R_["exams"]:
                k = f"{r}@{st}"
                if k not in seen["exams"]:
                    seen["exams"][k] = acc
                    info.append(f"{r}: exam at step {st}: {acc}")
            if ended[r] and r not in seen["ended"]:
                seen["ended"].append(r)
                info.append(f"{r}: ended ({[l for l in lines if r + ': attempt' in l and ' ended ' in l][-1][26:200]})")
            if r in last_mirror and not ended[r]:
                ts = time.mktime(time.strptime(last_mirror[r][1][:19], "%Y-%m-%dT%H:%M:%S")) - time.timezone
                if time.time() - ts > 25 * 60:
                    attn.append(f"{r}: no new mirrored step for {int((time.time() - ts) / 60)} min (last step {last_mirror[r][0]})")
        total = sum(spend.values())
        if total > 25:
            attn.append(f"total spend ${total:.2f} is above $25")
        if not alive and not all(ended.values()):
            attn.append("launcher process is gone but not every run has ended")
        json.dump(seen, open(a.state, "w"))
        stamp = time.strftime("%H:%M", time.gmtime())
        status = " | ".join(f"{r[-2:]} step {runs[r]['step']}" + (" ENDED" if ended[r] else "") for r in RUNS)
        if attn:
            print(f"{stamp} ATTENTION: " + " ; ".join(attn + info) + f" || {status} | spend ${total:.2f}")
            raise SystemExit(2)
        if all(ended.values()):
            print(f"{stamp} ALL ENDED: " + " ; ".join(info) + f" || {status} | spend ${total:.2f} | launcher alive {alive}")
            raise SystemExit(3)
        if info:
            print(f"{stamp} INFO: " + " ; ".join(info) + f" || {status} | spend ${total:.2f}")
            raise SystemExit(1)
        if time.time() - t0 > a.max_seconds:
            print(f"{stamp} quiet || {status} | spend ${total:.2f}")
            raise SystemExit(0)
        time.sleep(max(1, min(60, a.max_seconds - (time.time() - t0) + 1)))


if __name__ == "__main__":
    main()
