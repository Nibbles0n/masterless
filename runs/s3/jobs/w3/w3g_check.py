"""Wave 3g (STAGE2_PLAN.md, Wave 3g): the in-run checks, on the rented machine, beside the trainer.

    python w3g_check.py TRAIN_LOG TRAINER_PID OUT_DIR DONE_MARKER

Reads the trainer's log as it grows (one JSON object per line among other text) and stops the trainer (SIGTERM to
TRAINER_PID, the `timeout` wrapper, which passes it on) when a check fails:
  start   the header (the line with "study"): start_values_moved == 0 and start_carry_violations == 0, i.e. the
          trainer's 4-bit weights at step 0 are GPTQ's exactly, and no leftover was out of the carry's range.
  step 1  the first training row: generator-vs-trainer gap prob_gap_mean <= 0.01, and the share of 4-bit values
          changed >= 0.000172 (a tenth of Wave 2d's GPTQ-start ticker at step 1, 0.172%). A step with no update
          logs changed = None; then the first later row with a number is judged instead.
On a failure it writes OUT_DIR/check_fail.json ({"check": "start" | "step1", ...}) before the signal. When both
checks have passed it writes OUT_DIR/check_ok.json and DONE_MARKER (kept with the training state, so a run resumed
after a pause is not judged again) and exits 0. It exits when the trainer exits.
"""
import json
import os
import signal
import sys
import time

GAP_MAX, CHANGED_MIN = 0.01, 0.000172


def rows(path, pos):
    """New complete JSON lines from pos on. Returns (list of dicts, new pos)."""
    try:
        with open(path, "rb") as f:
            f.seek(pos)
            data = f.read()
    except OSError:
        return [], pos
    end = data.rfind(b"\n")
    if end < 0:
        return [], pos
    out = []
    for line in data[:end].decode("utf-8", "replace").splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out, pos + end + 1


def judge_header(h):
    bad = {k: h.get(k) for k in ("start_values_moved", "start_carry_violations") if h.get(k) != 0}
    return None if not bad else dict(check="start", why="start not GPTQ's values exactly, or carry out of range",
                                     **bad, start=h.get("start"), start_file=h.get("start_file"))


def judge_row(r):
    """None: passed; "wait": no update at this step, judge the next; dict: failed."""
    gap, ch = r.get("prob_gap_mean"), r.get("changed")
    if gap is None or gap > GAP_MAX:
        return dict(check="step1", why=f"generator vs trainer gap above {GAP_MAX}", step=r.get("step"),
                    prob_gap_mean=gap, changed=ch)
    if ch is None:
        return "wait"
    if ch < CHANGED_MIN:
        return dict(check="step1", why=f"share of 4-bit values changed below {CHANGED_MIN}", step=r.get("step"),
                    prob_gap_mean=gap, changed=ch)
    return None


def alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def main():
    log, pid, out, marker = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    pos, header_ok, row_ok = 0, False, False
    while True:
        dead = not alive(pid)  # read once more after the trainer exits, so its last lines are judged
        new, pos = rows(log, pos)
        for r in new:
            fail = None
            if not header_ok and "study" in r and "arm" in r:
                fail = judge_header(r)
                header_ok = fail is None
            elif header_ok and not row_ok and r.get("reward") is not None and r.get("step") is not None \
                    and r.get("kind") is None:
                j = judge_row(r)
                if j == "wait":
                    continue
                fail = j
                row_ok = fail is None
            if fail:
                json.dump(fail, open(os.path.join(out, "check_fail.json"), "w"))
                print("w3g_check: FAIL", json.dumps(fail), flush=True)
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
                return 1
        if header_ok and row_ok:
            json.dump(dict(start="ok", step1="ok"), open(os.path.join(out, "check_ok.json"), "w"))
            open(marker, "w").write("ok\n")
            print("w3g_check: start and step 1 passed", flush=True)
            return 0
        if dead:
            return 0
        time.sleep(5)


if __name__ == "__main__":
    sys.exit(main())
