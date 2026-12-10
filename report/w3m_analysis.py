"""W3m (STAGE2_PLAN.md): read runs/s3/W3m and write w3m_summary.json with, per run: memory (setup and training peak,
bytes held per weight), seconds per step split into generation / training / optimizer + weight copy, GPU busy share
(from nvidia-smi samples between the run's marks), the start's exam score; plus the GPTQ step and the model download.
Also an estimate of a 200-step run's hours and dollars at the measured pace. Usage: python report/w3m_analysis.py [DIR]"""
import csv
import glob
import json
import os
import sys

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "runs", "s3", "W3m")
PRICE = float(os.environ.get("DPH", "0.90"))  # $/h of the machine (vast_job.json has the real one)


def marks():
    out = {}
    p = os.path.join(D, "marks.txt")
    if not os.path.exists(p):
        return out
    for line in open(p):
        t, kind, name, *rest = line.split()
        out.setdefault(name, {})[kind] = int(t)
    return out


def gpu_samples():
    rows = []
    p = os.path.join(D, "gpu_samples.csv")
    if not os.path.exists(p):
        return rows
    import datetime as dt
    for r in csv.reader(open(p)):
        try:
            ts = dt.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=dt.timezone.utc).timestamp()
            rows.append((ts, float(r[1].split()[0]), float(r[2].split()[0]), float(r[3].split()[0])))
        except (ValueError, IndexError):
            continue
    return rows


def busy(samples, t0, t1):
    s = [x for x in samples if t0 <= x[0] <= t1]
    if not s:
        return None
    return dict(samples=len(s), util_mean=round(sum(x[1] for x in s) / len(s), 1),
                busy_share=round(sum(x[1] >= 50 for x in s) / len(s), 3),
                mem_max_gb=round(max(x[2] for x in s) / 1024, 1), power_mean_w=round(sum(x[3] for x in s) / len(s)))


M, G = marks(), gpu_samples()
runs = {}
for f in sorted(glob.glob(os.path.join(D, "s3_*.json"))):
    d = json.load(open(f))
    name = os.path.basename(f)[:-5].split("_s1_", 1)[-1]  # the --tag (an out-of-memory retry ends in _m)
    tr = d.get("train", [])
    steps = tr[1:] if len(tr) > 1 else tr  # step 1 includes warm-up
    avg = lambda k: round(sum(r[k] for r in steps if r.get(k) is not None) / max(1, len(steps)), 2) if steps else None  # noqa: E731
    ev = d.get("evals", [])
    runs[name] = dict(
        arm=d["arm"], storage=d.get("storage"), task=d.get("task"), gpu=d.get("gpu"),
        steps_done=d.get("steps_done"), setup_peak_mem_gb=d.get("setup_peak_mem_gb"), peak_mem_gb=d.get("peak_mem_gb"),
        state_bytes_held=d.get("state_bytes_held"), state_bytes_held_end=d.get("state_bytes_held_end"),
        state_bytes_per_weight_counted=d.get("state_bytes_per_weight"), decoder_matrix_weights=d.get("decoder_matrix_weights"),
        trainable_params=d.get("trainable_params"),
        step_s=avg("step_s"), gen_s=avg("gen_s"), train_s=avg("train_s"), opt_sync_s=avg("opt_sync_s"),
        mean_len=avg("mean_len"), truncated=avg("truncated"), reward=avg("reward"),
        acc_start=ev[0]["acc"] if ev else None, eval_n=ev[0].get("n") if ev else None,
        eval_s=ev[0].get("eval_s") if ev else None, acc_end_10=ev[-1]["acc"] if len(ev) > 1 else None,
        wall_s=d.get("wall_s"), changed_mean=d.get("changed_mean"))
    mk = M.get(name[:-2] if name.endswith("_m") else name)
    if mk and "start" in mk and "end" in mk:
        runs[name]["gpu"] = busy(G, mk["start"], mk["end"]) or runs[name]["gpu"]
        runs[name]["run_s"] = mk["end"] - mk["start"]
    if runs[name]["step_s"]:
        h = (200 * runs[name]["step_s"] + 2 * (runs[name]["eval_s"] or 0) + 300) / 3600  # 200 steps, 2 exams, 5 min setup
        runs[name]["est_200_steps_h"] = round(h, 2)
        runs[name]["est_200_steps_usd"] = round(h * PRICE, 2)

extra = {}
p = os.path.join(D, "gptq_start.json")
if os.path.exists(p):
    extra["gptq"] = json.load(open(p))
    if "gptq" in M and "end" in M["gptq"]:
        extra["gptq_s"] = M["gptq"]["end"] - M["gptq"]["start"]
for n in ("versions.json",):
    if os.path.exists(os.path.join(D, n)):
        extra[n[:-5]] = json.load(open(os.path.join(D, n)))
if os.path.exists(os.path.join(D, "job_events.txt")):
    extra["events"] = open(os.path.join(D, "job_events.txt")).read().splitlines()
summary = dict(price_usd_per_h=PRICE, runs=runs, **extra)
json.dump(summary, open(os.path.join(D, "w3m_summary.json"), "w"), indent=1)
for k, v in runs.items():
    print(f"{k:12s} peak {v['peak_mem_gb']} GB (setup {v['setup_peak_mem_gb']}), held {v['state_bytes_held_end']} B/w, "
          f"step {v['step_s']} s = gen {v['gen_s']} + train {v['train_s']} + opt {v['opt_sync_s']}, "
          f"start {v['acc_start']} (n={v['eval_n']}), 200 steps ~{v.get('est_200_steps_h')} h ${v.get('est_200_steps_usd')}, "
          f"gpu {v['gpu']}")
