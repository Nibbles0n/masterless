# Runs on runtime w2bb (owner, 2026-12-04 ~20:30 UTC: stop what is useless). 1) measure how far GPTQ moved each weight
# from the bf16 model, in units of the 4-bit grid gap (post mortem). 2) wait until (d2b) seed 1 is done and packed
# (the next run's log appears), re-pack, then end the job script so colab-job downloads, stops and confirms as usual.
import json, os, subprocess, sys, time
LOG = open("/content/w2b_stopper.log", "a", buffering=1)
def say(m): LOG.write(time.strftime("%H:%M:%S ") + m + "\n")
OUT = "/content/ml/runs/s2/W2b"
try:
    sys.path.insert(0, "/content/ml"); os.chdir("/content/ml")
    import torch
    torch.set_num_threads(4)
    import s2_rl as p5
    from transformers import AutoModelForCausalLM
    start = torch.load("/content/w2bpt/gptq_start.pt", map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.bfloat16)
    params = dict(model.named_parameters())
    tot = dict(n=0, same=0, fit=0, gt1=0, abs_sum=0.0, rtn_abs_sum=0.0)
    hist = [0] * 12  # |leftover| in gaps: bins of 0.25 up to 3, last bin is >= 2.75
    missing = []
    for name, Q in start.items():
        P = params.get(name) or next((v for k, v in params.items() if k.endswith(name) or name.endswith(k)), None)
        if P is None:
            missing.append(name); continue
        B = P.detach().float()
        x, s, _ = p5.quant_f8(Q.float())
        b = B.view_as(x) / s
        r = b - x
        up, dn = p5.side_gaps(x)
        c = (r / torch.where(r > 0, up, dn)).abs()
        rx = p5.rtn_codes(b)  # bf16 rounded to nearest on GPTQ's own scales
        tot["n"] += c.numel(); tot["same"] += int((rx == x).sum())
        tot["fit"] += int((c <= 0.5).sum()); tot["gt1"] += int((c > 1).sum())
        tot["abs_sum"] += float(c.sum())
        h = torch.histc(c.clamp(max=2.99), bins=12, min=0, max=3)
        hist = [a + int(v) for a, v in zip(hist, h)]
    n = tot["n"]
    res = dict(what="bf16 weight minus its GPTQ 4-bit value, in units of the grid gap on its side, on GPTQ's scales",
               weights=n, share_same_code_as_nearest=tot["same"] / n, share_within_half_gap=tot["fit"] / n,
               share_beyond_one_gap=tot["gt1"] / n, mean_abs_gaps=tot["abs_sum"] / n,
               hist_bins_quarter_gap=hist, missing=missing)
    json.dump(res, open(OUT + "/gptq_leftover.json", "w"), indent=1)
    say("analysis " + json.dumps({k: v for k, v in res.items() if k != "hist_bins_quarter_gap"}))
    del model, params, start
except Exception as e:
    say(f"analysis failed: {e!r}")
t0 = time.time()
while time.time() - t0 < 3 * 3600:
    if os.path.exists("/content/W2BB.exit"):
        say("job already ended; nothing to do"); sys.exit(0)
    sk = open(OUT + "/skipped.txt").read() if os.path.exists(OUT + "/skipped.txt") else ""
    if os.path.exists(OUT + "/c2b_s2.log") or "c2b_s2" in sk:
        break
    time.sleep(20)
else:
    say("gave up waiting (3 h); job left to finish by itself"); sys.exit(0)
time.sleep(5)
r = subprocess.run("tar czf /content/W2BB.tar.gz -C /content/ml/runs/s2 --exclude='*.pt' W2b", shell=True)
say(f"repacked (exit {r.returncode})")
ps = subprocess.run(["pgrep", "-f", "bash /content/ml/runs/s2/jobs/jobW2bB.sh"], capture_output=True, text=True).stdout.split()
say(f"job script pids {ps}")
for pid in ps:
    subprocess.run(["kill", "-TERM", pid])
subprocess.run(["pkill", "-TERM", "-f", "s2_rl.py"]); time.sleep(10); subprocess.run(["pkill", "-KILL", "-f", "s2_rl.py"])
say("ended the job script and the RL run; colab-job watch downloads and stops the runtime")
