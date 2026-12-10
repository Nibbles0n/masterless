"""W1d helper, run on the Colab runtime by jobQ.sh as `python w1d_pick.py --deterministic --out OUT --lane N`.
Both lanes meet here after the sweep; lane 1 applies STAGE2_PLAN.md's W1d selection rule and writes
/content/ml/W1D_ARMS.json; lane 2 waits for that file."""
import json, math, os, sys, time
lane = sys.argv[sys.argv.index("--lane") + 1]
ML, SW = "/content/ml", "/content/ml/runs/s2/W1d/sweep"
open(f"{ML}/bar{lane}", "w").write("x")
t0 = time.time()
while not (os.path.exists(f"{ML}/bar1") and os.path.exists(f"{ML}/bar2")) and time.time() - t0 < 4 * 3600:
    time.sleep(20)
if lane != "1":
    while not os.path.exists(f"{ML}/W1D_ARMS.json") and time.time() - t0 < 4.5 * 3600:
        time.sleep(20)
    print("lane", lane, "sees", open(f"{ML}/W1D_ARMS.json").read())
    sys.exit(0)
ORDER = {4: ["hysx1", "hysx0.5", "hysx2", "hysx3", "hysx1_soft25", "hysx1_soft50"],
         6: ["hysx0", "hysx1", "hysx0.5", "hysx1_soft50"]}
def load(arm, lr):
    p = f"{SW}/{arm}_lr{lr}_s1.json"
    return json.load(open(p)) if os.path.exists(p) else None
def gap(a, f):
    d = [x - y for x, y in zip(a["final_per_window"], f["final_per_window"])]
    m = sum(d) / len(d)
    return m, math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))
fc = {lr: load("q4_float_copy", lr) for lr in ("0.001", "0.0001")}
out = {}
for b, names in ORDER.items():
    rows = []
    for n in names:
        arm = f"q4_t{b}_m8_{n}"
        r = [load(arm, lr) for lr in ("0.001", "0.0001")]
        if None in r or None in fc.values():
            print("missing", arm); continue
        g = [gap(r[0], fc["0.001"]), gap(r[1], fc["0.0001"])]
        rows.append((arm, (g[0][0] + g[1][0]) / 2, g))
        print(f"{arm:24s} gap 1e-3 {g[0][0]:+.5f} ± {g[0][1]:.5f}  gap 1e-4 {g[1][0]:+.5f} ± {g[1][1]:.5f}  "
              f"mean {rows[-1][1]:+.5f}")
    if not rows:
        out[str(b)] = f"q4_t{b}_m8_hysx1"; print("no sweep data at", b, "bits: W1a's hys"); continue
    best = min(v for _, v, _ in rows)
    out[str(b)] = next(a for a, v, _ in rows if v <= best + 0.001)
    print(f"{b} bits: min {best:+.5f}, chosen {out[str(b)]}")
json.dump(out, open(f"{ML}/W1D_ARMS.json", "w"))
print("W1D_ARMS", out)
