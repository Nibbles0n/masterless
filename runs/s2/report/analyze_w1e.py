"""W1e (STAGE2_PLAN.md): ECO with Muon made fair. Reads the long runs, P1's references and the memory runs, and applies
the pass lines as written.

Usage: python -I analyze_w1e.py RUNS_W1E_DIR P1_DIR OUT_JSON
"""
import json
import math
import sys

W1E, P1, OUT = sys.argv[1:4]
SEEDS = (1, 2, 3)
HIDDEN = 84934656


def load(path):
    d = json.load(open(path + ".json"))
    rows = [json.loads(l) for l in open(path + ".jsonl")]
    ch = [r["changed4"] for r in rows if r.get("changed4") is not None]
    d["flips"] = sum(ch) / len(ch) if ch else None
    d["rows"] = rows
    return d


def mse(v):
    m = sum(v) / len(v)
    return m, (math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)) if len(v) > 1 else None)


def paired(a, b):
    """Mean and standard error of a - b over the 256 evaluation windows."""
    return mse([x - y for x, y in zip(a["final_per_window"], b["final_per_window"])])


tuned = {}
for line in open(f"{W1E}/tuned.txt"):
    w = line.split()
    if w[0] == "TUNED" and len(w) == 3:
        tuned[w[1]] = w[2]
    elif w[0] == "TUNED":  # "TUNED eco_muon_q4_rtn 0.01, eco_muon_q4 0.001": the first job's pick, rtn part only
        tuned.setdefault(w[1], w[2].rstrip(","))
lr_rtn, lr_sr = float(tuned["eco_muon_q4_rtn"]), float(tuned["eco_muon_q4"])

tick = {s: load(f"{P1}/q4_t8_m8_lr0.001_s{s}") for s in SEEDS}
fc = {s: load(f"{P1}/q4_float_copy_lr0.001_s{s}") for s in SEEDS}
rtn = {s: load(f"{W1E}/eco_muon_q4_rtn_lr{lr_rtn:g}_s{s}") for s in SEEDS}
sr = {s: load(f"{W1E}/eco_muon_q4_lr{lr_sr:g}_s{s}") for s in SEEDS}
frozen = load(f"{W1E}/q4_float_copy_lr0_s1")
p1_sr = load(f"{P1}/eco_muon_q4_lr0.001_s1_nsfp32")

out = dict(gpu=rtn[1]["gpu"], torch=rtn[1]["torch"], lr_rtn=lr_rtn, lr_sr=lr_sr, runs={}, per_seed={})
for s in SEEDS:
    out["runs"][s] = {k: dict(final=v[s]["final_val_ce"], flips=v[s]["flips"], wall_s=v[s]["wall_s"],
                              top4_blocks=v[s].get("offgrid_top4_blocks"))
                      for k, v in (("ticker", tick), ("float_copy", fc), ("eco_rtn", rtn), ("eco_sr", sr))}
    out["per_seed"][s] = dict(rtn_minus_ticker=paired(rtn[s], tick[s]), sr_minus_ticker=paired(sr[s], tick[s]),
                              rtn_minus_fc=paired(rtn[s], fc[s]), sr_minus_rtn=paired(sr[s], rtn[s]))
out["frozen"] = dict(final=frozen["final_val_ce"], flips=frozen["flips"], wall_s=frozen["wall_s"])

# Pass lines
out["W1eA"] = all(out["per_seed"][s]["rtn_minus_ticker"][0] > 2 * out["per_seed"][s]["rtn_minus_ticker"][1]
                  for s in SEEDS)
out["W1eB"] = all(out["per_seed"][s]["sr_minus_ticker"][0] > 2 * out["per_seed"][s]["sr_minus_ticker"][1]
                  for s in SEEDS)
d_frozen = abs(rtn[1]["final_val_ce"] - frozen["final_val_ce"])
d_ticker = abs(rtn[1]["final_val_ce"] - tick[1]["final_val_ce"])
out["W1eF"] = dict(rtn_minus_frozen=paired(rtn[1], frozen), rtn_minus_ticker=paired(rtn[1], tick[1]),
                   pass_=d_frozen < d_ticker)
out["sr_minus_frozen_s1"] = paired(sr[1], frozen)

# Means over seeds of the per-seed paired gaps
for k in ("rtn_minus_ticker", "sr_minus_ticker", "rtn_minus_fc", "sr_minus_rtn"):
    out[k] = mse([out["per_seed"][s][k][0] for s in SEEDS])

# Split of P1's +0.037 (seed 1): P1 ECO-Muon (random rounding, lr 1e-3) minus ticker
tot = paired(p1_sr, tick[1])
tun = paired(p1_sr, sr[1])        # tuning the learning rate
rnd = paired(sr[1], rtn[1])       # random rounding -> round to nearest
rest = paired(rtn[1], tick[1])    # what is left with a fair ECO-Muon
out["split_s1"] = dict(total=tot, tuning=tun, rounding=rnd, remaining=rest)

# Memory and step time (each run alone, 50 steps)
mem = {}
for arm, counted in (("q4_t8_m8", 2.7812), ("q4_t8_m8_f8", None), ("q4_float_copy", None)):
    d = json.load(open(f"{W1E}/mem/{arm}_lr0.001_s1.json"))
    rows = [json.loads(l) for l in open(f"{W1E}/mem/{arm}_lr0.001_s1.jsonl")]
    tr = [r for r in rows if "tok_per_s" in r]
    tps = [r["tok_per_s"] for r in tr if r["step"] >= 20]  # the first logged window includes compiling
    mem[arm] = dict(mem_gb=max(r["mem_gb"] for r in tr), tok_per_s=sum(tps) / len(tps),
                    step_s=d["tokens_per_step"] / (sum(tps) / len(tps)),
                    counted_bytes=d["state_bytes_per_weight"])
base = mem["q4_float_copy"]
for arm, m in mem.items():
    m["counted_gb_vs_copy"] = (m["counted_bytes"] - base["counted_bytes"]) * HIDDEN / 2 ** 30
    m["measured_gb_vs_copy"] = m["mem_gb"] - base["mem_gb"]
out["memory"] = mem
for k in ("runs", "per_seed"):
    out[k] = {str(s): v for s, v in out[k].items()}
json.dump(out, open(OUT, "w"), indent=1)

print("gpu", out["gpu"], out["torch"], "| tuned lr: rtn", lr_rtn, "sr", lr_sr)
for s in SEEDS:
    r = out["runs"][str(s)]
    print(f"seed {s}: " + "  ".join(f"{k} {v['final']:.5f}" for k, v in r.items()))
    print("   flips", {k: v["flips"] and f"{v['flips']:.2e}" for k, v in r.items()},
          "top4 blocks", r["eco_sr"]["top4_blocks"])
    print("   " + "  ".join(f"{k} {v[0]:+.5f}±{v[1]:.5f}" for k, v in out["per_seed"][str(s)].items()))
print("frozen", out["frozen"])
for k in ("rtn_minus_ticker", "sr_minus_ticker", "rtn_minus_fc", "sr_minus_rtn"):
    print(f"{k:18s} {out[k][0]:+.5f} ± {out[k][1]:.5f}")
f = out["W1eF"]
print(f"W1e-F: rtn-frozen {f['rtn_minus_frozen'][0]:+.5f}±{f['rtn_minus_frozen'][1]:.5f}, "
      f"rtn-ticker {f['rtn_minus_ticker'][0]:+.5f}±{f['rtn_minus_ticker'][1]:.5f}; "
      f"sr-frozen {out['sr_minus_frozen_s1'][0]:+.5f}±{out['sr_minus_frozen_s1'][1]:.5f}")
print("split s1:", {k: f"{v[0]:+.5f}±{v[1]:.5f}" for k, v in out["split_s1"].items()})
for arm, m in mem.items():
    print(arm, {k: round(v, 4) for k, v in m.items()})
print("W1e-A", "PASS" if out["W1eA"] else "FAIL", "| W1e-B", "PASS" if out["W1eB"] else "FAIL",
      "| W1e-F", "PASS" if f["pass_"] else "FAIL")
