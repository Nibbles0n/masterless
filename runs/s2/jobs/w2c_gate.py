"""Wave 2c gate W2c-G (STAGE2_PLAN.md, Wave 2c), by script on the runtime before any full run.

usage: python w2c_gate.py start OUT VERSIONS_EXIT   versions and GPU (w2b_versions.py's exit code), the GPTQ start's
                                                     exam is exactly 682 / 1,319
       python w2c_gate.py smoke OUT                 (c2c) and (d2c), 3 RL steps each from the start: at step 0 no more
                                                     than 0.01% of 4-bit values differ from the GPTQ start (and none at
                                                     all, so none in a clipped block), and the share of values changed
                                                     at each of steps 1-3 is within 3x of P5's own arm (seed 1)
Prints one line per check and a last line ending in PASS or FAIL; exits 0 only on PASS."""
import json
import os
import sys

P5_CHANGED = {"c2c": [0.00226, 0.00169, 0.00164],  # P5 (c) ticker seed 1, steps 1-3 (runs/paper/P5)
              "d2c": [0.0016, 0.00064, 0.00048]}    # P5 (d) fp32 master copy seed 1
SMOKE = {"c2c": "s2g_ticker_muon_c8_fp8_gptq_vllm_s1_smoke.json", "d2c": "s2g_copy4_muon_fp8_gptq_vllm_s1_smoke.json"}

mode, out = sys.argv[1], sys.argv[2]
ok, lines = True, []


def check(cond, msg):
    global ok
    ok &= bool(cond)
    lines.append(f"  {'ok  ' if cond else 'FAIL'} {msg}")


if mode == "start":
    check(sys.argv[3] == "0", "versions and GPU as Wave 2b (gate_versions.json)")
    try:
        g = json.load(open(f"{out}/gptq_start.json"))
        n = sum(int(c) for c in g["gptq_f8"]["correct"])
        check(n == 682, f"GPTQ start exam {n} / 1319 (want 682, as Wave 2b)")
        lo = g["gptq_info"].get("leftover", {})
        lines.append(f"  info leftovers: {json.dumps(lo)}")
    except Exception as e:
        check(False, f"no GPTQ start exam ({e!r})")
else:
    for arm, f in SMOKE.items():
        try:
            r = json.load(open(f"{out}/smoke/{f}"))
        except Exception as e:
            check(False, f"{arm}: no smoke run ({e!r})")
            continue
        moved, total = r.get("start_values_moved"), r.get("start_values")
        check(moved is not None and total and moved == 0,
              f"{arm}: step 0 values moved from the GPTQ start {moved} of {total} (want 0; at most 0.01% and none in "
              f"a clipped block)")
        ch = [x.get("changed") for x in r["train"]]
        for i, (c, ref) in enumerate(zip(ch, P5_CHANGED[arm])):
            check(c is not None and ref / 3 <= c <= 3 * ref,
                  f"{arm}: step {i + 1} share changed {c} (P5 {ref}; want {ref / 3:.6f} .. {3 * ref:.6f})")
        check(len(ch) == 3, f"{arm}: {len(ch)} steps logged (want 3)")
        lines.append(f"  info {arm}: carry violations at start {r.get('start_carry_violations')}, per step "
                     f"{[x.get('carry_violations') for x in r['train']]}, start_requant_codes_changed "
                     f"{r.get('start_requant_codes_changed')}")
print("\n".join(lines))
print(f"GATE W2c-G {mode}: {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
