"""Wave 2d gate W2d-G (STAGE2_PLAN.md, Wave 2d), by script on the runtime before any full run. A copy of w2c_gate.py
with the smoke test of Wave 2d.

usage: python w2d_gate.py start OUT VERSIONS_EXIT   versions and GPU (w2b_versions.py's exit code), the GPTQ start's
                                                     exam is exactly 682 / 1,319 (as w2c_gate.py)
       python w2d_gate.py smoke OUT                 (c2d) and (d2d), 10 RL steps each from the start: at step 0 no
                                                     4-bit value differs from the GPTQ start; the share of values
                                                     changed at step 5 is at least a tenth of P5's own arm at step 5
                                                     (the tripwire); the mean share over steps 6-10 is within 3x of
                                                     P5's own arm over steps 6-10
Prints one line per check and a last line ending in PASS or FAIL; exits 0 only on PASS.

P5's numbers, from runs/paper/P5/p5_ticker_muon_c8_vllm_s1_lr4e-5.json and p5_copy4_muon_vllm_s1_lr4e-5.json
("changed" of train rows 5 and 6-10; computed 2026-12-05, before any Wave 2d run)."""
import json
import sys

P5 = {"c2d": dict(step5=0.00147955, mean6_10=0.00137124),   # P5 (c) ticker, seed 1
      "d2d": dict(step5=0.00038321, mean6_10=0.00034310)}   # P5 (d) fp32 master copy, seed 1
SMOKE = {"c2d": "s2h_ticker_muon_c8_fp8_gptq_vllm_s1_smoke.json", "d2d": "s2h_copy4_muon_fp8_gptq_vllm_s1_smoke.json"}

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
        lines.append(f"  info leftovers: {json.dumps(g['gptq_info'].get('leftover', {}))}")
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
              f"{arm}: step 0 values moved from the GPTQ start {moved} of {total} (want 0)")
        ch = [x.get("changed") for x in r["train"]]  # None: a step with no update (every answer scored the same)
        check(len(ch) == 10 and not r.get("tripped"),
              f"{arm}: {len(ch)} steps logged, tripped {r.get('tripped')} (want 10 steps, not tripped)")
        ref = P5[arm]
        c5 = ch[4] if len(ch) >= 5 else None
        check(c5 is None and len(ch) >= 5 or c5 is not None and c5 >= ref["step5"] / 10,
              f"{arm}: step 5 share changed {c5} (tripwire: want >= {ref['step5'] / 10:.7f}, a tenth of P5's "
              f"{ref['step5']}; None = no update at step 5, not checked)")
        late = [c for c in ch[5:10] if c is not None]
        if len(late) >= 3:
            m = sum(late) / len(late)
            lo, hi = ref["mean6_10"] / 3, 3 * ref["mean6_10"]
            check(lo <= m <= hi, f"{arm}: mean share changed over steps 6-10 {m:.7f} ({len(late)} steps with an "
                                 f"update; P5 {ref['mean6_10']}; want {lo:.7f} .. {hi:.7f})")
        else:
            check(False, f"{arm}: fewer than 3 of steps 6-10 had an update")
        lines.append(f"  info {arm}: per step {ch}; start: re-rounded share {r.get('start_requant_codes_changed')}, "
                     f"carry ties {r.get('start_carry_ties')}, carry violations {r.get('start_carry_violations')}, "
                     f"leftover trimmed {r.get('start_leftover_trimmed')}")
print("\n".join(lines))
print(f"GATE W2d-G {mode}: {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
