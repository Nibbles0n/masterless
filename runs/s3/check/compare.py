"""Bit-for-bit comparison of the CPU runs: old script (s2h) vs new script (s3) with fp32 storage vs s3 packed."""
import json, sys, torch, glob, os
M = sys.argv[1]
def rows(stem):
    R = [json.loads(l) for l in open(stem + ".jsonl")]
    return [r for r in R if r.get("kind") != "eval" and "loss" in r]
def same_pt(a, b):
    A, B = torch.load(a + ".pt"), torch.load(b + ".pt")
    if set(A) != set(B): return False, f"keys differ {len(A)} vs {len(B)}"
    bits = lambda t: (t.float() + 0.0).view(torch.int32)  # bit patterns, -0 folded into +0
    bad = [k for k in A if not torch.equal(bits(A[k]), bits(B[k]))]
    nz = sum(int(((A[k].view(torch.int32) != B[k].view(torch.int32)) & (A[k] == 0)).sum()) for k in A if A[k].dtype == torch.float32)
    return not bad, f"{len(A)} tensors, {sum(v.numel() for v in A.values())} values, {len(bad)} tensors differ in any bit; +0/-0 only: {nz}" + (f" (e.g. {bad[0]})" if bad else "")
def same_rows(a, b, keys=("loss", "grad_norm", "changed", "update_rms", "reward")):
    ra, rb = rows(a), rows(b)
    if len(ra) != len(rb): return False, f"{len(ra)} vs {len(rb)} steps"
    bad = [(r["step"], k) for r, s in zip(ra, rb) for k in keys if r.get(k) != s.get(k)]
    return not bad, f"{len(ra)} steps x {len(keys)} numbers, {len(bad)} differ" + (f" {bad[:3]}" if bad else "")
def same_hash(a, b):
    ra, rb = rows(a), rows(b)
    bad = [r["step"] for r, s in zip(ra, rb) if r["hash"] != s["hash"]]
    return not bad and len(ra) == len(rb), f"{len(ra)} steps x 4 hashes, steps differing: {bad}"
O, N = f"{M}/o_old", f"{M}/" + (sys.argv[2] if len(sys.argv) > 2 else "o_s3")
cases = []
for arm in ("ticker", "copy4"):
    cb = "_c8" if arm == "ticker" else ""
    for tag, start in (("", "rtn"), ("_g", "gptq")):
        cases.append((arm, start, f"{O}/s2h_{arm}_muon{cb}_fp8_{start}_hf_s1{tag}", f"{N}/s3_{arm}_muon{cb}_fp8_{start}_st32_hf_s1{tag}", f"{N}/s3_{arm}_muon{cb}_fp8_{start}_hf_s1{tag}"))
out = []
for arm, start, old, s32, pk in cases:
    for name, fn, a, b in (("s2h vs s3 fp32: weights file", same_pt, old, s32), ("s2h vs s3 fp32: step numbers", same_rows, old, s32),
                           ("s3 fp32 vs s3 packed: state hashes", same_hash, s32, pk), ("s3 fp32 vs s3 packed: weights file", same_pt, s32, pk),
                           ("s2h vs s3 packed: step numbers", same_rows, old, pk), ("s2h vs s3 packed: weights file", same_pt, old, pk)):
        if not (os.path.exists(a + ".jsonl") and os.path.exists(b + ".jsonl")):
            out.append((arm, start, name, None, "not run")); continue
        ok, msg = fn(a, b); out.append((arm, start, name, ok, msg))
fl_old = glob.glob(f"{O}/s2h_float_*.jsonl"); fl_new = glob.glob(f"{N}/s3_float_*.jsonl")
if fl_old and fl_new:
    a, b = fl_old[0][:-6], fl_new[0][:-6]
    for name, fn in (("s2h vs s3: weights file", same_pt), ("s2h vs s3: step numbers", same_rows)):
        ok, msg = fn(a, b); out.append(("float", "bf16", name, ok, msg))
for r in out: print(f"{'PASS' if r[3] else ('----' if r[3] is None else 'FAIL')}  {r[0]:6s} {r[1]:4s}  {r[2]:38s} {r[4]}")
json.dump([dict(arm=a, start=s, check=n, same=o, detail=m) for a, s, n, o, m in out], open(f"{N}/compare.json", "w"), indent=1)
