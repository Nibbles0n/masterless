"""Compare two runs' logged numbers (all fields but script name and timings). Usage: compare.py DIR_A DIR_B"""
import glob, json, os, sys
A, B = sys.argv[1:3]
SKIP = {"script", "wall_s", "tok_per_s", "mem_gb"}
def clean(x):
    if isinstance(x, dict): return {k: clean(v) for k, v in x.items() if k not in SKIP}
    if isinstance(x, list): return [clean(v) for v in x]
    return x
ok = True
for fa in sorted(glob.glob(f"{A}/*.json")):
    fb = os.path.join(B, os.path.basename(fa))
    ja, jb = clean(json.load(open(fa))), clean(json.load(open(fb)))
    la = [clean(json.loads(l)) for l in open(fa[:-5] + ".jsonl")]
    lb = [clean(json.loads(l)) for l in open(fb[:-5] + ".jsonl")]
    same = ja == jb and la == lb
    ok &= same
    print(os.path.basename(fa), "identical" if same else "DIFFERENT", f"({len(la)} log lines)")
print("ALL IDENTICAL" if ok else "MISMATCH")
