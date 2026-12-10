"""W3s2 CPU check of s3e_rl.py (runs/s3/W3/check/cpu_runs_e.sh): writes runs/s3/W3/check/cpu_check_e.json.
  resume_exact_vs_s3d: s3e killed after step 2 and started again (copy4 with --offload) resumes at step 2 and ends bit
                       for bit as s3d's uninterrupted run d (per-step rows and state hashes, saved weights).
  offload_header:      copy4's header says offload true; the others false.
Not re-checked here (unchanged code, passed in cpu_check.json): s3d = s3c, and the NaN guard."""
import glob
import json
import os
import sys

import torch

O, D = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("loss", "grad_norm", "changed", "update_rms", "reward")


def stem(base, d, arm):
    f = glob.glob(f"{base}/{d}/{arm}/s3*_{arm}_*.jsonl")
    assert len(f) == 1, (base, d, arm, f)
    return f[0][:-6]


def all_rows(s):
    return [json.loads(l) for l in open(s + ".jsonl") if l.strip()]


def rows(s):
    return [r for r in all_rows(s) if "loss" in r and r.get("kind") is None]


def bits(t):
    return (t.float() + 0.0).view(torch.int32)


def same_weights(a, b):
    A, B = torch.load(a + ".pt"), torch.load(b + ".pt")
    return set(A) == set(B) and all(torch.equal(bits(A[k]), bits(B[k])) for k in A)


def same_rows(ra, rb):
    return (len(ra) == len(rb) and all(x.get("hash") == y.get("hash") for x, y in zip(ra, rb))
            and all(x.get(k) == y.get(k) for x, y in zip(ra, rb) for k in KEYS))


def header(log):
    for l in open(log):
        if l.startswith('{"study"'):
            return json.loads(l)


out = {}
for arm in ("ticker", "copy4", "float"):
    d, r = stem(D, "d", arm), stem(O, "r", arm)
    rr = all_rows(r)
    res = [x for x in rr if x.get("kind") == "resume"]
    hs = [header(os.path.join(O, f"{p}_{arm}.log")) for p in ("r1", "r2")]
    out[arm] = dict(
        resume_exact_vs_s3d=same_rows(rows(d), rows(r)) and same_weights(d, r) and len(res) == 1 and res[0]["step"] == 2,
        steps=[x.get("step") for x in rows(r)],
        resume_row=res[0] if res else None,
        offload_header=all(h is not None and h.get("offload") == (arm == "copy4") and h.get("script") == "s3e_rl.py"
                           for h in hs),
    )
out["all_pass"] = all(out[a][k] for a in ("ticker", "copy4", "float") for k in ("resume_exact_vs_s3d", "offload_header"))
json.dump(out, open(os.path.join(HERE, "cpu_check_e.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
sys.exit(0 if out["all_pass"] else 1)
