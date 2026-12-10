"""Wave 3 CPU check of s3d_rl.py (runs/s3/W3/check/cpu_runs.sh): writes runs/s3/W3/check/cpu_check.json.
  same_as_s3c:   s3d with state saving (d) gives s3c's numbers bit for bit (per-step state hashes, step numbers, weights)
  resume_exact:  a run killed after step 2 and started again (r) resumes at step 2 and ends bit for bit as d
  nan_guard:     with step 3's loss made NaN (n), the run stops at step 3, does not apply that step, and its saved
                 weights are bit for bit those of a 2-step run (two)"""
import glob
import json
import os
import sys

import torch

O = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("loss", "grad_norm", "changed", "update_rms", "reward")


def stem(d, arm):
    f = glob.glob(f"{O}/{d}/{arm}/s3*_{arm}_*.jsonl")
    assert len(f) == 1, (d, arm, f)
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


out = {}
for arm in ("ticker", "copy4", "float"):
    c, d, r, n, two = (stem(x, arm) for x in ("c", "d", "r", "n", "two"))
    rr = all_rows(r)
    resume_rows = [x for x in rr if x.get("kind") == "resume"]
    nr = all_rows(n)
    nsum = json.load(open(n + ".json"))
    out[arm] = dict(
        same_as_s3c=same_rows(rows(c), rows(d)) and same_weights(c, d),
        resume_exact=same_rows(rows(d), rows(r)) and same_weights(d, r) and len(resume_rows) == 1
        and resume_rows[0]["step"] == 2,
        resume_row=resume_rows[0] if resume_rows else None,
        state_saves=[x for x in all_rows(d) if x.get("kind") == "state_saved"],
        nan_guard=any(x.get("kind") == "nonfinite" and x["step"] == 3 for x in nr) and nsum["stopped_nonfinite"]
        and len(rows(n)) == 3 and same_rows(rows(two), rows(n)[:2]) and same_weights(two, n),
    )
out["all_pass"] = all(out[a][k] for a in ("ticker", "copy4", "float") for k in ("same_as_s3c", "resume_exact", "nan_guard"))
json.dump(out, open(os.path.join(HERE, "cpu_check.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
sys.exit(0 if out["all_pass"] else 1)
