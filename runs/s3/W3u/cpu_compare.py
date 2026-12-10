"""W3u CPU check: compares the runs of cpu_runs.sh and writes runs/s3/W3u/cpu_check.json.
W3u-E (a): s3c with --bucket 0 (weight cache only) gives s3b's numbers bit for bit (per-step state hashes of weights,
carry, momentum, master; step numbers; the saved weights), for ticker and copy4; the float arm too (no cache there).
W3u-E (b): s3c with --bucket 64 (cache + padded fixed shapes): how far its numbers are from s3b's."""
import glob
import json
import os
import sys

import torch

O = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("loss", "grad_norm", "changed", "update_rms", "reward")


def stem(d, arm):
    f = [x for x in glob.glob(f"{O}/{d}/s3*_{arm}_*.jsonl")]
    assert len(f) == 1, (d, arm, f)
    return f[0][:-6]


def rows(s):
    return [r for r in map(json.loads, open(s + ".jsonl")) if "loss" in r and r.get("kind") != "eval"]


def bits(t):
    return (t.float() + 0.0).view(torch.int32)


def compare(a, b):
    ra, rb = rows(a), rows(b)
    A, B = torch.load(a + ".pt"), torch.load(b + ".pt")
    same_w = set(A) == set(B) and all(torch.equal(bits(A[k]), bits(B[k])) for k in A)
    rel = max(float((A[k].float() - B[k].float()).norm() / (A[k].float().norm() + 1e-30)) for k in A)
    return dict(steps=(len(ra), len(rb)),
                hashes_equal=len(ra) == len(rb) and all(x.get("hash") == y.get("hash") for x, y in zip(ra, rb)),
                step_numbers_equal=all(x.get(k) == y.get(k) for x, y in zip(ra, rb) for k in KEYS),
                weights_bits_equal=same_w, weights_max_rel_diff=rel,
                loss=[(x["loss"], y["loss"]) for x, y in zip(ra, rb)],
                changed=[(x.get("changed"), y.get("changed")) for x, y in zip(ra, rb)],
                c_rows=[{k: y.get(k) for k in ("micro_batches", "pad_tokens")} for y in rb])


out = {}
for arm in ("ticker", "copy4", "float"):
    b = stem("b", arm)
    out[arm] = {"cache_only": compare(b, stem("c0", arm)), "cache_and_buckets": compare(b, stem("c64", arm))}
    h = json.load(open(stem("c64", arm) + ".json"))
    out[arm]["warm"] = dict(warmup_s=h.get("warmup_s"), shapes=len(h.get("warm_shapes") or []))
ok = all(out[a]["cache_only"][k] for a in out for k in ("hashes_equal", "step_numbers_equal", "weights_bits_equal"))
out["W3u_E_a_cache_bits_equal"] = ok
json.dump(out, open(os.path.join(HERE, "cpu_check.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
