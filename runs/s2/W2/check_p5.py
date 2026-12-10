"""Wave 2 check: s2_rl.py --scales fp32 (round-to-nearest start) against p5_rl.py, same arguments.
Usage: python check_p5.py P5_STEM S2_STEM   (stems without .jsonl/.pt). Exits 0 if every logged number (timings and
memory aside) and every saved tensor is bit-for-bit equal."""
import json
import sys

import torch

SKIP = {"gen_s", "train_s", "opt_sync_s", "step_s", "eval_s", "mem_gb"}


def rows(stem):
    return [{k: v for k, v in json.loads(line).items() if k not in SKIP} for line in open(stem + ".jsonl")]


a, b = sys.argv[1], sys.argv[2]
ra, rb = rows(a), rows(b)
same_rows = ra == rb
diff = [(x, y) for x, y in zip(ra, rb) if x != y][:2]
ta, tb = torch.load(a + ".pt"), torch.load(b + ".pt")
bad = [n for n in ta if n not in tb or not torch.equal(ta[n], tb[n])] + [n for n in tb if n not in ta]
ok = same_rows and len(ra) == len(rb) and not bad and len(ta) > 0
print(json.dumps(dict(p5=a, s2=b, logged_rows=len(ra), rows_equal=same_rows, tensors=len(ta), tensors_differ=len(bad),
                      first_bad=bad[:3], first_row_diff=diff, bit_for_bit=ok)))
sys.exit(0 if ok else 1)
