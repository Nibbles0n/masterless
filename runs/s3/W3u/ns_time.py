"""W3u (E): the optimizer's Newton-Schulz steps (s3c_rl.py's newton_schulz, 5 steps) on random matrices of the 248
decoder-matrix shapes of Qwen3.5-4B, timed for one optimizer step in fp32 (as the runs), TF32 and bf16, with how far
the TF32 and bf16 results land from fp32 (relative Frobenius distance, mean and largest over the matrices).
Usage (GPU): python runs/s3/W3u/ns_time.py OUT_JSON"""
import glob
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import s3c_rl as C  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from safetensors import safe_open  # noqa: E402


def ns_bf16(G, steps=5):
    """newton_schulz with X held in bf16 (as Keller Jordan's Muon)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    tall = X.size(0) > X.size(1)
    if tall:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return (X.T if tall else X).float()


snap = snapshot_download("Qwen/Qwen3.5-4B", allow_patterns=["*.safetensors", "*.json"])
shapes = []
for f in sorted(glob.glob(os.path.join(snap, "*.safetensors"))):
    with safe_open(f, "pt") as fh:
        shapes += [(n, fh.get_slice(n).get_shape()) for n in fh.keys()]
mats = C.ckpt_decoder_matrices(shapes)
shape = dict(shapes)
gen = torch.Generator("cuda").manual_seed(0)
Gs = [torch.randn(shape[n], device="cuda", generator=gen) for n in mats]


def run(mode):
    torch.backends.cuda.matmul.allow_tf32 = mode == "tf32"
    fn = ns_bf16 if mode == "bf16" else C.newton_schulz
    outs = [fn(G) for G in Gs[:8]]  # warm
    torch.cuda.synchronize()
    t = time.time()
    outs = [fn(G) for G in Gs]
    torch.cuda.synchronize()
    return time.time() - t, outs


res = {}
t32, ref = run("fp32")
res["fp32"] = dict(s=round(t32, 3))
for mode in ("tf32", "bf16"):
    t, outs = run(mode)
    d = [float((o - r).norm() / r.norm()) for o, r in zip(outs, ref)]
    res[mode] = dict(s=round(t, 3), speedup=round(t32 / t, 2), rel_diff_mean=sum(d) / len(d), rel_diff_max=max(d))
    del outs
torch.backends.cuda.matmul.allow_tf32 = False
res.update(matrices=len(mats), weights=sum(G.numel() for G in Gs), gpu=torch.cuda.get_device_name(),
           note="random Gaussian matrices, not real momentum; one optimizer step = one pass over all 248")
json.dump(res, open(sys.argv[1], "w"), indent=1)
print(json.dumps(res, indent=1))
