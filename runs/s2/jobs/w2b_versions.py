"""Wave 2b gate, setup half: are the installed versions the pinned list (STAGE2_PLAN.md, Wave 2b) and is the GPU
P5's type? Prints one JSON line; exits 0 if everything matches, 1 otherwise."""
import importlib.metadata as m
import json
import sys

import torch

WANT = {"torch": "2.13.0+cu130", "vllm": "0.32.0", "transformers": "5.19.0", "flash-linear-attention": "0.6.0",
        "fla-core": "0.6.0"}
GPU = "NVIDIA A100-SXM4-40GB"


def ver(name):
    if name == "torch":
        return torch.__version__
    try:
        return m.version(name)
    except m.PackageNotFoundError:
        return None


got = {k: ver(k) for k in WANT}
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
import fla  # noqa: E402  (what p5_rl.py / s2_rl.py record as "fla")
ok = got == WANT and gpu == GPU and getattr(fla, "__version__", None) == WANT["flash-linear-attention"]
print(json.dumps(dict(want=WANT, got=got, gpu=gpu, fla_module=getattr(fla, "__version__", None), versions_ok=ok)))
sys.exit(0 if ok else 1)
