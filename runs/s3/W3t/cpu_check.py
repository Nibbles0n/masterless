"""W3t CPU check of s3b_rl.py before the GPU run (a tiny random Qwen3.5 with the real tokenizer; no vLLM on the CPU).

  python runs/s3/W3t/cpu_check.py TINY_DIR SCRATCH_DIR
TINY_DIR: made by runs/s3/check/mk_tiny.py. Checks:
  (a) the NVFP4 checkpoint s3b writes for vLLM holds byte for byte the trainer's start (to_modelopt of the packed codes
      after PackedOpt.init_storage with fused groups), and reads back to the same values;
  (b) every fused group has one g, and a matrix alone keeps s3_rl.py's own g;
  (c) with every matrix alone in its group, s3b's PackedOpt gives bit for bit s3_rl.py's (start and 3 steps, ticker
      and copy4: codes, block scales, g, carry, momentum, master).
Writes cpu_check.json next to this file."""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))
import s3_rl as A  # noqa: E402
import s3b_rl as B  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

tiny, scratch = sys.argv[1], sys.argv[2]
torch.manual_seed(0)
torch.set_num_threads(2)
out = {}

model = AutoModelForCausalLM.from_pretrained(tiny, dtype=torch.float32)
W = {n: p.detach().clone() for n, p in model.named_parameters() if B.is_decoder_matrix(n, p)}
names = list(W)


def packed_set(mod):
    return {n: mod.PackedLinear(W[n].size(0), W[n].size(1), None, "cpu") for n in names}


# (a), (b): the checkpoint and the trainer's start
mats_ck, info = B.write_nvfp4_checkpoint(tiny, os.path.join(scratch, "nvfp4"), "cpu")
ck_t = {}
for f in sorted(os.listdir(os.path.join(scratch, "nvfp4"))):
    if f.endswith(".safetensors"):
        with safe_open(os.path.join(scratch, "nvfp4", f), "pt") as fh:
            for k in fh.keys():
                ck_t[k] = fh.get_tensor(k)
# the tiny model was saved from the text-only class, so its names lack the real checkpoint's "language_model."
ck = {n: n if n in ck_t else B.ckpt_name(n) for n in names}
out["write_info"] = info
out["ckpt_matrices_equal_trainer"] = sorted(mats_ck) == sorted(ck[n] for n in names)  # file order is alphabetical
pl = packed_set(B)
opt = B.PackedOpt([pl[n] for n in names], lr=4e-5, gen=torch.Generator().manual_seed(1), ticker=True)
by_ck = {ck[n]: pl[n] for n in names}
opt.groups = [[by_ck[c] for c in g] for g in B.fused_groups(list(by_ck))]
opt.init_storage(lambda m: W[next(n for n in names if pl[n] is m)].clone())
out["groups"] = [len(g) for g in opt.groups]
out["fused_g_equal"] = opt.fused_g_equal()
bad, readback = 0, 0.0
for n in names:
    m, c = pl[n], ck[n]
    w, ws, g = B.to_modelopt(m.codes, m.r8, m.g, m.shape)
    base = c[:-len(".weight")]
    same = (torch.equal(w, ck_t[c]) and torch.equal(ws.view(torch.uint8), ck_t[base + ".weight_scale"].view(torch.uint8))
            and torch.equal(g, ck_t[base + ".weight_scale_2"]))
    bad += not same
    readback = max(readback, float((B.modelopt_dense(w, ws, g) - m.dense()).abs().max()))
out["ckpt_bytes_equal_trainer_start"] = bad == 0
out["ckpt_readback_max_err"] = readback
alone_same = True
for g in opt.groups:
    if len(g) == 1:
        n = next(x for x in names if pl[x] is g[0])
        _, _, g_own, _ = A.quant_f8_parts(W[n])
        alone_same &= bool(g[0].g == g_own)
out["alone_keeps_own_g"] = alone_same
other = sorted(k for k in ck_t if not any(k.startswith(ck[n][:-len(".weight")] + ".") for n in names))
sd = {(n if n in ck_t else B.ckpt_name(n)): p for n, p in model.named_parameters()}
out["other_tensors_unchanged"] = all(torch.equal(ck_t[k].float(), sd[k].float()) for k in other if k in sd)
out["other_tensors"] = len(other)


# (c): singleton groups = s3_rl.py, ticker and copy4, start and 3 steps with the same gradients
def run(mod, ticker):
    p = packed_set(mod)
    o = mod.PackedOpt([p[n] for n in names], lr=4e-5, gen=torch.Generator().manual_seed(7), ticker=ticker)
    o.init_storage(lambda m: W[next(n for n in names if p[n] is m)].clone())
    gg = torch.Generator().manual_seed(3)
    for _ in range(3):
        for n in names:
            p[n].grad = torch.randn(p[n].shape, generator=gg) * 1e-2
        o.step()
        o.zero_grad()
    return p, o


def state_bytes(p, o):
    t = []
    for n in names:
        m = p[n]
        t += [m.codes, m.r8.view(torch.uint8), m.g.reshape(1)]
        t += [v for v in o.state[m].values() if torch.is_tensor(v)]
    return t


for arm, ticker in (("ticker", True), ("copy4", False)):
    pa, oa = run(A, ticker)
    pb, ob = run(B, ticker)
    ta, tb = state_bytes(pa, oa), state_bytes(pb, ob)
    out[f"singleton_equals_s3_rl_{arm}"] = len(ta) == len(tb) and all(
        x.dtype == y.dtype and torch.equal(x.view(-1).view(torch.uint8) if x.dtype.is_floating_point else x,
                                           y.view(-1).view(torch.uint8) if y.dtype.is_floating_point else y)
        for x, y in zip(ta, tb))
    out[f"singleton_changed_{arm}"] = oa.read()[0]

ok = all(out[k] for k in ("ckpt_matrices_equal_trainer", "fused_g_equal", "ckpt_bytes_equal_trainer_start",
                          "alone_keeps_own_g", "other_tensors_unchanged", "singleton_equals_s3_rl_ticker",
                          "singleton_equals_s3_rl_copy4")) and out["ckpt_readback_max_err"] == 0.0
out["all_ok"] = ok
json.dump(out, open(os.path.join(HERE, "cpu_check.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
sys.exit(0 if ok else 1)
