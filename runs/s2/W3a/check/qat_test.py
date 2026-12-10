"""W3a amendment, item 1: prove the master-copy arms are true QAT. For each arm, on a small model, every step:
  - every weight matrix the forward pass multiplies by is the master rounded to the 4-bit grid (E2M1 codes times FP8
    block scales recomputed from the master), checked by recording the weights handed to F.linear; a code may be off
    the grid only by fp32 rounding of code x scale (tolerance 1e-4, as the script's own grid check);
  - the gradient reaches the master and equals the gradient of the 4-bit weights (straight-through);
  - after the optimizer step the master has moved and is still in its own format.

Usage: python -I qat_test.py REPO_DIR
"""
import sys

sys.path.insert(0, sys.argv[1])
import torch  # noqa: E402
import s2f_gpt2 as S  # noqa: E402

ARMS = ("q4_float_copy_f8", "q4_float_copy_m8_f8", "q4_bf16copy_m8", "q4_bf16copy_sr_m8", "q4_fp8copy_sr_m8")
STEPS, LAYERS, D, HEADS, T, B = 5, 2, 128, 2, 64, 4
E2M1 = S.E2M1.clone()
linear = S.F.linear
used = []


def recording_linear(x, w, b=None):
    if w.dim() == 2 and w.requires_grad and w.shape[0] % 16 == 0 and w.shape[1] % 16 == 0 and w.grad_fn is not None:
        w.retain_grad()
        used.append(w)
    return linear(x, w, b)


S.F.linear = recording_linear


def in_master_format(arm, w):
    if "bf16" in arm:
        return bool((w == w.to(torch.bfloat16).float()).all())
    if "fp8copy" in arm:
        return S.on_fp8_grid(w)
    return True


ok_all = True
for arm in ARMS:
    cfg = S.arm_config(arm)
    torch.manual_seed(1001)
    model = S.GPT(LAYERS, HEADS, D)
    S.init_scratch(model, torch.Generator().manual_seed(1))
    opts = S.build_optimizers(model, cfg, 0.02, 1e-3, 0.1, torch.float32, False, compile=False)
    muon = opts[0][0]
    muon.init_storage()
    model.fake4, model.f8 = cfg["fake4"], True
    gen = torch.Generator().manual_seed(0)
    res = dict(grid_dev=0.0, on_grid=True, fwd_is_q=True, max_dev=0.0, grad_ok=True, moved=True, fmt=True)
    for step in range(STEPS):
        masters = {k: w.detach().clone() for k, w in model.W.items()}
        q = {k: S.quantize_rtn_f8(w) for k, w in masters.items()}
        for k, w in masters.items():  # q is E2M1 codes times the FP8 block scales of the master
            s8, _ = S.block_scale_f8(w)
            codes = (S.blocks(q[k]) / s8).abs()
            off = (codes.unsqueeze(-1) - E2M1).abs().amin(-1).max().item()  # fp32 rounding of code x scale
            res["grid_dev"] = max(res["grid_dev"], off)
            res["on_grid"] &= off < 1e-4  # the script's own grid check (on_grid_s)
        used.clear()
        x = torch.randint(0, 50257, (B, T), generator=gen)
        y = torch.randint(0, 50257, (B, T), generator=gen)
        loss = model(x, y)
        loss.backward()
        # the forward multiplies by layer i of each stacked matrix, in order c_attn, attn_c_proj, c_fc, mlp_c_proj
        order = [(k, i) for i in range(LAYERS) for k in ("c_attn", "attn_c_proj", "c_fc", "mlp_c_proj")]
        assert len(used) == len(order), (len(used), len(order))
        for (k, i), w_eff in zip(order, used):
            dev = (w_eff.detach() - q[k][i]).abs().max().item()
            res["max_dev"] = max(res["max_dev"], dev)
            res["fwd_is_q"] &= dev == 0.0
            g_master = model.W[k].grad[i]
            res["grad_ok"] &= bool(g_master.abs().sum() > 0) and torch.equal(g_master, w_eff.grad)
        for opt, _ in opts:
            opt.step()
            opt.zero_grad(set_to_none=True)
        for k, w in model.W.items():
            res["moved"] &= bool((w.detach() != masters[k]).any())
            res["fmt"] &= in_master_format(arm, w.detach())
    ok = all(v for k, v in res.items() if k not in ("max_dev", "grid_dev"))
    ok_all &= ok
    print(f"{arm:22s} forward weights on the 4-bit grid: {res['on_grid']} (largest distance of a code from the grid {res['grid_dev']:.1e}); forward uses exactly them: "
          f"{res['fwd_is_q']} (max difference {res['max_dev']:.1e}); gradient reaches the master unchanged: "
          f"{res['grad_ok']}; master moves every step: {res['moved']}; master stays in its format: {res['fmt']}")
print("ALL PASS" if ok_all else "SOME CHECK FAILED")
