# W3s2 (STAGE2_PLAN.md): s3e_rl.py's --offload for copy4, checked on the optimizer alone in seconds instead of the slow
# full-model CPU check (cpu_runs_e.sh, stopped on 2026-12-09: 15 minutes of warm-up per run on this CPU, and two runs
# killed for lack of main memory). Two PackedOpt copies (copy4: fp32 master and momentum) on the same random 4-bit
# matrices, one fused group of two and one single matrix, weight decay on, the same random gradients for 5 steps:
# offload off vs on must end with equal bits in the codes, block scales, matrix scales, master and momentum, and with
# --offload the master and momentum must live in main memory. Runs on a GPU when there is one (the real case: pinned
# main memory, copies to and from the GPU), else on the CPU.
#   python runs/s3/W3/check/offload_unit.py [OUT_JSON]
import json, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../.."))
import s3e_rl as s  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
shapes = [(256, 512), (128, 512), (512, 256)]  # the first two form one fused group


def build(offload):
    torch.manual_seed(0)
    mods = [s.PackedLinear(o, i, None, dev) for o, i in shapes]
    w = {m: torch.randn(m.shape, device=dev) * 0.02 for m in mods}
    opt = s.PackedOpt(mods, lr=3e-3, gen=torch.Generator(device=dev).manual_seed(1), ticker=False, weight_decay=0.1)
    opt.groups = [mods[:2], mods[2:]]
    opt.offload = offload
    opt.init_storage(lambda m: w[m])
    return mods, opt


def run(offload):
    mods, opt = build(offload)
    opt.codes0 = [m.codes.clone() for m in mods]
    gr = torch.Generator(device=dev).manual_seed(2)
    for _ in range(5):
        for m in mods:
            m.grad = torch.randn(m.shape, device=dev, generator=gr).to(torch.bfloat16)
        opt.step()
        opt.zero_grad()
    return mods, opt


t = time.time()
(ma, oa), (mb, ob) = run(False), run(True)
eq = lambda a, b: bool(torch.equal(a.cpu().view(torch.uint8) if a.dtype == torch.float8_e4m3fn else a.cpu(),  # noqa: E731
                                   b.cpu().view(torch.uint8) if b.dtype == torch.float8_e4m3fn else b.cpu()))
res = dict(device=dev, steps=5,
           codes_equal=all(eq(a.codes, b.codes) for a, b in zip(ma, mb)),
           block_scales_equal=all(eq(a.r8, b.r8) for a, b in zip(ma, mb)),
           matrix_scales_equal=all(eq(a.g, b.g) for a, b in zip(ma, mb)),
           master_equal=all(eq(oa.state[a]["master"], ob.state[b]["master"]) for a, b in zip(ma, mb)),
           momentum_equal=all(eq(oa.state[a]["momentum"], ob.state[b]["momentum"]) for a, b in zip(ma, mb)),
           offload_in_main_memory=all(ob.state[b][k].device.type == "cpu" for b in mb for k in ("master", "momentum")),
           pinned=(all(ob.state[b][k].is_pinned() for b in mb for k in ("master", "momentum")) if dev == "cuda" else None),
           codes_changed_share=round(sum(int((a.codes != c).sum()) for a, c in zip(ma, oa.codes0)) /
                                     sum(a.codes.numel() for a in ma), 4),
           fused_g_equal=oa.fused_g_equal() and ob.fused_g_equal(),
           gpu_state_bytes_off=oa.held_bytes(gpu_only=True)[0], gpu_state_bytes_on=ob.held_bytes(gpu_only=True)[0],
           seconds=round(time.time() - t, 2))
res["all_pass"] = res["codes_changed_share"] > 0 and all(res[k] for k in ("codes_equal", "block_scales_equal", "matrix_scales_equal", "master_equal",
                                       "momentum_equal", "offload_in_main_memory", "fused_g_equal")) \
    and res["pinned"] is not False and res["gpu_state_bytes_on"] < res["gpu_state_bytes_off"] if dev == "cuda" else \
    res["codes_changed_share"] > 0 and all(res[k] for k in ("codes_equal", "block_scales_equal", "matrix_scales_equal", "master_equal", "momentum_equal",
                         "offload_in_main_memory", "fused_g_equal"))
print(json.dumps(res, indent=1))
if len(sys.argv) > 1:
    json.dump(res, open(sys.argv[1], "w"), indent=1)
sys.exit(0 if res["all_pass"] else 1)
