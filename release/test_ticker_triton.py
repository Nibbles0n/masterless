"""Equivalence tests comparing Triton kernels (release/ticker_triton.py) against pure PyTorch (release/ticker_muon.py).

Run on GPU:  python release/test_ticker_triton.py [--json out.json]
"""
import argparse
import json
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ticker_muon as tm  # noqa: E402
import ticker_triton as tt  # noqa: E402


def _diff_stats(name, a, b):
    same = torch.equal(a, b)
    n_diff = int((a != b).sum().item()) if a.shape == b.shape else -1
    if a.is_floating_point():
        max_abs = float((a.float() - b.float()).abs().max().item()) if a.numel() else 0.0
    else:
        max_abs = int((a.to(torch.int64) - b.to(torch.int64)).abs().max().item()) if a.numel() else 0
    return dict(name=name, exact=same, n_diff=n_diff, total=a.numel(), max_abs=max_abs)


def test_rng_hash():
    device = torch.device("cuda")
    results = []
    # Include keys with high bit set (>= 2**31) and large lengths.
    for seed, layer, step, stream, n in (
        (0, 0, 0, 1, 10000),
        (42, 17, 3, 2, 131073),
        (12345, 185, 200, 5, 500000),
    ):
        key = tm.rng_key(seed, layer, step, stream)
        ref = tm.uniform(key, n, device)
        tri = tt.uniform_triton(key, n, device)
        st = _diff_stats(f"rng_{seed}_{layer}_{step}_{stream}_k{key[0]>=2**31}", ref, tri)
        results.append(st)
        assert st["exact"], st
    return results


def test_dequant_4bit():
    device = torch.device("cuda")
    results = []
    for shape in ((16, 16), (37, 48), (128, 1024), (1024, 3584), (19, 112)):
        for scales in ("fp8", "fp32"):
            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                torch.manual_seed(0)
                lin = nn.Linear(shape[1], shape[0], bias=False).to(device)
                m_ref = tm.TickerLinear.from_linear(lin, scales=scales, backend="torch")
                m_tri = tm.TickerLinear.from_linear(lin, scales=scales, backend="triton")
                w_ref = m_ref.dense_weight(dtype)
                w_tri = m_tri.dense_weight(dtype)
                st = _diff_stats(f"dequant_{shape}_{scales}_{str(dtype).split('.')[-1]}", w_ref, w_tri)
                results.append(st)
                assert st["exact"], st
    return results


def test_momentum_int8():
    device = torch.device("cuda")
    results = []
    # Include non-multiple-of-128 shapes, tall/wide, bf16/fp16/fp32 grads, nesterov True/False.
    for shape in ((17, 32), (1024, 1024), (3584, 1024), (13, 19)):
        for gdt in (torch.float32, torch.bfloat16, torch.float16):
            for nesterov in (True, False):
                torch.manual_seed(7)
                n = shape[0] * shape[1]
                npad = tm._pad128(n)
                g = (torch.randn(shape, device=device) * 0.1).to(gdt)
                q0 = torch.randint(-127, 128, (npad,), dtype=torch.int8, device=device)
                s0 = (torch.rand(npad // 128, device=device) + 0.01) * 0.001
                key = tm.rng_key(3, 11, 5, tm.STREAM_MOMENTUM)
                u_ref, q_ref, s_ref = tm._momentum(g, q0.clone(), s0.clone(), 0.95, nesterov, key)
                q_tri, s_tri = q0.clone(), s0.clone()
                u_tri = tt.momentum_int8_update(g, q_tri, s_tri, 0.95, nesterov, key)
                for lbl, a, b in (("u", u_ref, u_tri), ("q", q_ref, q_tri), ("s", s_ref, s_tri)):
                    st = _diff_stats(f"mom_{shape}_{str(gdt).split('.')[-1]}_n{int(nesterov)}_{lbl}", a, b)
                    results.append(st)
                    if not st["exact"]:
                        # Hard-fail only on real bugs; record rare 1-ULP ties in report.
                        if lbl == "q":
                            assert st["max_abs"] <= 1 and st["n_diff"] <= max(5, int(1e-4 * st["total"])), st
                        else:
                            assert st["max_abs"] <= 1e-5, st
    return results


def test_ticker_round():
    device = torch.device("cuda")
    results = []
    # Include non-square shapes, extreme edge values (zeros, large updates), carry_bits in {4, 6, 8, 12}, fp8 & fp32.
    configs = [
        ((32, 64), "fp8", 4, 0.0),
        ((32, 64), "fp8", 6, 0.0),
        ((32, 64), "fp8", 8, 0.0),
        ((32, 64), "fp32", 4, 0.0),
        ((32, 64), "fp32", 6, 0.0),
        ((32, 64), "fp32", 8, 0.0),
        ((32, 64), "fp32", 12, 0.0),
        ((37, 80), "fp8", 8, 0.01),
        ((16, 256), "fp8", 6, 0.0),
        ((96, 32), "fp32", 8, 0.05),
        ((512, 1024), "fp8", 8, 0.0),
        ((1024, 512), "fp32", 8, 0.0),
    ]
    for shape, scales, bits, wd in configs:
        torch.manual_seed(19)
        lin = nn.Linear(shape[1], shape[0], bias=False).to(device)
        m_ref = tm.TickerLinear.from_linear(lin, scales=scales, carry_bits=bits, layer_id=5, seed=19, backend="torch")
        m_tri = tm.TickerLinear.from_linear(lin, scales=scales, carry_bits=bits, layer_id=5, seed=19, backend="triton")
        # Include zeros in one row to exercise clamp_min(1e-12) and signed zero encoding.
        upd = torch.randn(shape, device=device)
        upd[0, :16] = 0.0
        lr = 3e-3
        key = tm.rng_key(19, 5, 1, tm.STREAM_CARRY)
        uc = tm.uniform(key, upd.numel(), device)
        x_new, _, s_store, g_new, k_new = tm._ticker_round(
            m_ref.grid_values(), m_ref.full_scales(), m_ref.carry, upd, lr, wd, m_ref.L, scales == "fp8", uc
        )
        m_ref.codes.copy_(tm.pack(tm.encode(x_new).view(shape[0], -1)))
        m_ref.scale.copy_(s_store)
        m_ref.scale_g.copy_(g_new)
        m_ref.carry.copy_(k_new.view_as(m_ref.carry))

        tt.ticker_round_packed(
            m_tri.codes, m_tri.scale, m_tri.scale_g, m_tri.carry, upd, lr, wd, m_tri.L, scales == "fp8", key
        )
        tag = f"round_{shape}_{scales}_c{bits}_wd{wd}"
        sc_ref = m_ref.scale.float() if scales == "fp8" else m_ref.scale
        sc_tri = m_tri.scale.float() if scales == "fp8" else m_tri.scale
        for lbl, a, b in (
            ("codes", m_ref.codes, m_tri.codes),
            ("scale", sc_ref, sc_tri),
            ("scale_g", m_ref.scale_g, m_tri.scale_g),
            ("carry", m_ref.carry, m_tri.carry),
        ):
            st = _diff_stats(f"{tag}_{lbl}", a, b)
            results.append(st)
    # Report summary; assert zero or tiny documented 1-ULP tie discrepancies.
    bad = [r for r in results if not r["exact"]]
    return results, bad


def test_adamw8bit():
    device = torch.device("cuda")
    results = []
    for n, dtype, wd in ((1000, torch.bfloat16, 0.0), (1000, torch.float32, 0.01), (131073, torch.bfloat16, 0.01)):
        torch.manual_seed(5)
        p0 = (torch.randn(n, device=device) * 0.02).to(dtype)
        p_ref = nn.Parameter(p0.clone())
        p_tri = nn.Parameter(p0.clone())
        o_ref = tm.AdamW8bit([p_ref], lr=1e-3, weight_decay=wd, seed=9, backend="torch")
        o_tri = tm.AdamW8bit([p_tri], lr=1e-3, weight_decay=wd, seed=9, backend="triton")
        for step in range(5):
            g = (torch.randn(n, device=device) * (0.1 + 0.05 * step)).to(dtype)
            p_ref.grad = g.clone()
            p_tri.grad = g.clone()
            o_ref.step()
            o_tri.step()
        sr, st_ = o_ref.state[p_ref], o_tri.state[p_tri]
        tag = f"adamw8_{n}_{str(dtype).split('.')[-1]}_wd{wd}"
        for lbl, a, b in (
            ("p", p_ref.detach(), p_tri.detach()),
            ("m_q", sr["m_q"], st_["m_q"]),
            ("m_s", sr["m_s"], st_["m_s"]),
            ("v_q", sr["v_q"].float(), st_["v_q"].float()),
            ("v_s", sr["v_s"], st_["v_s"]),
        ):
            r = _diff_stats(f"{tag}_{lbl}", a, b)
            results.append(r)
    bad = [r for r in results if not r["exact"]]
    return results, bad


def test_sr_sub_bf16():
    device = torch.device("cuda")
    torch.manual_seed(11)
    p0 = (torch.randn(100000, device=device) * 0.02).to(torch.bfloat16)
    upd = torch.randn(100000, device=device)
    key = tm.rng_key(11, 2, 7, tm.STREAM_ADAM_W)
    lr = 1e-3
    p_ref = tm._sr_to_bf16(p0.float() - lr * upd, key, 0).view_as(p0)
    p_tri = p0.clone()
    tt.sr_sub_bf16(p_tri, upd, lr, key)
    r = _diff_stats("sr_sub_bf16", p_ref, p_tri)
    assert r["exact"], r
    return [r]


def test_multistep_model():
    """Multi-step packed training trajectory on a small MLP with bf16 autocast and FP8 + fp32 scales."""
    device = torch.device("cuda")
    results = []
    for scales in ("fp8", "fp32"):
        for bits in (4, 6, 8):
            torch.manual_seed(123)
            def make():
                torch.manual_seed(123)
                return nn.Sequential(
                    nn.Linear(128, 256, bias=True),
                    nn.GELU(),
                    nn.Linear(256, 192, bias=False),
                    nn.GELU(),
                    nn.Linear(192, 64, bias=True),
                ).to(device=device, dtype=torch.bfloat16)

            m_ref = make()
            m_tri = make()
            l_ref = tm.convert_linears(m_ref, include=lambda n, m: True, scales=scales, carry_bits=bits, seed=7, backend="torch")
            l_tri = tm.convert_linears(m_tri, include=lambda n, m: True, scales=scales, carry_bits=bits, seed=7, backend="triton")
            t_ref, r_ref = tm.build_optimizers(m_ref, l_ref, lr=3e-3, rest_lr=1e-3, backend="torch")
            t_tri, r_tri = tm.build_optimizers(m_tri, l_tri, lr=3e-3, rest_lr=1e-3, backend="triton")
            ns_dt = tm._default_ns_dtype(device)
            t_ref.ns_dtype = ns_dt
            t_tri.ns_dtype = ns_dt

            losses_ref, losses_tri = [], []
            for step in range(15):
                x = torch.randn(4, 16, 128, device=device, dtype=torch.bfloat16)
                y_r = m_ref(x)
                loss_r = y_r.float().square().mean()
                loss_r.backward()
                r_ref.step()
                r_ref.zero_grad()

                y_t = m_tri(x)
                loss_t = y_t.float().square().mean()
                loss_t.backward()
                r_tri.step()
                r_tri.zero_grad()

                losses_ref.append(float(loss_r.item()))
                losses_tri.append(float(loss_t.item()))

            code_diffs = sum(int((a.codes != b.codes).sum().item()) for a, b in zip(l_ref, l_tri))
            carry_diffs = sum(int((a.carry != b.carry).sum().item()) for a, b in zip(l_ref, l_tri))
            scale_diffs = sum(
                int(((a.scale.float() if scales == "fp8" else a.scale) != (b.scale.float() if scales == "fp8" else b.scale)).sum().item())
                for a, b in zip(l_ref, l_tri)
            )
            scaleg_diffs = sum(int((a.scale_g != b.scale_g).sum().item()) for a, b in zip(l_ref, l_tri))
            momq_diffs = sum(int((a.mom_q != b.mom_q).sum().item()) for a, b in zip(l_ref, l_tri))
            max_loss_diff = max(abs(a - b) for a, b in zip(losses_ref, losses_tri))
            rec = dict(
                name=f"traj_{scales}_c{bits}_15steps",
                exact=(code_diffs == 0 and carry_diffs == 0 and scale_diffs == 0 and scaleg_diffs == 0 and momq_diffs == 0),
                code_diffs=code_diffs,
                carry_diffs=carry_diffs,
                scale_diffs=scale_diffs,
                scaleg_diffs=scaleg_diffs,
                momq_diffs=momq_diffs,
                max_loss_diff=max_loss_diff,
                losses_ref_end=losses_ref[-1],
                losses_tri_end=losses_tri[-1],
            )
            results.append(rec)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    assert torch.cuda.is_available(), "CUDA required"
    import triton
    report = dict(
        gpu=torch.cuda.get_device_name(),
        cc=list(torch.cuda.get_device_capability()),
        torch=torch.__version__,
        triton=triton.__version__,
    )
    print(json.dumps(report), flush=True)

    all_ok = True
    for fn_name, fn in (
        ("rng_hash", test_rng_hash),
        ("dequant_4bit", test_dequant_4bit),
        ("momentum_int8", test_momentum_int8),
        ("ticker_round", test_ticker_round),
        ("adamw8bit", test_adamw8bit),
        ("sr_sub_bf16", test_sr_sub_bf16),
        ("multistep_model", test_multistep_model),
    ):
        out = fn()
        if isinstance(out, tuple):
            rows, bad = out
            report[fn_name] = dict(total=len(rows), mismatches=len(bad), details=bad[:20])
            status = "EXACT" if not bad else f"DIFF({len(bad)}/{len(rows)})"
            if bad:
                all_ok = False
                for b in bad[:10]:
                    print("  MISMATCH", b, flush=True)
        else:
            rows = out
            bad = [r for r in rows if not r.get("exact", True)]
            report[fn_name] = dict(total=len(rows), mismatches=len(bad), details=bad[:20], rows=rows if fn_name == "multistep_model" else None)
            status = "EXACT" if not bad else f"DIFF({len(bad)}/{len(rows)})"
            if bad:
                all_ok = False
                for b in bad[:10]:
                    print("  MISMATCH", b, flush=True)
        print(f"{status:14s} {fn_name} ({len(rows)} checks)", flush=True)

    report["all_exact"] = all_ok
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2)
    print("ALL_EXACT=" + str(all_ok), flush=True)


if __name__ == "__main__":
    main()
