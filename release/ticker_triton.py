"""Fused Triton kernels for release/ticker_muon.py.

Implements the exact same counter-based lowbias32 RNG, E2M1 grid rounding, FP8 (E4M3FN) / fp32 block scaling,
stochastic carry rounding, 8-bit momentum update, 4-bit dequantization, and 8-bit AdamW update as the pure-PyTorch
reference in ticker_muon.py. Keep pure PyTorch as the reference fallback.

Kernels:
  dequant_4bit           packed 4-bit codes + FP8/fp32 block scales -> bf16/fp16/fp32 dense weight
  momentum_int8_update   in-place int8 momentum lerp + optional Nesterov + lowbias32 SR -> fp32 update vector
  ticker_round_packed    fused unpack + carry + lr*upd + block scales + E2M1 round + carry SR + repack
                         (single pass for fp32 scales; two-pass with 1-float/block scratch for FP8 global scale)
  adamw8bit_step         in-place fused AdamW8bit (int8 m, FP8 sqrt(v), bf16 SR / fp32 write), zero temp buffers
  sr_sub_bf16            in-place bf16 <- SR_bf16(bf16 - lr * upd), for fair fused bf16-SR benchmarking
"""
import math

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice as _ld

    _HAS_TRITON = True
except Exception:  # noqa: BLE001
    triton = None
    tl = None
    _ld = None
    _HAS_TRITON = False

BLOCK = 16
MBLOCK = 128
FP8_MAX = 448.0

# Per-device reusable scratch buffers for FP8 two-pass ticker update (avoid per-layer allocations).
_SCRATCH = {}


def is_available(device=None):
    if not _HAS_TRITON or not torch.cuda.is_available():
        return False
    if device is not None:
        dev = torch.device(device)
        if dev.type != "cuda":
            return False
    return True


def _u32_to_i32(x):
    """Represent a Python uint32 in [0, 2^32) as a signed 32-bit int with identical bit pattern."""
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _get_fp8_scratch(device, n_blocks):
    st = _SCRATCH.get(device)
    if st is None:
        st = dict(
            exact=torch.empty(n_blocks, dtype=torch.float32, device=device),
            max_bits=torch.zeros((), dtype=torch.int32, device=device),
            new_g=torch.empty((), dtype=torch.float32, device=device),
        )
        _SCRATCH[device] = st
    elif st["exact"].numel() < n_blocks:
        st["exact"] = torch.empty(n_blocks, dtype=torch.float32, device=device)
    return st["exact"], st["max_bits"], st["new_g"]


if _HAS_TRITON:

    # ---------------------------------------------------------------- counter-based RNG (lowbias32)

    @triton.jit
    def _mix_u32(x):
        c1 = tl.full((), 0x7FEB352D, tl.uint32)
        c2 = tl.full((), -2073254261, tl.int32).to(tl.uint32, bitcast=True)  # 0x846CA68B
        x = x ^ (x >> 16)
        x = x * c1
        x = x ^ (x >> 15)
        x = x * c2
        return x ^ (x >> 16)

    @triton.jit
    def _hash_u32(idx, k0, k1):
        i = idx.to(tl.uint32)
        a = k0.to(tl.uint32, bitcast=True)
        b = k1.to(tl.uint32, bitcast=True)
        return _mix_u32(_mix_u32(i ^ a) ^ b)

    @triton.jit
    def _uniform_u32(idx, k0, k1):
        h = _hash_u32(idx, k0, k1)
        return (h >> 8).to(tl.float32) * 5.960464477539063e-08  # 2.0 ** -24

    @triton.jit
    def _sr_to_bf16_bits(w, idx, k0, k1):
        r = _hash_u32(idx, k0, k1) & tl.full((), 0xFFFF, tl.uint32)
        mask_hi = tl.full((), -65536, tl.int32).to(tl.uint32, bitcast=True)  # 0xFFFF0000
        bits = (w.to(tl.uint32, bitcast=True) + r) & mask_hi
        return bits.to(tl.float32, bitcast=True).to(tl.bfloat16)

    # ---------------------------------------------------------------- software E4M3FN (works on all SMs incl. T4 sm_75)

    @triton.jit
    def _e4m3fn_u8_to_fp32(u):
        """Exact bit-for-bit finite E4M3FN (uint8 bit pattern) -> fp32. Works on Turing sm_75+."""
        u32 = u.to(tl.uint32)
        sign = (u32 & 0x80) != 0
        e = (u32 >> 3) & 0xF
        m = u32 & 0x7
        norm_bits = ((e + 120) << 23) | (m << 20)
        norm_val = norm_bits.to(tl.float32, bitcast=True)
        sub_val = m.to(tl.float32) * 0.001953125  # 2 ** -9
        mag = tl.where(e == 0, sub_val, norm_val)
        return tl.where(sign, -mag, mag)

    @triton.jit
    def _fp32_to_e4m3fn_u8(x):
        """Exact RNE fp32 -> E4M3FN (uint8 bit pattern), saturating finite inputs >= 448.0 to 0x7E."""
        neg = x < 0.0
        ax = tl.abs(x)
        bits = ax.to(tl.uint32, bitcast=True)
        exp32 = (bits >> 23) & 0xFF
        mant32 = bits & 0x7FFFFF
        # Normal range: ax >= 2^-6 (biased exp32 >= 121).
        m3 = mant32 >> 20
        rem = mant32 & 0xFFFFF
        inc_norm = (rem > 0x80000) | ((rem == 0x80000) & ((m3 & 1) != 0))
        norm_code = (((exp32 - 120) << 3) | m3) + inc_norm.to(tl.uint32)
        # Subnormal range: 0 <= ax < 2^-6 -> scale by 2^9 = 512 and RNE to 0..8 (8 = min normal 0x08).
        s = ax * 512.0
        fl = tl.floor(s)
        frac = s - fl
        fl_u = fl.to(tl.uint32)
        inc_sub = (frac > 0.5) | ((frac == 0.5) & ((fl_u & 1) != 0))
        sub_code = fl_u + inc_sub.to(tl.uint32)
        code = tl.where(exp32 < 121, sub_code, norm_code)
        code = tl.where(ax >= 448.0, tl.full(code.shape, 0x7E, tl.uint32), code)
        code = tl.where(neg, code | 0x80, code)
        return code.to(tl.uint8)

    # ---------------------------------------------------------------- E2M1 grid helpers (pure ALU)

    @triton.jit
    def _decode_e2m1(c):
        """4-bit code (0..15) -> signed E2M1 fp32 value."""
        m = c & 7
        neg = (c & 8) != 0
        mag = tl.where(
            m <= 4,
            m.to(tl.float32) * 0.5,
            tl.where(m == 5, 3.0, tl.where(m == 6, 4.0, 6.0)),
        )
        return tl.where(neg, -mag, mag)

    @triton.jit
    def _old_gap_from_code(c, k_pos):
        """Distance to the next signed E2M1 value on the side selected by k_pos (k > 0 -> up, else down)."""
        m = c & 7
        neg = (c & 8) != 0
        g_out = tl.where(m <= 3, 0.5, tl.where(m <= 5, 1.0, 2.0))
        g_in = tl.where(m <= 4, 0.5, tl.where(m <= 6, 1.0, 2.0))
        toward_zero = k_pos == neg
        return tl.where(toward_zero, g_in, g_out)

    @triton.jit
    def _round_encode_gaps(x):
        """x in scale units (fp32) -> (x_new fp32, code uint8, gap_up fp32, gap_dn fp32)."""
        ax = tl.abs(x)
        m = (
            (ax > 0.25).to(tl.int32)
            + (ax > 0.75).to(tl.int32)
            + (ax > 1.25).to(tl.int32)
            + (ax > 1.75).to(tl.int32)
            + (ax > 2.5).to(tl.int32)
            + (ax > 3.5).to(tl.int32)
            + (ax > 5.0).to(tl.int32)
        )
        mag = tl.where(
            m <= 4,
            m.to(tl.float32) * 0.5,
            tl.where(m == 5, 3.0, tl.where(m == 6, 4.0, 6.0)),
        )
        neg = (m > 0) & (x < 0.0)
        x_new = tl.where(neg, -mag, mag)
        code = (m + tl.where(neg, 8, 0)).to(tl.uint8)
        g_out = tl.where(m <= 3, 0.5, tl.where(m <= 5, 1.0, 2.0))
        g_in = tl.where(m <= 4, 0.5, tl.where(m <= 6, 1.0, 2.0))
        gap_up = tl.where(neg, g_in, g_out)
        gap_dn = tl.where(neg, g_out, g_in)
        return x_new, code, gap_up, gap_dn

    @triton.jit
    def _pack_carry_store(
        codes_ptr, scale_ptr, carry_ptr,
        target, s_full, offs_w, offs_b, gb, gmask, wmask,
        two_L, L_f, k0, k1,
        G: tl.constexpr,
    ):
        x_new, code, gap_up, gap_dn = _round_encode_gaps(tl.div_rn(target, s_full[:, None]))
        r = tl.div_rn(_ld.sub_rn(target, _ld.mul_rn(x_new, s_full[:, None])), s_full[:, None])
        gap = tl.where(r > 0.0, gap_up, gap_dn)
        c = tl.div_rn(_ld.mul_rn(two_L, r), gap)
        lo = tl.floor(c)
        u = _uniform_u32(offs_w, k0, k1)
        k_new = _ld.add_rn(lo, (u < _ld.sub_rn(c, lo)).to(tl.float32))
        k_new = tl.minimum(tl.maximum(k_new, -L_f), L_f)
        tl.store(carry_ptr + offs_w, k_new.to(carry_ptr.dtype.element_ty), mask=wmask)

        c_even, c_odd = tl.split(tl.reshape(code, (G, 8, 2)))
        packed = c_even | (c_odd << 4)
        tl.store(codes_ptr + offs_b, packed, mask=wmask)

    @triton.jit
    def _compute_target(
        codes_ptr, scale_ptr, s_old_g, carry_ptr, upd_ptr,
        gb, gmask, lr, lr_wd, inv_2L,
        IS_FP8_SCALE: tl.constexpr,
    ):
        j = tl.arange(0, 8)
        offs_b = gb[:, None] * 8 + j[None, :]
        wmask = gmask[:, None]
        b = tl.load(codes_ptr + offs_b, mask=wmask, other=0)
        c_old = tl.interleave(b & 15, b >> 4)

        cols = tl.arange(0, 16)
        offs_w = gb[:, None] * 16 + cols[None, :]
        kf = tl.load(carry_ptr + offs_w, mask=wmask, other=0).to(tl.float32)
        upd = tl.load(upd_ptr + offs_w, mask=wmask, other=0.0).to(tl.float32)
        if IS_FP8_SCALE:
            s_raw = _e4m3fn_u8_to_fp32(tl.load(scale_ptr + gb, mask=gmask, other=0))
        else:
            s_raw = tl.load(scale_ptr + gb, mask=gmask, other=1.0).to(tl.float32)
        s_old = _ld.mul_rn(s_raw, s_old_g)

        x_old = _decode_e2m1(c_old)
        old_gap = _old_gap_from_code(c_old, kf > 0.0)
        carry_val = _ld.mul_rn(_ld.mul_rn(_ld.mul_rn(kf, inv_2L), old_gap), s_old[:, None])
        w = _ld.mul_rn(x_old, s_old[:, None])
        target = _ld.add_rn(_ld.sub_rn(w, _ld.mul_rn(lr, upd)), carry_val)
        if lr_wd != 0.0:
            target = _ld.sub_rn(target, _ld.mul_rn(lr_wd, w))
        return target, offs_w, offs_b, wmask

    # ---------------------------------------------------------------- kernels

    @triton.jit(do_not_specialize=("n_bytes",))
    def _dequant_4bit_kernel(
        codes_ptr, scale_ptr, scale_g_ptr, out_ptr, n_bytes,
        IS_FP8_SCALE: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
        mask = offs_b < n_bytes
        b = tl.load(codes_ptr + offs_b, mask=mask, other=0)
        s_g = tl.load(scale_g_ptr).to(tl.float32)
        if IS_FP8_SCALE:
            s_raw = _e4m3fn_u8_to_fp32(tl.load(scale_ptr + (offs_b >> 3), mask=mask, other=0))
        else:
            s_raw = tl.load(scale_ptr + (offs_b >> 3), mask=mask, other=0.0).to(tl.float32)
        s = _ld.mul_rn(s_raw, s_g)
        w_lo = _ld.mul_rn(_decode_e2m1(b & 15), s)
        w_hi = _ld.mul_rn(_decode_e2m1(b >> 4), s)
        w = tl.interleave(w_lo, w_hi)
        offs_w = pid * (2 * BLOCK_B) + tl.arange(0, 2 * BLOCK_B)
        tl.store(out_ptr + offs_w, w.to(out_ptr.dtype.element_ty), mask=offs_w < (2 * n_bytes))

    @triton.jit(do_not_specialize=("n_elem", "n_blocks", "k0", "k1"))
    def _momentum_int8_kernel(
        g_ptr, q_ptr, s_ptr, u_ptr,
        n_elem, n_blocks, beta, w1,
        k0, k1,
        NESTEROV: tl.constexpr,
        GROUPS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        gb = pid * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
        gmask = gb < n_blocks
        cols = tl.arange(0, 128)
        offs = gb[:, None] * 128 + cols[None, :]
        wmask = offs < n_elem
        bmask = gmask[:, None]

        gf = tl.load(g_ptr + offs, mask=wmask, other=0.0).to(tl.float32)
        q_old = tl.load(q_ptr + offs, mask=bmask, other=0).to(tl.float32)
        s_old = tl.load(s_ptr + gb, mask=gmask, other=0.0).to(tl.float32)
        buf = _ld.mul_rn(q_old, s_old[:, None])

        # Match PyTorch CUDA lerp(start, end, weight) exactly (fp64-computed w1 for 1-beta; fp32 1-beta inside lerp(g, buf, beta)).
        buf = tl.where(tl.abs(w1) < 0.5, buf + w1 * (gf - buf), gf - (1.0 - w1) * (gf - buf))
        if NESTEROV:
            u = tl.where(tl.abs(beta) < 0.5, gf + beta * (buf - gf), buf - (1.0 - beta) * (buf - gf))
            tl.store(u_ptr + offs, u, mask=wmask)
        else:
            tl.store(u_ptr + offs, buf, mask=wmask)

        amax = tl.max(tl.abs(buf), axis=1)
        inv_127 = tl.full((), 1.0 / 127.0, tl.float32)
        s_new = _ld.mul_rn(tl.maximum(amax, 1e-30), inv_127)
        x = tl.div_rn(buf, s_new[:, None])
        lo = tl.floor(x)
        rng = _uniform_u32(offs, k0, k1)
        q_new = tl.minimum(tl.maximum(_ld.add_rn(lo, (rng < _ld.sub_rn(x, lo)).to(tl.float32)), -127.0), 127.0).to(tl.int8)
        tl.store(q_ptr + offs, q_new, mask=bmask)
        tl.store(s_ptr + gb, s_new, mask=gmask)

    @triton.jit(do_not_specialize=("n_blocks", "k0", "k1"))
    def _ticker_fp32_kernel(
        codes_ptr, scale_ptr, scale_g_ptr, carry_ptr, upd_ptr,
        n_blocks, lr, lr_wd, two_L, inv_2L, L_f, k0, k1,
        G: tl.constexpr,
    ):
        pid = tl.program_id(0)
        gb = pid * G + tl.arange(0, G)
        gmask = gb < n_blocks
        s_old_g = tl.load(scale_g_ptr).to(tl.float32)
        target, offs_w, offs_b, wmask = _compute_target(
            codes_ptr, scale_ptr, s_old_g, carry_ptr, upd_ptr,
            gb, gmask, lr, lr_wd, inv_2L, False,
        )
        inv_6 = tl.full((), 1.0 / 6.0, tl.float32)
        s_full = _ld.mul_rn(tl.maximum(tl.max(tl.abs(target), axis=1), 1e-12), inv_6)
        tl.store(scale_ptr + gb, s_full, mask=gmask)
        _pack_carry_store(
            codes_ptr, scale_ptr, carry_ptr,
            target, s_full, offs_w, offs_b, gb, gmask, wmask,
            two_L, L_f, k0, k1, G,
        )

    @triton.jit(do_not_specialize=("n_blocks",))
    def _ticker_fp8_pass1_kernel(
        codes_ptr, scale_ptr, scale_g_ptr, carry_ptr, upd_ptr,
        exact_ptr, max_bits_ptr,
        n_blocks, lr, lr_wd, inv_2L,
        G: tl.constexpr,
    ):
        pid = tl.program_id(0)
        gb = pid * G + tl.arange(0, G)
        gmask = gb < n_blocks
        s_old_g = tl.load(scale_g_ptr).to(tl.float32)
        target, _, _, _ = _compute_target(
            codes_ptr, scale_ptr, s_old_g, carry_ptr, upd_ptr,
            gb, gmask, lr, lr_wd, inv_2L, True,
        )
        inv_6 = tl.full((), 1.0 / 6.0, tl.float32)
        exact = _ld.mul_rn(tl.maximum(tl.max(tl.abs(target), axis=1), 1e-12), inv_6)
        tl.store(exact_ptr + gb, exact, mask=gmask)
        blk_max = tl.max(tl.where(gmask, exact, 0.0), axis=0)
        # exact > 0 strictly, so signed int32 bit pattern preserves IEEE-754 order.
        tl.atomic_max(max_bits_ptr, blk_max.to(tl.int32, bitcast=True))

    @triton.jit(do_not_specialize=("n_blocks", "k0", "k1"))
    def _ticker_fp8_pass2_kernel(
        codes_ptr, scale_ptr, scale_g_ptr, carry_ptr, upd_ptr,
        exact_ptr, max_bits_ptr, new_g_ptr,
        n_blocks, lr, lr_wd, two_L, inv_2L, L_f, k0, k1,
        G: tl.constexpr,
    ):
        pid = tl.program_id(0)
        gb = pid * G + tl.arange(0, G)
        gmask = gb < n_blocks
        s_old_g = tl.load(scale_g_ptr).to(tl.float32)
        target, offs_w, offs_b, wmask = _compute_target(
            codes_ptr, scale_ptr, s_old_g, carry_ptr, upd_ptr,
            gb, gmask, lr, lr_wd, inv_2L, True,
        )
        inv_448 = tl.full((), 1.0 / 448.0, tl.float32)
        g_new = _ld.mul_rn(tl.load(max_bits_ptr).to(tl.float32, bitcast=True), inv_448)
        if pid == 0:
            tl.store(new_g_ptr, g_new)
        exact = tl.load(exact_ptr + gb, mask=gmask, other=1.0)
        s8_u8 = _fp32_to_e4m3fn_u8(tl.maximum(tl.div_rn(exact, g_new), 0.001953125))  # 2 ** -9
        tl.store(scale_ptr + gb, s8_u8, mask=gmask)
        s_full = _ld.mul_rn(_e4m3fn_u8_to_fp32(s8_u8), g_new)
        _pack_carry_store(
            codes_ptr, scale_ptr, carry_ptr,
            target, s_full, offs_w, offs_b, gb, gmask, wmask,
            two_L, L_f, k0, k1, G,
        )

    @triton.jit(do_not_specialize=("n_elem", "n_blocks", "km0", "km1", "kw0", "kw1"))
    def _adamw8bit_kernel(
        p_ptr, g_ptr, mq_ptr, ms_ptr, vq_ptr, vs_ptr,
        n_elem, n_blocks,
        lr, w1, w2, inv_bc1, inv_bc2_sqrt, eps, wd_fac,
        km0, km1, kw0, kw1,
        IS_BF16: tl.constexpr,
        GROUPS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        gb = pid * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
        gmask = gb < n_blocks
        cols = tl.arange(0, 128)
        offs = gb[:, None] * 128 + cols[None, :]
        wmask = offs < n_elem
        bmask = gmask[:, None]

        g = tl.load(g_ptr + offs, mask=wmask, other=0.0).to(tl.float32)
        mq = tl.load(mq_ptr + offs, mask=bmask, other=0).to(tl.float32)
        ms = tl.load(ms_ptr + gb, mask=gmask, other=0.0).to(tl.float32)
        m = _ld.mul_rn(mq, ms[:, None])

        vq = _e4m3fn_u8_to_fp32(tl.load(vq_ptr + offs, mask=bmask, other=0))
        vs = tl.load(vs_ptr + gb, mask=gmask, other=0.0).to(tl.float32)
        rv = _ld.mul_rn(vq, vs[:, None])

        m = tl.where(tl.abs(w1) < 0.5, m + w1 * (g - m), g - (1.0 - w1) * (g - m))
        rv2 = _ld.mul_rn(rv, rv)
        g2 = _ld.mul_rn(g, g)
        v = tl.where(tl.abs(w2) < 0.5, rv2 + w2 * (g2 - rv2), g2 - (1.0 - w2) * (g2 - rv2))
        rv = _ld.sqrt_rn(v)

        inv_448 = tl.full((), 1.0 / 448.0, tl.float32)
        rs = _ld.mul_rn(tl.maximum(tl.max(rv, axis=1), 1e-30), inv_448)
        vq_new_u8 = _fp32_to_e4m3fn_u8(tl.div_rn(rv, rs[:, None]))
        tl.store(vq_ptr + offs, vq_new_u8, mask=bmask)
        tl.store(vs_ptr + gb, rs, mask=gmask)

        rv_stored = _ld.mul_rn(_e4m3fn_u8_to_fp32(vq_new_u8), rs[:, None])
        upd = tl.div_rn(_ld.mul_rn(m, inv_bc1), _ld.add_rn(_ld.mul_rn(rv_stored, inv_bc2_sqrt), eps))

        inv_127 = tl.full((), 1.0 / 127.0, tl.float32)
        ms_new = _ld.mul_rn(tl.maximum(tl.max(tl.abs(m), axis=1), 1e-30), inv_127)
        mx = tl.div_rn(m, ms_new[:, None])
        mlo = tl.floor(mx)
        um = _uniform_u32(offs, km0, km1)
        mq_new = tl.minimum(tl.maximum(_ld.add_rn(mlo, (um < _ld.sub_rn(mx, mlo)).to(tl.float32)), -127.0), 127.0).to(tl.int8)
        tl.store(mq_ptr + offs, mq_new, mask=bmask)
        tl.store(ms_ptr + gb, ms_new, mask=gmask)

        w = tl.load(p_ptr + offs, mask=wmask, other=0.0).to(tl.float32)
        w = _ld.sub_rn(_ld.mul_rn(w, wd_fac), _ld.mul_rn(lr, upd))
        if IS_BF16:
            tl.store(p_ptr + offs, _sr_to_bf16_bits(w, offs, kw0, kw1), mask=wmask)
        else:
            tl.store(p_ptr + offs, w, mask=wmask)

    @triton.jit(do_not_specialize=("n_elem", "k0", "k1"))
    def _sr_sub_bf16_kernel(
        p_ptr, upd_ptr, n_elem, lr, k0, k1,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < n_elem
        w = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        upd = tl.load(upd_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = _ld.sub_rn(w, _ld.mul_rn(lr, upd))
        tl.store(p_ptr + offs, _sr_to_bf16_bits(y, offs, k0, k1), mask=mask)

    @triton.jit(do_not_specialize=("n_elem", "k0", "k1"))
    def _hash_test_kernel(out_ptr, n_elem, k0, k1, BLOCK_N: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < n_elem
        tl.store(out_ptr + offs, _uniform_u32(offs, k0, k1), mask=mask)


# ---------------------------------------------------------------- Python launch wrappers

def _check_cuda():
    if not _HAS_TRITON:
        raise RuntimeError("Triton is not installed.")
    if not torch.cuda.is_available():
        raise RuntimeError("Triton backend requires CUDA.")


def dequant_4bit(codes, scale, scale_g, dtype=torch.float32):
    """Dequantize packed (out, in//2) uint8 codes + (out, in//16) FP8/fp32 scales + 0-d scale_g -> dense (out, in)."""
    _check_cuda()
    out_f, in_bytes = codes.shape
    in_f = in_bytes * 2
    out = torch.empty((out_f, in_f), dtype=dtype, device=codes.device)
    n_bytes = out_f * in_bytes
    BLOCK_B = 512
    grid = (triton.cdiv(n_bytes, BLOCK_B),)
    is_fp8 = scale.dtype == torch.float8_e4m3fn
    sc = scale.contiguous() if not scale.is_contiguous() else scale
    if is_fp8:
        sc = sc.view(torch.uint8)
    _dequant_4bit_kernel[grid](
        codes.contiguous() if not codes.is_contiguous() else codes,
        sc,
        scale_g,
        out,
        n_bytes,
        IS_FP8_SCALE=is_fp8,
        BLOCK_B=BLOCK_B,
        num_warps=4,
    )
    return out


def momentum_int8_update(grad, mom_q, mom_s, beta, nesterov, key):
    """Update (mom_q, mom_s) in place with lowbias32 SR and return fp32 Nesterov/momentum tensor u of shape grad.shape."""
    _check_cuda()
    g = grad if grad.is_contiguous() else grad.contiguous()
    n = g.numel()
    n_blocks = mom_s.numel()
    u = torch.empty((n,), dtype=torch.float32, device=g.device)
    G = 4
    grid = (triton.cdiv(n_blocks, G),)
    _momentum_int8_kernel[grid](
        g, mom_q, mom_s, u,
        n, n_blocks, float(beta), float(1.0 - beta),
        _u32_to_i32(key[0]), _u32_to_i32(key[1]),
        NESTEROV=bool(nesterov),
        GROUPS_PER_CTA=G,
        num_warps=4,
    )
    return u.view_as(grad)


def ticker_round_packed(codes, scale, scale_g, carry, upd, lr, wd, L, fp8, key):
    """Fused in-place packed TickerMuon rounding step matching ticker_muon._ticker_round + pack(encode(...))."""
    _check_cuda()
    assert codes.is_contiguous() and scale.is_contiguous() and carry.is_contiguous()
    upd_c = upd if upd.is_contiguous() else upd.contiguous()
    if upd_c.dtype != torch.float32:
        upd_c = upd_c.float()
    n_blocks = scale.numel()
    G = 32
    grid = (triton.cdiv(n_blocks, G),)
    two_L = float(2 * L)
    inv_2L = float(1.0 / (2 * L))
    L_f = float(L)
    lr_f = float(lr)
    lr_wd = float(lr * wd)
    k0, k1 = _u32_to_i32(key[0]), _u32_to_i32(key[1])
    if fp8:
        sc_u8 = scale.view(torch.uint8)
        exact, max_bits, new_g = _get_fp8_scratch(codes.device, n_blocks)
        max_bits.zero_()
        _ticker_fp8_pass1_kernel[grid](
            codes, sc_u8, scale_g, carry, upd_c,
            exact, max_bits,
            n_blocks, lr_f, lr_wd, inv_2L,
            G=G, num_warps=4,
        )
        _ticker_fp8_pass2_kernel[grid](
            codes, sc_u8, scale_g, carry, upd_c,
            exact, max_bits, new_g,
            n_blocks, lr_f, lr_wd, two_L, inv_2L, L_f, k0, k1,
            G=G, num_warps=4,
        )
        scale_g.copy_(new_g)
    else:
        _ticker_fp32_kernel[grid](
            codes, scale, scale_g, carry, upd_c,
            n_blocks, lr_f, lr_wd, two_L, inv_2L, L_f, k0, k1,
            G=G, num_warps=4,
        )


def adamw8bit_step(p, grad, m_q, m_s, v_q, v_s, lr, b1, b2, bc1, bc2_sqrt, eps, wd, key_m, key_w):
    """Fused in-place AdamW8bit step for a single parameter tensor (bf16 with SR, or fp32)."""
    _check_cuda()
    assert p.is_contiguous()
    g = grad if grad.is_contiguous() else grad.contiguous()
    n = p.numel()
    n_blocks = m_s.numel()
    G = 4
    grid = (triton.cdiv(n_blocks, G),)
    _adamw8bit_kernel[grid](
        p, g, m_q, m_s, v_q.view(torch.uint8), v_s,
        n, n_blocks,
        float(lr), float(1.0 - b1), float(1.0 - b2), float(1.0 / bc1), float(1.0 / bc2_sqrt), float(eps), float(1.0 - lr * wd),
        _u32_to_i32(key_m[0]), _u32_to_i32(key_m[1]),
        _u32_to_i32(key_w[0]), _u32_to_i32(key_w[1]),
        IS_BF16=(p.dtype == torch.bfloat16),
        GROUPS_PER_CTA=G,
        num_warps=4,
    )


def sr_sub_bf16(p, upd, lr, key):
    """Fused in-place p <- SR_bf16(p.float() - lr * upd) for fair bf16-SR benchmarking."""
    _check_cuda()
    assert p.dtype == torch.bfloat16 and p.is_contiguous()
    upd_c = upd if (upd.is_contiguous() and upd.dtype == torch.float32) else upd.contiguous().float()
    n = p.numel()
    BLOCK_N = 1024
    grid = (triton.cdiv(n, BLOCK_N),)
    _sr_sub_bf16_kernel[grid](
        p, upd_c, n, float(lr),
        _u32_to_i32(key[0]), _u32_to_i32(key[1]),
        BLOCK_N=BLOCK_N,
        num_warps=4,
    )


def uniform_triton(key, n, device):
    """Test helper: expose the Triton lowbias32 uniform generator."""
    _check_cuda()
    out = torch.empty(n, dtype=torch.float32, device=device)
    BLOCK_N = 1024
    grid = (triton.cdiv(n, BLOCK_N),)
    _hash_test_kernel[grid](
        out, n, _u32_to_i32(key[0]), _u32_to_i32(key[1]), BLOCK_N=BLOCK_N, num_warps=4
    )
    return out
