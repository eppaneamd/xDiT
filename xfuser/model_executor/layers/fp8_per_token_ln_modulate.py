"""A FLUX.3 block's LayerNorm, modulation and per-token FP8 quantization of its input in one Triton kernel.

A FLUX.3 block computes ``(1 + scale) * LayerNorm(x) + shift`` (a LayerNorm without affine; one modulation row for
every token) and hands the result to its Q, K, V and gate-up projections. On per-token FP8 linears
(``fp8_per_token_linear``) each of the four quantizes that bf16 tensor itself, one AITER kernel each, after the
kernel Inductor compiles for the LayerNorm and modulation. ``ln_modulate_fp8`` computes all of it in one kernel
and writes only what the four GEMMs read: the FP8 codes [rows, K] and one float32 scale per row. The joint block's
text rows and content rows, each with its own modulation, go through one launch, text rows first.

The codes and scales are to be the stock path's bit for bit: Inductor's LayerNorm-modulate kernel as the runner
compiles it by default (one heuristic configuration per reduction), then AITER's quantization of its bf16 output.
So the kernel keeps the tile Inductor takes for FLUX.3's rows, one row per program over chunks of 2,048 lanes with
8 warps, and its arithmetic:

- the mean and variance by Inductor's Welford reduction: per lane over the row's chunks in order, then the
  cross-lane tree (``triton_helpers.welford_combine``'s expressions), each division by an integer count computed
  without the IEEE division sequence: a multiply by 1/2, or ``v_rcp_f32`` and two correcting FMAs;
- the modulation in float32 in Inductor's order, ``(scale + 1) * ((x - mean) * rsqrt(m2 / K + eps)) + shift``,
  rounded to bf16;
- AITER's per-token quantization of those bf16 values (``fp8_per_token_linear._quantize_rows``): the row's max |y|,
  the scale ``amax * fp32(1 / 448)``, ``y`` times the scale's ``v_rcp_f32`` reciprocal, clamped to +-448 (NaN, as
  ``0 * inf`` of a zero row, to -448), rounded to nearest even.

At FLUX.3 klein's width, 3,072, ``_ln_modulate_fp8_kernel_3072`` computes the same values. There lanes 0-1,023 hold
two elements and the others one, so every level of the tree within a warp combines two partials of one weight,
whose quotient is 1/2. That kernel writes those levels out with the constant and without the division, selects the
row's segment once, and issues all of a row's loads before any store.

``probe_reason`` checks the equality on the device, against the stock path compiled there, before a model takes
the kernel.
"""

import functools
import os
import struct
from typing import Optional, Tuple

import torch

from xfuser.logger import init_logger

logger = init_logger(__name__)

try:
    import triton
    import triton.language as tl
    from torch._inductor.runtime import triton_helpers
except ImportError:  # pragma: no cover - only where Triton is absent; requested() is then never acted on
    triton = None

GATE = "XFUSER_FLUX3_LN_MOD_FP8"
# Adds a block's gated residual in the next block's kernel (residual_ln_modulate_fp8); needs GATE.
RESIDUAL_GATE = "XFUSER_FLUX3_RESIDUAL_LN_MOD_FP8"

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = float(torch.finfo(FP8_DTYPE).max)
# AITER's inverted_DTYPE_MAX, 1 / FP8_MAX as a float32, which a Python float holds exactly.
INV_FP8_MAX = struct.unpack("f", struct.pack("f", 1.0 / FP8_MAX))[0]

# Inductor's tile for these rows: one row per program, 2,048 lanes, 8 warps. A row is one or two chunks.
R0_BLOCK = 2048
NUM_WARPS = 8
MAX_K = 2 * R0_BLOCK
# The width _ln_modulate_fp8_kernel_3072 takes, and the divisibility, in bytes for a pointer and in elements for a row
# stride, of the arguments its bitwise tests ran with: Triton specializes both on divisibility by 16, and the lanes'
# layout, which orders the general kernel's tree, can follow the loads' alignment.
SPECIALIZED_K = 3072
_ALIGNMENT = 16

# The load-time probe: content rows and text rows (the two-segment case), and the rows' seed.
_PROBE_ROWS = 96
_PROBE_TEXT_ROWS = 16
_PROBE_SEED = 20261218

# The ops whose first call this process has logged (the probe calls the kernel outside them).
_announced = set()


def requested(gate: str = GATE) -> bool:
    """Whether ``gate``, XFUSER_FLUX3_LN_MOD_FP8 or RESIDUAL_GATE, asks for its path (any value but 0; unset is 0)."""
    return os.environ.get(gate, "0") != "0"


def _announce(op: str, message: str) -> None:
    if op not in _announced:
        _announced.add(op)
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        logger.info(f"rank {rank}: {message}")


def k_reason(k: int) -> Optional[str]:
    """None where the kernel takes rows of width ``k``, else why not."""
    if k > MAX_K:
        return f"width {k} is above {MAX_K}, two chunks of {R0_BLOCK}"
    return None


if triton is not None:

    @triton.jit
    def _rcp(x):
        # v_rcp_f32 (1 ulp), the reciprocal AITER's quantization takes of the row scale.
        return tl.inline_asm_elementwise("v_rcp_f32 $0, $1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1)

    @triton.jit
    def _combine(mean_1, m2_1, weight_1, mean_2, m2_2, weight_2):
        # triton_helpers.welford_combine with weight_2 / new_weight as v_rcp_f32 and two correcting FMAs: the
        # weights are integers up to the lane count.
        delta = tl.where(mean_1 == mean_2, 0.0, mean_2 - mean_1)
        new_weight = weight_1 + weight_2
        r = _rcp(new_weight)
        q0 = weight_2 * r
        q = tl.fma(tl.fma(-q0, new_weight, weight_2), r, q0)
        w2_over_w = tl.where(new_weight == 0.0, 0.0, q)
        return mean_1 + delta * w2_over_w, m2_1 + m2_2 + delta * delta * weight_1 * w2_over_w, new_weight

    @triton.jit
    def _load_row(
        xa_ptr, xb_ptr, xa_off, xb_off, in_a, in_b, xmask, C: tl.constexpr, r0_base, K: tl.constexpr, R0: tl.constexpr
    ):
        # Chunk C of the row from its segment: lane j holds element C * R0 + j.
        r0_index = C * R0 + r0_base
        r0_mask = r0_index < K
        m = r0_mask & xmask
        va = tl.load(xa_ptr + (xa_off + r0_index), m & in_a, other=0.0, eviction_policy="evict_first")
        vb = tl.load(xb_ptr + (xb_off + r0_index), m & in_b, other=0.0, eviction_policy="evict_first")
        return tl.where(in_a, va, vb).to(tl.float32), m, r0_index, r0_mask

    @triton.jit
    def _feature(pa, pb, r0_index, r0_mask, in_a, in_b):
        # A modulation row's chunk, the row's segment's.
        paa, maa = tl.broadcast(pa + r0_index, r0_mask & in_a)
        pbb, mbb = tl.broadcast(pb + r0_index, r0_mask & in_b)
        va = tl.load(paa, maa, other=0.0, eviction_policy="evict_last")
        vb = tl.load(pbb, mbb, other=0.0, eviction_policy="evict_last")
        return tl.where(in_a, va, vb).to(tl.float32)

    @triton.jit
    def _load_residual_row(
        ha_ptr,
        hb_ptr,
        at_ptr,
        ff_ptr,
        ga_ptr,
        gb_ptr,
        hoa_ptr,
        hob_ptr,
        ha_off,
        hb_off,
        at_off,
        ff_off,
        hoa_off,
        hob_off,
        in_a,
        in_b,
        xmask,
        C: tl.constexpr,
        r0_base,
        K: tl.constexpr,
        R0: tl.constexpr,
    ):
        # Chunk C of the previous block's gated residual h + gate * (attn + ff), as Inductor's fused kernel forms it:
        # float32 from the bf16 inputs, one rounding to bf16. Stored as this block's input, and returned as
        # _load_row returns that input.
        h, m, r0_index, r0_mask = _load_row(ha_ptr, hb_ptr, ha_off, hb_off, in_a, in_b, xmask, C, r0_base, K, R0)
        a = tl.load(at_ptr + (at_off + r0_index), m, other=0.0, eviction_policy="evict_first").to(tl.float32)
        f = tl.load(ff_ptr + (ff_off + r0_index), m, other=0.0, eviction_policy="evict_first").to(tl.float32)
        g = _feature(ga_ptr, gb_ptr, r0_index, r0_mask, in_a, in_b)
        hn = (h + g * (a + f)).to(tl.bfloat16)
        tl.store(hoa_ptr + (hoa_off + r0_index), hn, m & in_a)
        tl.store(hob_ptr + (hob_off + r0_index), hn, m & in_b)
        return hn.to(tl.float32), m, r0_index, r0_mask

    @triton.jit
    def _modulate(v, mean, m2, sc, sh, K: tl.constexpr, EPS: tl.constexpr):
        # Inductor's order, in float32: (scale + 1) * ((x - mean) * rsqrt(m2 / K + eps)) + shift.
        one = tl.full([1, 1], 1.0, tl.float32)
        rstd = tl.rsqrt(m2 / tl.full([1, 1], K, tl.float32) + tl.full([1, 1], EPS, tl.float32))
        return (sc + one) * ((v - mean) * rstd) + sh

    @triton.jit
    def _bf16_value(y):
        # The bf16 value the stock path stores, widened exactly: AITER's quantization reads the bf16 tensor.
        b = y.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32)
        return (b * tl.full([1, 1], 65536, tl.int32)).to(tl.float32, bitcast=True)

    @triton.jit
    def _quantize(yf, rcp, FP8_MAX_: tl.constexpr):
        q = yf * rcp
        lo = tl.full([1, 1], -FP8_MAX_, tl.float32)
        hi = tl.full([1, 1], FP8_MAX_, tl.float32)
        qc = tl.minimum(tl.maximum(q, lo, tl.PropagateNan.ALL), hi, tl.PropagateNan.ALL)
        return tl.where(q != q, lo, qc).to(tl.float8e4nv)

    @triton.jit(do_not_specialize=["M", "T"])
    def _ln_modulate_fp8_kernel(
        xa_ptr,
        xb_ptr,
        sha_ptr,
        sca_ptr,
        shb_ptr,
        scb_ptr,
        at_ptr,
        ff_ptr,
        ga_ptr,
        gb_ptr,
        hoa_ptr,
        hob_ptr,
        q_ptr,
        s_ptr,
        M,
        T,
        stride_xa,
        stride_xb,
        stride_at,
        stride_ff,
        stride_hoa,
        stride_hob,
        stride_q,
        K: tl.constexpr,
        EPS: tl.constexpr,
        INV_FP8_MAX_: tl.constexpr,
        FP8_MAX_: tl.constexpr,
        R0: tl.constexpr,
        NCHUNK: tl.constexpr,
        RESIDUAL: tl.constexpr,
    ):
        # Rows 0..T-1 are segment a (text rows), rows T..M-1 segment b (content rows), each with its shift and scale.
        # RESIDUAL: x is the previous block's input h, and the rows are h + gate * (attn + ff), stored to ho; attn
        # and ff hold all M rows, text rows first, and each segment has its gate.
        xindex = tl.program_id(0) + tl.arange(0, 1)[:, None]
        xmask = xindex < M
        r0_base = tl.arange(0, R0)[None, :]
        row = xindex.to(tl.int64)
        in_a = xindex < T
        in_b = xindex >= T
        xa_off = row * stride_xa
        xb_off = (row - T) * stride_xb
        q_off = row * stride_q

        # 1. The mean and m2: a Welford step per lane and chunk, then the cross-lane tree. A lane's count after
        #    chunk 1 is 2, so its division is a multiply by 1/2.
        if RESIDUAL:
            at_off, ff_off = row * stride_at, row * stride_ff
            hoa_off, hob_off = row * stride_hoa, (row - T) * stride_hob
            v0, m0, r0, rm0 = _load_residual_row(
                xa_ptr,
                xb_ptr,
                at_ptr,
                ff_ptr,
                ga_ptr,
                gb_ptr,
                hoa_ptr,
                hob_ptr,
                xa_off,
                xb_off,
                at_off,
                ff_off,
                hoa_off,
                hob_off,
                in_a,
                in_b,
                xmask,
                0,
                r0_base,
                K,
                R0,
            )
        else:
            v0, m0, r0, rm0 = _load_row(xa_ptr, xb_ptr, xa_off, xb_off, in_a, in_b, xmask, 0, r0_base, K, R0)
        mean = tl.where(m0, v0, 0.0)
        m2 = tl.zeros([1, R0], tl.float32)
        weight = tl.where(m0, 1.0, 0.0)
        if NCHUNK > 1:
            if RESIDUAL:
                v1, m1, r1, rm1 = _load_residual_row(
                    xa_ptr,
                    xb_ptr,
                    at_ptr,
                    ff_ptr,
                    ga_ptr,
                    gb_ptr,
                    hoa_ptr,
                    hob_ptr,
                    xa_off,
                    xb_off,
                    at_off,
                    ff_off,
                    hoa_off,
                    hob_off,
                    in_a,
                    in_b,
                    xmask,
                    1,
                    r0_base,
                    K,
                    R0,
                )
            else:
                v1, m1, r1, rm1 = _load_row(xa_ptr, xb_ptr, xa_off, xb_off, in_a, in_b, xmask, 1, r0_base, K, R0)
            delta = v1 - mean
            mean_n = mean + delta * 0.5
            m2_n = m2 + delta * (v1 - mean_n)
            mean = tl.where(m1, mean_n, mean)
            m2 = tl.where(m1, m2_n, m2)
            weight = tl.where(m1, weight + 1, weight)
        mean_red, m2_red, _ = tl.reduce((mean, m2, weight), 1, _combine)
        mean_r = mean_red[:, None]
        m2_r = m2_red[:, None]

        # 2. Modulate, round to bf16, and the row's max |y| over the bf16 values.
        amax = tl.full([1, R0], float("-inf"), tl.float32)
        sc0 = _feature(sca_ptr, scb_ptr, r0, rm0, in_a, in_b)
        sh0 = _feature(sha_ptr, shb_ptr, r0, rm0, in_a, in_b)
        yf0 = _bf16_value(_modulate(v0, mean_r, m2_r, sc0, sh0, K, EPS))
        amax = tl.where(m0, tl.maximum(amax, tl.abs(yf0), tl.PropagateNan.ALL), amax)
        if NCHUNK > 1:
            sc1 = _feature(sca_ptr, scb_ptr, r1, rm1, in_a, in_b)
            sh1 = _feature(sha_ptr, shb_ptr, r1, rm1, in_a, in_b)
            yf1 = _bf16_value(_modulate(v1, mean_r, m2_r, sc1, sh1, K, EPS))
            amax = tl.where(m1, tl.maximum(amax, tl.abs(yf1), tl.PropagateNan.ALL), amax)

        # 3. AITER's per-token scale and quantization.
        scale = triton_helpers.max2(amax, 1)[:, None] * tl.full([1, 1], INV_FP8_MAX_, tl.float32)
        rcp = _rcp(scale)
        tl.store(s_ptr + xindex, scale, xmask)
        tl.store(q_ptr + (q_off + r0), _quantize(yf0, rcp, FP8_MAX_), m0)
        if NCHUNK > 1:
            tl.store(q_ptr + (q_off + r1), _quantize(yf1, rcp, FP8_MAX_), m1)

    @triton.jit
    def _combine_half(mean_1, m2_1, weight_1, mean_2, m2_2, weight_2):
        # _combine of two partials of one weight: weight_2 / new_weight is 1/2, the new weight 2 weight_1.
        delta = tl.where(mean_1 == mean_2, 0.0, mean_2 - mean_1)
        return mean_1 + delta * 0.5, m2_1 + m2_2 + delta * delta * weight_1 * 0.5, weight_1 + weight_1

    @triton.jit
    def _tree_3072(mean, m2, weight):
        # _ln_modulate_fp8_kernel's tree over its [1, 2048] lanes at width 3,072, as Triton lowers its tl.reduce:
        # lane 256 w + 4 t + i is element i of thread t of warp w. Within each thread (lane 0 . lane 1) . (lane 2 .
        # lane 3), then the warp's 64 threads, then the 8 warps; every level but the warps' combines two partials of
        # one weight.
        mean_e, mean_o = tl.split(tl.reshape(mean, [8, 64, 2, 2]))
        m2_e, m2_o = tl.split(tl.reshape(m2, [8, 64, 2, 2]))
        weight_e, weight_o = tl.split(tl.reshape(weight, [8, 64, 2, 2]))
        mean_0, mean_2 = tl.split(mean_e)
        mean_1, mean_3 = tl.split(mean_o)
        m2_0, m2_2 = tl.split(m2_e)
        m2_1, m2_3 = tl.split(m2_o)
        weight_0, weight_2 = tl.split(weight_e)
        weight_1, weight_3 = tl.split(weight_o)
        mean_a, m2_a, weight_a = _combine_half(mean_0, m2_0, weight_0, mean_1, m2_1, weight_1)
        mean_c, m2_c, weight_c = _combine_half(mean_2, m2_2, weight_2, mean_3, m2_3, weight_3)
        mean_a, m2_a, weight_a = _combine_half(mean_a, m2_a, weight_a, mean_c, m2_c, weight_c)
        mean_w, m2_w, weight_w = tl.reduce((mean_a, m2_a, weight_a), 1, _combine_half)
        mean_r, m2_r, _ = tl.reduce((mean_w, m2_w, weight_w), 0, _combine)
        return mean_r, m2_r

    @triton.jit(do_not_specialize=["M", "T"])
    def _ln_modulate_fp8_kernel_3072(
        xa_ptr,
        xb_ptr,
        sha_ptr,
        sca_ptr,
        shb_ptr,
        scb_ptr,
        at_ptr,
        ff_ptr,
        ga_ptr,
        gb_ptr,
        hoa_ptr,
        hob_ptr,
        q_ptr,
        s_ptr,
        M,
        T,
        stride_xa,
        stride_xb,
        stride_at,
        stride_ff,
        stride_hoa,
        stride_hob,
        stride_q,
        K: tl.constexpr,
        EPS: tl.constexpr,
        INV_FP8_MAX_: tl.constexpr,
        FP8_MAX_: tl.constexpr,
        RESIDUAL: tl.constexpr,
    ):
        # _ln_modulate_fp8_kernel at width 3,072, with its arguments and its values: the tree's equal-weight levels
        # without a division (_tree_3072), the row's segment selected once, and every load before any store.
        pid = tl.program_id(0)
        row = pid.to(tl.int64)
        in_a = pid < T
        i0 = tl.arange(0, 2048)[None, :]
        i1 = 2048 + i0
        m1 = i1 < K
        x_row = tl.where(in_a, xa_ptr + row * stride_xa, xb_ptr + (row - T) * stride_xb)
        sh_row = tl.where(in_a, sha_ptr, shb_ptr)
        sc_row = tl.where(in_a, sca_ptr, scb_ptr)
        x0 = tl.load(x_row + i0, eviction_policy="evict_first")
        x1 = tl.load(x_row + i1, m1, other=0.0, eviction_policy="evict_first")
        if RESIDUAL:
            a0 = tl.load(at_ptr + row * stride_at + i0, eviction_policy="evict_first")
            a1 = tl.load(at_ptr + row * stride_at + i1, m1, other=0.0, eviction_policy="evict_first")
            f0 = tl.load(ff_ptr + row * stride_ff + i0, eviction_policy="evict_first")
            f1 = tl.load(ff_ptr + row * stride_ff + i1, m1, other=0.0, eviction_policy="evict_first")
            g_row = tl.where(in_a, ga_ptr, gb_ptr)
            g0 = tl.load(g_row + i0, eviction_policy="evict_last")
            g1 = tl.load(g_row + i1, m1, other=0.0, eviction_policy="evict_last")
        sh0 = tl.load(sh_row + i0, eviction_policy="evict_last")
        sh1 = tl.load(sh_row + i1, m1, other=0.0, eviction_policy="evict_last")
        sc0 = tl.load(sc_row + i0, eviction_policy="evict_last")
        sc1 = tl.load(sc_row + i1, m1, other=0.0, eviction_policy="evict_last")

        if RESIDUAL:
            # _load_residual_row's sum, stored as this block's input.
            ho_row = tl.where(in_a, hoa_ptr + row * stride_hoa, hob_ptr + (row - T) * stride_hob)
            h0 = (x0.to(tl.float32) + g0.to(tl.float32) * (a0.to(tl.float32) + f0.to(tl.float32))).to(tl.bfloat16)
            h1 = (x1.to(tl.float32) + g1.to(tl.float32) * (a1.to(tl.float32) + f1.to(tl.float32))).to(tl.bfloat16)
            tl.store(ho_row + i0, h0)
            tl.store(ho_row + i1, h1, m1)
            v0 = h0.to(tl.float32)
            v1 = h1.to(tl.float32)
        else:
            v0 = x0.to(tl.float32)
            v1 = x1.to(tl.float32)

        # 1. The mean and m2: _ln_modulate_fp8_kernel's step per lane, then _tree_3072.
        mean = v0
        m2 = tl.zeros([1, 2048], tl.float32)
        weight = tl.full([1, 2048], 1.0, tl.float32)
        delta = v1 - mean
        mean_n = mean + delta * 0.5
        m2_n = m2 + delta * (v1 - mean_n)
        mean = tl.where(m1, mean_n, mean)
        m2 = tl.where(m1, m2_n, m2)
        weight = tl.where(m1, weight + 1, weight)
        mean_r, m2_r = _tree_3072(mean, m2, weight)

        # 2. and 3. as _ln_modulate_fp8_kernel.
        yf0 = _bf16_value(_modulate(v0, mean_r, m2_r, sc0.to(tl.float32), sh0.to(tl.float32), K, EPS))
        yf1 = _bf16_value(_modulate(v1, mean_r, m2_r, sc1.to(tl.float32), sh1.to(tl.float32), K, EPS))
        amax = tl.maximum(tl.full([1, 2048], float("-inf"), tl.float32), tl.abs(yf0), tl.PropagateNan.ALL)
        amax = tl.where(m1, tl.maximum(amax, tl.abs(yf1), tl.PropagateNan.ALL), amax)
        scale = triton_helpers.max2(amax, 1)[:, None] * tl.full([1, 1], INV_FP8_MAX_, tl.float32)
        rcp = _rcp(scale)
        tl.store(s_ptr + pid + tl.zeros([1, 1], tl.int32), scale)
        tl.store(q_ptr + row * stride_q + i0, _quantize(yf0, rcp, FP8_MAX_))
        tl.store(q_ptr + row * stride_q + i1, _quantize(yf1, rcp, FP8_MAX_), m1)


def _rows(x: torch.Tensor, k: int, name: str) -> torch.Tensor:
    if x.dtype != torch.bfloat16:
        raise TypeError(f"{name}: bf16 expected, got {x.dtype}")
    rows = x.reshape(-1, k)
    if rows.shape[0] and rows.stride(1) != 1:
        raise ValueError(f"{name}: the last dimension must be contiguous")
    return rows


def _feature_row(t: torch.Tensor, k: int, name: str) -> torch.Tensor:
    if t.dtype != torch.bfloat16 or t.shape != (k,) or t.stride(0) != 1:
        raise ValueError(f"{name}: a contiguous bf16 [{k}] row expected, got {t.dtype} {tuple(t.shape)}")
    return t


def empty_codes(rows: int, k: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """New FP8 codes [rows, k] and float32 row scales [rows, 1] for the kernel to write."""
    return (
        torch.empty((rows, k), dtype=FP8_DTYPE, device=device),
        torch.empty((rows, 1), dtype=torch.float32, device=device),
    )


def _takes_3072(k, rows, features) -> bool:
    """Whether _ln_modulate_fp8_kernel_3072 takes a call of width ``k`` on these [n, K] and [K] rows: as in its
    bitwise tests, the pointer of each ``_ALIGNMENT``-byte aligned, and the row stride of each [n, K] one a multiple
    of ``_ALIGNMENT``. The call's row scales are not among them."""
    return (
        k == SPECIALIZED_K
        and all(t.data_ptr() % _ALIGNMENT == 0 and t.stride(0) % _ALIGNMENT == 0 for t in rows)
        and all(t.data_ptr() % _ALIGNMENT == 0 for t in features)
    )


def _launch(k, eps, a, b, t_rows, out, residual=None):
    """The kernel on segment a's ``t_rows`` rows, then segment b's; each segment (rows [n, K], shift, scale, gate),
    the [K] rows bf16 and the gate None without ``residual``: (attn [M, K], ff [M, K], segment a's and b's
    outputs) of the residual form, whose segment rows are the previous block's input. Writes ``out``, the codes and
    scales of all M rows (`empty_codes`), and returns them."""
    (xa, sha, sca, ga), (xb, shb, scb, gb) = a, b
    m_rows = t_rows + xb.shape[0]
    codes, scales = out
    if m_rows:
        # Without residual, the residual form's pointers are unread: any tensor of the call stands in.
        at, fo, hoa, hob = residual if residual is not None else (xb, xb, xb, xb)
        ga, gb = shb if ga is None else ga, shb if gb is None else gb
        rows, features = (xa, xb, at, fo, hoa, hob, codes), (sha, sca, shb, scb, ga, gb)
        args = (xa, xb, sha, sca, shb, scb, at, fo, ga, gb, hoa, hob, codes, scales, m_rows, t_rows)
        args += tuple(t.stride(0) for t in (xa, xb, at, fo, hoa, hob, codes))
        meta = dict(K=k, EPS=eps, INV_FP8_MAX_=INV_FP8_MAX, FP8_MAX_=FP8_MAX, RESIDUAL=residual is not None)
        if _takes_3072(k, rows, features):
            _ln_modulate_fp8_kernel_3072[(m_rows,)](*args, **meta, num_warps=NUM_WARPS, num_stages=1)
        else:
            chunks = -(-k // R0_BLOCK)
            _ln_modulate_fp8_kernel[(m_rows,)](
                *args, **meta, R0=R0_BLOCK, NCHUNK=chunks, num_warps=NUM_WARPS, num_stages=1
            )
    return codes, scales


def _width(k: int) -> int:
    reason = k_reason(k)
    if reason is not None:
        raise ValueError(reason)
    return k


def ln_modulate_fp8(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    text: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    *,
    eps: float,
    out: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(1 + scale) * LayerNorm(x) + shift`` (no affine), rounded to bf16, then AITER's per-token FP8 quantization.

    ``x`` [..., K] bf16 with a contiguous last dimension; ``shift`` and ``scale`` contiguous bf16 [K] rows, one for
    every row of ``x``. ``text``: None, or (rows, shift, scale) of a second segment, whose rows go first. ``out``: the
    codes and scales to write, as `empty_codes` gives them for all rows; new ones when None. Returns (codes [rows, K]
    float8_e4m3fn, scales [rows, 1] float32)."""
    k = _width(x.shape[-1])
    b = (_rows(x, k, "x"), _feature_row(shift, k, "shift"), _feature_row(scale, k, "scale"), None)
    if text is None:
        a, t_rows = b, 0
    else:
        a = (_rows(text[0], k, "text rows"), _feature_row(text[1], k, "text shift"))
        a = (*a, _feature_row(text[2], k, "text scale"), None)
        t_rows = a[0].shape[0]
    out = empty_codes(t_rows + b[0].shape[0], k, x.device) if out is None else out
    return _launch(k, eps, a, b, t_rows, out)


def residual_ln_modulate_fp8(
    h: torch.Tensor,
    attn: torch.Tensor,
    ff: torch.Tensor,
    gate: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    text: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    *,
    eps: float,
    out: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """A block's gated residual ``h + gate * (attn + ff)``, then `ln_modulate_fp8` of that sum, in one kernel.

    The sum is formed as Inductor's fused kernel forms it: in float32 from the bf16 inputs, rounded once to bf16.
    ``h`` [..., K] bf16, the block's input rows; ``attn`` and ``ff`` [..., K] bf16, its attention and feed-forward
    outputs over the text rows, then ``h``'s; ``gate`` the block's [K] gate row, ``shift`` and ``scale`` the next
    block's. ``text``: None, or (rows, gate, shift, scale) of the text segment. ``out``: the outputs to write, as
    `empty_residual_outputs` gives them; new ones when None. Returns (codes, scales, the sum in ``h``'s shape, the
    text rows' sum or None)."""
    k = _width(h.shape[-1])
    b = (_rows(h, k, "h"), _feature_row(shift, k, "shift"), _feature_row(scale, k, "scale"))
    b = (*b, _feature_row(gate, k, "gate"))
    if text is None:
        a, t_rows = b, 0
    else:
        a = (_rows(text[0], k, "text h"), _feature_row(text[2], k, "text shift"))
        a = (*a, _feature_row(text[3], k, "text scale"), _feature_row(text[1], k, "text gate"))
        t_rows = a[0].shape[0]
    attn_rows, ff_rows = _rows(attn, k, "attn"), _rows(ff, k, "ff")
    if attn_rows.shape[0] != t_rows + b[0].shape[0] or ff_rows.shape[0] != attn_rows.shape[0]:
        raise ValueError("attn and ff must hold the text rows, then h's")
    out = empty_residual_outputs(h, None if text is None else text[0]) if out is None else out
    codes, scales, h_out, h_text_out = out
    outputs = (h_out.view(-1, k) if h_text_out is None else h_text_out.view(-1, k), h_out.view(-1, k))
    _launch(k, eps, a, b, t_rows, (codes, scales), (attn_rows, ff_rows, *outputs))
    return codes, scales, h_out, h_text_out


def empty_residual_outputs(
    h: torch.Tensor, h_text: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """New outputs for `residual_ln_modulate_fp8` to write: the codes and scales of the text rows and ``h``'s, the
    sum in ``h``'s shape, the text rows' sum (None without them)."""
    k = h.shape[-1]
    rows = h.numel() // k + (0 if h_text is None else h_text.numel() // k)
    h_text_out = None if h_text is None else torch.empty(h_text.shape, dtype=torch.bfloat16, device=h.device)
    return (*empty_codes(rows, k, h.device), torch.empty(h.shape, dtype=torch.bfloat16, device=h.device), h_text_out)


@torch.library.custom_op("xfuser::fp8_per_token_ln_modulate", mutates_args=("codes", "scales"))
def _fp8_per_token_ln_modulate(
    codes: torch.Tensor,
    scales: torch.Tensor,
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    x_text: Optional[torch.Tensor],
    shift_text: Optional[torch.Tensor],
    scale_text: Optional[torch.Tensor],
    eps: float,
) -> None:
    """`ln_modulate_fp8` into the caller's ``codes`` and ``scales`` (`empty_codes`), as an op that torch.compile keeps
    whole; the text segment's three tensors or None."""
    text = None if x_text is None else (x_text, shift_text, scale_text)
    ln_modulate_fp8(x, shift, scale, text, eps=eps, out=(codes, scales))
    _announce("ln_modulate", "a FLUX.3 block ran its LayerNorm-modulate and FP8 quantization as one kernel.")


@_fp8_per_token_ln_modulate.register_fake
def _(codes, scales, x, shift, scale, x_text, shift_text, scale_text, eps):
    return None


@torch.library.custom_op(
    "xfuser::fp8_per_token_residual_ln_modulate", mutates_args=("codes", "scales", "h_out", "h_text_out")
)
def _fp8_per_token_residual_ln_modulate(
    codes: torch.Tensor,
    scales: torch.Tensor,
    h_out: torch.Tensor,
    h_text_out: Optional[torch.Tensor],
    h: torch.Tensor,
    attn: torch.Tensor,
    ff: torch.Tensor,
    gate: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    h_text: Optional[torch.Tensor],
    gate_text: Optional[torch.Tensor],
    shift_text: Optional[torch.Tensor],
    scale_text: Optional[torch.Tensor],
    eps: float,
) -> None:
    """`residual_ln_modulate_fp8` into the caller's outputs (`empty_residual_outputs`), as an op that torch.compile
    keeps whole; the text segment's four tensors and its sum, or None."""
    text = None if h_text is None else (h_text, gate_text, shift_text, scale_text)
    out = (codes, scales, h_out, h_text_out)
    residual_ln_modulate_fp8(h, attn, ff, gate, shift, scale, text, eps=eps, out=out)
    _announce("residual", "a FLUX.3 block added the previous block's residual in its LayerNorm-modulate-FP8 kernel.")


@_fp8_per_token_residual_ln_modulate.register_fake
def _(
    codes, scales, h_out, h_text_out, h, attn, ff, gate, shift, scale, h_text, gate_text, shift_text, scale_text, eps
):
    return None


def _stock(x, mod, eps):
    """A FLUX.3 block's LayerNorm and modulation of its input."""
    shift, scale, _ = torch.chunk(mod, 3, dim=-1)
    return (1 + scale) * torch.nn.functional.layer_norm(x, (x.shape[-1],), None, None, eps) + shift


def _stock_joint(x, mod, x_text, mod_text, eps):
    return torch.cat([_stock(x_text, mod_text, eps), _stock(x, mod, eps)], dim=1)


def _stock_residual(h, attn, ff, mod):
    """`Flux3ModeTransformerBlock.forward`'s gated residual."""
    _, _, gate = torch.chunk(mod, 3, dim=-1)
    return h + gate * (attn + ff)


def _stock_joint_residual(h, h_text, attn, ff, mod, mod_text):
    """`Flux3SingleTransformerBlock.forward`'s gated residual: the content rows' sum, then the text rows'."""
    _, _, gate = torch.chunk(mod, 3, dim=-1)
    _, _, gate_text = torch.chunk(mod_text, 3, dim=-1)
    context, content = torch.split(attn + ff, [h_text.shape[1], h.shape[1]], dim=1)
    return h + gate * content, h_text + gate_text * context


# The runner's reduction settings without --inductor_autotune_reductions (base_model's _compile_model): one heuristic
# configuration per reduction. The probes compile the stock path under them.
_REDUCTION_SETTINGS = {"test_configs.force_filter_reduction_configs": True, "dynamic_scale_rblock": False}


def reduction_settings() -> dict:
    """`_REDUCTION_SETTINGS` that this torch's Inductor config has, for ``torch._inductor.config.patch``."""
    from torch._inductor import config

    settings = {}
    for name, value in _REDUCTION_SETTINGS.items():
        holder, _, leaf = name.rpartition(".")
        if hasattr(getattr(config, holder) if holder else config, leaf):
            settings[name] = value
    return settings


def _compiled(fn, *args):
    from torch._inductor import config

    with config.patch(reduction_settings()):
        return torch.compile(fn, fullgraph=True, dynamic=False)(*args)


def _probe_inputs(k: int, device: torch.device):
    """Probe rows [1, n, k] (1 % of the channels 20 times larger) and [1, n, 3k] modulations, one row for all."""
    generator = torch.Generator().manual_seed(_PROBE_SEED)

    def rows(n):
        r = torch.randn(1, n, k, generator=generator)
        r[..., : max(1, k // 100)] *= 20.0
        return r.to(device, torch.bfloat16)

    def mod(n):
        return (torch.randn(1, 1, 3 * k, generator=generator) * 0.5).to(device, torch.bfloat16).expand(-1, n, -1)

    return rows, mod


def _part(mod, i):
    """Part ``i`` (shift, scale, gate) of a modulation's [3K] row."""
    return torch.chunk(mod[0, 0], 3)[i]


def _differing(pairs) -> int:
    """How many elements differ in their bits, summed over (actual, expected) pairs."""
    count = 0
    for actual, expected in pairs:
        bits = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[actual.element_size()]
        count += int((actual.reshape(-1).view(bits) != expected.reshape(-1).view(bits)).sum())
    return count


@functools.lru_cache(maxsize=None)
def _probe(k: int, eps: float, device: torch.device) -> Optional[str]:
    from xfuser.model_executor.layers.fp8_per_token_linear import _quantize_rows

    rows, mod = _probe_inputs(k, device)
    x, x_text = rows(_PROBE_ROWS), rows(_PROBE_TEXT_ROWS)
    m, m_text = mod(_PROBE_ROWS), mod(_PROBE_TEXT_ROWS)
    try:
        text = (x_text, _part(m_text, 0), _part(m_text, 1))
        cases = {
            "one segment": (_compiled(_stock, x, m, eps), ln_modulate_fp8(x, _part(m, 0), _part(m, 1), eps=eps)),
            "two segments": (
                _compiled(_stock_joint, x, m, x_text, m_text, eps),
                ln_modulate_fp8(x, _part(m, 0), _part(m, 1), text, eps=eps),
            ),
        }
        for name, (stock, actual) in cases.items():
            differing = _differing(zip(actual, _quantize_rows()(stock.reshape(-1, k), quant_dtype=FP8_DTYPE)))
            if differing:
                return f"it differs from the stock path in {differing} codes and scales of the {name} probe rows"
    except Exception as error:  # noqa: BLE001 - a kernel or compiler that fails here keeps the stock path
        return f"its probe failed ({type(error).__name__}: {str(error)[:200]})"
    return None


@functools.lru_cache(maxsize=None)
def _residual_probe(k: int, eps: float, device: torch.device) -> Optional[str]:
    rows, mod = _probe_inputs(k, device)
    n, t = _PROBE_ROWS, _PROBE_TEXT_ROWS
    h, h_text, attn, ff = rows(n), rows(t), rows(t + n), rows(t + n)
    # The residual's modulation (its gate) and the next block's (shift and scale).
    m, m_text, m_next, m_next_text = mod(n), mod(t), mod(n), mod(t)
    # A quarter of the rows sum to near zero: h is -(gate * (attn + ff)), rounded to bf16.
    total = attn.float() + ff.float()
    h[:, : n // 4] = (-_part(m, 2).float() * total[:, t:])[:, : n // 4].to(torch.bfloat16)
    h_text[:, : t // 4] = (-_part(m_text, 2).float() * total[:, :t])[:, : t // 4].to(torch.bfloat16)
    shift, scale = _part(m_next, 0), _part(m_next, 1)
    try:
        attn_b, ff_b = attn[:, t:], ff[:, t:]
        one = _compiled(_stock_residual, h, attn_b, ff_b, m)
        two, two_text = _compiled(_stock_joint_residual, h, h_text, attn, ff, m, m_text)
        text = (_part(m_next_text, 0), _part(m_next_text, 1))
        cases = {
            "one segment": (
                residual_ln_modulate_fp8(h, attn_b, ff_b, _part(m, 2), shift, scale, eps=eps)[:3],
                (*ln_modulate_fp8(one, shift, scale, eps=eps), one),
            ),
            "two segments": (
                residual_ln_modulate_fp8(
                    h, attn, ff, _part(m, 2), shift, scale, (h_text, _part(m_text, 2), *text), eps=eps
                ),
                (*ln_modulate_fp8(two, shift, scale, (two_text, *text), eps=eps), two, two_text),
            ),
        }
        for name, (actual, expected) in cases.items():
            differing = _differing(zip(actual, expected))
            if differing:
                return f"it differs from the stock path in {differing} sums, codes and scales of the {name} probe rows"
    except Exception as error:  # noqa: BLE001 - a kernel or compiler that fails here keeps the stock path
        return f"its probe failed ({type(error).__name__}: {str(error)[:200]})"
    return None


def probe_reason(k: int, eps: float, device: torch.device, residual: bool = False) -> Optional[str]:
    """None where the kernel gives the stock path's codes and scales bit for bit on probe rows of width ``k``, one
    and two segments, on ``device``: Inductor's compiled LayerNorm-modulate under the runner's default reduction
    settings, then AITER's quantization. Else why not. With ``residual``, the residual form instead, against
    Inductor's compiled gated residual of the FLUX.3 blocks, then the kernel: the sum, codes and scales. Checked
    once per width, eps and device."""
    reason = k_reason(k)
    if reason is not None:
        return reason
    if torch.version.hip is None:
        return "its reciprocal is the ROCm instruction v_rcp_f32"
    if triton is None:
        return "Triton is not installed"
    device = torch.device(device)
    if device.type != "cuda":
        return "the weights are not on a GPU"
    return (_residual_probe if residual else _probe)(k, float(eps), device)
