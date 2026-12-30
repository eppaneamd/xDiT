"""A feed-forward's activation and the per-token FP8 quantization of its output in one Triton kernel.

What it replaces
----------------
A feed-forward applies GELU or SwiGLU to one GEMM's output and hands the result to another. On per-token FP8 linears
(``fp8_per_token_linear``) one kernel writes the activation in bf16, and then the second GEMM quantizes it. This kernel
writes only what that GEMM reads: the FP8 codes and one fp32 scale per row.

Numerics
--------
fp32 throughout, with the one bf16 rounding of the compiled path it replaces: that of the activation, before it is
quantized. Both activations are a product with a sigmoid: SwiGLU as it is defined, and tanh-approximated GELU because
``(1 + tanh(z)) / 2`` is ``sigmoid(2 z)``.
"""

import math
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - only where Triton is absent
    triton = None

FP8_DTYPE = torch.float8_e4m3fn


def available() -> bool:
    return triton is not None


if triton is not None:

    @triton.jit
    def _kernel(
        x_ptr,
        other_ptr,
        prefix_ptr,
        codes_ptr,
        row_scales_ptr,
        X_STRIDE,
        OTHER_STRIDE,
        PREFIX_STRIDE,
        H: tl.constexpr,
        P: tl.constexpr,
        SWIGLU: tl.constexpr,
        BIAS: tl.constexpr,
        FP8_MAX: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        # One row per program: P columns as they are, then the H activated ones.
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        x = tl.load(x_ptr + row * X_STRIDE + cols, mask=mask, other=0.0).to(tl.float32)
        if SWIGLU:
            other = tl.load(other_ptr + row * OTHER_STRIDE + cols, mask=mask, other=0.0).to(tl.float32)
            y = x * other / (1.0 + tl.exp(-x))
        else:
            if BIAS:
                x += tl.load(other_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = x / (1.0 + tl.exp(-1.5957691216057308 * (x + 0.044715 * x * x * x)))  # 2 * sqrt(2 / pi)
        # The GEMM would quantize the bf16 value.
        y = y.to(tl.bfloat16).to(tl.float32)
        largest = tl.max(tl.abs(y), 0)
        if P:
            prefix_cols = tl.arange(0, BLOCK_P)
            prefix_mask = prefix_cols < P
            prefix = tl.load(prefix_ptr + row * PREFIX_STRIDE + prefix_cols, mask=prefix_mask, other=0.0).to(tl.float32)
            largest = tl.maximum(largest, tl.max(tl.abs(prefix), 0))

        # The floor keeps a row of zeros finite: its codes are 0.
        row_scale = tl.maximum(largest / FP8_MAX, 1e-30)
        inverse = 1.0 / row_scale
        tl.store(row_scales_ptr + row, row_scale)
        codes_ptr += row * (P + H)
        if P:
            tl.store(codes_ptr + prefix_cols, (prefix * inverse).to(tl.float8e4nv), mask=prefix_mask)
        tl.store(codes_ptr + P + cols, (y * inverse).to(tl.float8e4nv), mask=mask)


def _rows(t: torch.Tensor) -> torch.Tensor:
    """``t`` as [rows, width], each row contiguous; the rows may lie apart, as a gate's half of a GEMM's output does."""
    t = t.reshape(-1, t.shape[-1])
    return t if t.stride(1) == 1 else t.contiguous()


@torch.library.custom_op("xfuser::fp8_per_token_activation", mutates_args=())
def _fp8_per_token_activation(
    x: torch.Tensor, swiglu: bool, other: Optional[torch.Tensor] = None, prefix: Optional[torch.Tensor] = None
) -> tuple[torch.Tensor, torch.Tensor]:
    x = _rows(x)
    rows, h = x.shape
    bias = other is not None and not swiglu
    other = x if other is None else _rows(other)  # without one, not read
    p = 0 if prefix is None else prefix.shape[-1]
    prefix = x if prefix is None else _rows(prefix)
    codes = torch.empty((rows, p + h), dtype=FP8_DTYPE, device=x.device)
    row_scales = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    if rows:
        _kernel[(rows,)](
            x,
            other,
            prefix,
            codes,
            row_scales,
            x.stride(0),
            other.stride(0),
            prefix.stride(0),
            H=h,
            P=p,
            SWIGLU=swiglu,
            BIAS=bias,
            FP8_MAX=torch.finfo(FP8_DTYPE).max,
            BLOCK_H=triton.next_power_of_2(h),
            BLOCK_P=triton.next_power_of_2(max(p, 1)),
            num_warps=4,
        )
    return codes, row_scales


@_fp8_per_token_activation.register_fake
def _(x, swiglu, other=None, prefix=None):
    rows = math.prod(x.shape[:-1])  # Size.numel() would fix a dynamic row count, and with it the caller's graph
    k = x.shape[-1] + (0 if prefix is None else prefix.shape[-1])
    return x.new_empty((rows, k), dtype=FP8_DTYPE), x.new_empty((rows, 1), dtype=torch.float32)


def activation_fp8(
    x: torch.Tensor,
    swiglu: bool,
    other: Optional[torch.Tensor] = None,
    prefix: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 codes [rows, P + H] and fp32 scales [rows, 1] of ``cat([prefix, y], -1)`` with ``y`` ``silu(x) * other``, or
    without ``swiglu`` ``gelu(x + other, approximate="tanh")``. bf16 ``x`` [..., H], ``other`` like ``x`` or a bias [H],
    ``prefix`` [..., P]."""
    return torch.ops.xfuser.fp8_per_token_activation(x, swiglu, other, prefix)
