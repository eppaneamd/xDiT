"""A SwiGLU feed-forward's gate-up GEMM and SwiGLU in one AITER kernel, on per-token FP8 linears (gfx950).

With per-token FP8 linears (``fp8_per_token_linear``), a SwiGLU feed-forward runs its gate-up linear, an
FP8 GEMM to a bf16 ``[M, 2d]`` output, then SiLU of the gate half times the up half, and its down linear
quantizes that ``[M, d]`` result for its own FP8 GEMM. AITER's ``flydsl_8wave_gemm_a8_swiglu``
(ROCm/aiter#9967) applies ``silu(G) * U`` to the gate-up GEMM's fp32 accumulators and writes only the bf16
``[M, d]`` result, so the ``[M, 2d]`` output is neither written nor read back.

``fuse_gateup_swiglu`` gives each feed-forward it fuses a copy of its FP8 gate-up weight in the kernel's
``shuffle_weight`` (16, 16) layout. A bf16 call of ``MIN_ROWS`` rows or more, up to the kernel's buffer
limit, then runs the gate-up linear's per-token quantization of its input and the kernel in one custom op,
and the down linear as before. Other calls run the feed-forward's own forward, so the gate-up linear keeps
its weight.

Opt-in with ``XFUSER_FP8_GATEUP_SWIGLU=1``, as ``XFUSER_FP8_PRESHUFFLE`` is for the block-scale FP8 linear.
The kernel changes the output: it rounds ``silu(G) * U`` once, where the linears round ``G`` and ``U`` to
bf16 first. The weight copy costs ``2d x K`` bytes per feed-forward, and the kernel is not in
a released AITER. Where the installed AITER lacks it, or a probe of it with a feed-forward's own weights
fails, the feed-forwards keep their linears, with a warning.
"""

import functools
import os
from typing import Iterable, Optional

import torch
import torch.nn as nn

from xfuser.core.utils.aiter_imports import import_failure_reason, load_aiter, require_aiter
from xfuser.logger import init_logger
from xfuser.model_executor.layers.fp8_per_token_linear import _quantize_rows, xFuserFP8PerTokenLinear

logger = init_logger(__name__)

GATE = "XFUSER_FP8_GATEUP_SWIGLU"
_KERNEL_MODULE = "aiter.ops.flydsl.gemm_a8w8_8wave_swiglu"
_KERNEL = "flydsl_8wave_gemm_a8_swiglu"
# What this module calls in the kernel's module.
_KERNEL_APIS = (_KERNEL, "check_buffer_sizes")
_KERNEL_PR = "ROCm/aiter#9967"

# The fewest rows (tokens) with which a call takes the kernel; fewer rows run the linears.
MIN_ROWS = 3000

# The load-time probe: rows of a random input, and the largest relative L2 distance of any row from SwiGLU in
# fp32 on the gate-up linear's output. The linear rounds G and U to bf16 (2^-9 relative each) and the kernel
# rounds its output once, so the rows differ by a few bf16 roundings: 2^-6 is over four times the probe's
# distance with a random weight of FLUX.3 klein base's size. 300 rows: a full 256-row tile and a partial one,
# as FLUX.3 klein base's 4,116-row calls end in (16 x 256 + 20).
_PROBE_ROWS = 300
_PROBE_RTOL = 2**-6

# Whether this process has logged a feed-forward's first call of the kernel.
_announced = False


def requested() -> bool:
    """Whether XFUSER_FP8_GATEUP_SWIGLU asks for the fused kernel (any value but 0; unset is 0)."""
    return os.environ.get(GATE, "0") != "0"


def _kernel():
    return getattr(require_aiter(_KERNEL_MODULE), _KERNEL)


def kernel_reason() -> Optional[str]:
    """None where the installed AITER has the fused kernel, else why not."""
    module = load_aiter(_KERNEL_MODULE)
    if module is None:
        return f"{import_failure_reason(_KERNEL_MODULE)}; {_KERNEL_PR} adds {_KERNEL}"
    missing = [name for name in _KERNEL_APIS if getattr(module, name, None) is None]
    if missing:
        return f"{_KERNEL_MODULE} has no {', '.join(missing)}, which {_KERNEL_PR} adds"
    return None


@torch.library.custom_op("xfuser::fp8_per_token_gateup_swiglu", mutates_args=())
def _fp8_per_token_gateup_swiglu(
    x: torch.Tensor, weight_shuffled: torch.Tensor, weight_scale: torch.Tensor
) -> torch.Tensor:
    """x [M, K] bf16; the gate-up weight [2d, K] FP8 in shuffle_weight's (16, 16) layout, gate rows first, and
    its [1, 2d] float32 scales -> silu(G) * U [M, d] bf16."""
    global _announced
    x_fp8, x_scale = _quantize_rows()(x, quant_dtype=weight_shuffled.dtype)
    out = _kernel()(x_fp8, weight_shuffled, x_scale, weight_scale)
    # The load-time probe's call, with fewer rows, leaves the line to a feed-forward's first call.
    if not _announced and x.shape[0] >= MIN_ROWS:
        _announced = True
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        logger.info(f"rank {rank}: a feed-forward ran AITER's fused FP8 gate-up GEMM and SwiGLU on {x.shape[0]} rows.")
    return out


@_fp8_per_token_gateup_swiglu.register_fake
def _(x: torch.Tensor, weight_shuffled: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight_shuffled.shape[0] // 2), dtype=torch.bfloat16)


def gateup_swiglu(feedforward: nn.Module, x: torch.Tensor) -> Optional[torch.Tensor]:
    """silu(G) * U of ``feedforward``'s gate-up linear on ``x`` [..., K] through the fused kernel, or None
    where the call keeps the linears: fewer than MIN_ROWS rows, more than the kernel's buffers hold, or an
    input that is not bf16."""
    linear_in = feedforward.linear_in
    rows = x.numel() // linear_in.in_features
    if x.dtype != torch.bfloat16 or not MIN_ROWS <= rows <= feedforward.gateup_swiglu_max_rows:
        return None
    out = torch.ops.xfuser.fp8_per_token_gateup_swiglu(
        x.reshape(rows, linear_in.in_features).contiguous(), feedforward.gateup_weight_shuffled, linear_in.weight_scale
    )
    return out.view(*x.shape[:-1], linear_in.out_features // 2)


def swiglu_pair(feedforward: nn.Module) -> bool:
    """Whether ``feedforward``'s ``linear_in`` and ``linear_out`` are per-token FP8 linears without bias, the
    down linear taking half the gate-up width."""
    linear_in, linear_out = getattr(feedforward, "linear_in", None), getattr(feedforward, "linear_out", None)
    if type(linear_in) is not xFuserFP8PerTokenLinear or type(linear_out) is not xFuserFP8PerTokenLinear:
        return False
    return linear_in.bias is None and linear_out.bias is None and linear_in.out_features == 2 * linear_out.in_features


@functools.lru_cache(maxsize=None)
def _max_rows(n: int, k: int) -> int:
    """The most rows the kernel's buffer-size check takes at gate-up width ``n`` and ``k``: its own check,
    bisected, so no bound is copied here."""
    check = require_aiter(_KERNEL_MODULE).check_buffer_sizes
    low, high = 0, 2**31
    while high - low > 1:
        middle = (low + high) // 2
        try:
            check(middle, n, k)
            low = middle
        except ValueError:
            high = middle
    return low


def _shuffle(weight: torch.Tensor) -> torch.Tensor:
    return require_aiter("aiter.ops.shuffle").shuffle_weight(weight, layout=(16, 16)).contiguous()


@torch.no_grad()
def _probe(feedforward: nn.Module) -> tuple[Optional[str], Optional[torch.Tensor]]:
    """Why the kernel cannot run ``feedforward``'s gate-up weight here (None where it can), and the weight in
    the kernel's layout. It can where the weight is on a GPU, AITER's shuffle_weight takes it, and the kernel,
    on a random input, gives the gate-up linear's SwiGLU output within _PROBE_RTOL per row. The first call also
    compiles the kernel, here at load and outside any timed or captured region."""
    linear_in = feedforward.linear_in
    weight = linear_in.weight_fp8
    if weight.device.type != "cuda":
        return "the gate-up weight is not on a GPU", None
    try:
        shuffled = _shuffle(weight)
    except Exception as error:  # noqa: BLE001 - a layout AITER refuses keeps the linears
        return f"shuffle_weight refused the gate-up weight ({type(error).__name__}: {str(error)[:200]})", None
    generator = torch.Generator(device=weight.device).manual_seed(0)
    x = torch.randn(
        (_PROBE_ROWS, linear_in.in_features), device=weight.device, dtype=torch.bfloat16, generator=generator
    )
    try:
        fused = torch.ops.xfuser.fp8_per_token_gateup_swiglu(x, shuffled, linear_in.weight_scale).float()
    except Exception as error:  # noqa: BLE001 - a kernel that refuses or fails to build keeps the linears
        return f"{_KERNEL} raised {type(error).__name__}: {str(error)[:200]}", None
    gate, up = linear_in(x).float().chunk(2, dim=-1)
    expected = torch.nn.functional.silu(gate) * up
    distance = ((fused - expected).norm(dim=-1) / expected.norm(dim=-1).clamp_min(1e-30)).max().item()
    if not distance <= _PROBE_RTOL:
        return f"{_KERNEL} is {distance:.3g} (relative L2) from the linears on a probe, over {_PROBE_RTOL:.3g}", None
    return None, shuffled


def fuse_gateup_swiglu(feedforwards: Iterable[nn.Module], fused_class: type) -> tuple[int, Optional[str]]:
    """Have each feed-forward among ``feedforwards`` whose linears form a per-token FP8 SwiGLU pair
    (`swiglu_pair`) run its gate-up GEMM and SwiGLU in the fused kernel: a copy of its gate-up weight in the
    kernel's layout, and ``fused_class``, whose forward calls `gateup_swiglu`.

    The kernel is probed once per gate-up shape and device, with the first such feed-forward's weights
    (`_probe`). Returns how many feed-forwards it changed, and why the others keep their linears (None when
    none does)."""
    feedforwards = list(feedforwards)
    pairs = [ff for ff in feedforwards if swiglu_pair(ff)]
    reasons = set()
    if len(pairs) < len(feedforwards):
        reasons.add(f"{len(feedforwards) - len(pairs)} have no per-token FP8 linear pair")
    kernel = kernel_reason() if pairs else None
    if kernel is not None:
        reasons.add(kernel)
        pairs = []
    # (gate-up weight shape, device) -> None once the probe passed, else why its feed-forwards keep the linears.
    probed: dict = {}
    fused = 0
    for ff in pairs:
        weight = ff.linear_in.weight_fp8
        key = (tuple(weight.shape), weight.device)
        if key not in probed:
            probed[key], shuffled = _probe(ff)
        elif probed[key] is None:
            # The probe of this shape passed: an error here (out of memory) is not a refusal.
            shuffled = _shuffle(weight)
        if probed[key] is not None:
            continue
        ff.register_buffer("gateup_weight_shuffled", shuffled, persistent=False)
        ff.gateup_swiglu_max_rows = _max_rows(*weight.shape)
        ff.__class__ = fused_class
        fused += 1
    reasons.update(r for r in probed.values() if r is not None)
    return fused, "; ".join(sorted(reasons)) or None
