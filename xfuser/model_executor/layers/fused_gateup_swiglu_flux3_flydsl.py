"""FLUX.3's feed-forward gate-up GEMM and SwiGLU as one AITER FlyDSL GEMM (gfx950).

diffusers' ``Flux3FeedForward`` computes ``linear_out(silu(y[..., :N/2]) * y[..., N/2:])`` with
``y = linear_in(x)``. Compiled, torch's GEMM writes ``y``, [M, N] in bf16, and an Inductor kernel reads it
back for the SiLU-mul. AITER's FlyDSL half-tile GEMM with its SwiGLU epilogue
(``flydsl_hgemm(..., swiglu=True)``, ROCm/aiter#9968) applies ``silu(gate) * up`` to the fp32
accumulators and writes only the [M, N/2] result.

Numerics
--------
The stock path rounds the gate and up products to bf16 before the SiLU-mul, then rounds its result;
the kernel rounds once. Its output is closer to fp32 math than the stock path's, so images change.

Envelope
--------
gfx950 and an AITER whose ``flydsl_hgemm`` takes ``swiglu``; inference (grad off); a ``linear_in`` that
is an ``nn.Linear`` without bias whose weight is an ordinary contiguous bf16 parameter of a shape in
``MIN_ROWS``; a bf16 input on the weight's GPU with at least that many rows (batch x tokens), and below
2 GiB. ``rows_in_range`` decides the rows, ``gateup_swiglu`` the rest; elsewhere the feed-forward runs as
diffusers builds it. On gfx950 with an AITER without ``swiglu``, the first call that is otherwise eligible
logs a warning once.

The checks on tensors and modules are guards under torch.compile and import nothing, so they break
no graph. The arch and AITER check imports AITER and may log, which Dynamo cannot trace: under
``assume_constant_result`` it runs in Python while Dynamo traces, and the graph holds its result. The
launch is a custom op, opaque to Dynamo.

The row count is decided outside the compiled block. A check on it there bounds the block's dynamic row
count; on ROCm, Inductor then tags more of the block kernels' pointer arguments ``tt.pointer_range=32``
(all 32 at 1024x1024 under Ulysses 4, against 4 without the bound), and Triton compiles the block's
normalization kernels to other floating-point instructions. The image then changes where the kernel never
runs. The transformer calls ``rows_in_range`` before its compiled blocks, per call.
"""

from typing import Optional

import torch

from xfuser.core.attention.requirements import ARCH, PARAM
from xfuser.core.utils.aiter_imports import require_aiter
from xfuser.logger import init_logger, warn_once

logger = init_logger(__name__)

_GEMM_MODULE = "aiter.ops.flydsl.gemm_kernels"
_GFX950 = ARCH("gfx950")
_SWIGLU_EPILOGUE = PARAM(f"{_GEMM_MODULE}:flydsl_hgemm", "swiglu")

# The gate-up weight shapes (N, K) whose fused GEMM was timed against torch's GEMM plus the SiLU-mul, each
# with its row threshold (batch x tokens): the lowest row count at which ROCm/aiter#9968 measured the
# fused call faster in all 20 rounds. FLUX.3 klein base on MI350X: slower at 1024 rows, within noise at
# 2048; faster than AITER's silu_and_mul by 3-13 % at 3000, 4096, 4116 and 8192 rows (ROCm/aiter#9968),
# and than Inductor's by 5-7 % at 2500, 4096, 4116, 8192, 16384 and 16464 rows.
MIN_ROWS = {(18432, 3072): 3000}

# The kernel computes its loads' offsets in 32-bit integers (gemm_a16w16_gfx950), some of them in bytes:
# a bf16 input stays below 2 GiB.
_MAX_INPUT_ELEMENTS = 1 << 30

# The tile those timings used: AITER's half-tile interleaved 256 x 256 x 64 config.
_TILE = dict(policy="hti", block_m=256, block_n=256, block_k=64, stages=2, m_waves=2, n_waves=4)

# The kernel's loads are 16 bytes wide and need a 16-byte-aligned input (gemm_a16w16 refuses others).
_ALIGNMENT = 16

_logged = False


@torch.compiler.assume_constant_result
def _available() -> bool:
    """Whether this process's GPU is a gfx950 and the installed AITER has the SwiGLU epilogue."""
    if not _GFX950.satisfied():
        return False
    reason = _SWIGLU_EPILOGUE.unmet()
    if reason is not None:
        warn_once(
            logger,
            f"FLUX.3's feed-forwards keep the separate gate-up GEMM and SiLU-mul: {reason}. "
            "An AITER with ROCm/aiter#9968 runs them as one FlyDSL GEMM on gfx950.",
        )
        return False
    return True


def _on_kernel_gpu(x: torch.Tensor) -> bool:
    """Whether ``x`` is on a GPU where the fused GEMM runs."""
    return x.is_cuda and _available()


def rows_in_range(linear_in: torch.nn.Module, rows: int) -> bool:
    """Whether ``rows`` rows (batch x tokens) of input to ``linear_in`` are in the kernel's range: at least its
    weight shape's ``MIN_ROWS``, and below 2 GiB. Decided outside the compiled block (module docstring)."""
    # Another module in the linear's place, such as an FP8 linear whose weight is None, never takes the kernel.
    if type(linear_in) is not torch.nn.Linear:
        return False
    weight = linear_in.weight
    min_rows = MIN_ROWS.get(tuple(weight.shape))
    return min_rows is not None and min_rows <= rows and rows * weight.shape[1] < _MAX_INPUT_ELEMENTS


def gateup_swiglu(linear_in: torch.nn.Module, x: torch.Tensor) -> Optional[torch.Tensor]:
    """``Flux3SwiGLU()(linear_in(x))`` from one AITER FlyDSL GEMM, or None outside the envelope. The caller
    has checked ``x``'s rows with ``rows_in_range``; this checks the rest, with no check on the row count."""
    if torch.is_grad_enabled() or type(linear_in) is not torch.nn.Linear or linear_in.bias is not None:
        return None
    weight = linear_in.weight
    # A quantized (torchao) or sharded (DTensor) weight is a tensor subclass. This checks the type
    # without plain_linear, whose torchao import would break the graph where torchao is missing.
    if type(weight) is not torch.nn.Parameter:
        return None
    if tuple(weight.shape) not in MIN_ROWS or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        return None
    k = weight.shape[1]
    if x.dtype != torch.bfloat16 or x.device != weight.device or x.shape[-1] != k:
        return None
    if not _on_kernel_gpu(x):
        return None
    hidden = torch.ops.xfuser.flux3_ff_gateup_swiglu(x.reshape(-1, k), weight)
    return hidden.unflatten(0, x.shape[:-1])


@torch.library.custom_op("xfuser::flux3_ff_gateup_swiglu", mutates_args=())
def flux3_ff_gateup_swiglu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """silu(x @ weight[:N/2].T) * (x @ weight[N/2:].T): [M, K] and [N, K] in, [M, N/2] out."""
    global _logged
    if x.data_ptr() % _ALIGNMENT:
        x = x.clone(memory_format=torch.contiguous_format)
    out = require_aiter(_GEMM_MODULE).flydsl_hgemm(x, weight, swiglu=True, **_TILE)
    if not _logged:
        # Once per process, from every rank: each rank selects the kernel on its own GPU.
        _logged = True
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        logger.info(
            f"rank {rank}: a FLUX.3 feed-forward of {x.shape[0]} rows ran its gate-up GEMM and SwiGLU "
            "as one AITER FlyDSL kernel"
        )
    return out


@flux3_ff_gateup_swiglu.register_fake
def _(x, weight):
    return x.new_empty((x.shape[0], weight.shape[0] // 2))
