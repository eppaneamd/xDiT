"""FP8 linear with one scale per activation row and weight output channel, on hipBLASLt (AITER hipb_mm).

The weight is quantized once at load, one scale per output channel. Each call quantizes its input with
one scale per row (token) and runs hipBLASLt's row-scaled FP8 GEMM through AITER's hipb_mm. The
quantization and the GEMM are one custom op, so torch.compile keeps both in the compiled region.

A caller that projects one input with several of these GEMMs can instead quantize the input once in
the graph torch.compile traces (`quantize_traced`): torch ops with AITER's arithmetic, which Inductor
can fuse with the kernel that produces the input, and an op for the GEMM alone (``quantized`` of
`fp8_per_token_linear`). usp_sdma's grouped Q/K/V projection does so for linears a model chose
(`quantize_inputs_in_graph`). The codes are AITER's for the values that kernel computes, but a
producer that reduces can compute other values once fused: Inductor picks a reduction's block size
and warps by the kernel's loads and reductions, so a LayerNorm fused with quantizations can sum its
mean and variance in another order than alone.

With torch 2.14 and the runner's compile settings, FLUX.3's LayerNorm-modulate kernels kept their
configuration with up to two quantizations fused into them; with three, they took another above 512
rows. One that also fused the join of text and image rows took another with two. FLUX.3's images
stayed byte for byte with two head groups' quantizations fused, and changed with the gate-up
projection's added. So the grouped projection quantizes its input once for all head groups, and a
linear's own call keeps AITER's quantization.
"""

import functools
import struct
from typing import Optional

import torch
import torch.nn as nn

from xfuser.core.utils.aiter_imports import require_aiter
from xfuser.core.utils.runner_utils import log
from xfuser.logger import init_logger, warn_once
from xfuser.model_executor.layers.fp8_linear import _rehome_sentinel

try:
    from torch._higher_order_ops.inline_asm_elementwise import inline_asm_elementwise
except ImportError:  # an older torch: compiled calls keep AITER's quantization
    inline_asm_elementwise = None

logger = init_logger(__name__)

# hipb_mm's row-scaled FP8 GEMM refuses other shapes (AITER gradlib/csrc/hipbsolgemm.cu: N >= 16,
# N % 16 == 0 and K % 16 == 0). TorchAO's FP8 config leaves the same linears unquantized.
_SHAPE_MULTIPLE = 16


def supports_shape(in_features: int, out_features: int) -> bool:
    """Whether hipb_mm's row-scaled FP8 GEMM takes a [*, in_features] x [in_features, out_features] product."""
    return (
        out_features >= _SHAPE_MULTIPLE and out_features % _SHAPE_MULTIPLE == 0 and in_features % _SHAPE_MULTIPLE == 0
    )


@functools.lru_cache(maxsize=1)
def _quantize_rows():
    # aiter.get_hip_quant builds its dispatch table on every call.
    aiter = require_aiter()
    return aiter.get_hip_quant(aiter.QuantType.per_Token)


@functools.lru_cache(maxsize=1)
def _hipblaslt():
    """AITER, after hipb_mm's hipBLASLt handle and workspace exist for this process's device.

    The extension holds one device's resources per process (aiter.ops.gradlib.hipb_create_extension),
    with a workspace allocated outside torch's caching allocator.
    """
    aiter = require_aiter()
    aiter.hipb_create_extension()
    return aiter


def quantize_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 [N, K] weight and its float32 [1, N] scales, one per output channel."""
    aiter = require_aiter()
    weight_fp8, scale = aiter.pertoken_quant(weight, quant_dtype=aiter.dtypes.fp8)
    return weight_fp8.contiguous(), scale.reshape(1, -1).to(torch.float32).contiguous()


def _gemm(x_fp8: torch.Tensor, x_scale: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    return _hipblaslt().hipb_mm(
        x_fp8,
        weight.t(),
        solution_index=-1,
        out_dtype=torch.bfloat16,
        scaleA=x_scale,
        scaleB=weight_scale,
    )


@torch.library.custom_op("xfuser::fp8_per_token_gemm", mutates_args=())
def _fp8_per_token_gemm(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    """x [M, K] bf16, weight [N, K] FP8, weight_scale [1, N] float32 -> [M, N] bf16."""
    if x.shape[0] == 0:
        return x.new_empty((0, weight.shape[0]))
    x_fp8, x_scale = _quantize_rows()(x, quant_dtype=weight.dtype)
    return _gemm(x_fp8, x_scale, weight, weight_scale)


@_fp8_per_token_gemm.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16)


_announced = False


@torch.library.custom_op("xfuser::fp8_per_token_gemm_prequantized", mutates_args=())
def _fp8_per_token_gemm_prequantized(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    after: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """x_fp8 [M, K] FP8 and x_scale [M, 1] float32 (`quantize_traced`), weight [N, K] FP8, weight_scale
    [1, N] float32 -> [M, N] bf16. `after` is not read: a graph runs the op that produced it first
    (usp_sdma's send token)."""
    global _announced
    if not _announced:
        _announced = True
        log("torch.compile: FP8 per-token linears quantize their inputs in the compiled graph.")
    if x_fp8.shape[0] == 0:
        return x_fp8.new_empty((0, weight.shape[0]), dtype=torch.bfloat16)
    return _gemm(x_fp8, x_scale, weight, weight_scale)


@_fp8_per_token_gemm_prequantized.register_fake
def _(x_fp8, x_scale, weight, weight_scale, after=None):
    return x_fp8.new_empty((x_fp8.shape[0], weight.shape[0]), dtype=torch.bfloat16)


# --- The input quantization in traced code ---------------------------------------------------
#
# AITER's per-token FP8 quantization (dynamic_per_token_scaled_quant_kernel, csrc/kernels/
# quant_kernels.cu) takes a row's max |x| over its bf16 values, the scale amax * fp32(1 / FP8_MAX),
# the scale's reciprocal by v_rcp_f32, x times that reciprocal, clamped to +-FP8_MAX by
# v_med3_f32 (NaN, as 0 * inf of a zero row, to -FP8_MAX), and converts with round to nearest
# even. `quantize_traced` does the same in torch ops, the reciprocal with the same instruction. A row
# holding a NaN differs: its max is NaN here, where AITER's fmaxf skips the NaN.

# v_rcp_f32 is not IEEE division: x / scale would round some codes differently.
_RCP_ASM = "v_rcp_f32 $0, $1"
# Per FP8 dtype: FP8_MAX, and fp32(1 / FP8_MAX), the float32 AITER's scale takes (inverted_DTYPE_MAX),
# which a Python float holds exactly.
_LIMITS = {
    dtype: (torch.finfo(dtype).max, struct.unpack("f", struct.pack("f", 1 / torch.finfo(dtype).max))[0])
    for dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
}
# 128 bf16 mantissas x 24 binades: the width of the check rows (`_check_rows`).
_CHECK_WIDTH = 3072
# FP8 dtype -> None where the traced quantization is AITER's, else why not (`traced_quantization_reason`).
_CHECKED = {}


def _reciprocal(scale: torch.Tensor) -> torch.Tensor:
    return inline_asm_elementwise(scale, asm_str=_RCP_ASM, constraints="=v,v", dtype=torch.float32)


def quantize_traced(x: torch.Tensor, fp8_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """x [..., K] -> the FP8 codes [M, K] and float32 scales [M, 1] of its M rows in bf16, as AITER's
    per-token quantization computes them, in torch ops that Inductor can fuse into the kernel producing x."""
    fp8_max, inverse_max = _LIMITS[fp8_dtype]
    x = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
    # Read through its bf16 bits (times 2^16, the shift into float32's upper half): Inductor keeps a
    # fused producer's result in float32, where AITER reads the stored bf16 tensor.
    x = (x.view(torch.int16).to(torch.int32) * 65536).view(torch.float32)
    scale = x.abs().amax(dim=-1, keepdim=True) * inverse_max
    y = x * _reciprocal(scale)
    y = torch.where(torch.isnan(y), -fp8_max, y.clamp(-fp8_max, fp8_max))
    return y.to(fp8_dtype), scale


def _check_rows() -> torch.Tensor:
    """[260, _CHECK_WIDTH] bf16 rows on the CPU, every value exact in bf16. Row r < 128 has max |x|
    2 (1 + r / 128), so each bf16 mantissa once, then elements +-(1 + m / 128) 2^(1 - e) for every
    mantissa m and binade e < 24, those of the max's binade capped at it, signs alternating. Rows
    128-255 are those negated; then a zero row, a row of +-0 with one 1, and rows 5 and 77 scaled by
    2^-60 and 2^60."""
    mantissas = 1 + torch.arange(128, dtype=torch.float32, device="cpu") / 128
    binades = torch.pow(2.0, 1 - torch.arange(24, dtype=torch.float32, device="cpu"))
    signs = 1 - 2 * ((torch.arange(24, device="cpu")[:, None] + torch.arange(128, device="cpu")) % 2)
    row_max = 2 * mantissas
    rows = (binades[:, None] * mantissas).expand(128, 24, 128).clone()
    rows[:, 0] = torch.minimum(rows[:, 0], row_max[:, None])
    rows = (rows * signs).flatten(1)
    rows[:, 0] = row_max
    signed_zeros = torch.where(torch.arange(_CHECK_WIDTH, device="cpu") % 2 == 0, 0.0, -0.0)
    signed_zeros[7] = 1.0
    extra = [torch.zeros(_CHECK_WIDTH, device="cpu"), signed_zeros, rows[5] * 2.0**-60, rows[77] * 2.0**60]
    return torch.cat([rows, -rows, torch.stack(extra)]).to(torch.bfloat16)


def _traced_quantization_check(fp8_dtype: torch.dtype, device: torch.device) -> Optional[str]:
    if torch.version.hip is None:
        return "its reciprocal is the ROCm instruction v_rcp_f32"
    if inline_asm_elementwise is None:
        return "this torch lacks torch._higher_order_ops.inline_asm_elementwise"
    x = _check_rows().to(device)
    expected_codes, expected_scales = _quantize_rows()(x, quant_dtype=fp8_dtype)
    try:
        codes, scales = torch.compile(quantize_traced, fullgraph=True, dynamic=False)(x, fp8_dtype)
    except Exception as error:  # a compiler that cannot build it keeps AITER's
        return f"it does not compile here ({type(error).__name__}: {str(error)[:200]})"
    differing = int((codes.view(torch.uint8) != expected_codes.view(torch.uint8)).sum()) + int(
        (scales.reshape(-1).view(torch.int32) != expected_scales.reshape(-1).view(torch.int32)).sum()
    )
    if differing:
        return f"it differs from AITER's in {differing} codes and scales of {x.shape[0]} check rows"
    return None


def traced_quantization_reason(fp8_dtype: torch.dtype, device: torch.device) -> Optional[str]:
    """None where `quantize_traced`, compiled, gives AITER's codes and scales bit for bit on
    `_check_rows`, else why it does not: checked once per process and FP8 dtype, on `device`."""
    if fp8_dtype not in _CHECKED:
        _CHECKED[fp8_dtype] = _traced_quantization_check(fp8_dtype, device)
    return _CHECKED[fp8_dtype]


def quantize_inputs_in_graph(linears) -> int:
    """Have the per-token FP8 Q/K/V linears among `linears` quantize their input once in the graph
    torch.compile traces where usp_sdma projects them one head group at a time
    (`usp_sdma._traced_fp8_input`), unless the traced quantization differs from AITER's here
    (`traced_quantization_reason`). Returns how many linears it set."""
    linears = [m for m in linears if type(m) is xFuserFP8PerTokenLinear]
    if not linears:
        return 0
    weight = linears[0].weight_fp8
    # Under CPU offload the weights wait on the host; the check runs on this process's GPU.
    device = weight.device if weight.device.type == "cuda" else torch.device("cuda")
    reason = traced_quantization_reason(weight.dtype, device)
    if reason is not None:
        warn_once(logger, f"FP8 per-token linears keep AITER's input quantization under torch.compile: {reason}.")
        return 0
    for linear in linears:
        linear.quantize_input_in_graph = True
    return len(linears)


def fp8_per_token_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    quantized: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    after: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """F.linear of ``input`` with an FP8 [N, K] weight and its [1, N] scales; the result in ``input``'s dtype.

    ``quantized``: ``input``'s codes and scales from `quantize_traced`, for calls that share one
    quantization of ``input`` (usp_sdma's grouped projection); the GEMM takes them and ``input`` is
    not read. ``after``, with ``quantized``: a tensor whose producer the graph runs before the GEMM
    (usp_sdma's send token)."""
    original_shape = input.shape
    if quantized is not None:
        output = torch.ops.xfuser.fp8_per_token_gemm_prequantized(*quantized, weight, weight_scale, after)
    else:
        x = input.reshape(-1, original_shape[-1])
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        output = torch.ops.xfuser.fp8_per_token_gemm(x.contiguous(), weight, weight_scale)
    if bias is not None:
        output = output + bias
    return output.to(input.dtype).view(*original_shape[:-1], weight.shape[0])


def gather_rows(linears, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 weight and scales holding output rows ``rows`` of each of ``linears`` in turn: the FP8 bytes
    and their scales as they are, not quantized again."""
    weight = torch.cat([m.weight_fp8.view(torch.uint8).index_select(0, rows) for m in linears])
    scale = torch.cat([m.weight_scale.index_select(1, rows) for m in linears], dim=1)
    return weight.view(linears[0].weight_fp8.dtype), scale.contiguous()


class xFuserFP8PerTokenLinear(nn.Module):
    """Drop-in BF16 nn.Linear: FP8 weight with a scale per output channel, FP8 input with a scale per
    row, hipBLASLt GEMM.

    ``weight`` is a 0-element sentinel of the original dtype outside the parameters and buffers, as in
    xFuserFP8BlockScaleLinear: code that reads ``linear.weight.dtype`` sees bf16.
    """

    # Set by `quantize_inputs_in_graph`; read by usp_sdma's grouped Q/K/V projection, not by `forward`.
    quantize_input_in_graph = False

    def __init__(self, in_features: int, out_features: int, bias: bool = True, device=None, dtype=None) -> None:
        super().__init__()
        if not supports_shape(in_features, out_features):
            raise ValueError(f"hipb_mm's row-scaled FP8 GEMM does not support N={out_features}, K={in_features}")
        self.in_features = in_features
        self.out_features = out_features
        self._compute_dtype = dtype or torch.bfloat16
        self.register_parameter("weight", None)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, device=device, dtype=dtype), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def load_and_quantize_weights(
        self,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        target = torch.device(device) if device is not None else weight.device
        if target.type == "meta":
            raise RuntimeError("FP8 per-token weights cannot be quantized on meta")
        _hipblaslt()
        weight_fp8, weight_scale = quantize_weight(weight.detach().to(target))
        self.weight_fp8 = nn.Parameter(weight_fp8, requires_grad=False)
        self.register_buffer("weight_scale", weight_scale, persistent=True)
        if bias is not None and self.bias is not None:
            self.bias = nn.Parameter(bias.detach().to(target), requires_grad=False)
        self._parameters.pop("weight", None)
        self.__dict__["weight"] = torch.empty(0, dtype=self._compute_dtype, device=target)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return fp8_per_token_linear(input, self.weight_fp8, self.weight_scale, self.bias)

    def _apply(self, fn, *args, **kwargs):
        """Carry the ``weight`` sentinel along with module moves (see xFuserFP8BlockScaleLinear._apply)."""
        module = super()._apply(fn, *args, **kwargs)
        sentinel = module.__dict__.get("weight")
        if sentinel is not None:
            module.__dict__["weight"] = _rehome_sentinel(sentinel, fn)
        return module

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"
