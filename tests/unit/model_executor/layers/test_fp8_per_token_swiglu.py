"""Which feed-forwards and calls take AITER's fused FP8 gate-up + SwiGLU kernel, and the fallback without it."""

import logging
import sys
from types import SimpleNamespace

import pytest
import torch
from diffusers.models.transformers.transformer_flux3 import Flux3FeedForward

from xfuser.core.utils import aiter_imports
from xfuser.model_executor.layers import fp8_per_token_swiglu as swiglu
from xfuser.model_executor.layers.fp8_per_token_linear import xFuserFP8PerTokenLinear
from xfuser.model_executor.models.transformers.transformer_flux3 import xFuserFlux3Fp8SwiGLUFeedForward

K, D = 32, 16


def _per_token(in_features, out_features, bias=False):
    """A per-token FP8 linear holding host tensors, as the loader leaves one under CPU offload."""
    layer = xFuserFP8PerTokenLinear(in_features, out_features, bias=bias, device="meta", dtype=torch.bfloat16)
    layer.weight_fp8 = torch.nn.Parameter(
        torch.randn(out_features, in_features).to(torch.float8_e4m3fn), requires_grad=False
    )
    layer.register_buffer("weight_scale", torch.rand(1, out_features))
    if bias:
        layer.bias = torch.nn.Parameter(torch.zeros(out_features), requires_grad=False)
    return layer


def _feedforward(linear_in=None, linear_out=None):
    ff = Flux3FeedForward(dim=K, dim_out=K, inner_dim=D)
    ff.linear_in = linear_in if linear_in is not None else _per_token(K, 2 * D)
    ff.linear_out = linear_out if linear_out is not None else _per_token(D, K)
    return ff


def _check_buffer_sizes(m, n, k):
    """The kernel's check: each buffer under 2**31 bytes (A [M, K] and B [N, K] FP8, C [M, N/2] bf16)."""
    if max(m * k, n * k, m * n) >= 2**31:
        raise ValueError("32-bit buffer offsets")


_KERNEL_MODULE = SimpleNamespace(flydsl_8wave_gemm_a8_swiglu=object(), check_buffer_sizes=_check_buffer_sizes)


def _fake_kernel(monkeypatch, calls):
    """Replace AITER at the quantization and the kernel; ``calls`` collects the kernel's inputs."""

    def quantize(x, quant_dtype):
        return x.to(quant_dtype), torch.ones(x.shape[0], 1)

    def kernel(x_fp8, weight, x_scale, w_scale):
        calls.append((x_fp8, weight, w_scale))
        return torch.zeros(x_fp8.shape[0], weight.shape[0] // 2, dtype=torch.bfloat16)

    monkeypatch.setattr(swiglu, "_quantize_rows", lambda: quantize)
    monkeypatch.setattr(swiglu, "_kernel", lambda: kernel)


@pytest.mark.parametrize(
    ("installed", "reason"),
    [
        (None, f"{swiglu._KERNEL_MODULE} is not installed; ROCm/aiter#9967 adds {swiglu._KERNEL}"),
        (
            SimpleNamespace(),
            f"{swiglu._KERNEL_MODULE} has no {swiglu._KERNEL}, check_buffer_sizes, which ROCm/aiter#9967 adds",
        ),
        (
            SimpleNamespace(flydsl_8wave_gemm_a8_swiglu=object()),
            f"{swiglu._KERNEL_MODULE} has no check_buffer_sizes, which ROCm/aiter#9967 adds",
        ),
        (_KERNEL_MODULE, "the gate-up weight is not on a GPU"),
    ],
    ids=["no-module", "no-kernel", "no-buffer-check", "host-weights"],
)
def test_feedforwards_keep_their_linears_where_the_kernel_cannot_run(monkeypatch, installed, reason):
    monkeypatch.setattr(aiter_imports, "_import_errors", {})
    monkeypatch.setitem(sys.modules, swiglu._KERNEL_MODULE, installed)
    feedforwards = [_feedforward(), _feedforward()]

    fused, why = swiglu.fuse_gateup_swiglu(feedforwards, xFuserFlux3Fp8SwiGLUFeedForward)

    assert (fused, why) == (0, reason)
    for ff in feedforwards:
        assert type(ff) is Flux3FeedForward and not hasattr(ff, "gateup_weight_shuffled")


@pytest.mark.parametrize(
    ("make", "pair"),
    [
        (lambda: _feedforward(), True),
        (lambda: _feedforward(linear_in=_per_token(K, 2 * D, bias=True)), False),
        (lambda: _feedforward(linear_out=_per_token(D, K, bias=True)), False),
        (lambda: _feedforward(linear_in=torch.nn.Linear(K, 2 * D, bias=False)), False),
        (lambda: _feedforward(linear_out=torch.nn.Linear(D, K, bias=False)), False),
        (lambda: _feedforward(linear_out=_per_token(2 * D, K)), False),
    ],
    ids=["per-token-pair", "gate-up-bias", "down-bias", "bf16-gate-up", "bf16-down", "down-takes-full-width"],
)
def test_only_a_per_token_fp8_swiglu_pair_without_bias_is_fused(make, pair):
    assert swiglu.swiglu_pair(make()) is pair


@pytest.mark.parametrize(
    ("rows", "dtype", "fused"),
    [
        (swiglu.MIN_ROWS - 1, torch.bfloat16, False),
        (swiglu.MIN_ROWS, torch.bfloat16, True),
        (swiglu.MIN_ROWS + 7, torch.bfloat16, True),
        (swiglu.MIN_ROWS + 8, torch.bfloat16, False),
        (swiglu.MIN_ROWS, torch.float32, False),
    ],
    ids=["below-min-rows", "min-rows", "kernel-limit", "past-kernel-limit", "float32"],
)
def test_a_call_takes_the_kernel_from_min_rows_up_to_its_buffer_limit(monkeypatch, rows, dtype, fused):
    """The kernel's inputs: the gate-up linear's per-token quantization of the input, the weight in the
    kernel's layout, and the gate-up linear's scales. AITER is replaced at the quantization and the kernel."""
    ff = _feedforward()
    ff.gateup_weight_shuffled = torch.randn(2 * D, K).to(torch.float8_e4m3fn)
    ff.gateup_swiglu_max_rows = swiglu.MIN_ROWS + 7
    calls = []
    _fake_kernel(monkeypatch, calls)
    x = torch.randn(1, rows, K, dtype=dtype)

    out = swiglu.gateup_swiglu(ff, x)

    if not fused:
        assert out is None and not calls
        return
    assert out.shape == (1, rows, D) and out.dtype == torch.bfloat16
    ((x_fp8, weight, w_scale),) = calls
    assert torch.equal(x_fp8.float(), x.reshape(rows, K).to(torch.float8_e4m3fn).float())
    assert weight is ff.gateup_weight_shuffled and w_scale is ff.linear_in.weight_scale


def test_the_first_feedforward_call_is_logged_and_the_load_time_probe_is_not(monkeypatch):
    """The probe calls the op with fewer than MIN_ROWS rows; the line marks a feed-forward's first call."""
    _fake_kernel(monkeypatch, [])
    monkeypatch.setattr(swiglu, "_announced", False)
    lines = []
    handler = logging.Handler(level=logging.INFO)
    handler.emit = lambda record: lines.append(record.getMessage())
    swiglu.logger.addHandler(handler)
    weight, scale = torch.randn(2 * D, K).to(torch.float8_e4m3fn), torch.ones(1, 2 * D)
    try:
        for rows in (swiglu._PROBE_ROWS, swiglu.MIN_ROWS, swiglu.MIN_ROWS):
            torch.ops.xfuser.fp8_per_token_gateup_swiglu(torch.randn(rows, K, dtype=torch.bfloat16), weight, scale)
    finally:
        swiglu.logger.removeHandler(handler)

    assert lines == [f"rank 0: a feed-forward ran AITER's fused FP8 gate-up GEMM and SwiGLU on {swiglu.MIN_ROWS} rows."]


def test_the_row_limit_is_the_kernels_own_buffer_check(monkeypatch):
    """At FLUX.3 klein base's gate-up width, the output [M, 9216] bf16 reaches 2**31 bytes first: 116,508
    rows fit."""
    monkeypatch.setattr(aiter_imports, "_import_errors", {})
    monkeypatch.setitem(sys.modules, swiglu._KERNEL_MODULE, _KERNEL_MODULE)

    assert swiglu._max_rows.__wrapped__(18432, 3072) == 116508
