"""The one-kernel feed-forward activation and per-token FP8 quantization against exact math and the path it replaces."""

import pytest
import torch
import torch.nn.functional as F
from diffusers.models.attention import FeedForward
from diffusers.models.transformers.transformer_flux2 import Flux2FeedForward

from xfuser.compile import shared_fp8_inputs
from xfuser.core.utils.runner_utils import aiter_fp8_per_token_reason, quantize_linear_layers_to_fp8_per_token
from xfuser.model_executor.layers import fp8_per_token_activation, fp8_per_token_linear
from xfuser.model_executor.layers.fp8_per_token_activation import FP8_DTYPE

pytestmark = pytest.mark.rocm

activation_fp8 = torch.ops.xfuser.fp8_per_token_activation


@pytest.fixture(scope="module", autouse=True)
def _per_token_fp8():
    reason = aiter_fp8_per_token_reason() if torch.cuda.is_available() else "no GPU"
    if reason is not None:
        pytest.skip(reason)


def _randn(*shape, seed, scale=1.0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(shape, device="cuda", generator=generator) * scale).to(torch.bfloat16)


def _rows(n, k, seed):
    """[n, k] rows, 1 % of the columns 20 times larger."""
    x = _randn(n, k, seed=seed)
    x[:, : k // 100] *= 20
    return x


def _activate(x, swiglu, other, prefix, dtype):
    x, other, prefix = (None if t is None else t.to(dtype) for t in (x, other, prefix))
    y = F.silu(x) * other if swiglu else F.gelu(x if other is None else x + other, approximate="tanh")
    return y if prefix is None else torch.cat([prefix, y], dim=-1)


def _quantize(y):
    return fp8_per_token_linear._quantize_rows()(y, quant_dtype=FP8_DTYPE)


def _steps(codes, scales, exact):
    """Each value's distance from ``exact`` in FP8 steps at that value."""
    value = (exact / scales).abs().clamp(min=2.0**-6)
    return (codes.double() * scales - exact).abs() / scales / torch.exp2(torch.floor(torch.log2(value)) - 3)


# Rows and widths of the feed-forwards and single-stream blocks of FLUX.1, Qwen-Image and FLUX.2 at 1024x1024.
@pytest.mark.parametrize(
    ("rows", "h", "swiglu", "other", "p"),
    [
        (4096, 12288, False, "bias", 0),
        (4608, 12288, False, "bias", 3072),
        (4096, 18432, True, "rows", 0),
        (4608, 18432, True, "rows", 6144),
        (3, 48, False, None, 16),
        (1, 48, True, "rows", 0),
    ],
)
@torch.no_grad()
def test_values_are_within_an_fp8_and_a_bf16_rounding_of_exact_math(rows, h, swiglu, other, p):
    x = _rows(rows, h, seed=0)
    other = {None: None, "bias": _randn(h, seed=1, scale=0.2), "rows": _rows(rows, h, seed=2)}[other]
    prefix = _rows(rows, p, seed=3) if p else None
    exact = _activate(x, swiglu, other, prefix, torch.float64)
    stock = _quantize(_activate(x, swiglu, other, prefix, torch.float32).to(torch.bfloat16))

    codes, scales = activation_fp8(x, swiglu, other, prefix)

    assert codes.shape == (rows, p + h) and scales.shape == (rows, 1)
    error = _steps(codes, scales.double(), exact)
    # Half an FP8 step, and half a bf16 one: 1/16 of an FP8 step at most.
    assert error.max() < 0.57
    assert error.mean() < 1.01 * _steps(stock[0], stock[1].reshape(-1, 1).double(), exact).mean()


@torch.no_grad()
def test_rows_of_zeros_are_zeros_and_a_nan_stays_where_it_is():
    x = _rows(3, 256, seed=0)
    x[1, 5] = float("nan")
    x[2] = -1000  # GELU's and the sigmoid's exponentials overflow
    codes, scales = activation_fp8(x, False)
    assert codes.float().isnan().nonzero().tolist() == [[1, 5]] and scales.isfinite().all()
    assert not codes.float()[2].any()

    codes, scales = activation_fp8(x[[0, 2]], True, torch.zeros_like(x[[0, 2]]))
    assert not codes.float().any() and scales.isfinite().all() and (scales > 0).all()


@torch.no_grad()
def test_rows_apart_in_memory_are_read_as_rows():
    both, prefix = _rows(16, 512, seed=0), _rows(16, 128, seed=1)
    gate, value = both.chunk(2, dim=-1)
    expected = activation_fp8(gate.contiguous(), True, value.contiguous(), prefix[:, :64].contiguous())
    for actual, e in zip(activation_fp8(gate, True, value, prefix[:, :64]), expected):
        assert torch.equal(actual.float(), e.float())


def _gelu_feed_forward(k):
    return FeedForward(k, k, activation_fn="gelu-approximate")


def _swiglu_feed_forward(k):
    return Flux2FeedForward(k, k, mult=3.0)


class _SingleStream(torch.nn.Module):
    """The end of a FLUX.1 single-stream block: the attention's output and the activation go into one projection."""

    def __init__(self, k):
        super().__init__()
        self.proj_mlp, self.proj_out = torch.nn.Linear(k, 4 * k), torch.nn.Linear(5 * k, k)

    def forward(self, x):
        return self.proj_out(torch.cat([x * 2, F.gelu(self.proj_mlp(x), approximate="tanh")], dim=2))


@pytest.mark.parametrize("module", [_gelu_feed_forward, _swiglu_feed_forward, _SingleStream])
@torch.no_grad()
def test_a_compiled_feed_forward_is_as_close_to_the_bf16_one_as_with_two_kernels(monkeypatch, module):
    k = 1024
    torch.manual_seed(0)
    block = module(k).to("cuda", torch.bfloat16).eval()
    x = _rows(512, k, seed=0)[None]
    calls = {"quantize": 0}
    quantize_rows = fp8_per_token_linear._quantize_rows()

    def quantize(*a, **kw):
        calls["quantize"] += 1
        return quantize_rows(*a, **kw)

    monkeypatch.setattr(fp8_per_token_linear, "_quantize_rows", lambda: quantize)

    def run(graph_pass=None):
        torch._dynamo.reset()
        calls["quantize"] = 0
        with torch._inductor.config.patch(post_grad_custom_pre_pass=graph_pass):
            return torch.compile(block, fullgraph=True)(x).double(), calls["quantize"]

    bf16, _ = run()
    assert quantize_linear_layers_to_fp8_per_token(block, device=torch.device("cuda")) == 2
    stock, quantized = run()
    assert quantized == 2
    merged, quantized = run(shared_fp8_inputs.SharedFP8Inputs())
    # The first GEMM still quantizes its own input.
    assert quantized == 1

    assert (merged - bf16).norm() < 1.01 * (stock - bf16).norm()


def test_triton_is_there():
    # An image without it would leave the kernel out without a word.
    assert fp8_per_token_activation.available()
