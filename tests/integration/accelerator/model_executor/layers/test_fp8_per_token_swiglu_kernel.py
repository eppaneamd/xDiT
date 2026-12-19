"""AITER's fused FP8 gate-up + SwiGLU kernel in a FLUX.3 feed-forward, against the per-token FP8 linears."""

import copy

import pytest
import torch
from diffusers.models.transformers.transformer_flux3 import Flux3FeedForward

from xfuser.core.utils.runner_utils import aiter_fp8_per_token_reason, quantize_linear_layers_to_fp8_per_token
from xfuser.model_executor.layers import fp8_per_token_swiglu as swiglu
from xfuser.model_executor.models.transformers.transformer_flux3 import xFuserFlux3Fp8SwiGLUFeedForward

pytestmark = pytest.mark.rocm

# FLUX.3 klein base's feed-forward: 3,072 wide, 9,216 inner.
DIM, INNER = 3072, 9216


@pytest.fixture(scope="module")
def flux3_feedforward():
    """A feed-forward of FLUX.3 klein base's size on per-token FP8 linears, and its BF16 weights. Skips
    unless per-token FP8 is selected here and the installed AITER has the kernel; asked when the test runs,
    since both checks import AITER, which must not happen during collection."""
    reason = aiter_fp8_per_token_reason() if torch.cuda.is_available() else "no GPU"
    if reason is None:
        reason = swiglu.kernel_reason()
    if reason is not None:
        pytest.skip(reason)
    generator = torch.Generator(device="cuda").manual_seed(25)
    ff = Flux3FeedForward(dim=DIM, dim_out=DIM, inner_dim=INNER).to("cuda", torch.bfloat16)
    with torch.no_grad():
        for linear in (ff.linear_in, ff.linear_out):
            fan_in = linear.in_features
            linear.weight.copy_(torch.randn(linear.weight.shape, device="cuda", generator=generator) * fan_in**-0.5)
    weights = (ff.linear_in.weight.detach().clone(), ff.linear_out.weight.detach().clone())
    assert quantize_linear_layers_to_fp8_per_token(ff, device=torch.device("cuda")) == 2
    return ff, weights


def _same_bits(a, b):
    """Bit for bit: torch.equal would take -0.0 for 0.0."""
    return a.dtype == b.dtype and torch.equal(a.view(torch.int16), b.view(torch.int16))


def _relative_l2(actual, expected):
    """The largest relative L2 distance of a row of ``actual`` from the row of ``expected``."""
    actual, expected = actual.float().flatten(0, -2), expected.float().flatten(0, -2)
    return ((actual - expected).norm(dim=-1) / expected.norm(dim=-1)).max().item()


def _input(rows, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(1, rows, DIM, device="cuda", dtype=torch.bfloat16, generator=generator)
    # Rows two orders of magnitude apart: a row's scale applied to another row shows in that row's error.
    return x * torch.logspace(-1, 1, rows, device="cuda", dtype=torch.bfloat16)[:, None]


def _fused(flux3_feedforward):
    ff, _ = flux3_feedforward
    fused = copy.deepcopy(ff)
    assert swiglu.fuse_gateup_swiglu([fused], xFuserFlux3Fp8SwiGLUFeedForward) == (1, None)
    assert type(fused) is xFuserFlux3Fp8SwiGLUFeedForward
    # The kernel's buffer check at FLUX.3 klein base's gate-up width: the bf16 [M, 9216] output stays under
    # 2**31 bytes.
    assert fused.gateup_swiglu_max_rows == 116508
    return fused


# 4,096 and 4,116 rows: FLUX.3 klein base's image-mode and joint feed-forwards per GPU at 2048x2048 under
# Ulysses 4 with an 80-token text window.
@pytest.mark.parametrize("rows", [swiglu.MIN_ROWS, 4096, 4116])
@torch.no_grad()
def test_fused_feedforward_matches_the_per_token_linears(flux3_feedforward, rows):
    ff, (w_in, w_out) = flux3_feedforward
    fused = _fused(flux3_feedforward)
    x = _input(rows, seed=rows)

    # silu(G) * U: the linears round G, U and SiLU to bf16 before the product (2^-9 relative each), the
    # kernel rounds the product once.
    hidden = swiglu.gateup_swiglu(fused, x)
    assert hidden.shape == (1, rows, INNER) and hidden.dtype == torch.bfloat16
    assert _relative_l2(hidden, ff.act_fn(ff.linear_in(x))) < 2**-6

    # The feed-forward's output, against fp32 math on the BF16 weights: no less accurate than the linears.
    # Both errors are mostly FP8 rounding, and the down linear's FP8 codes differ between the two paths, so
    # the largest row errors differ by up to 1 % at these sizes either way: 2 % slack.
    output, unfused = fused(x), ff(x)
    gate, up = (x.float() @ w_in.float().t()).chunk(2, dim=-1)
    reference = (torch.nn.functional.silu(gate) * up) @ w_out.float().t()
    assert _relative_l2(output, reference) < 1.02 * _relative_l2(unfused, reference)

    # Compiled and replayed in a CUDA graph, as the runner runs it: the same kernels, the same bytes.
    assert _same_bits(torch.compile(fused, fullgraph=True)(x), output)
    torch._dynamo.reset()
    graph = torch.cuda.CUDAGraph()
    static = x.clone()
    with torch.cuda.graph(graph):
        replayed = fused(static)
    graph.replay()
    assert _same_bits(replayed, output)


@torch.no_grad()
def test_calls_below_min_rows_keep_the_linears(flux3_feedforward):
    """80 rows: a FLUX.3 run's text-mode stage with an 80-token text window."""
    ff, _ = flux3_feedforward
    fused = _fused(flux3_feedforward)
    x = _input(80, seed=80)

    assert swiglu.gateup_swiglu(fused, x) is None
    assert _same_bits(fused(x), ff(x))


@torch.no_grad()
def test_a_kernel_that_disagrees_with_the_linears_leaves_them(flux3_feedforward, monkeypatch):
    """The load-time probe: a gate-up weight in the wrong layout (not shuffled) fails it."""
    ff, _ = flux3_feedforward
    plain = copy.deepcopy(ff)
    monkeypatch.setattr(swiglu, "_shuffle", lambda weight: weight.contiguous())

    fused, reason = swiglu.fuse_gateup_swiglu([plain], xFuserFlux3Fp8SwiGLUFeedForward)

    assert fused == 0 and "from the linears on a probe" in reason
    assert type(plain) is Flux3FeedForward and not hasattr(plain, "gateup_weight_shuffled")
