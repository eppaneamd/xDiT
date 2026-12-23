"""AITER's fused gate-up SwiGLU GEMM in FLUX.3's feed-forward, at FLUX.3 klein base's shapes on one GPU.

Accuracy is judged against fp32 math, with the stock path's own error as the bar: torch's GEMM rounds the
gate-up product to bf16 and Inductor's SiLU-mul rounds again, where the kernel rounds once.
"""

import pytest
import torch
import torch.nn.functional as F

from xfuser.model_executor.layers import fused_gateup_swiglu_flux3_flydsl as fused

pytestmark = pytest.mark.rocm

if not torch.cuda.is_available():
    pytest.skip("requires a ROCm device", allow_module_level=True)
if not fused._GFX950.satisfied():
    pytest.skip(fused._GFX950.unmet(), allow_module_level=True)
if not fused._SWIGLU_EPILOGUE.satisfied():
    pytest.skip(f"requires ROCm/aiter#9968: {fused._SWIGLU_EPILOGUE.unmet()}", allow_module_level=True)

from diffusers.models.transformers.transformer_flux3 import Flux3FeedForward, Flux3SwiGLU  # noqa: E402

from xfuser.model_executor.models.transformers.transformer_flux3 import xFuserFlux3FeedForward  # noqa: E402

# FLUX.3 klein base: dim 3072, mlp_ratio 3, so linear_in is [18432, 3072] and linear_out [3072, 9216].
DIM, INNER = 3072, 9216
MIN_ROWS = fused.MIN_ROWS[(2 * INNER, DIM)]
OP = torch.ops.xfuser.flux3_ff_gateup_swiglu


def _rel_l2(got, want):
    return ((got.float() - want).norm() / want.norm()).item()


def _feedforward():
    torch.manual_seed(0)
    ff = Flux3FeedForward(dim=DIM, dim_out=DIM, mult=3).to("cuda", torch.bfloat16).eval()
    ff.__class__ = xFuserFlux3FeedForward
    return ff


def _input(rows):
    torch.manual_seed(1)
    return torch.randn(1, rows, DIM, device="cuda", dtype=torch.bfloat16)


@pytest.fixture(scope="module")
def stock_compiled():
    """The stock gate-up linear and SwiGLU as torch.compile runs them: torch's GEMM, then Inductor's SiLU-mul."""
    return torch.compile(lambda x, w: Flux3SwiGLU()(F.linear(x, w)), dynamic=False)


@pytest.mark.parametrize("rows", [MIN_ROWS, 4096, 4116, 8192])
def test_fused_gateup_swiglu_is_closer_to_fp32_than_the_stock_path(rows, stock_compiled):
    """4096 and 4116 are an image and a joint block's rows at 2048x2048 under Ulysses 4; 4116 leaves
    a partial 256-row tile."""
    w = _feedforward().linear_in.weight
    x = _input(rows)[0]

    with torch.no_grad():
        want = Flux3SwiGLU()(F.linear(x.float(), w.float()))
        got = OP(x, w)
        eager = Flux3SwiGLU()(F.linear(x, w))
        compiled = stock_compiled(x, w)

    assert got.shape == (rows, INNER) and got.dtype == torch.bfloat16
    error = _rel_l2(got, want)
    stock_error = min(_rel_l2(eager, want), _rel_l2(compiled, want))
    assert error <= stock_error, f"relative L2 error against fp32: fused {error:.5f}, stock {stock_error:.5f}"
    worst, stock_worst = ((t.float() - want).abs().max().item() for t in (got, compiled))
    assert worst <= stock_worst, f"largest error against fp32: fused {worst:.4g}, stock {stock_worst:.4g}"


@pytest.mark.parametrize("rows", [80, MIN_ROWS - 1, MIN_ROWS, 4116])
def test_the_feedforward_takes_the_kernel_from_min_rows(rows, monkeypatch):
    """80 rows is the text stage, below MIN_ROWS; there the feed-forward runs as diffusers builds it."""
    calls = []

    def spy(*args):
        calls.append(args)
        return OP(*args)

    monkeypatch.setattr(torch.ops.xfuser, "flux3_ff_gateup_swiglu", spy)
    ff = _feedforward()
    x = _input(rows)

    ff.set_rows(rows)
    with torch.no_grad():
        got = ff(x)
        stock = Flux3FeedForward.forward(ff, x)
        want = Flux3FeedForward.forward(_feedforward().float(), x.float())

    if rows < MIN_ROWS:
        assert not calls
        assert torch.equal(got, stock)
    else:
        assert len(calls) == 1
        error, stock_error = _rel_l2(got, want), _rel_l2(stock, want)
        assert error <= stock_error, f"relative L2 error against fp32: fused {error:.5f}, stock {stock_error:.5f}"


def test_compiled_feedforward_runs_the_kernel():
    graphs = []

    def backend(gm, example_inputs):
        from torch._inductor.compile_fx import compile_fx

        graphs.append(gm)
        return compile_fx(gm, example_inputs)

    ff = _feedforward()
    x = _input(4116)
    ff.set_rows(4116)
    with torch.no_grad():
        eager = ff(x)
        compiled = torch.compile(ff, backend=backend, fullgraph=True)(x)

    targets = {node.target for gm in graphs for node in gm.graph.nodes if node.op == "call_function"}
    assert targets & {OP, OP.default}, f"the compiled graph calls {sorted(map(str, targets))}"
    torch.testing.assert_close(compiled, eager, rtol=2**-7, atol=2**-10)


def test_cuda_graph_replays_run_the_kernel_on_each_input():
    """FLUX.3 compiles with mode="reduce-overhead": after warm-up, its calls replay a CUDA graph."""
    ff = _feedforward()
    ff.set_rows(4116)
    compiled = torch.compile(ff, mode="reduce-overhead", fullgraph=True)
    first = _input(4116)
    second = torch.randn_like(first)

    with torch.no_grad():
        want = [ff(first), ff(second)]
        for _ in range(3):  # warm-up, record, replay
            got_first = compiled(first).clone()
        got_second = compiled(second).clone()

    torch.testing.assert_close(got_first, want[0], rtol=2**-7, atol=2**-10)
    torch.testing.assert_close(got_second, want[1], rtol=2**-7, atol=2**-10)


def test_an_unaligned_input_is_copied_first():
    """The kernel refuses an input that is not 16-byte aligned, as a view at an odd offset is."""
    w = _feedforward().linear_in.weight
    aligned = _input(MIN_ROWS)[0]
    unaligned = torch.empty(aligned.numel() + 1, device="cuda", dtype=torch.bfloat16)[1:].view_as(aligned)
    unaligned.copy_(aligned)
    assert unaligned.data_ptr() % 16

    with torch.no_grad():
        assert torch.equal(OP(unaligned, w), OP(aligned, w))
