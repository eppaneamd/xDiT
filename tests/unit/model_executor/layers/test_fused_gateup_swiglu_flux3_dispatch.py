"""Which FLUX.3 feed-forward calls take AITER's fused gate-up SwiGLU GEMM, and what the others run.

The kernel needs a gfx950 GPU and an AITER whose ``flydsl_hgemm`` takes ``swiglu``; the accelerator
test runs it. Here the GPU boundary (``_on_kernel_gpu``) and the op are stubbed, so every check in
front of them runs on CPU tensors, on a feed-forward small enough for a CPU GEMM.
"""

import logging

import pytest
import torch
import torch.nn.functional as F

from xfuser import logger as xfuser_logger
from xfuser.core.attention.requirements import Requirement
from xfuser.model_executor.layers import fused_gateup_swiglu_flux3_flydsl as fused

transformer_flux3 = pytest.importorskip("xfuser.model_executor.models.transformers.transformer_flux3")

from diffusers.models.transformers.transformer_flux3 import Flux3FeedForward, Flux3SwiGLU  # noqa: E402

DIM, INNER = 8, 12
MIN_ROWS = 4

TINY = {
    "in_channels": 8,
    "cond_in_channels": 8,
    "num_layers": 1,
    "num_single_layers": 1,
    "attention_head_dim": 16,
    "num_attention_heads": 2,
    "joint_attention_dim": 12,
    "timestep_channels": 32,
    "axes_dims_rope": (4, 4, 4, 4),
    "rope_theta": 2000,
}


class _Requirement(Requirement):
    def __init__(self, reason=None):
        self.reason = reason

    def unmet(self):
        return self.reason


@pytest.fixture
def warnings_logged(monkeypatch):
    """Warnings the module logged during this test. The xfuser loggers do not propagate to root."""
    records = []
    handler = logging.Handler(level=logging.WARNING)
    handler.emit = records.append
    # warn_once drops repeats across the whole session.
    monkeypatch.setattr(xfuser_logger, "_logged_once", set())
    fused.logger.addHandler(handler)
    yield lambda: [record.getMessage() for record in records]
    fused.logger.removeHandler(handler)


@pytest.fixture
def kernel_calls(monkeypatch):
    """The op's calls; each returns what the stock gate-up linear and SwiGLU compute."""
    calls = []

    def op(x, weight):
        calls.append((x, weight))
        return Flux3SwiGLU()(F.linear(x, weight))

    monkeypatch.setattr(torch.ops.xfuser, "flux3_ff_gateup_swiglu", op)
    monkeypatch.setattr(fused, "MIN_ROWS", {(2 * INNER, DIM): MIN_ROWS})
    return calls


def _feedforward(dtype=torch.bfloat16, inner=INNER, bias=False, linear_in=None):
    torch.manual_seed(0)
    ff = Flux3FeedForward(dim=DIM, dim_out=DIM, inner_dim=inner, bias=bias)
    if linear_in is not None:
        ff.linear_in = linear_in(DIM, 2 * inner, bias=bias)
    ff = ff.to(dtype).eval()
    ff.__class__ = transformer_flux3.xFuserFlux3FeedForward
    return ff


class _ReplacedLinear(torch.nn.Linear):
    """A module in place of the linear, as a quantized GEMM or LoRA puts there."""


class _WeightSubclass(torch.nn.Parameter):
    """A weight of a tensor subclass, as torchao's quantized weights and sharded DTensors are."""


def _subclass_weight_linear(*args, **kwargs):
    linear = torch.nn.Linear(*args, **kwargs)
    linear.weight = _WeightSubclass(linear.weight.detach())
    return linear


def _non_contiguous_linear(*args, **kwargs):
    linear = torch.nn.Linear(*args, **kwargs)
    linear.weight.data = linear.weight.data.t().contiguous().t()
    return linear


@pytest.mark.parametrize(
    ("shape", "build", "on_gpu", "fused_call"),
    [
        pytest.param((1, MIN_ROWS, DIM), {}, True, True, id="eligible"),
        pytest.param((2, MIN_ROWS // 2, DIM), {}, True, True, id="rows-over-two-batch-entries"),
        pytest.param((1, MIN_ROWS - 1, DIM), {}, True, False, id="fewer-rows-than-min-rows"),
        pytest.param((1, MIN_ROWS, DIM), {}, False, False, id="off-the-kernel-gpu"),
        pytest.param((1, MIN_ROWS, DIM), {"dtype": torch.float32}, True, False, id="float32"),
        pytest.param((1, MIN_ROWS, DIM), {"bias": True}, True, False, id="bias"),
        pytest.param((1, MIN_ROWS, DIM), {"inner": INNER + 4}, True, False, id="unmeasured-weight-shape"),
        pytest.param((1, MIN_ROWS, DIM), {"linear_in": _ReplacedLinear}, True, False, id="replaced-linear"),
        pytest.param((1, MIN_ROWS, DIM), {"linear_in": _subclass_weight_linear}, True, False, id="subclass-weight"),
        pytest.param(
            (1, MIN_ROWS, DIM), {"linear_in": _non_contiguous_linear}, True, False, id="non-contiguous-weight"
        ),
    ],
)
def test_a_call_takes_the_kernel_only_inside_the_envelope(kernel_calls, monkeypatch, shape, build, on_gpu, fused_call):
    monkeypatch.setattr(fused, "_on_kernel_gpu", lambda x: on_gpu)
    ff = _feedforward(**build)
    x = torch.randn(shape, dtype=ff.linear_in.weight.dtype)

    with torch.no_grad():
        out = ff(x)
        stock = Flux3FeedForward.forward(ff, x)

    assert len(kernel_calls) == int(fused_call)
    if fused_call:
        ((rows, weight),) = kernel_calls
        assert rows.shape == (shape[0] * shape[1], DIM) and weight is ff.linear_in.weight
    assert torch.equal(out, stock)


# The kernel's 32-bit offsets: the input stays below 2 GiB, 2**30 bf16 elements.
_MAX_ROWS = (1 << 30) // DIM


@pytest.mark.parametrize(
    ("x_shape", "x_dtype", "x_device", "weight_dtype", "weight_device", "fused_call"),
    [
        pytest.param((1, _MAX_ROWS - 1, DIM), torch.bfloat16, "meta", torch.bfloat16, "meta", True, id="below-2-gib"),
        pytest.param((1, _MAX_ROWS, DIM), torch.bfloat16, "meta", torch.bfloat16, "meta", False, id="2-gib"),
        pytest.param((1, MIN_ROWS, DIM), torch.float32, "cpu", torch.bfloat16, "cpu", False, id="float32-input"),
        # Under autocast, a bf16 input meets the weight in its stored dtype.
        pytest.param((1, MIN_ROWS, DIM), torch.bfloat16, "cpu", torch.float32, "cpu", False, id="float32-weight"),
        pytest.param(
            (1, 2 * MIN_ROWS, DIM // 2),
            torch.bfloat16,
            "cpu",
            torch.bfloat16,
            "cpu",
            False,
            id="input-of-another-width",
        ),
        # Sequential CPU offload leaves the weight on meta until the linear's own hook runs.
        pytest.param(
            (1, MIN_ROWS, DIM), torch.bfloat16, "cpu", torch.bfloat16, "meta", False, id="weight-on-another-device"
        ),
    ],
)
def test_inputs_the_kernel_cannot_take_keep_the_stock_path(
    kernel_calls, monkeypatch, x_shape, x_dtype, x_device, weight_dtype, weight_device, fused_call
):
    monkeypatch.setattr(fused, "_on_kernel_gpu", lambda x: True)
    linear_in = _feedforward(dtype=weight_dtype).linear_in.to(weight_device)
    x = torch.empty(x_shape, dtype=x_dtype, device=x_device)

    with torch.no_grad():
        hidden = fused.gateup_swiglu(linear_in, x)

    assert len(kernel_calls) == int(fused_call)
    if fused_call:
        assert hidden.shape == (*x_shape[:-1], INNER)
    else:
        assert hidden is None


def test_training_keeps_the_stock_feedforward(kernel_calls, monkeypatch):
    monkeypatch.setattr(fused, "_on_kernel_gpu", lambda x: True)
    ff = _feedforward()

    ff(torch.randn(1, MIN_ROWS, DIM, dtype=torch.bfloat16))

    assert not kernel_calls


def test_cpu_tensors_keep_the_stock_feedforward(kernel_calls, monkeypatch):
    """The real GPU boundary: a CPU call never reaches the arch or AITER check."""
    monkeypatch.setattr(fused, "_available", lambda: pytest.fail("checked the arch and AITER for CPU tensors"))
    ff = _feedforward()
    x = torch.randn(1, MIN_ROWS, DIM, dtype=torch.bfloat16)

    with torch.no_grad():
        assert torch.equal(ff(x), Flux3FeedForward.forward(ff, x))
    assert not kernel_calls


def test_the_checks_compile_without_a_graph_break(kernel_calls, monkeypatch):
    """The runner compiles each block; a break in the feed-forward would split its graph."""
    monkeypatch.setattr(fused, "_on_kernel_gpu", lambda x: True)
    ff = _feedforward()
    x = torch.randn(1, MIN_ROWS, DIM, dtype=torch.bfloat16)

    with torch.no_grad():
        compiled = torch.compile(ff, backend="eager", fullgraph=True)(x)
        stock = Flux3FeedForward.forward(ff, x)

    assert len(kernel_calls) == 1
    assert torch.equal(compiled, stock)


@pytest.mark.parametrize(
    ("arch_unmet", "epilogue_unmet", "available"),
    [
        (None, None, True),
        ("requires gfx950, found gfx942", None, False),
        ("requires gfx950, found gfx942", "flydsl_hgemm takes no 'swiglu' parameter in this build", False),
        (None, "flydsl_hgemm takes no 'swiglu' parameter in this build", False),
    ],
)
def test_the_kernel_needs_gfx950_and_the_swiglu_epilogue(
    monkeypatch, warnings_logged, arch_unmet, epilogue_unmet, available
):
    monkeypatch.setattr(fused, "_GFX950", _Requirement(arch_unmet))
    monkeypatch.setattr(fused, "_SWIGLU_EPILOGUE", _Requirement(epilogue_unmet))

    assert fused._available() is available
    assert fused._available() is available

    if arch_unmet is None and epilogue_unmet is not None:
        # Only a gfx950 run without the epilogue warns, once.
        (warning,) = warnings_logged()
        assert epilogue_unmet in warning and "ROCm/aiter#9968" in warning
    else:
        assert warnings_logged() == []


def test_a_compiled_check_without_the_epilogue_warns_without_a_graph_break(monkeypatch, warnings_logged):
    """A compiled block on gfx950 with an AITER without the epilogue: the check logs, which Dynamo cannot trace."""
    monkeypatch.setattr(fused, "_GFX950", _Requirement(None))
    monkeypatch.setattr(
        fused, "_SWIGLU_EPILOGUE", _Requirement("flydsl_hgemm takes no 'swiglu' parameter in this build")
    )

    @torch.compile(backend="eager", fullgraph=True)
    def double_if_available(x):
        return x * 2 if fused._available() else x

    x = torch.ones(2)
    assert torch.equal(double_if_available(x), x)
    assert len(warnings_logged()) == 1


def test_the_wrapper_gives_every_feedforward_the_fused_forward():
    from diffusers.models.transformers.transformer_flux3 import Flux3Transformer2DModel

    wrapper = transformer_flux3.xFuserFlux3Transformer2DWrapper(**TINY)
    stock = Flux3Transformer2DModel(**TINY)

    blocks = transformer_flux3.flux3_blocks(wrapper)
    assert len(blocks) == len(transformer_flux3.flux3_blocks(stock))
    assert {type(block.ff) for block in blocks} == {transformer_flux3.xFuserFlux3FeedForward}
    assert wrapper.state_dict().keys() == stock.state_dict().keys()
