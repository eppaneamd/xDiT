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

    ff.set_rows(shape[0] * shape[1])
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


class _WeightlessLinear(torch.nn.Module):
    """A module in place of the linear whose weight is None, as xFuserFP8BlockScaleLinear's is."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.register_parameter("weight", None)


@pytest.mark.parametrize(
    ("rows", "build", "in_range"),
    [
        pytest.param(MIN_ROWS - 1, {}, False, id="fewer-than-min-rows"),
        pytest.param(MIN_ROWS, {}, True, id="min-rows"),
        pytest.param(_MAX_ROWS - 1, {}, True, id="below-2-gib"),
        pytest.param(_MAX_ROWS, {}, False, id="2-gib"),
        pytest.param(MIN_ROWS, {"inner": INNER + 4}, False, id="unmeasured-weight-shape"),
        pytest.param(MIN_ROWS, {"linear_in": _WeightlessLinear}, False, id="weightless-linear"),
    ],
)
def test_the_rows_in_range_run_from_min_rows_to_below_2_gib(kernel_calls, rows, build, in_range):
    assert fused.rows_in_range(_feedforward(**build).linear_in, rows) is in_range


def test_a_feedforward_whose_rows_were_never_set_runs_diffusers_forward(kernel_calls, monkeypatch):
    monkeypatch.setattr(fused, "_on_kernel_gpu", lambda x: True)
    ff = _feedforward()
    x = torch.randn(1, MIN_ROWS, DIM, dtype=torch.bfloat16)

    with torch.no_grad():
        assert torch.equal(ff(x), Flux3FeedForward.forward(ff, x))
    assert not kernel_calls


@pytest.mark.parametrize(
    ("x_shape", "x_dtype", "x_device", "weight_dtype", "weight_device", "fused_call"),
    [
        pytest.param((1, MIN_ROWS, DIM), torch.bfloat16, "cpu", torch.bfloat16, "cpu", True, id="eligible"),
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

    ff.set_rows(MIN_ROWS)
    ff(torch.randn(1, MIN_ROWS, DIM, dtype=torch.bfloat16))

    assert not kernel_calls


def test_cpu_tensors_keep_the_stock_feedforward(kernel_calls, monkeypatch):
    """The real GPU boundary: a CPU call never reaches the arch or AITER check."""
    monkeypatch.setattr(fused, "_available", lambda: pytest.fail("checked the arch and AITER for CPU tensors"))
    ff = _feedforward()
    x = torch.randn(1, MIN_ROWS, DIM, dtype=torch.bfloat16)

    ff.set_rows(MIN_ROWS)
    with torch.no_grad():
        assert torch.equal(ff(x), Flux3FeedForward.forward(ff, x))
    assert not kernel_calls


def test_the_checks_compile_without_a_graph_break(kernel_calls, monkeypatch):
    """The runner compiles each block; a break in the feed-forward would split its graph."""
    monkeypatch.setattr(fused, "_on_kernel_gpu", lambda x: True)
    ff = _feedforward()
    x = torch.randn(1, MIN_ROWS, DIM, dtype=torch.bfloat16)

    ff.set_rows(MIN_ROWS)
    with torch.no_grad():
        compiled = torch.compile(ff, backend="eager", fullgraph=True)(x)
        stock = Flux3FeedForward.forward(ff, x)

    assert len(kernel_calls) == 1
    assert torch.equal(compiled, stock)


def test_a_compiled_feedforward_below_min_rows_holds_for_any_row_count(kernel_calls, monkeypatch):
    """The runner compiles each block with a dynamic row count. A check on the rows inside the block would
    bound that count; on ROCm, Inductor then compiles the block's other kernels to other instructions, and
    the image changes where the kernel never runs. So one compile, below MIN_ROWS, serves any row count."""
    monkeypatch.setattr(fused, "_on_kernel_gpu", lambda x: True)
    ff = _feedforward()
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    compiled = torch.compile(ff, backend=backend, dynamic=True)

    ff.set_rows(MIN_ROWS - 1)
    with torch.no_grad():
        for rows in (MIN_ROWS - 2, MIN_ROWS - 1, 64 * MIN_ROWS):
            compiled(torch.randn(1, rows, DIM, dtype=torch.bfloat16))

    assert len(graphs) == 1, "a call of other rows recompiled: the graph bounds its row count"
    assert not kernel_calls


def test_a_compiled_feedforward_from_min_rows_holds_for_any_row_count(kernel_calls, monkeypatch):
    """Where set_rows takes the kernel, the compiled forward checks no row count either. No caller passes
    other rows than it set; the call of MIN_ROWS - 1 rows here only shows that the graph bounds none."""
    monkeypatch.setattr(fused, "_on_kernel_gpu", lambda x: True)
    # kernel_calls' list would add a guard on its length; a tensor counts the calls inside the graph.
    calls = torch.zeros((), dtype=torch.int64)

    def op(x, weight):
        calls.add_(1)
        return Flux3SwiGLU()(F.linear(x, weight))

    monkeypatch.setattr(torch.ops.xfuser, "flux3_ff_gateup_swiglu", op)
    ff = _feedforward()
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    compiled = torch.compile(ff, backend=backend, dynamic=True)

    ff.set_rows(MIN_ROWS)
    with torch.no_grad():
        for rows in (MIN_ROWS - 1, MIN_ROWS, 64 * MIN_ROWS):
            compiled(torch.randn(1, rows, DIM, dtype=torch.bfloat16))

    assert len(graphs) == 1, "a call of other rows recompiled: the graph bounds its row count"
    assert calls.item() == 3


def test_a_compiled_feedforward_follows_its_rows_when_they_change(kernel_calls, monkeypatch):
    """Whether the rows take the kernel is a guard of the compiled block, so a compiled call follows the
    last set_rows, not the rows of the call it was compiled for."""
    monkeypatch.setattr(fused, "_on_kernel_gpu", lambda x: True)
    ff = _feedforward()
    compiled = torch.compile(ff, backend="eager", dynamic=True)

    with torch.no_grad():
        for rows in (MIN_ROWS, MIN_ROWS - 1, 2 * MIN_ROWS, MIN_ROWS - 2):
            x = torch.randn(1, rows, DIM, dtype=torch.bfloat16)
            ff.set_rows(rows)
            before = len(kernel_calls)
            assert torch.equal(compiled(x), Flux3FeedForward.forward(ff, x))
            assert len(kernel_calls) - before == int(rows >= MIN_ROWS), f"{rows} rows"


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


def _ids(height, width):
    grid = torch.meshgrid(torch.arange(1), torch.arange(height), torch.arange(width), torch.tensor([0]), indexing="ij")
    return torch.stack(grid, dim=-1).reshape(-1, 4).float()


def _wrapper_inputs(text_len, image_grid, cond_grid=None):
    generator = torch.Generator().manual_seed(0)
    inputs = {
        "hidden_states": torch.randn(1, image_grid[0] * image_grid[1], TINY["in_channels"], generator=generator),
        "encoder_hidden_states": torch.randn(1, text_len, TINY["joint_attention_dim"], generator=generator),
        "timestep": torch.tensor([0.7]),
        "img_ids": _ids(*image_grid),
        "txt_ids": torch.stack([torch.zeros(text_len)] * 3 + [torch.arange(text_len).float()], dim=-1),
    }
    if cond_grid is not None:
        inputs["image_cond_hidden_states"] = torch.randn(
            1, cond_grid[0] * cond_grid[1], TINY["cond_in_channels"], generator=generator
        )
        inputs["image_cond_ids"] = _ids(*cond_grid)
    return inputs


@pytest.mark.parametrize(("world", "rank"), [(1, 0), (2, 0), (2, 1)])
def test_every_feedforward_call_takes_the_kernel_by_the_rows_it_sees(monkeypatch, world, rank):
    """The wrapper sets each stage's rows before the stage's blocks run, as this rank's blocks see them: the
    text whole when every rank holds it, the image and reference sharded, a joint block's text and content
    chunk together. Two forwards of other sizes: each sets them again."""
    from types import SimpleNamespace

    dim = TINY["num_attention_heads"] * TINY["attention_head_dim"]
    # TINY's feed-forwards: linear_in is [6 * dim, dim] (mlp_ratio 3). 6 rows split the stages below.
    monkeypatch.setattr(fused, "MIN_ROWS", {(6 * dim, dim): 6})
    runtime = SimpleNamespace(get_cross_attention_backend=lambda: None, increment_step_counter=lambda: None)
    monkeypatch.setattr(transformer_flux3, "get_runtime_state", lambda: runtime)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_world_size", lambda: world)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_rank", lambda: rank)
    monkeypatch.setattr(transformer_flux3, "USP", lambda query, key, value, **kwargs: query)
    monkeypatch.setattr(transformer_flux3, "attention", lambda query, key, value, **kwargs: query)
    # Every rank's chunk stands in for this rank's: the gathered shapes are what this test needs.
    monkeypatch.setattr(
        transformer_flux3,
        "gather_and_unpad",
        lambda x, pad, dim: torch.cat([x] * world, dim).narrow(dim, 0, x.shape[dim] * world - pad),
    )
    calls = []
    forward = transformer_flux3.xFuserFlux3FeedForward.forward

    def spy(ff, x):
        calls.append((ff.rows_take_kernel, fused.rows_in_range(ff.linear_in, x.shape[:-1].numel())))
        return forward(ff, x)

    monkeypatch.setattr(transformer_flux3.xFuserFlux3FeedForward, "forward", spy)
    wrapper = transformer_flux3.xFuserFlux3Transformer2DWrapper(**TINY).eval()

    with torch.no_grad():
        wrapper(**_wrapper_inputs(text_len=6, image_grid=(3, 4), cond_grid=(2, 3)))
        wrapper(**_wrapper_inputs(text_len=4, image_grid=(1, 2)))

    # Per forward, one call per block: text, image, reference, joint; then no reference.
    assert len(calls) == 4 + 3
    assert [taken for taken, _ in calls] == [in_range for _, in_range in calls]
    assert {taken for taken, _ in calls} == {True, False}
