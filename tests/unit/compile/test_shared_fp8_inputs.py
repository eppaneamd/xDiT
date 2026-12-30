"""In the graph Inductor compiles, per-token FP8 GEMMs that read one input take one conversion of it, and a GEMM that
reads an activation takes its codes from the activation's kernel.

On the CPU, torch ops stand in for AITER's quantization and GEMM and for the Triton kernel, and the pass runs on a
traced graph, which is then called.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch._inductor.pattern_matcher import fwd_only
from torch._subclasses import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv, StatelessSymbolicContext

from xfuser.compile import shared_fp8_inputs
from xfuser.model_executor.layers import fp8_per_token_activation, fp8_per_token_linear
from xfuser.model_executor.models.runner_models.base_model import xFuserModel

FP8 = torch.float8_e4m3fn
K, N = 32, 16


@pytest.fixture
def converted(monkeypatch):
    """The inputs AITER's quantization was called on."""
    inputs = []

    def quantize(x, quant_dtype):
        inputs.append(x)
        scale = x.float().abs().amax(dim=-1, keepdim=True) / 448.0
        return (x.float() / scale).to(quant_dtype), scale

    def hipb_mm(x_fp8, weight_t, *, solution_index, out_dtype, scaleA, scaleB):
        return ((x_fp8.float() * scaleA) @ (weight_t.float() * scaleB)).to(out_dtype)

    monkeypatch.setattr(fp8_per_token_linear, "_quantize_rows", lambda: quantize)
    monkeypatch.setattr(fp8_per_token_linear, "_hipblaslt", lambda: SimpleNamespace(hipb_mm=hipb_mm))
    return inputs


def _linear(x, weight, scale):
    return fp8_per_token_linear.fp8_per_token_linear(x, weight, scale)


def _one_input(x, *w):
    return _linear(x, *w), _linear(x, *w), _linear(x, *w)


def _one_input_in_two_shapes(x, *w):
    return _linear(x, *w), _linear(x.view(2, 3, K), *w)


def _two_inputs(x, *w):
    return _linear(x, *w), _linear(x * 2, *w)


def _two_widths(x, *w):
    # The same elements in other rows.
    weight, scale = w
    return _linear(x, *w), _linear(x.view(1, 12, K // 2), weight[:, : K // 2], scale)


def _one_input_twice_and_another(x, *w):
    y = x + 1
    return _linear(x, *w), _linear(y, *w), _linear(x, *w)


def _converted_already(x, *w):
    codes, scale = torch.ops.xfuser.fp8_per_token_quantize(x.view(-1, K), FP8)
    return tuple(torch.ops.xfuser.fp8_per_token_gemm(codes, *w, scale) for _ in range(2))


@pytest.mark.parametrize(
    "call, before, after",
    [
        (_one_input, 3, 1),
        (_one_input_in_two_shapes, 2, 1),
        (_two_inputs, 2, 2),
        (_two_widths, 2, 2),
        (_one_input_twice_and_another, 3, 2),
        (_converted_already, 1, 1),
    ],
)
def test_gemms_of_one_input_share_its_conversion(converted, call, before, after):
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(1, 6, K, generator=generator, dtype=torch.bfloat16)
    args = (x, torch.randn(N, K, generator=generator).to(FP8), torch.rand(1, N, generator=generator))
    traced = make_fx(call, tracing_mode="fake")(*args)
    converted.clear()
    expected = traced(*args)
    assert len(converted) == before

    shared_fp8_inputs.SharedFP8Inputs()(traced.graph)
    traced.graph.lint()
    traced.recompile()
    converted.clear()
    actual = traced(*args)

    assert len(converted) == after
    assert all(torch.equal(a, e) for a, e in zip(actual, expected))
    for node in traced.graph.nodes:
        if node.op == "call_function":
            assert "val" in node.meta, node
            # Inductor compares a custom op's inputs with those it recorded when it traced the call.
            traced_args, _ = node.meta.get("eager_input_vals", (node.args, None))
            assert len(traced_args) == len(node.args), node


@pytest.fixture
def merged(converted, monkeypatch):
    """The Triton kernel's calls: whether it computed a SwiGLU, whether it added a bias, and the columns before."""
    calls = []

    class Kernel:
        def __getitem__(self, grid):
            return self.run

        def run(self, x, other, prefix, codes, row_scales, *strides, H, P, SWIGLU, BIAS, **sizes):
            calls.append((SWIGLU, BIAS, P))
            x = x.float()
            if SWIGLU:
                y = F.silu(x) * other.float()
            else:
                y = F.gelu(x + other.float() if BIAS else x, approximate="tanh")
            y = y.to(torch.bfloat16)
            for out, value in zip((codes, row_scales), quantize(torch.cat([prefix, y], dim=-1) if P else y, FP8)):
                out.copy_(value)

    quantize = fp8_per_token_linear._quantize_rows()
    monkeypatch.setattr(fp8_per_token_activation, "_kernel", Kernel(), raising=False)
    monkeypatch.setattr(fp8_per_token_activation, "triton", SimpleNamespace(next_power_of_2=lambda n: n))
    return calls


def _compiled(call, args):
    """``call`` as the graph the pass gets from Inductor."""
    with FakeTensorMode() as mode, torch.no_grad():
        return fwd_only(call, [mode.from_tensor(t) for t in args])


def _gelu(y, bias, before, *w):
    return _linear(F.gelu((y + bias).view(1, 6, K), approximate="tanh"), *w)


def _gelu_without_bias(y, bias, before, *w):
    return _linear(F.gelu(y, approximate="tanh"), *w)


def _gelu_after_columns(y, bias, before, *w):
    act = F.gelu((y + bias).view(1, 6, K), approximate="tanh")
    return _linear(torch.cat([before, act], dim=2), *w)


def _gelu_of_two_rows(y, bias, before, *w):
    # The other summand is no bias.
    return _linear(F.gelu(y[None] + before, approximate="tanh"), *w)


def _gelu_of_a_scaled_bias(y, bias, before, *w):
    return _linear(F.gelu(torch.add(y, bias, alpha=2), approximate="tanh"), *w)


def _gelu_of_a_shifted_input(y, bias, before, *w):
    return _linear(F.gelu(y + 1, approximate="tanh"), *w)


def _gelu_after_two_columns(y, bias, before, *w):
    return _linear(torch.cat([before[0], before[0], F.gelu(y, approximate="tanh")], dim=1), *w)


def _swiglu(y, bias, before, weight, scale):
    gate, value = y.view(1, 6, K).chunk(2, dim=-1)
    return _linear(F.silu(gate) * value, weight[:, : K // 2], scale)


def _swiglu_after_columns(y, bias, before, *w):
    return _linear(torch.cat([before, F.silu(y[None]) * (before + 1)], dim=-1), *w)


def _exact_gelu(y, bias, before, *w):
    return _linear(F.gelu(y + bias), *w)


def _silu(y, bias, before, *w):
    return _linear(F.silu(y), *w)


def _swiglu_of_one_gate_for_all_rows(y, bias, before, *w):
    return _linear(F.silu(bias[None]) * y, *w)


def _swiglu_of_two_gates(y, bias, before, *w):
    gate = y.float() / ((-before[0].float()).exp() + 1)
    return _linear(gate.to(torch.bfloat16) * y, *w)


def _activation_read_twice(y, bias, before, *w):
    act = F.gelu(y + bias, approximate="tanh")
    return _linear(act, *w), act


def _a_view_of_the_activation_read_twice(y, bias, before, *w):
    act = F.gelu(y, approximate="tanh").view(1, 6, K)
    return _linear(act, *w), act * 2


def _columns_and_activation_read_twice(y, bias, before, *w):
    both = torch.cat([before, F.gelu(y, approximate="tanh").view(1, 6, K)], dim=2)
    return _linear(both, *w), both * 2


def _activation_of_two_gemms(y, bias, before, *w):
    act = F.gelu(y + bias, approximate="tanh")
    return _linear(act, *w), _linear(act, *w)


def _other_rows(y, bias, before, weight, scale):
    # The activation's elements in rows of half its width.
    return _linear(F.gelu(y, approximate="tanh").view(12, K // 2), weight[:, : K // 2], scale)


def _activations_stacked(y, bias, before, *w):
    # A concatenation of rows, not of columns.
    return _linear(torch.cat([before[0], F.gelu(y, approximate="tanh")], dim=0), *w)


@pytest.mark.parametrize(
    "call, width, kernel",
    [
        (_gelu, K, (False, True, 0)),
        (_gelu_without_bias, K, (False, False, 0)),
        (_gelu_after_columns, 2 * K, (False, True, K)),
        (_gelu_of_two_rows, K, (False, False, 0)),
        (_gelu_of_a_scaled_bias, K, (False, False, 0)),
        (_gelu_of_a_shifted_input, K, (False, False, 0)),
        (_gelu_after_two_columns, 3 * K, None),
        (_swiglu, K, (True, False, 0)),
        (_swiglu_after_columns, 2 * K, (True, False, K)),
        (_exact_gelu, K, None),
        (_silu, K, None),
        (_swiglu_of_one_gate_for_all_rows, K, None),
        (_swiglu_of_two_gates, K, None),
        (_activation_read_twice, K, None),
        (_a_view_of_the_activation_read_twice, K, None),
        (_columns_and_activation_read_twice, 2 * K, None),
        (_activation_of_two_gemms, K, None),
        (_other_rows, K, None),
        (_activations_stacked, K, None),
    ],
)
def test_a_gemm_that_reads_an_activation_takes_its_codes_from_one_kernel(converted, merged, call, width, kernel):
    generator = torch.Generator().manual_seed(0)
    y, bias, before = (torch.randn(s, generator=generator, dtype=torch.bfloat16) for s in ((6, K), (K,), (1, 6, K)))
    args = (y, bias, before, torch.randn(N, width, generator=generator).to(FP8), torch.rand(1, N, generator=generator))
    traced = _compiled(call, args)
    expected = traced(*args)

    shared_fp8_inputs.SharedFP8Inputs()(traced.graph)
    traced.graph.lint()
    traced.recompile()
    actual = traced(*args)

    assert merged == ([] if kernel is None else [kernel])
    for a, e in zip(*((r if isinstance(r, (tuple, list)) else (r,)) for r in (actual, expected))):
        assert (a - e).float().norm() < 0.02 * e.float().norm()
    assert all("val" in node.meta and node.users for node in traced.graph.nodes if node.op == "call_function")


@pytest.mark.parametrize("rows", [6, 0])
@pytest.mark.parametrize(
    "swiglu, other, prefix", [(False, None, None), (False, (K,), (1, 6, N)), (True, (1, 6, K), (1, 6, N))]
)
def test_the_op_returns_the_shapes_its_fake_gives(merged, swiglu, other, prefix, rows):
    x, other, prefix = (s and torch.zeros(s, dtype=torch.bfloat16) for s in ((1, 6, K), other, prefix))
    x, other, prefix = (t if t is None or t.dim() == 1 else t[:, :rows] for t in (x, other, prefix))
    op = torch.ops.xfuser.fp8_per_token_activation.default
    torch.library.opcheck(op, (x, swiglu, other, prefix), test_utils="test_faketensor")


@pytest.mark.parametrize("weight_dtype, count", [(FP8, 1), (torch.float8_e5m2, 0)])
def test_the_kernel_serves_one_fp8_format(merged, weight_dtype, count):
    args = (torch.empty(6, K, dtype=torch.bfloat16), torch.empty(N, K, dtype=weight_dtype), torch.empty(1, N))
    graph = _compiled(_gelu_rows, args).graph

    shared_fp8_inputs.SharedFP8Inputs()(graph)

    op = torch.ops.xfuser.fp8_per_token_activation.default
    assert len(graph.find_nodes(op="call_function", target=op)) == count


def test_without_triton_an_activation_stays(converted, monkeypatch):
    monkeypatch.setattr(fp8_per_token_activation, "triton", None)
    args = (torch.empty(6, K, dtype=torch.bfloat16), torch.empty(N, K, dtype=FP8), torch.empty(1, N))
    graph = _compiled(_gelu_rows, args).graph
    shared_fp8_inputs.SharedFP8Inputs()(graph)
    assert not graph.find_nodes(op="call_function", target=torch.ops.xfuser.fp8_per_token_activation.default)


def _shared_rows(x, *w):
    return _linear(x, *w), _linear(x.view(1, -1, K), *w)


def _gelu_rows(x, *w):
    return _linear(F.gelu(x.view(1, -1, K), approximate="tanh"), *w)


def _swiglu_rows(x, weight, scale):
    gate, value = x.view(1, -1, K).chunk(2, dim=-1)
    return _linear(F.silu(gate) * value, weight[:, : K // 2], scale)


@pytest.mark.parametrize(
    "call, op", [(_shared_rows, "quantize"), (_gelu_rows, "activation"), (_swiglu_rows, "activation")]
)
def test_the_pass_keeps_a_dynamic_row_count(merged, call, op):
    """A second row count compiles a graph for any. Fixed to one by a pass, it is another graph, in which Inductor
    picks other kernels for the whole block: other low bits in the reductions, and a compilation per row count."""
    rows, env = torch.empty(6, K, dtype=torch.bfloat16), ShapeEnv()
    context = StatelessSymbolicContext(dynamic_sizes=[DimDynamic.DYNAMIC, DimDynamic.STATIC])
    with FakeTensorMode(shape_env=env) as mode, torch.no_grad():
        x = mode.from_tensor(rows, symbolic_context=context)
        args = (x, torch.empty(N, K, dtype=FP8), torch.empty(1, N))
        graph = fwd_only(call, args).graph
        guards = len(env.guards)

        shared_fp8_inputs.SharedFP8Inputs()(graph)

    (node,) = graph.find_nodes(op="call_function", target=getattr(torch.ops.xfuser, f"fp8_per_token_{op}").default)
    assert all(isinstance(t.shape[0], torch.SymInt) for t in node.meta["val"])
    assert len(env.guards) == guards


class _Runner(xFuserModel):
    def _load_model(self):
        raise NotImplementedError

    def _run_pipe(self, input_args):
        raise NotImplementedError


def _compile(linear):
    model = object.__new__(_Runner)
    model.config = SimpleNamespace(fully_shard_degree=1, profile_capture_phase=False, cache_method=None)
    model.pipe = SimpleNamespace(transformer=torch.nn.Sequential(linear))
    model.settings = SimpleNamespace(fsdp_strategy={}, transformer_attr_names=())
    model._enable_compute_comm_overlap = lambda: None
    model._get_compile_mode = lambda: "default"
    model._get_compile_dynamic = lambda: False
    model._get_compiled_pipe_components = lambda: ["transformer"]
    model._get_compile_warmup_steps = lambda input_args: None
    model._run_timed_pipe = lambda input_args: None
    model._compile_model({"num_inference_steps": 4})


def test_the_runner_installs_the_pass_for_per_token_fp8_linears_only(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: module)
    config = torch._inductor.config
    fp8 = fp8_per_token_linear.xFuserFP8PerTokenLinear(K, N, device="meta", dtype=torch.bfloat16)

    def other(graph):
        pass

    with config.patch(post_grad_custom_pre_pass=None):
        _compile(torch.nn.Linear(K, N))
        assert config.post_grad_custom_pre_pass is None
        _compile(fp8)
        installed = config.post_grad_custom_pre_pass
        assert isinstance(installed, shared_fp8_inputs.SharedFP8Inputs)
        # Inductor caches compiled graphs only under passes that name their version.
        assert installed.uuid()
        _compile(fp8)
        assert config.post_grad_custom_pre_pass is installed
        config.post_grad_custom_pre_pass = other
        _compile(fp8)
        assert config.post_grad_custom_pre_pass is other
