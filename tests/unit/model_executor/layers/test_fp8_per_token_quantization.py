"""Where the AITER per-token FP8 linear quantizes its input: in its GEMM op, or, for linears a model
chose where the traced quantization is AITER's, once in the graph torch.compile traces for usp_sdma's
grouped projection."""

import pytest
import torch

from xfuser.model_executor.layers import fp8_per_token_linear as per_token

FP8 = torch.float8_e4m3fn


class _Aiter:
    """AITER's per-token quantization and hipb_mm on the CPU, counting the quantizations."""

    def __init__(self):
        self.quantizations = 0

    def quantize(self, x, quant_dtype):
        self.quantizations += 1
        scale = x.float().abs().amax(dim=-1, keepdim=True) / torch.finfo(quant_dtype).max
        return (x.float() / scale).to(quant_dtype), scale

    def hipb_mm(self, a, b, *, solution_index, out_dtype, scaleA, scaleB):
        return ((a.float() * scaleA) @ (b.float() * scaleB)).to(out_dtype)


@pytest.fixture
def aiter(monkeypatch):
    """AITER on the CPU, and IEEE division for the ROCm reciprocal instruction."""
    stub = _Aiter()
    monkeypatch.setattr(per_token, "_quantize_rows", lambda: stub.quantize)
    monkeypatch.setattr(per_token, "_hipblaslt", lambda: stub)
    monkeypatch.setattr(per_token, "_reciprocal", torch.reciprocal)
    return stub


def _linear():
    """A per-token FP8 linear holding FP8 weights and scales as if quantized, without AITER."""
    linear = per_token.xFuserFP8PerTokenLinear(64, 32, bias=False)
    linear.weight_fp8 = torch.nn.Parameter(torch.randn(32, 64).to(FP8), requires_grad=False)
    linear.register_buffer("weight_scale", torch.rand(1, 32) + 0.5)
    return linear


def _graph_ops(fn, *args):
    """The xfuser ops, by name, in the graph torch.compile traces for `fn(*args)`, which then runs."""
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    try:
        torch.compile(fn, backend=backend, fullgraph=True)(*args)
    finally:
        torch._dynamo.reset()
    return [
        str(node.target).split(".")[1]
        for gm in graphs
        for node in gm.graph.nodes
        if node.op == "call_function" and str(node.target).startswith("xfuser.")
    ]


@pytest.mark.parametrize(
    ("call", "ops", "aiter_quantizations"),
    [
        # Given the input's codes and scales, quantized in the graph, the GEMM takes them.
        ("quantized", ["fp8_per_token_gemm_prequantized"], 0),
        ("in_op", ["fp8_per_token_gemm"], 1),
        # A chosen linear's own call keeps AITER's quantization (the module docstring says why).
        ("chosen_linear", ["fp8_per_token_gemm"], 1),
    ],
)
@torch.no_grad()
def test_compiled_calls_quantize_in_the_graph_only_where_given_the_quantized_input(
    aiter, call, ops, aiter_quantizations
):
    linear = _linear()
    linear.quantize_input_in_graph = True
    calls = {
        "quantized": lambda x: per_token.fp8_per_token_linear(
            x, linear.weight_fp8, linear.weight_scale, quantized=per_token.quantize_traced(x, FP8)
        ),
        "in_op": lambda x: per_token.fp8_per_token_linear(x, linear.weight_fp8, linear.weight_scale),
        "chosen_linear": linear,
    }
    x = torch.randn(2, 5, 64, dtype=torch.bfloat16)

    assert _graph_ops(calls[call], x) == ops
    assert aiter.quantizations == aiter_quantizations


@pytest.mark.parametrize(("check", "chosen"), [(None, 2), ("it differs from AITER's", 0)])
def test_only_per_token_linears_quantize_in_the_graph_and_only_where_the_check_passed(monkeypatch, check, chosen):
    checks = []
    monkeypatch.setattr(per_token, "_CHECKED", {})
    monkeypatch.setattr(per_token, "_traced_quantization_check", lambda dtype, device: checks.append(dtype) or check)
    linears = [_linear(), torch.nn.Linear(64, 32), _linear()]

    assert per_token.quantize_inputs_in_graph(linears) == chosen
    assert [getattr(m, "quantize_input_in_graph", False) for m in linears] == [chosen > 0, False, chosen > 0]
    # The check runs once per process and FP8 dtype.
    assert per_token.quantize_inputs_in_graph([_linear()]) == (1 if check is None else 0)
    assert checks == [FP8]


def test_traced_quantization_gives_zero_rows_finite_codes(aiter):
    """A zero row takes scale 0 and, as AITER clamps its NaN (0 x inf), the code -FP8_MAX throughout:
    its products are then 0, not NaN. A row's largest magnitude is +-FP8_MAX."""
    fp8_max = torch.finfo(FP8).max
    x = torch.tensor([[0.0, -0.0, 0.0, 0.0], [-3.0, 1.0, 0.5, 0.0], [2.0**-90, 0.0, -(2.0**-91), 0.0]])

    codes, scales = per_token.quantize_traced(x.to(torch.bfloat16), FP8)

    assert scales.shape == (3, 1) and scales.dtype == torch.float32
    assert scales[0].item() == 0 and torch.equal(codes[0].float(), torch.full((4,), -fp8_max))
    assert codes[1, 0].float().item() == -fp8_max and codes[2, 0].float().item() == fp8_max
    torch.testing.assert_close((codes[1:].float() * scales[1:]), x[1:], rtol=0.07, atol=0)


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("same", None),
        ("one_code_differs", "it differs from AITER's in 1 codes and scales of 260 check rows"),
        ("does_not_compile", "it does not compile here (RuntimeError: no compiler)"),
        ("no_inline_asm", "this torch lacks torch._higher_order_ops.inline_asm_elementwise"),
        ("cuda", "its reciprocal is the ROCm instruction v_rcp_f32"),
    ],
)
def test_the_load_check_keeps_aiters_quantization_unless_the_compiled_one_is_aiters(monkeypatch, case, reason):
    """The check compiles the traced quantization of the check rows and compares it with AITER's, byte
    for byte; a difference, a failed compile, a torch without the inline-assembly op or a build
    without ROCm gives the reason AITER's quantization stays."""
    monkeypatch.setattr(per_token, "_reciprocal", torch.reciprocal)
    monkeypatch.setattr(torch.version, "hip", None if case == "cuda" else "7.18")
    if case == "no_inline_asm":
        monkeypatch.setattr(per_token, "inline_asm_elementwise", None)

    def compile(fn, **kwargs):
        def failing(*args):
            raise RuntimeError("no compiler")

        return failing if case == "does_not_compile" else fn

    monkeypatch.setattr(torch, "compile", compile)

    def aiter_quantization(x, quant_dtype):
        # AITER's codes, standing in: the traced ones, with one code changed where they must differ.
        codes, scales = per_token.quantize_traced(x, quant_dtype)
        if case == "one_code_differs":
            codes = codes.clone()
            codes.view(torch.uint8)[3, 5] ^= 1
        return codes, scales

    monkeypatch.setattr(per_token, "_quantize_rows", lambda: aiter_quantization)

    assert per_token._traced_quantization_check(FP8, torch.device("cpu")) == reason


def test_the_check_rows_hold_every_bf16_mantissa_as_a_row_maximum():
    """As the load check's rows promise: each of the 128 bf16 mantissas as a row maximum, both signs
    and 24 binades in each such row, the rows negated, a zero row, a row of +-0 and two rows scaled
    by 2^-60 and 2^60."""
    rows = per_token._check_rows().float()

    assert rows.shape == (260, per_token._CHECK_WIDTH)
    assert torch.equal(rows[:128].abs().amax(dim=-1), 2 * (1 + torch.arange(128) / 128))
    assert all(len(torch.frexp(row)[1].unique()) == 24 for row in rows[:128])
    assert ((rows[:128] > 0).any(dim=-1) & (rows[:128] < 0).any(dim=-1)).all()
    assert torch.equal(rows[128:256], -rows[:128])
    assert not rows[256].any() and rows[257].abs().sum() == 1 and torch.signbit(rows[257]).any()
    assert torch.equal(rows[258], rows[5] * 2.0**-60) and torch.equal(rows[259], rows[77] * 2.0**60)
