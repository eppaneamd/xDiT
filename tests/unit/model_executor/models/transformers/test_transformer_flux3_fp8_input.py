"""Which FLUX.3 blocks take their FP8 input from one LayerNorm-modulate-quantize kernel, and what they compute.

On the CPU, AITER's quantization and GEMM and the kernel are replaced by torch ops: the kernel by the block's own
eager LayerNorm and modulation followed by the replaced quantization. A block on the kernel then computes what the
stock block computes, so the outputs match bit for bit when the codes reach the right projections in the right
row order.
"""

import copy
import logging
from types import SimpleNamespace

import pytest
import torch
from torch import nn

# The real check, kept before the fixture replaces it.
_is_compiling = torch.compiler.is_compiling

transformer_flux3 = pytest.importorskip("xfuser.model_executor.models.transformers.transformer_flux3")

from xfuser.model_executor.layers import fp8_per_token_linear, fp8_per_token_ln_modulate  # noqa: E402

TINY = {
    "in_channels": 8,
    "cond_in_channels": 8,
    "num_layers": 3,
    "num_single_layers": 3,
    "attention_head_dim": 16,
    "num_attention_heads": 2,
    "joint_attention_dim": 12,
    "timestep_channels": 32,
    "axes_dims_rope": (4, 4, 4, 4),
    "flow_map": False,
}
TEXT_LEN, IMAGE_GRID = 5, (2, 3)
FP8 = torch.float8_e4m3fn


def _ids(height, width):
    grid = torch.meshgrid(torch.arange(1), torch.arange(height), torch.arange(width), torch.tensor([0]), indexing="ij")
    return torch.stack(grid, dim=-1).reshape(-1, 4).float()


def _inputs(text_len=TEXT_LEN):
    generator = torch.Generator().manual_seed(0)
    image_len = IMAGE_GRID[0] * IMAGE_GRID[1]
    return {
        "hidden_states": torch.randn(1, image_len, 8, generator=generator, dtype=torch.bfloat16),
        "encoder_hidden_states": torch.randn(1, text_len, 12, generator=generator, dtype=torch.bfloat16),
        "timestep": torch.tensor([0.7], dtype=torch.bfloat16),
        "img_ids": _ids(*IMAGE_GRID),
        "txt_ids": torch.stack([torch.zeros(text_len)] * 3 + [torch.arange(text_len).float()], dim=-1),
    }


def _quantize(x, quant_dtype):
    """Per-row FP8 codes and scales in torch ops, standing in for AITER's."""
    scale = x.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 448.0
    return (x.float() / scale).to(quant_dtype), scale


def _gemm(x_fp8, x_scale, weight, weight_scale):
    return ((x_fp8.float() * x_scale) @ (weight.float() * weight_scale.t()).t()).to(torch.bfloat16)


def _kernel(x, shift, scale, text=None, *, eps, out=None):
    """The block's eager LayerNorm and modulation of each segment, text first, then the quantization; written into
    ``out`` when given, as the kernel writes."""

    def segment(rows, shift, scale):
        normed = nn.functional.layer_norm(rows, (rows.shape[-1],), None, None, eps)
        return ((1 + scale) * normed + shift).reshape(-1, rows.shape[-1])

    rows = [segment(*text)] if text is not None else []
    codes, scales = _quantize(torch.cat([*rows, segment(x, shift, scale)]), FP8)
    if out is None:
        return codes, scales
    out[0].copy_(codes)
    out[1].copy_(scales)
    return out


def _residual_kernel(h, attn, ff, gate, shift, scale, text=None, *, eps, out=None):
    """The blocks' eager gated residual of each segment, text first, then `_kernel` of the sums; written into
    ``out`` when given, as the kernel writes."""
    t = 0 if text is None else text[0].shape[1]
    total = attn + ff
    h_out = h + gate * total[:, t:]
    if text is None:
        result = (*_kernel(h_out, shift, scale, eps=eps), h_out, None)
    else:
        h_text_out = text[0] + text[1] * total[:, :t]
        result = (*_kernel(h_out, shift, scale, (h_text_out, text[2], text[3]), eps=eps), h_out, h_text_out)
    if out is None:
        return result
    for target, value in zip(out, result):
        if target is not None:
            target.copy_(value)
    return out


def _per_token(linear):
    """``linear`` as a per-token FP8 linear holding host tensors."""
    layer = fp8_per_token_linear.xFuserFP8PerTokenLinear(
        linear.in_features, linear.out_features, bias=False, device="meta", dtype=torch.bfloat16
    )
    weight_fp8, scale = _quantize(linear.weight.detach(), FP8)
    layer.weight_fp8 = nn.Parameter(weight_fp8, requires_grad=False)
    layer.register_buffer("weight_scale", scale.reshape(1, -1))
    return layer


def _usp(query, key, value, **kwargs):
    return nn.functional.scaled_dot_product_attention(query, key, value)


@pytest.fixture
def flux3(monkeypatch):
    """A tiny FLUX.3 transformer on one rank whose block linears are per-token FP8, with AITER and the kernel
    replaced; ``calls`` counts the kernel's and the stock quantization's calls."""
    calls = {"kernel": 0, "residual": 0, "quantize": 0}

    def kernel(*args, **kwargs):
        calls["kernel"] += 1
        return _kernel(*args, **kwargs)

    def residual_kernel(*args, **kwargs):
        calls["residual"] += 1
        return _residual_kernel(*args, **kwargs)

    def quantize(*args, **kwargs):
        calls["quantize"] += 1
        return _quantize(*args, **kwargs)

    runtime = SimpleNamespace(get_cross_attention_backend=lambda: None, increment_step_counter=lambda: None)
    monkeypatch.setattr(transformer_flux3, "get_runtime_state", lambda: runtime)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_rank", lambda: 0)
    monkeypatch.setattr(transformer_flux3, "USP", _usp)
    monkeypatch.setattr(transformer_flux3, "gather_and_unpad", lambda x, pad, dim: x)
    monkeypatch.setattr(fp8_per_token_linear, "_quantize_rows", lambda: quantize)
    monkeypatch.setattr(fp8_per_token_linear, "_gemm", _gemm)
    monkeypatch.setattr(fp8_per_token_ln_modulate, "ln_modulate_fp8", kernel)
    monkeypatch.setattr(fp8_per_token_ln_modulate, "residual_ln_modulate_fp8", residual_kernel)
    monkeypatch.setattr(fp8_per_token_ln_modulate, "probe_reason", lambda k, eps, device, residual=False: None)
    # The blocks take the kernel only while torch.compile traces them; here they run eagerly as if traced.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    torch.manual_seed(0)
    wrapper = transformer_flux3.xFuserFlux3Transformer2DWrapper(**TINY).to(torch.bfloat16).eval()
    for blocks in transformer_flux3.flux3_block_lists(wrapper):
        for block in blocks:
            attn, ff = block.attn, block.ff
            for owner, name in ((attn, "to_q"), (attn, "to_k"), (attn, "to_v"), (ff, "linear_in"), (ff, "linear_out")):
                setattr(owner, name, _per_token(getattr(owner, name)))
            attn.to_out[0] = _per_token(attn.to_out[0])
    return wrapper, calls


def _blocks(wrapper):
    return [block for blocks in transformer_flux3.flux3_block_lists(wrapper) for block in blocks]


@torch.no_grad()
def test_blocks_on_the_kernel_give_the_stock_blocks_output(flux3):
    wrapper, calls = flux3
    taken = copy.deepcopy(wrapper)
    blocks = _blocks(taken)

    expected = wrapper(**_inputs()).sample
    # 9 blocks run (the reference-image mode's 3 do not), each quantizing for its 6 projections.
    assert calls == {"kernel": 0, "residual": 0, "quantize": 6 * 9}

    assert transformer_flux3.use_fp8_input_kernel(blocks) == (12, None)
    calls.update(kernel=0, quantize=0)
    actual = taken(**_inputs()).sample

    # One kernel per block; the attention's output and down projections quantize their own inputs.
    assert calls == {"kernel": 9, "residual": 0, "quantize": 2 * 9}
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@torch.no_grad()
def test_deferred_residuals_give_the_stock_blocks_output(flux3):
    wrapper, calls = flux3
    taken = copy.deepcopy(wrapper)
    expected = wrapper(**_inputs()).sample
    assert transformer_flux3.use_fp8_input_kernel(_blocks(taken)) == (12, None)

    # In each list of 3, the middle block hands its residual to the last.
    assert transformer_flux3.defer_residuals(taken) == (4, None)
    deferring = [getattr(block, "_xfuser_defers_residual", False) for block in _blocks(taken)]
    assert deferring == [False, True, False] * 4
    calls.update(kernel=0, quantize=0)
    actual = taken(**_inputs()).sample

    assert calls == {"kernel": 6, "residual": 3, "quantize": 2 * 9}
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@torch.no_grad()
def test_deferring_blocks_compiled_one_by_one_stay_compiled_over_two_text_lengths(flux3, monkeypatch):
    """Each block compiled on its own, as the runner compiles them, and called with text of 5 tokens, then 3, twice:
    every block call takes the kernel, none runs eagerly. Sequential CFG calls the blocks with two text lengths in turn
    when the prompt's and the negative prompt's text windows differ. FLUX.3 pads each window to a multiple of 80 tokens,
    so with the default empty negative prompt, they differ only for a prompt over 80 tokens with its chat template."""
    wrapper, calls = flux3
    monkeypatch.setattr(torch.compiler, "is_compiling", _is_compiling)
    # Four blocks a list, so that a list holds every role: forming, taking and deferring, taking only.
    for blocks in transformer_flux3.flux3_block_lists(wrapper):
        blocks.append(copy.deepcopy(blocks[0]))
    assert transformer_flux3.use_fp8_input_kernel(_blocks(wrapper)) == (16, None)
    assert transformer_flux3.defer_residuals(wrapper) == (8, None)
    for blocks in transformer_flux3.flux3_block_lists(wrapper):
        for i, block in enumerate(blocks):
            blocks[i] = torch.compile(block, backend="eager")

    torch._dynamo.reset()
    try:
        served = []
        for text_len in (5, 3, 5, 3):
            calls.update(kernel=0, residual=0)
            wrapper(**_inputs(text_len))
            wrapper.release_step_constants()
            served.append(calls["kernel"] + calls["residual"])
    finally:
        torch._dynamo.reset()

    # 12 blocks run a call (the reference-image mode's 4 do not), each on the kernel.
    assert served == [12, 12, 12, 12]


@pytest.mark.parametrize(
    ("stock", "probe", "result", "deferring"),
    [
        ([], None, (2, None), [False, True, True, False]),
        ([2], None, (0, None), [False, False, False, False]),
        ([0], None, (2, None), [False, True, True, False]),
        ([3], None, (1, None), [False, True, False, False]),
        ([], "it differs", (0, "2: it differs"), [False, False, False, False]),
    ],
    ids=["all-on-the-kernel", "a-middle-block-stock", "first-block-stock", "last-block-stock", "probe-fails"],
)
def test_only_a_block_between_two_on_the_kernel_defers(flux3, monkeypatch, stock, probe, result, deferring):
    """In a list of 4 joint blocks, ``stock`` keep their own forward. A list's first block takes its input from the
    stage, so it never defers; nor does a block whose next one is not on the kernel."""
    wrapper, _ = flux3
    blocks = wrapper.single_transformer_blocks
    blocks.append(copy.deepcopy(blocks[0]))
    transformer_flux3.use_fp8_input_kernel([block for i, block in enumerate(blocks) if i not in stock])
    if probe is not None:
        monkeypatch.setattr(fp8_per_token_ln_modulate, "probe_reason", lambda k, eps, device, residual=False: probe)

    assert transformer_flux3.defer_residuals(wrapper) == result
    assert [getattr(block, "_xfuser_defers_residual", False) for block in blocks] == deferring


def test_blocks_of_another_class_defer_nothing(flux3):
    """FSDP2's fully_shard swaps each block's class for a subclass of its own, whose blocks use_fp8_input_kernel
    refuses: none of them is on the kernel, so none defers."""
    wrapper, _ = flux3
    blocks = wrapper.single_transformer_blocks
    for block in blocks:
        block.__class__ = type(f"FSDP{type(block).__name__}", (type(block),), {})
    assert transformer_flux3.use_fp8_input_kernel(list(blocks)) == (0, "3: not a FLUX.3 block with diffusers' forward")

    assert transformer_flux3.defer_residuals(wrapper) == (0, None)
    assert not any(hasattr(block, "_xfuser_defers_residual") for block in blocks)


def _set_hook(block):
    block.attn.to_k.register_forward_pre_hook(lambda module, args: None)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (
            lambda b: setattr(b.attn, "to_v", nn.Linear(32, 32, bias=False)),
            "its Q, K, V and gate-up projections are not per-token FP8 linears",
        ),
        (lambda b: setattr(b, "norm", nn.LayerNorm(32)), "its norm is not a LayerNorm without affine"),
        (lambda b: setattr(b.attn, "processor", object()), "its attention processor is not xDiT's"),
        (lambda b: setattr(b, "forward", lambda *args: None), "not a FLUX.3 block with diffusers' forward"),
        (_set_hook, "it, its attention, feed-forward or a projection has a hook"),
        (
            lambda b: setattr(
                b.ff.linear_in,
                "weight_fp8",
                nn.Parameter(b.ff.linear_in.weight_fp8.to(torch.float8_e5m2), requires_grad=False),
            ),
            "its FP8 weights are not torch.float8_e4m3fn",
        ),
    ],
    ids=["bf16-linear", "affine-norm", "processor", "forward-replaced", "hook", "fp8-dtype"],
)
def test_a_block_the_kernel_cannot_serve_keeps_its_forward(flux3, change, reason):
    wrapper, _ = flux3
    block = wrapper.mode_blocks["image"][0]
    change(block)

    assert transformer_flux3.use_fp8_input_kernel([block]) == (0, f"1: {reason}")
    assert "forward" not in vars(block) or reason == "not a FLUX.3 block with diffusers' forward"


def test_a_failed_probe_keeps_every_forward(flux3, monkeypatch):
    wrapper, _ = flux3
    blocks = _blocks(wrapper)
    monkeypatch.setattr(fp8_per_token_ln_modulate, "probe_reason", lambda k, eps, device: "it differs")

    assert transformer_flux3.use_fp8_input_kernel(blocks) == (0, f"{len(blocks)}: it differs")
    assert all("forward" not in vars(block) for block in blocks)


def _block_args(block):
    generator = torch.Generator().manual_seed(1)
    rows = torch.randn(1, 4, 32, generator=generator, dtype=torch.bfloat16)
    mod = torch.randn(1, 1, 96, generator=generator, dtype=torch.bfloat16).expand(-1, 4, -1)
    rotary = (torch.ones(4, 16), torch.zeros(4, 16))
    return rows, mod, rotary


@pytest.mark.parametrize("case", ["eager", "modulation"])
@torch.no_grad()
def test_a_call_the_kernel_cannot_serve_runs_the_stock_forward_and_warns_once(flux3, monkeypatch, case):
    wrapper, calls = flux3
    block = wrapper.mode_blocks["image"][0]
    stock = copy.deepcopy(block)
    assert transformer_flux3.use_fp8_input_kernel([block]) == (1, None)
    rows, mod, rotary = _block_args(block)
    if case == "eager":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
        reason = "the call is eager: the kernel reproduces the compiled path"
    else:
        mod = torch.cat([mod[:, :2], mod[:, 2:] + 1], dim=1)
        reason = "its modulation is not one row for every token"
    records = []
    handler = logging.Handler(level=logging.WARNING)
    handler.emit = records.append
    transformer_flux3.logger.addHandler(handler)
    monkeypatch.setattr(transformer_flux3, "_fp8_input_warned", set())
    try:
        outputs = [block(rows, mod, rotary) for _ in range(2)]
    finally:
        transformer_flux3.logger.removeHandler(handler)

    assert calls["kernel"] == 0
    assert all(torch.equal(output, stock(rows, mod, rotary)) for output in outputs)
    assert [record.getMessage() for record in records] == [
        f"A FLUX.3 block call keeps its own LayerNorm-modulate and FP8 quantizations ({reason})."
    ]


@pytest.mark.parametrize("stage", ["image", "joint"])
@torch.no_grad()
def test_a_block_that_cannot_take_a_deferred_residual_adds_it_as_the_stock_block(flux3, monkeypatch, stage):
    """The next block's call runs eagerly: it adds the residual as the stock block would, then runs its own forward."""
    wrapper, calls = flux3
    blocks = wrapper.mode_blocks["image"] if stage == "image" else wrapper.single_transformer_blocks
    first, second = blocks[1], blocks[2]
    stock_first, stock_second = copy.deepcopy(first), copy.deepcopy(second)
    assert transformer_flux3.use_fp8_input_kernel([first, second]) == (2, None)
    first._xfuser_defers_residual = True
    rows, mod, rotary = _block_args(first)
    if stage == "image":
        args = (rows, mod, rotary)
    else:
        args = (rows[:, 1:], rows[:, :1], mod[:, 1:], mod[:, :1], (rotary[0], rotary[1]))

    deferred = first(*args)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    if stage == "image":
        assert isinstance(deferred, tuple) and len(deferred) == 4
        actual, expected = second(deferred, *args[1:]), stock_second(stock_first(*args), *args[1:])
    else:
        assert deferred[0] == () and len(deferred[1]) == 6
        actual = second(deferred[1], deferred[0], *args[2:])
        expected = stock_second(*reversed(stock_first(*args)), *args[2:])

    assert calls["residual"] == 0
    for a, e in zip(torch.utils._pytree.tree_leaves(actual), torch.utils._pytree.tree_leaves(expected)):
        assert torch.equal(a, e)
