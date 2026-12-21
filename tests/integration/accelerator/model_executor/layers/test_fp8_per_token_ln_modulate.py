"""Bit-for-bit tests of the FLUX.3 blocks' one-kernel LayerNorm-modulate and FP8 quantization.

The stock path is Inductor's compiled LayerNorm-modulate under the runner's default reduction settings, then
AITER's per-token FP8 quantization of its bf16 output, as each per-token FP8 linear runs it.
"""

import functools

import pytest
import torch
from diffusers.models.transformers.transformer_flux3 import Flux3ModeTransformerBlock, Flux3SingleTransformerBlock
from torch._inductor.utils import run_and_get_code

from xfuser.core.utils.runner_utils import aiter_fp8_per_token_reason, quantize_linear_layers_to_fp8_per_token
from xfuser.model_executor.layers import fp8_per_token_linear
from xfuser.model_executor.layers import fp8_per_token_ln_modulate as ln_modulate
from xfuser.model_executor.models.transformers import transformer_flux3

pytestmark = pytest.mark.rocm

triton = pytest.importorskip("triton")
tl = pytest.importorskip("triton.language")

# FLUX.3 klein base: 3,072 wide, 24 heads of 128, LayerNorm eps 1e-6.
K, HEADS, EPS = 3072, 24, 1e-6


@pytest.fixture(scope="module")
def quantize():
    """AITER's per-token quantization, as the per-token FP8 linear calls it. Skips unless per-token FP8 is
    selected here; asked when the test runs, since the check imports AITER."""
    reason = aiter_fp8_per_token_reason() if torch.cuda.is_available() else "no GPU"
    if reason is not None:
        pytest.skip(reason)
    from xfuser.model_executor.layers.fp8_per_token_linear import _quantize_rows

    return lambda y: _quantize_rows()(y.reshape(-1, y.shape[-1]), quant_dtype=ln_modulate.FP8_DTYPE)


def _rows(n, seed, k=K):
    """[1, n, k] bf16 rows of several scales and offsets, 1 % of the channels 20 times larger, and four edge
    rows first: a constant row (variance 0), a row of variance near 1e-6, a row near 300 and a zero row."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    z = torch.randn(n, k, device="cuda", generator=generator)
    z[:, torch.randperm(k, device="cuda", generator=generator)[: k // 100]] *= 20.0
    spread = torch.exp(torch.empty(n, 1, device="cuda").uniform_(-2.0, 2.0, generator=generator))
    x = z * spread + torch.randn(n, 1, device="cuda", generator=generator) * 2.0
    noise = torch.randn(k, device="cuda", generator=generator)
    edges = [torch.full((k,), 1.5, device="cuda"), 1.0 + 1e-3 * noise, 300.0 + noise, torch.zeros(k, device="cuda")]
    for i, row in enumerate(edges[:n]):
        x[i] = row
    return x.to(torch.bfloat16).reshape(1, n, k)


def _modulation(n, seed, k=K):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    mod = torch.randn(1, 1, 3 * k, device="cuda", generator=generator) * 0.5
    return mod.to(torch.bfloat16).expand(-1, n, -1)


def _same_bits(codes, scales, expected_codes, expected_scales):
    return torch.equal(codes.view(torch.uint8), expected_codes.view(torch.uint8)) and torch.equal(
        scales.reshape(-1).view(torch.int32), expected_scales.reshape(-1).view(torch.int32)
    )


def _bits_equal(actual, expected):
    bits = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[actual.element_size()]
    return actual.shape == expected.shape and torch.equal(actual.view(bits), expected.view(bits))


def _row(t):
    return t[0, 0]


def _count_calls(monkeypatch, calls, module, name):
    """Replace ``module.name`` by a wrapper that counts its calls in ``calls[name]``."""
    fn = getattr(module, name)
    calls[name] = 0

    def counted(*args, **kwargs):
        calls[name] += 1
        return fn(*args, **kwargs)

    monkeypatch.setattr(module, name, counted)


# Rows per GPU of FLUX.3 klein base at 2048x2048 under Ulysses 4 with an 80-token text window: the image-mode
# blocks (4,096), the text-mode blocks (80), the joint blocks of rank 0 (80 text and 4,036 content rows) and of the
# other ranks (4,116); then one row, and one text row with one content row.
@pytest.mark.parametrize(("text_rows", "rows"), [(0, 4096), (0, 80), (80, 4036), (0, 4116), (0, 1), (1, 1)])
@torch.no_grad()
def test_codes_and_scales_are_the_stock_paths(quantize, text_rows, rows):
    torch._dynamo.reset()
    x, mod = _rows(rows, seed=rows), _modulation(rows, seed=1)
    shift, scale, _ = torch.chunk(mod, 3, dim=-1)
    with torch._inductor.config.patch(ln_modulate.reduction_settings()):
        if text_rows:
            x_text, mod_text = _rows(text_rows, seed=text_rows + 7), _modulation(text_rows, seed=2)
            stock = torch.compile(ln_modulate._stock_joint, fullgraph=True, dynamic=False)(
                x, mod, x_text, mod_text, EPS
            )
            shift_text, scale_text, _ = torch.chunk(mod_text, 3, dim=-1)
            text = (x_text, _row(shift_text), _row(scale_text))
        else:
            stock = torch.compile(ln_modulate._stock, fullgraph=True, dynamic=False)(x, mod, EPS)
            text = None

    codes, scales = ln_modulate.ln_modulate_fp8(x, _row(shift), _row(scale), text, eps=EPS)

    assert codes.shape == (text_rows + rows, K) and scales.shape == (text_rows + rows, 1)
    assert _same_bits(codes, scales, *quantize(stock))


@torch.no_grad()
def test_a_row_modulated_to_zero_has_the_stock_codes_and_scale(quantize):
    """A modulation with scale -1 and shift 0 makes every row zero: scale 0, whose reciprocal is inf, so each
    product is NaN, which AITER's quantization maps to -448."""
    x = _rows(64, seed=64)
    mod = torch.cat([torch.zeros(1, 1, K), -torch.ones(1, 1, K), torch.ones(1, 1, K)], dim=-1)
    mod = mod.to("cuda", torch.bfloat16).expand(-1, 64, -1)
    shift, scale, _ = torch.chunk(mod, 3, dim=-1)
    torch._dynamo.reset()
    with torch._inductor.config.patch(ln_modulate.reduction_settings()):
        stock = torch.compile(ln_modulate._stock, fullgraph=True, dynamic=False)(x, mod, EPS)

    codes, scales = ln_modulate.ln_modulate_fp8(x, _row(shift), _row(scale), eps=EPS)

    assert not stock.any() and not scales.any()
    assert _same_bits(codes, scales, *quantize(stock))


@torch.no_grad()
def test_the_probe_passes_here_and_fails_a_kernel_one_code_off(quantize, monkeypatch):
    ln_modulate._probe.cache_clear()
    assert ln_modulate.probe_reason(K, EPS, torch.device("cuda")) is None

    kernel = ln_modulate.ln_modulate_fp8

    def one_code_off(*args, **kwargs):
        codes, scales = kernel(*args, **kwargs)
        codes.view(torch.uint8)[3, 5] += 1
        return codes, scales

    monkeypatch.setattr(ln_modulate, "ln_modulate_fp8", one_code_off)
    ln_modulate._probe.cache_clear()
    reason = ln_modulate.probe_reason(K, EPS, torch.device("cuda"))
    ln_modulate._probe.cache_clear()
    assert reason == "it differs from the stock path in 1 codes and scales of the one segment probe rows"


def _block(cls, seed):
    """A FLUX.3 block of klein base's size on per-token FP8 linears, xDiT's processor attending locally."""
    torch.manual_seed(seed)
    block = cls(dim=K, num_attention_heads=HEADS, attention_head_dim=K // HEADS).to("cuda", torch.bfloat16).eval()
    with torch.no_grad():
        for linear in block.modules():
            if isinstance(linear, torch.nn.Linear):
                linear.weight.normal_(0.0, linear.in_features**-0.5)
    assert quantize_linear_layers_to_fp8_per_token(block, device=torch.device("cuda")) == 6
    block.attn.processor = transformer_flux3.xFuserFlux3AttnProcessor()
    block.attn.processor.local = True
    return block


def _rotary(rows, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    angles = torch.rand(rows, K // HEADS // 2, device="cuda", generator=generator).repeat_interleave(2, dim=-1) * 6.3
    return angles.cos(), angles.sin()


def _sdpa(query, key, value, **kwargs):
    # The attention itself is not under test: a fixed stand-in for the runtime's backend.
    return torch.nn.functional.scaled_dot_product_attention(query, key, value)


def _compiled(block, *args):
    torch._dynamo.reset()
    with torch._inductor.config.patch(ln_modulate.reduction_settings()):
        return torch.compile(block, fullgraph=True)(*args)


@torch.no_grad()
def test_a_block_recompiled_for_a_second_row_count_gives_the_stock_blocks_bits(quantize, monkeypatch):
    """Compiled as the runner compiles a block, with ``dynamic`` unset: a second row count recompiles it with the
    rows dynamic. Both calls take the kernel and give the stock block's bits."""
    monkeypatch.setattr(transformer_flux3, "attention", _sdpa)
    block = _block(Flux3ModeTransformerBlock, seed=11)

    def run():
        torch._dynamo.reset()
        compiled = torch.compile(block, fullgraph=True)
        with torch._inductor.config.patch(ln_modulate.reduction_settings()):
            return [compiled(_rows(n, seed=n), _modulation(n, seed=5), _rotary(n, seed=3)) for n in (4096, 4036)]

    stock = run()
    assert transformer_flux3.use_fp8_input_kernel([block]) == (1, None)
    kernel, launches = ln_modulate.ln_modulate_fp8, []
    monkeypatch.setattr(ln_modulate, "ln_modulate_fp8", lambda *a, **kw: launches.append(1) or kernel(*a, **kw))
    taken = run()

    assert len(launches) == 2
    for expected, actual in zip(stock, taken):
        assert actual.shape == expected.shape and torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@torch.no_grad()
def test_a_block_on_a_shard_of_a_longer_sequence_gives_the_stock_blocks_bits_and_alignment(quantize, monkeypatch):
    """As on a sequence-parallel rank: the image-mode block's rows are the second 4,096 of 8,192, compiled after an
    80-row text call, so with the rows dynamic. Inductor cannot prove that input 16-byte aligned. The block takes the
    kernel and gives the stock block's bits, and Inductor's generated code assumes as many of its buffers unaligned
    as the stock block's: the kernels that read the projections keep their alignment hints."""
    monkeypatch.setattr(transformer_flux3, "attention", _sdpa)
    block = _block(Flux3ModeTransformerBlock, seed=13)
    shard = _rows(2 * 4096, seed=8)[:, 4096:]

    def run():
        torch._dynamo.reset()
        compiled = torch.compile(block, fullgraph=True)

        def calls():
            compiled(_rows(80, seed=9), _modulation(80, seed=5), _rotary(80, seed=3))
            return compiled(shard, _modulation(4096, seed=5), _rotary(4096, seed=3))

        with torch._inductor.config.patch({**ln_modulate.reduction_settings(), "fx_graph_cache": False}):
            out, code = run_and_get_code(calls)
        return out, sum(c.count("is assumed to be not aligned") for c in code)

    stock, stock_unaligned = run()
    assert transformer_flux3.use_fp8_input_kernel([block]) == (1, None)
    kernel, launches = ln_modulate.ln_modulate_fp8, []
    monkeypatch.setattr(ln_modulate, "ln_modulate_fp8", lambda *a, **kw: launches.append(1) or kernel(*a, **kw))
    taken, taken_unaligned = run()

    assert len(launches) == 2
    assert torch.equal(taken.view(torch.int16), stock.view(torch.int16))
    assert taken_unaligned == stock_unaligned


@pytest.mark.parametrize(
    ("cls", "text_rows", "rows"),
    [
        (Flux3ModeTransformerBlock, 0, 4096),
        (Flux3SingleTransformerBlock, 80, 4036),
        (Flux3SingleTransformerBlock, 0, 4116),
    ],
)
@torch.no_grad()
def test_a_block_on_the_kernel_gives_the_stock_blocks_bits(quantize, monkeypatch, cls, text_rows, rows):
    """Compiled, a block that takes its FP8 input from the kernel returns the stock block's outputs bit for bit."""
    monkeypatch.setattr(transformer_flux3, "attention", _sdpa)
    block = _block(cls, seed=rows)
    rotary = _rotary(text_rows + rows, seed=3)
    if cls is Flux3ModeTransformerBlock:
        args = (_rows(rows, seed=4), _modulation(rows, seed=5), rotary)
    else:
        args = (
            _rows(rows, seed=4),
            _rows(text_rows, seed=6),
            _modulation(rows, seed=5),
            _modulation(text_rows, seed=7),
            rotary,
        )
    calls = {}
    _count_calls(monkeypatch, calls, ln_modulate, "ln_modulate_fp8")
    _count_calls(monkeypatch, calls, fp8_per_token_linear, "_quantize_rows")
    stock = _compiled(block, *args)
    assert calls == {"ln_modulate_fp8": 0, "_quantize_rows": 6}

    assert transformer_flux3.use_fp8_input_kernel([block]) == (1, None)
    calls.update(ln_modulate_fp8=0, _quantize_rows=0)
    taken = _compiled(block, *args)
    # The kernel once; the attention's output and down projections quantize their own inputs.
    assert calls == {"ln_modulate_fp8": 1, "_quantize_rows": 2}

    for expected, actual in zip(torch.utils._pytree.tree_leaves(stock), torch.utils._pytree.tree_leaves(taken)):
        assert _bits_equal(actual, expected)


def _residual_inputs(text_rows, rows):
    """A block's input, attention and feed-forward rows and modulations, a quarter of the rows summing to near zero,
    and the next block's shift and scale rows."""
    total_rows = text_rows + rows
    h, h_text = _rows(rows, seed=21), _rows(text_rows, seed=22)
    attn, ff = _rows(total_rows, seed=23), _rows(total_rows, seed=24)
    mod, mod_text = _modulation(rows, seed=25), _modulation(text_rows, seed=26)
    gate, gate_text = torch.chunk(mod, 3, dim=-1)[2], torch.chunk(mod_text, 3, dim=-1)[2]
    total = attn.float() + ff.float()
    h[:, : rows // 4] = (-gate.float() * total[:, text_rows:])[:, : rows // 4].to(torch.bfloat16)
    h_text[:, : text_rows // 4] = (-gate_text.float() * total[:, :text_rows])[:, : text_rows // 4].to(torch.bfloat16)
    shift, scale, _ = torch.chunk(_modulation(1, seed=27)[0, 0], 3)
    shift_text, scale_text, _ = torch.chunk(_modulation(1, seed=28)[0, 0], 3)
    return h, h_text, attn, ff, mod, mod_text, gate, gate_text, shift, scale, shift_text, scale_text


# The joint blocks of rank 0 and of the other ranks, the image-mode blocks and the text-mode blocks, as above.
@pytest.mark.parametrize(("text_rows", "rows"), [(80, 4036), (0, 4116), (0, 4096), (0, 80)])
@torch.no_grad()
def test_the_residual_form_gives_the_stock_sum_codes_and_scales(quantize, text_rows, rows):
    """The previous block's gated residual, as Inductor compiles it, then the kernel on the sum; a quarter of the
    rows sum to near zero."""
    torch._dynamo.reset()
    h, h_text, attn, ff, mod, mod_text, gate, gate_text, shift, scale, shift_text, scale_text = _residual_inputs(
        text_rows, rows
    )

    with torch._inductor.config.patch(ln_modulate.reduction_settings()):
        if text_rows:
            stock = torch.compile(ln_modulate._stock_joint_residual, fullgraph=True, dynamic=False)(
                h, h_text, attn, ff, mod, mod_text
            )
        else:
            stock = (torch.compile(ln_modulate._stock_residual, fullgraph=True, dynamic=False)(h, attn, ff, mod),)
    text = (h_text, _row(gate_text), shift_text, scale_text) if text_rows else None
    codes, scales, h_out, h_text_out = ln_modulate.residual_ln_modulate_fp8(
        h, attn, ff, _row(gate), shift, scale, text, eps=EPS
    )

    assert _bits_equal(h_out, stock[0])
    assert h_text_out is None if not text_rows else _bits_equal(h_text_out, stock[1])
    stock_text = (stock[1], shift_text, scale_text) if text_rows else None
    expected_codes, expected_scales = ln_modulate.ln_modulate_fp8(stock[0], shift, scale, stock_text, eps=EPS)
    assert _same_bits(codes, scales, expected_codes, expected_scales)


@torch.no_grad()
def test_the_residual_probe_passes_here_and_fails_a_sum_one_bit_off(quantize, monkeypatch):
    ln_modulate._residual_probe.cache_clear()
    assert ln_modulate.probe_reason(K, EPS, torch.device("cuda"), residual=True) is None

    kernel = ln_modulate.residual_ln_modulate_fp8

    def one_bit_off(*args, **kwargs):
        codes, scales, h_out, h_text_out = kernel(*args, **kwargs)
        h_out.view(torch.int16)[0, 7, 11] ^= 1
        return codes, scales, h_out, h_text_out

    monkeypatch.setattr(ln_modulate, "residual_ln_modulate_fp8", one_bit_off)
    ln_modulate._residual_probe.cache_clear()
    reason = ln_modulate.probe_reason(K, EPS, torch.device("cuda"), residual=True)
    ln_modulate._residual_probe.cache_clear()
    assert reason == "it differs from the stock path in 1 sums, codes and scales of the one segment probe rows"


@pytest.mark.parametrize(
    ("cls", "text_rows", "rows"), [(Flux3ModeTransformerBlock, 0, 4096), (Flux3SingleTransformerBlock, 80, 4036)]
)
@torch.no_grad()
def test_three_blocks_deferring_a_residual_give_the_stock_blocks_bits(quantize, monkeypatch, cls, text_rows, rows):
    """Three blocks, each compiled on its own as the runner compiles them; the middle one hands its residual to the
    last, whose kernel forms the sum."""
    monkeypatch.setattr(transformer_flux3, "attention", _sdpa)
    blocks = torch.nn.ModuleList([_block(cls, seed=rows + i) for i in range(3)])
    rotary = _rotary(text_rows + rows, seed=3)
    mod, mod_text = _modulation(rows, seed=5), _modulation(text_rows, seed=7)

    def run():
        torch._dynamo.reset()
        compiled = [torch.compile(block, fullgraph=True) for block in blocks]
        hidden, text = _rows(rows, seed=4), _rows(text_rows, seed=6)
        with torch._inductor.config.patch(ln_modulate.reduction_settings()):
            for block in compiled:
                if cls is Flux3ModeTransformerBlock:
                    hidden = block(hidden, mod, rotary)
                else:
                    text, hidden = block(hidden, text, mod, mod_text, rotary)
        return hidden if cls is Flux3ModeTransformerBlock else (text, hidden)

    stock = run()
    assert transformer_flux3.use_fp8_input_kernel(blocks) == (3, None)
    calls = {}
    _count_calls(monkeypatch, calls, ln_modulate, "ln_modulate_fp8")
    _count_calls(monkeypatch, calls, ln_modulate, "residual_ln_modulate_fp8")
    blocks[1]._xfuser_defers_residual = True
    taken = run()

    assert calls == {"ln_modulate_fp8": 2, "residual_ln_modulate_fp8": 1}
    for expected, actual in zip(torch.utils._pytree.tree_leaves(stock), torch.utils._pytree.tree_leaves(taken)):
        assert _bits_equal(actual, expected)


@torch.no_grad()
def test_a_block_summing_a_shards_residual_gives_the_stock_blocks_bits_and_alignment(quantize, monkeypatch):
    """Two image-mode blocks on a shard of a longer sequence, as in the shard test above: the first hands its
    residual to the second, whose kernel forms the sum of the shard's rows. Both calls (80 rows, then the shard) give
    the stock blocks' bits, and Inductor's generated code assumes as many buffers unaligned as the stock blocks'."""
    monkeypatch.setattr(transformer_flux3, "attention", _sdpa)
    blocks = torch.nn.ModuleList([_block(Flux3ModeTransformerBlock, seed=20 + i) for i in range(2)])
    shard = _rows(2 * 4096, seed=8)[:, 4096:]

    def run():
        torch._dynamo.reset()
        compiled = [torch.compile(block, fullgraph=True) for block in blocks]

        def calls():
            outputs = []
            for hidden in (_rows(80, seed=9), shard):
                mod, rotary = _modulation(hidden.shape[1], seed=5), _rotary(hidden.shape[1], seed=3)
                for block in compiled:
                    hidden = block(hidden, mod, rotary)
                outputs.append(hidden)
            return outputs

        with torch._inductor.config.patch({**ln_modulate.reduction_settings(), "fx_graph_cache": False}):
            out, code = run_and_get_code(calls)
        return out, sum(c.count("is assumed to be not aligned") for c in code)

    stock, stock_unaligned = run()
    assert transformer_flux3.use_fp8_input_kernel(blocks) == (2, None)
    calls = {}
    _count_calls(monkeypatch, calls, ln_modulate, "ln_modulate_fp8")
    _count_calls(monkeypatch, calls, ln_modulate, "residual_ln_modulate_fp8")
    blocks[0]._xfuser_defers_residual = True
    taken, taken_unaligned = run()

    assert calls == {"ln_modulate_fp8": 2, "residual_ln_modulate_fp8": 2}
    for expected, actual in zip(stock, taken):
        assert _bits_equal(actual, expected)
    assert taken_unaligned == stock_unaligned


class _Launches:
    """A kernel whose launches are counted."""

    def __init__(self, kernel):
        self.kernel, self.count = kernel, 0

    def __getitem__(self, grid):
        self.count += 1
        return self.kernel[grid]


# The joint blocks of rank 0 and the image-mode blocks, as above, in both forms.
@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize(("text_rows", "rows"), [(80, 4036), (0, 4096)])
@torch.no_grad()
def test_the_3072_wide_kernel_gives_the_general_kernels_bits(monkeypatch, residual, text_rows, rows):
    h, h_text, attn, ff, mod, mod_text, gate, gate_text, shift, scale, shift_text, scale_text = _residual_inputs(
        text_rows, rows
    )
    if residual:
        text = (h_text, _row(gate_text), shift_text, scale_text) if text_rows else None
        call = functools.partial(ln_modulate.residual_ln_modulate_fp8, h, attn, ff, _row(gate), shift, scale, text)
    else:
        text = (h_text, shift_text, scale_text) if text_rows else None
        call = functools.partial(ln_modulate.ln_modulate_fp8, h, shift, scale, text)
    specialized = _Launches(ln_modulate._ln_modulate_fp8_kernel_3072)
    monkeypatch.setattr(ln_modulate, "_ln_modulate_fp8_kernel_3072", specialized)

    taken = call(eps=EPS)
    monkeypatch.setattr(ln_modulate, "SPECIALIZED_K", 0)
    general = call(eps=EPS)

    assert specialized.count == 1
    for actual, expected in zip(taken, general, strict=True):
        assert actual is None if expected is None else _bits_equal(actual, expected)


@triton.jit
def _trees(mean_ptr, m2_ptr, weight_ptr, out_ptr, SPECIALIZED: tl.constexpr):
    # One row of 2,048 lane states a program; each lane stores the row's mean and m2 as that lane holds them.
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, 2048)[None, :]
    mean = tl.load(mean_ptr + row * 2048 + lane)
    m2 = tl.load(m2_ptr + row * 2048 + lane)
    weight = tl.load(weight_ptr + row * 2048 + lane)
    if SPECIALIZED:
        mean_r, m2_r = ln_modulate._tree_3072(mean, m2, weight)
    else:
        mean_red, m2_red, _ = tl.reduce((mean, m2, weight), 1, ln_modulate._combine)
        mean_r, m2_r = mean_red[:, None], m2_red[:, None]
    tl.store(out_ptr + row * 4096 + lane, tl.where(lane >= 0, mean_r, 0.0))
    tl.store(out_ptr + row * 4096 + 2048 + lane, tl.where(lane >= 0, m2_r, 0.0))


@torch.no_grad()
def test_the_3072_wide_tree_gives_the_general_trees_bits_in_every_lane():
    """The two kernels' trees over random lane states with a 3,072-wide row's weights (two elements in lanes 0-1,023,
    one in the others): every lane's mean and m2, bit for bit."""
    rows = 4096
    generator = torch.Generator(device="cuda").manual_seed(31)
    spread = torch.exp(torch.randn(rows, 1, device="cuda", generator=generator))
    mean = torch.randn(rows, 2048, device="cuda", generator=generator) * spread
    weight = torch.ones(rows, 2048, device="cuda")
    weight[:, :1024] = 2.0
    m2 = torch.rand(rows, 2048, device="cuda", generator=generator) * (weight - 1)
    outputs = []
    for specialized in (True, False):
        out = torch.empty(rows, 4096, device="cuda")
        _trees[(rows,)](mean, m2, weight, out, SPECIALIZED=specialized, num_warps=ln_modulate.NUM_WARPS, num_stages=1)
        outputs.append(out)

    assert outputs[1].any()
    assert torch.equal(outputs[0].view(torch.int32), outputs[1].view(torch.int32))
