"""What each FLUX.3 attention stage hands the attention layer.

The text stage attends the prompt alone, too few KV blocks for a backend that selects blocks, so it
runs on the cross-attention backend. The joint stage marks the prompt's keys and rows exact for
such a backend, with one mask tensor per shape. Each forward advances the per-step schedules once.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

transformer_flux3 = pytest.importorskip("xfuser.model_executor.models.transformers.transformer_flux3")

TINY = {
    "in_channels": 8,
    "cond_in_channels": 8,
    "num_layers": 1,
    "num_single_layers": 2,
    "attention_head_dim": 16,
    "num_attention_heads": 2,
    "joint_attention_dim": 12,
    "timestep_channels": 32,
    "axes_dims_rope": (4, 4, 4, 4),
    "flow_map": False,
}
TEXT_LEN, IMAGE_GRID = 5, (2, 3)


def _ids(height, width):
    grid = torch.meshgrid(torch.arange(1), torch.arange(height), torch.arange(width), torch.tensor([0]), indexing="ij")
    return torch.stack(grid, dim=-1).reshape(-1, 4).float()


def _inputs(text_len=TEXT_LEN):
    generator = torch.Generator().manual_seed(0)
    image_len = IMAGE_GRID[0] * IMAGE_GRID[1]
    return {
        "hidden_states": torch.randn(1, image_len, 8, generator=generator),
        "encoder_hidden_states": torch.randn(1, text_len, 12, generator=generator),
        "timestep": torch.tensor([0.7]),
        "img_ids": _ids(*IMAGE_GRID),
        "txt_ids": torch.stack([torch.zeros(text_len)] * 3 + [torch.arange(text_len).float()], dim=-1),
    }


def test_each_stage_gets_its_backend_and_the_joint_stage_marks_the_prompt(monkeypatch):
    from xfuser.core.attention.spec import EXACT_KV_TOKENS_KEY, EXACT_Q_TOKENS_KEY, AttentionBackendType

    steps = []
    runtime = SimpleNamespace(
        get_cross_attention_backend=lambda: AttentionBackendType.AITER,
        increment_step_counter=lambda: steps.append(True),
    )
    calls = []

    def usp(query, key, value, *, attn_layer=None, backend=None, attention_kwargs=None, **kwargs):
        calls.append((attn_layer, backend, attention_kwargs))
        return query

    monkeypatch.setattr(transformer_flux3, "get_runtime_state", lambda: runtime)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_rank", lambda: 0)
    monkeypatch.setattr(transformer_flux3, "USP", usp)
    # One rank and no pad: gathering is the identity, and there is no process group to ask.
    monkeypatch.setattr(transformer_flux3, "gather_and_unpad", lambda x, pad, dim: x)
    wrapper = transformer_flux3.xFuserFlux3Transformer2DWrapper(**TINY).eval()

    # Sequential CFG: the prompt and the shorter negative prompt alternate.
    with torch.no_grad():
        for text_len in (TEXT_LEN, TEXT_LEN - 2, TEXT_LEN, TEXT_LEN - 2):
            wrapper(**_inputs(text_len))

    assert len(steps) == 4, "one step per forward"
    text = {id(block.attn) for block in wrapper.txt_mode_blocks}
    joint = {id(block.attn) for block in wrapper.single_transformer_blocks}
    first_forward = calls[: len(calls) // 4]
    for attn, backend, kwargs in first_forward:
        if id(attn) in text:
            assert backend is AttentionBackendType.AITER, "the text stage runs on the cross-attention backend"
        else:
            assert backend is None, "the other stages run on the selected backend"
        if id(attn) in joint:
            exact = kwargs[EXACT_KV_TOKENS_KEY]
            expected = torch.zeros(TEXT_LEN + IMAGE_GRID[0] * IMAGE_GRID[1], dtype=torch.bool)
            expected[:TEXT_LEN] = True
            assert torch.equal(exact, expected), "the prompt's keys, and only those, are exact"
            assert torch.equal(kwargs[EXACT_Q_TOKENS_KEY], expected), "and so are the prompt's own rows"
        else:
            assert kwargs is None or (
                kwargs.get(EXACT_KV_TOKENS_KEY) is None and kwargs.get(EXACT_Q_TOKENS_KEY) is None
            )
    assert {id(attn) for attn, _, _ in first_forward} >= text | joint
    # The compiled joint blocks capture CUDA graphs that read the mask as a static input.
    masks = {}
    for attn, _, kwargs in calls:
        if id(attn) in joint:
            mask = kwargs[EXACT_KV_TOKENS_KEY]
            masks.setdefault(int(mask.sum()), set()).add(id(mask))
    assert set(masks) == {TEXT_LEN, TEXT_LEN - 2}
    assert all(len(ids) == 1 for ids in masks.values()), "each shape keeps one mask tensor across forwards"


def test_the_sdma_path_exchanges_over_the_ulysses_group_of_the_sp_group(monkeypatch):
    """xDiT makes its groups after the transformer module loads; the SDMA path must use them."""
    from xfuser.core.distributed import parallel_state

    group = object()
    monkeypatch.setattr(parallel_state, "_SP", SimpleNamespace(ulysses_group=group))
    groups = []

    def grouped_qkv_attention(
        attn, hidden_states, norm_rope, *, backend, attention_kwargs, group, pack=None, quant_pack=None
    ):
        groups.append(group)
        return torch.zeros(1, 2, 3, 4)

    monkeypatch.setattr(transformer_flux3.usp_sdma, "grouped_qkv_attention", grouped_qkv_attention)
    attn = SimpleNamespace(to_out=[nn.Identity(), nn.Identity()])

    output = transformer_flux3.xFuserFlux3SdmaAttnProcessor()(attn, torch.zeros(1, 3, 8))

    assert groups == [group]
    assert output.shape == (1, 3, 8)


@pytest.mark.parametrize(("compiled", "overlap_qkv"), [(True, True), (True, False), (False, True)])
def test_the_runner_has_each_blocks_qkv_linears_quantize_in_the_graph_where_compiled_and_grouped(
    monkeypatch, compiled, overlap_qkv
):
    """Under --use_torch_compile and --ulysses_sdma_overlap_qkv the runner has Q, K and V of every
    block quantize their input, the block's modulated LayerNorm output, in the compiled graph. The
    gate-up projection takes it too and keeps AITER's quantization
    (_Flux3Model._quantize_fp8_inputs_in_graph)."""
    from xfuser.model_executor.layers import fp8_per_token_linear
    from xfuser.model_executor.models.runner_models import flux3 as flux3_runner

    runtime = SimpleNamespace(get_cross_attention_backend=lambda: None, increment_step_counter=lambda: None)
    monkeypatch.setattr(transformer_flux3, "get_runtime_state", lambda: runtime)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_rank", lambda: 0)
    monkeypatch.setattr(transformer_flux3, "USP", lambda query, key, value, **kwargs: query)
    monkeypatch.setattr(transformer_flux3, "gather_and_unpad", lambda x, pad, dim: x)
    wrapper = transformer_flux3.xFuserFlux3Transformer2DWrapper(**TINY).eval()
    inputs = {}
    for name, module in wrapper.named_modules():
        if isinstance(module, nn.Linear):
            module.register_forward_pre_hook(lambda m, args, name=name: inputs.setdefault(name, args[0]))
    with torch.no_grad():
        wrapper(**_inputs())
    opted = []
    monkeypatch.setattr(fp8_per_token_linear, "quantize_inputs_in_graph", lambda linears: opted.extend(linears) or 0)
    monkeypatch.setattr(flux3_runner.xFuserModel, "_post_load_and_state_initialization", lambda self, input_args: None)
    monkeypatch.setattr(flux3_runner.usp_sdma, "overlap_qkv", lambda: overlap_qkv)
    runner = object.__new__(flux3_runner.xFuserFlux3KleinBaseModel)
    runner.config = SimpleNamespace(use_torch_compile=compiled)
    runner.pipe = SimpleNamespace(transformer=wrapper)

    runner._post_load_and_state_initialization({})

    chosen = {id(m) for m in opted}
    names = {id(m): name for name, m in wrapper.named_modules()}
    blocks = [*wrapper.txt_mode_blocks, *wrapper.mode_blocks["image"], *wrapper.single_transformer_blocks]
    opted_in = compiled and overlap_qkv
    assert len(chosen) == opted_in * 3 * (len(blocks) + len(wrapper.mode_blocks["image_cond"]))
    for block in blocks if opted_in else ():
        taken = [inputs[names[id(m)]] for m in block.modules() if id(m) in chosen]
        assert len(taken) == 3 and all(torch.equal(x, taken[0]) for x in taken)
        assert id(block.ff.linear_in) not in chosen
        assert torch.equal(inputs[names[id(block.ff.linear_in)]], taken[0])
