from types import SimpleNamespace

import pytest
import torch
from diffusers.models.attention_processor import Attention, AttnProcessor, AttnProcessor2_0
from diffusers.models.autoencoders.vae import Decoder

from distvae.utils import ParallelContext
from xfuser.model_executor.layers.vae_mid_attention_split import MidBlockAttentionSplit, split_mid_block_attention


def _adapter(world_size=2, **decoder):
    """A stand-in for DistVAE's 2D DecoderAdapter: the diffusers Decoder it wraps and its group."""
    torch.manual_seed(0)
    options = dict(
        in_channels=4,
        up_block_types=("UpDecoderBlock2D",) * 2,
        block_out_channels=(32, 32),
        layers_per_block=1,
        norm_num_groups=8,
    )
    options.update(decoder)
    context = ParallelContext(group=None, rank=0, world_size=world_size, patch_dim=-2)
    return SimpleNamespace(decoder=Decoder(**options).double().eval(), parallel_context=context)


def _another_processor(adapter):
    adapter.decoder.mid_block.attentions[0].set_processor(AttnProcessor())
    return adapter


# Which mid-block attentions take the split, by the decoder and the group it runs on.
CASES = {
    "plain self-attention": (lambda: _adapter(), 1),
    "one rank": (lambda: _adapter(world_size=1), 0),
    "no attention": (lambda: _adapter(mid_block_add_attention=False), 0),
    "spatial norm": (lambda: _adapter(norm_type="spatial"), 0),
    "another processor": (lambda: _another_processor(_adapter()), 0),
}


@pytest.mark.parametrize(("make", "expected"), CASES.values(), ids=CASES.keys())
def test_split_takes_the_plain_self_attentions_of_the_mid_block(make, expected):
    adapter = make()
    stock = [attn.processor if attn is not None else None for attn in adapter.decoder.mid_block.attentions]

    assert split_mid_block_attention(adapter) == expected

    for attn, processor in zip(adapter.decoder.mid_block.attentions, stock):
        if attn is None:
            continue
        if expected:
            assert isinstance(attn.processor, MidBlockAttentionSplit)
            assert attn.processor.stock is processor
            assert attn.processor.context is adapter.parallel_context
        else:
            assert attn.processor is processor


def test_fewer_positions_than_ranks_take_the_stock_processor():
    # Six positions for eight ranks: DistVAE refuses such an image after the mid block, so the stock processor serves
    # it, without a collective (none is initialized here).
    torch.manual_seed(0)
    attn = Attention(
        16,
        heads=1,
        dim_head=16,
        norm_num_groups=8,
        residual_connection=True,
        bias=True,
        upcast_softmax=True,
        _from_deprecated_attn_block=True,
    ).double()
    stock = attn.processor
    assert type(stock) is AttnProcessor2_0
    hidden_states = torch.randn(1, 16, 2, 3, dtype=torch.float64)
    expected = attn(hidden_states)

    context = ParallelContext(group=None, rank=3, world_size=8, patch_dim=-2)
    attn.set_processor(MidBlockAttentionSplit(stock, context))

    assert torch.equal(attn(hidden_states), expected)
