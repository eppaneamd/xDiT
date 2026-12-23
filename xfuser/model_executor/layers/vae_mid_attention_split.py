"""The mid-block attention of a row-sharded 2D VAE decoder, split by query rows over the ranks that decode it.

DistVAE's 2D ``DecoderAdapter`` (diffusers' ``Decoder``, as in ``AutoencoderKL`` and ``AutoencoderKLFlux2``) shards
rows only after the decoder's input convolution and mid block, so every rank of the VAE group runs the mid block on
the whole latent image. Its attention is one head over every latent position: in FLUX.3's VAE at 2048x2048, 65,536
positions of 512 dimensions, the same attention on every rank.

``split_mid_block_attention`` gives that attention a ``MidBlockAttentionSplit``. It computes what diffusers'
``AttnProcessor2_0`` computes, except that each rank attends with its own band of query rows, against every key and
value, and one all-gather over the group assembles the bands. The group norm and the projections run on every rank
as before. The output is ``AttnProcessor2_0``'s to the bit wherever the attention kernel computes a band of query
rows as it computes those rows of the whole attention.
"""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from xfuser.model_executor.layers.vae_sharded.layout import bands


def _gather_bands(band: torch.Tensor, context, split) -> torch.Tensor:
    """The whole attention output, [batch, positions, heads * head_dim], from this rank's band [batch, heads, rows,
    head_dim]: the layout ``AttnProcessor2_0`` reshapes its attention output to."""
    batch, heads, rows, head_dim = band.shape
    tallest = split[0][1]
    local = band.transpose(1, 2)
    if rows < tallest:
        # An all-gather moves equal sizes: a shorter band travels padded.
        local = F.pad(local, (0, 0, 0, 0, 0, tallest - rows))
    # Concatenated along the first dimension, the output form that every backend takes.
    parts = local.new_empty(context.world_size * batch, tallest, heads, head_dim)
    dist.all_gather_into_tensor(parts, local.contiguous(), group=context.group)
    parts = parts.view(context.world_size, batch, tallest, heads * head_dim)
    return torch.cat([parts[rank, :, :size] for rank, (_, size) in enumerate(split)], dim=1)


class MidBlockAttentionSplit:
    """``AttnProcessor2_0`` for a self-attention that every rank of ``context``'s group runs on the same input.

    ``stock`` is the attention's own ``AttnProcessor2_0``. It serves an input with fewer positions than ranks, which
    DistVAE refuses with its own error right after the mid block.
    """

    def __init__(self, stock, context):
        self.stock = stock
        self.context = context

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None):
        # The mid block calls attn(hidden_states, temb=temb). AttnProcessor2_0 reads temb only through a spatial
        # norm, which split_mid_block_attention requires this attention not to have.
        assert encoder_hidden_states is None and attention_mask is None
        batch, channels, height, width = hidden_states.shape
        positions = height * width
        if positions < self.context.world_size:
            return self.stock(attn, hidden_states, encoder_hidden_states, attention_mask, temb)

        residual = hidden_states
        hidden_states = hidden_states.view(batch, channels, positions).transpose(1, 2)
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)
        head_dim = key.shape[-1] // attn.heads
        query, key, value = (x.view(batch, -1, attn.heads, head_dim).transpose(1, 2) for x in (query, key, value))

        split = bands(positions, self.context.world_size)
        first, rows = split[self.context.rank]
        band = F.scaled_dot_product_attention(query.narrow(2, first, rows), key, value, dropout_p=0.0, is_causal=False)
        hidden_states = _gather_bands(band, self.context, split).to(query.dtype)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        hidden_states = hidden_states.transpose(-1, -2).reshape(batch, channels, height, width)
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        return hidden_states / attn.rescale_output_factor


def split_mid_block_attention(adapter) -> int:
    """Give the mid-block attentions of a DistVAE 2D ``DecoderAdapter`` a ``MidBlockAttentionSplit``; return how many.

    Only a group of two or more ranks splits, and only a plain ``AttnProcessor2_0`` self-attention: no spatial norm,
    no query or key norm.
    """
    from diffusers.models.attention_processor import Attention, AttnProcessor2_0

    context = adapter.parallel_context
    if context.world_size < 2:
        return 0
    split = 0
    for attn in adapter.decoder.mid_block.attentions:
        if (
            isinstance(attn, Attention)
            and type(attn.processor) is AttnProcessor2_0
            and not attn.is_cross_attention
            and attn.spatial_norm is None
            and attn.norm_q is None
            and attn.norm_k is None
        ):
            attn.set_processor(MidBlockAttentionSplit(attn.processor, context))
            split += 1
    return split
