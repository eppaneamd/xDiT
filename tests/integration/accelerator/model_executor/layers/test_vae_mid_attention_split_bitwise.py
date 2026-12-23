"""The parallel VAE's mid-block attention split by query rows gives the unsplit attention's output to the bit.

FLUX.3's VAE (AutoencoderKLFlux2; diffusers' defaults are its configuration) decodes 2048x2048 from 256x256 latents:
its mid-block attention is one head of 512 dimensions over 65,536 positions. Groups of 3, 5, 6 and 7 ranks divide
none of these sizes' position counts but one (16,900 by 5), and 8 ranks do not divide the 16,900 of 1040x1040, so the
bands differ in size there. The split is on only on the archs in vae_manager's _ARCHS_SPLITTING_MID_BLOCK_ATTENTION,
each added once these tests passed on it.
"""

from types import SimpleNamespace

import pytest

# (batch, height, width) of the decoded images: five square sizes, 1040x1040 among them because 8 ranks do not divide
# its 16,900 positions, and batches of two
ATTENTION_CASES = [
    (1, 512, 512),
    (1, 1024, 1024),
    (1, 1040, 1040),
    (1, 2048, 2048),
    (1, 4096, 4096),
    (2, 1024, 1024),
    (2, 1040, 1040),
]
# (height, width) of the decoded image
DECODE_SIZES = [(2048, 2048), (1024, 1024), (1040, 1040)]


def _require_split_arch():
    import torch

    from xfuser.model_executor.models.runner_models import vae_manager

    if not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch not in vae_manager._ARCHS_SPLITTING_MID_BLOCK_ATTENTION:
        pytest.skip(
            f"the parallel VAE splits its mid-block attention on {vae_manager._ARCHS_SPLITTING_MID_BLOCK_ATTENTION}"
        )


def _mid_block_attention():
    """FLUX.3's VAE mid-block attention, as UNetMidBlock2D builds it, with random weights in bf16."""
    import torch
    from diffusers.models.attention_processor import Attention

    torch.manual_seed(0)
    attn = Attention(
        512,
        heads=1,
        dim_head=512,
        eps=1e-6,
        norm_num_groups=32,
        residual_connection=True,
        bias=True,
        upcast_softmax=True,
        _from_deprecated_attn_block=True,
    )
    return attn.to(device="cuda", dtype=torch.bfloat16).eval()


@pytest.mark.parametrize("case", ATTENTION_CASES)
@pytest.mark.parametrize("world_size", range(2, 9))
def test_split_attention_on_emulated_ranks_is_the_stock_attention(monkeypatch, case, world_size):
    """One process runs the split as each rank would, its all-gather returning the bands that every rank sent."""
    _require_split_arch()
    import torch

    from distvae.utils import ParallelContext
    from xfuser.model_executor.layers import vae_mid_attention_split

    attn = _mid_block_attention()
    stock = attn.processor
    batch, height, width = case
    generator = torch.Generator(device="cuda").manual_seed(1)
    hidden_states = torch.randn(
        batch, 512, height // 8, width // 8, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    with torch.inference_mode():
        expected = attn(hidden_states)

    sent = {}
    for gathering in (False, True):
        for rank in range(world_size):

            def all_gather_into_tensor(output, local, group=None, rank=rank, gathering=gathering):
                if gathering:
                    torch.cat([sent[peer] for peer in range(world_size)], out=output)
                else:
                    sent[rank] = local.clone()
                    output.zero_()

            monkeypatch.setattr(
                vae_mid_attention_split, "dist", SimpleNamespace(all_gather_into_tensor=all_gather_into_tensor)
            )
            context = ParallelContext(group=None, rank=rank, world_size=world_size, patch_dim=-2)
            attn.set_processor(vae_mid_attention_split.MidBlockAttentionSplit(stock, context))
            with torch.inference_mode():
                out = attn(hidden_states)
            if gathering:
                assert torch.equal(out, expected), f"rank {rank} of {world_size}"
        assert len(sent) == world_size


def _decode_worker(rank, world_size, init_method, size):
    import torch
    import torch.nn.functional as F
    from diffusers import AutoencoderKLFlux2

    from xfuser.core.distributed import init_distributed_environment, initialize_model_parallel
    from xfuser.model_executor.layers.vae_mid_attention_split import MidBlockAttentionSplit
    from xfuser.model_executor.models.runner_models.vae_manager import VAEManager

    torch.cuda.set_device(rank)
    init_distributed_environment(rank=rank, world_size=world_size, local_rank=rank, distributed_init_method=init_method)
    initialize_model_parallel(ulysses_degree=world_size, use_parallel_vae=True)
    torch.manual_seed(0)
    vae = AutoencoderKLFlux2().to(device="cuda", dtype=torch.bfloat16).eval()
    config = SimpleNamespace(use_parallel_vae=True, enable_tiling=False)
    manager = VAEManager(config, SimpleNamespace(use_parallel_vae_encoder=False), SimpleNamespace())
    manager.setup_parallel_vae([vae])
    attn = vae.decoder.decoder.mid_block.attentions[0]
    assert isinstance(attn.processor, MidBlockAttentionSplit)

    height, width = size
    generator = torch.Generator(device="cuda").manual_seed(1)
    latents = torch.randn(1, 32, height // 8, width // 8, device="cuda", dtype=torch.bfloat16, generator=generator)
    # The query rows of each attention call in the decoder, the stock processor's included.
    rows = []
    sdpa = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = lambda query, *args, **kwargs: (
        rows.append(query.shape[2]) or sdpa(query, *args, **kwargs)
    )
    # The outputs of the mid-block attention and of the whole mid block. The mid block is the last module the split
    # reaches: after it the 2D adapter shards rows, and the decode runs the same code with and without the split.
    outputs = {"attention": [], "mid block": []}
    hooks = [
        module.register_forward_hook(lambda hooked, args, output, kept=kept: kept.append(output.detach().clone()))
        for module, kept in ((attn, outputs["attention"]), (vae.decoder.decoder.mid_block, outputs["mid block"]))
    ]
    try:
        with torch.inference_mode():
            split = vae.decode(latents).sample
            attn.set_processor(attn.processor.stock)
            vae.decode(latents)
    finally:
        F.scaled_dot_product_attention = sdpa
        for hook in hooks:
            hook.remove()

    assert split.shape == (1, 3, height, width)
    for name, (with_split, stock) in outputs.items():
        assert torch.equal(with_split, stock), f"{name}, rank {rank} of {world_size}"
    positions = (height // 8) * (width // 8)
    base, extra = divmod(positions, world_size)
    assert rows == [base + (rank < extra), positions]


@pytest.mark.multi_gpu
@pytest.mark.parametrize("size", DECODE_SIZES)
@pytest.mark.parametrize("world_size", [2, 8])
def test_parallel_vae_decode_with_the_split_has_the_stock_mid_block(accelerator_ranks, size, world_size):
    """The real parallel decode, on 2 and 8 GPUs: the mid block's output with the split is the stock one to the bit.

    The image is not compared. On 8 ranks, the decoded image did not repeat bit for bit from one stock decode to the
    next on some nodes:
    - At 1040x1040 and 1024x1024 on MI355X, and at 1040x1040 on MI350X, with main's tree too. In the runs that
      checksummed each module's output while the image varied there, the first difference came after the mid block.
    - At 1024x1024 on MI350X.
    """
    _require_split_arch()
    accelerator_ranks(_decode_worker, world_size=world_size, timeout=600, args=(size,))
