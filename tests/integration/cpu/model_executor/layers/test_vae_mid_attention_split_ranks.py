"""The VAE mid-block attention split by query rows over Gloo ranks against the stock processor.

Every rank holds the same attention and input, attends with its band of query rows and all-gathers the bands. The
bands are cut as evenly as possible, the larger first, so a position count that the ranks do not divide gives bands
of two sizes, which travel padded. Two heads and a batch of two check that the gathered bands land in the layout of
the stock attention output.

DistVAE's own 2D adapter then decodes with the split in place, as the parallel VAE runs it: it runs the mid block on
the whole latent image on every rank before it shards rows. The runner's setup splits only if every rank's device can,
so a VAE group whose ranks report different archs keeps the whole attention on every rank and decodes.

On CPU the attention kernel need not compute a band as it computes those rows of the whole attention, so the outputs
are compared in float64 to a tolerance far below what a misplaced band would give.
"""

import traceback

import pytest

pytestmark = [pytest.mark.gloo, pytest.mark.slow]

# name -> (batch, channels, heads, height, width)
CASES = {
    "positions the ranks divide": (1, 32, 1, 6, 8),
    "remainders": (1, 32, 1, 5, 7),
    "two heads": (1, 32, 2, 5, 7),
    "a batch of two": (2, 32, 1, 5, 7),
    "fewer positions than ranks": (1, 32, 1, 1, 1),
}


def _worker(rank, world_size, init_method, result_queue, cases):
    try:
        import torch
        import torch.distributed as dist
        from diffusers.models.attention_processor import Attention

        from distvae.utils import ParallelContext
        from xfuser.model_executor.layers import vae_mid_attention_split

        dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world_size)
        context = ParallelContext(group=dist.group.WORLD, rank=rank, world_size=world_size, patch_dim=-2)
        sizes = {}
        for name, (batch, channels, heads, height, width) in cases.items():
            torch.manual_seed(0)
            # The mid-block attention of diffusers' UNetMidBlock2D, the same on every rank.
            attn = Attention(
                channels,
                heads=heads,
                dim_head=channels // heads,
                norm_num_groups=8,
                residual_connection=True,
                bias=True,
                upcast_softmax=True,
                _from_deprecated_attn_block=True,
            ).double()
            hidden_states = torch.randn(batch, channels, height, width, dtype=torch.float64)
            with torch.no_grad():
                expected = attn(hidden_states)
                attn.set_processor(vae_mid_attention_split.MidBlockAttentionSplit(attn.processor, context))
                # The query rows of each attention call, the stock processor's included: F is torch.nn.functional.
                rows = []
                functional = vae_mid_attention_split.F
                sdpa = functional.scaled_dot_product_attention
                functional.scaled_dot_product_attention = lambda q, *a, **k: rows.append(q.shape[2]) or sdpa(q, *a, **k)
                try:
                    out = attn(hidden_states)
                finally:
                    functional.scaled_dot_product_attention = sdpa
            torch.testing.assert_close(out, expected, rtol=0, atol=1e-12, msg=name)
            sizes[name] = rows
        result_queue.put(("returned", rank, sizes))
    except Exception:  # noqa: BLE001 - report arbitrary child failures to the parent
        result_queue.put(("error", rank, traceback.format_exc()))


@pytest.mark.parametrize("world_size", [2, 3, 4])
def test_split_attention_is_the_stock_attention_over_gloo(run_spawned, tmp_path, world_size):
    init_method = f"file://{tmp_path / 'dist-init'}"
    results = run_spawned(_worker, init_method, world_size=world_size, args=(CASES,))

    for rank, (status, result_rank, sizes) in enumerate(results):
        assert (status, result_rank) == ("returned", rank)
        for name, (_, _, _, height, width) in CASES.items():
            positions = height * width
            if positions < world_size:
                # The stock processor attends with every position.
                assert sizes[name] == [positions], name
                continue
            # This rank's band: an even split, the larger bands first.
            base, extra = divmod(positions, world_size)
            assert sizes[name] == [base + (rank < extra)], name


def _adapter_worker(rank, world_size, init_method, result_queue):
    try:
        from types import SimpleNamespace

        import torch
        import torch.distributed as dist
        from diffusers.models.autoencoders.vae import Decoder

        from distvae.vae import parallel as vae_parallel
        from xfuser.model_executor.layers.vae_mid_attention_split import split_mid_block_attention

        dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world_size)
        torch.manual_seed(0)
        decoder = Decoder(
            in_channels=4,
            up_block_types=("UpDecoderBlock2D",) * 2,
            block_out_channels=(32, 32),
            layers_per_block=1,
            norm_num_groups=8,
        ).double()
        vae = SimpleNamespace(decoder=decoder.eval(), device=torch.device("cpu"), config=SimpleNamespace())
        adapter_name = vae_parallel.parallelize_decoder(vae, dist.group.WORLD)
        adapter = vae.decoder
        split = split_mid_block_attention(adapter)
        attn = adapter.decoder.mid_block.attentions[0]
        # A batch of two; 7 x 5 latent positions, which neither 2 nor 3 ranks divide.
        latents = torch.randn(2, 4, 7, 5, dtype=torch.float64)
        with torch.no_grad():
            out = adapter(latents)
            attn.set_processor(attn.processor.stock)
            expected = adapter(latents)
        torch.testing.assert_close(out, expected, rtol=0, atol=1e-12)
        result_queue.put(("returned", rank, adapter_name, split))
    except Exception:  # noqa: BLE001 - report arbitrary child failures to the parent
        result_queue.put(("error", rank, traceback.format_exc()))


@pytest.mark.parametrize("world_size", [2, 3])
def test_distvaes_2d_adapter_decodes_with_the_split_as_with_the_stock_attention(run_spawned, tmp_path, world_size):
    init_method = f"file://{tmp_path / 'dist-init'}"
    results = run_spawned(_adapter_worker, init_method, world_size=world_size)

    assert results == [("returned", rank, "DecoderAdapter", 1) for rank in range(world_size)]


# The arch each rank's device reports, by case; of these, only gfx950 is in _ARCHS_SPLITTING_MID_BLOCK_ATTENTION.
ARCHS = {
    "every rank gfx950": ("gfx950:sramecc+:xnack-", "gfx950:sramecc+:xnack-"),
    "gfx950 and gfx942": ("gfx950:sramecc+:xnack-", "gfx942:sramecc+:xnack-"),
}


def _setup_worker(rank, world_size, init_method, result_queue, archs):
    try:
        from types import SimpleNamespace
        from unittest.mock import patch

        import torch
        from diffusers import AutoencoderKLFlux2

        from xfuser.core.distributed import parallel_state
        from xfuser.model_executor.layers.vae_mid_attention_split import MidBlockAttentionSplit
        from xfuser.model_executor.models.runner_models import vae_manager

        # Keep every rank on CPU even when accelerators are visible.
        with patch.object(parallel_state, "set_device"):
            parallel_state.init_distributed_environment(
                backend="gloo",
                distributed_init_method=init_method,
                local_rank=rank,
                rank=rank,
                world_size=world_size,
            )
            parallel_state.initialize_model_parallel(
                backend="gloo", classifier_free_guidance_degree=world_size, use_parallel_vae=True
            )
        torch.manual_seed(0)
        vae = AutoencoderKLFlux2(block_out_channels=(32, 32, 32, 32), norm_num_groups=8).to(torch.bfloat16).eval()
        manager = vae_manager.VAEManager(
            SimpleNamespace(use_parallel_vae=True, enable_tiling=False),
            SimpleNamespace(use_parallel_vae_encoder=False),
            SimpleNamespace(),
        )
        with patch.object(vae_manager, "device_arch", return_value=archs[rank]):
            manager.setup_parallel_vae([vae])
        split = isinstance(vae.decoder.decoder.mid_block.attentions[0].processor, MidBlockAttentionSplit)
        latents = torch.randn(1, 32, 8, 8, dtype=torch.bfloat16)
        with torch.no_grad():
            image = vae.decode(latents).sample
        result_queue.put(("returned", rank, split, tuple(image.shape)))
    except Exception:  # noqa: BLE001 - report arbitrary child failures to the parent
        result_queue.put(("error", rank, traceback.format_exc()))


@pytest.mark.parametrize("archs", ARCHS.values(), ids=ARCHS.keys())
def test_the_ranks_of_a_vae_group_split_only_if_all_of_them_can(run_spawned, tmp_path, archs):
    init_method = f"file://{tmp_path / 'dist-init'}"
    results = run_spawned(_setup_worker, init_method, world_size=len(archs), timeout=180, args=(archs,))

    split = all(arch.startswith("gfx950") for arch in archs)
    assert results == [("returned", rank, split, (1, 3, 64, 64)) for rank in range(len(archs))]
