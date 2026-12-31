"""FLUX.3's per-call constants under the runner's compilation, on one GPU.

The runner compiles each block with CUDA graphs and marks a step boundary before each forward.
After a call's first step the text and reference blocks no longer run, nor do the image blocks in
the second guidance branch of a step, the RoPE buffers are not filled again, and each reused output
is a copy taken out of the graphs' memory. Every forward's output must still equal, bit for bit, the
same forward run with the call's constants released before it.

One rank of a simulated 4-rank sequence-parallel group runs, as in the unit test: the text runs
whole, the image is a quarter, a stand-in attention attends this rank's tokens and the gather
tiles them. The joint chunk takes the previous rank's last image rows, which under that tiling
are this rank's own. The transformer has FLUX.3 klein base's hidden size and a 2,048-wide text
input (the checkpoint's is 20,480), two blocks of each kind and random weights.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

transformer_flux3 = pytest.importorskip("xfuser.model_executor.models.transformers.transformer_flux3")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")

WORLD, RANK = 4, 1
TEXT_LEN, IMAGE_GRID, STEPS = 80, (32, 32), 4
MODES = ("txt", "image", "image_cond")


def _sdpa(query, key, value, **kwargs):
    return F.scaled_dot_product_attention(query, key, value)


@pytest.fixture
def compiled(monkeypatch):
    runtime = SimpleNamespace(
        get_cross_attention_backend=lambda: None, increment_step_counter=lambda: None, step_counter=None
    )

    def gather_and_unpad(x, pad, dim):
        x = torch.cat([x] * WORLD, dim=dim)
        return x.narrow(dim, 0, x.shape[dim] - pad)

    monkeypatch.setattr(transformer_flux3, "get_runtime_state", lambda: runtime)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_world_size", lambda: WORLD)
    monkeypatch.setattr(transformer_flux3, "get_sequence_parallel_rank", lambda: RANK)
    monkeypatch.setattr(transformer_flux3, "get_classifier_free_guidance_world_size", lambda: 1)
    monkeypatch.setattr(transformer_flux3, "USP", _sdpa)
    monkeypatch.setattr(transformer_flux3, "attention", _sdpa)
    monkeypatch.setattr(transformer_flux3, "gather_and_unpad", gather_and_unpad)

    torch.manual_seed(0)
    wrapper = (
        transformer_flux3.xFuserFlux3Transformer2DWrapper(
            num_layers=2, num_single_layers=2, joint_attention_dim=2048, flow_map=False
        )
        .to("cuda", torch.bfloat16)
        .eval()
    )
    # As the runner compiles FLUX.3: block by block, CUDA graphs, a step boundary per forward.
    for blocks in (wrapper.txt_mode_blocks, *wrapper.mode_blocks.values(), wrapper.single_transformer_blocks):
        for index in range(len(blocks)):
            blocks[index] = torch.compile(blocks[index], mode="reduce-overhead", dynamic=False)
    wrapper.register_forward_pre_hook(lambda *_: torch.compiler.cudagraph_mark_step_begin())
    yield wrapper
    torch._dynamo.reset()


@pytest.fixture
def exchanges(monkeypatch):
    """The halo's all-to-all on the simulated rank, counted: the tiling gather has the previous
    rank's shard equal to this rank's own, so its last rows arrive."""
    from xfuser.model_executor.models.transformers import transformers_utils

    calls = []
    halo_chunk = transformers_utils.halo_chunk

    def chunk(prefix, shard, chunks, sp_rank):
        def all_to_all_single(output, input, output_split_sizes, input_split_sizes, group):
            calls.append(output.shape[0])
            output.copy_(shard[:, shard.shape[1] - output.shape[0] :].transpose(0, 1))

        monkeypatch.setattr(transformers_utils.dist, "all_to_all_single", all_to_all_single)
        return halo_chunk(prefix, shard, chunks, sp_rank)

    monkeypatch.setattr(transformers_utils, "get_sp_group", lambda: SimpleNamespace(device_group=None))
    monkeypatch.setattr(transformer_flux3, "halo_chunk", chunk)
    return calls


def _ids(height, width, layer=0):
    grid = torch.meshgrid(
        torch.arange(1), torch.arange(height), torch.arange(width), torch.tensor([layer]), indexing="ij"
    )
    return torch.stack(grid, dim=-1).reshape(-1, 4).float().cuda()


def _call(seed, prompts, references):
    generator = torch.Generator().manual_seed(seed)
    txt_ids = torch.stack([torch.zeros(TEXT_LEN)] * 3 + [torch.arange(TEXT_LEN).float()], dim=-1).cuda()
    embeds = [torch.randn(1, TEXT_LEN, 2048, generator=generator).cuda().bfloat16() for _ in range(prompts)]
    # Each prompt has its own ids, as the pipeline's two branches do.
    branches = [(embed, txt_ids.clone()) for embed in embeds]
    image_len = IMAGE_GRID[0] * IMAGE_GRID[1]
    shared = {"img_ids": _ids(*IMAGE_GRID)}
    if references:
        shared["image_cond_hidden_states"] = torch.randn(1, image_len, 128, generator=generator).cuda().bfloat16()
        shared["image_cond_ids"] = _ids(*IMAGE_GRID, layer=-1)
    forwards = []
    for step in range(STEPS):
        latents = torch.randn(1, image_len, 128, generator=generator).cuda().bfloat16()
        timestep = torch.tensor([1.0 - step / STEPS]).cuda()
        for prompt_embeds, ids in branches:
            forwards.append(
                {
                    "hidden_states": latents,
                    "encoder_hidden_states": prompt_embeds,
                    "timestep": timestep,
                    "txt_ids": ids,
                    **shared,
                }
            )
    return forwards


def _run(wrapper, forwards, release_every_step):
    runs = dict.fromkeys(MODES, 0)
    first_blocks = (wrapper.txt_mode_blocks[0], wrapper.mode_blocks["image"][0], wrapper.mode_blocks["image_cond"][0])
    handles = [
        block.register_forward_pre_hook(lambda *_, mode=mode: runs.__setitem__(mode, runs[mode] + 1))
        for mode, block in zip(MODES, first_blocks)
    ]
    outputs = []
    with torch.inference_mode():
        for forward in forwards:
            if release_every_step:
                wrapper.release_step_constants()
            # A copy: the next replay of the last graph overwrites its output.
            outputs.append(wrapper(**forward).sample.clone())
        wrapper.release_step_constants()
    for handle in handles:
        handle.remove()
    return outputs, runs


@pytest.mark.parametrize("references", [False, True], ids=["no references", "references"])
@pytest.mark.parametrize("prompts", [1, 2], ids=["one prompt", "sequential CFG"])
def test_compiled_steps_reuse_the_calls_constants_bit_for_bit(compiled, exchanges, prompts, references):
    # Warm-up: the first calls record the graphs of every sequence of blocks, reused and recomputed.
    _run(compiled, _call(0, prompts, references), release_every_step=False)
    _run(compiled, _call(0, prompts, references), release_every_step=True)

    for seed in (1, 2):
        forwards = _call(seed, prompts, references)
        expected, every_step = _run(compiled, forwards, release_every_step=True)
        actual, once = _run(compiled, forwards, release_every_step=False)

        n = len(forwards)
        assert every_step == {"txt": n, "image": n, "image_cond": n * references}
        assert once == {"txt": prompts, "image": STEPS, "image_cond": int(references)}
        # 80 text and 1,024 image tokens over 4 ranks: rank 1 takes rank 0's last 60 image rows.
        assert exchanges[-2 * n :] == ([] if references else [60] * (2 * n))
        for index, (a, e) in enumerate(zip(actual, expected)):
            assert torch.equal(a, e), f"call {seed}, forward {index}"
