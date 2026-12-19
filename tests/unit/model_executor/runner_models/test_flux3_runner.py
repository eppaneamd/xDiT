import inspect
from types import SimpleNamespace

import pytest
import torch
from PIL import Image


@pytest.fixture
def build_flux3(monkeypatch):
    from xfuser import xFuserArgs
    from xfuser.runner import xFuserModelRunner

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    runner = object.__new__(xFuserModelRunner)

    def _build(name="FLUX.3-image-klein", **config):
        return runner._select_model(name, xFuserArgs(model=name, **config))

    return _build


def _args(**overrides):
    args = {
        "prompt": ["a bison"],
        "dataset_path": None,
        "height": None,
        "width": None,
        "num_inference_steps": 16,
        "seed": 0,
        "input_images": [],
    }
    return {**args, **overrides}


@pytest.mark.parametrize(
    ("name", "checkpoint"),
    [
        ("FLUX.3-image-klein", "black-forest-labs/flux-3-image-klein"),
        ("flux-3-image-klein", "black-forest-labs/flux-3-image-klein"),
        ("black-forest-labs/flux-3-image-klein", "black-forest-labs/flux-3-image-klein"),
        ("FLUX.3-image-klein-base", "black-forest-labs/flux-3-image-klein-base"),
        ("flux-3-image-klein-base", "black-forest-labs/flux-3-image-klein-base"),
        ("black-forest-labs/flux-3-image-klein-base", "black-forest-labs/flux-3-image-klein-base"),
    ],
)
def test_name_selects_its_checkpoint(build_flux3, name, checkpoint):
    model = build_flux3(name)

    assert model.loader.checkpoint_request().model_name_or_path == checkpoint


def test_batching_more_than_one_prompt_per_call_is_refused(build_flux3):
    with pytest.raises(ValueError, match="--batch_size must be 1"):
        build_flux3(batch_size=2)


def test_the_distilled_model_refuses_cfg_parallel(build_flux3):
    with pytest.raises(ValueError, match="does not support use_cfg_parallel"):
        build_flux3(use_cfg_parallel=True)


def test_the_base_model_validates_with_cfg_parallel(build_flux3):
    # Construction validates the config and raises for a flag the model does not support.
    build_flux3("FLUX.3-image-klein-base", use_cfg_parallel=True)


@pytest.mark.parametrize("name", ["FLUX.3-image-klein", "FLUX.3-image-klein-base"])
def test_both_checkpoints_accept_capture_phase_profiling(build_flux3, name):
    # Construction validates the config and raises for a flag the model does not support.
    build_flux3(name, profile_capture_phase=True)


@pytest.mark.parametrize(("cfg_parallel", "ulysses_degree"), [(False, 4), (True, 2)])
def test_base_dbcache_requires_the_supported_cfg_layout(build_flux3, cfg_parallel, ulysses_degree):
    with pytest.raises(ValueError, match="DBCache requires CFG parallel with Ulysses degree 4"):
        build_flux3(
            "FLUX.3-image-klein-base",
            cache_method="dbcache",
            use_cfg_parallel=cfg_parallel,
            ulysses_degree=ulysses_degree,
        )


def test_distilled_flux3_refuses_dbcache(build_flux3):
    with pytest.raises(ValueError, match="does not support step caching"):
        build_flux3(cache_method="dbcache")


def test_distilled_flux3_refuses_spd(build_flux3):
    with pytest.raises(ValueError, match="does not support --use_spd"):
        build_flux3(use_spd=True)


def test_base_flux3_spd_requires_a_calibrated_scale_and_grid(build_flux3):
    name = "FLUX.3-image-klein-base"
    with pytest.raises(ValueError, match="requires --spd_scales"):
        build_flux3(name, use_spd=True, spd_scales=(0.5, 0.75, 1.0))

    model = build_flux3(name, use_spd=True, spd_scales=(0.75, 1.0))
    with pytest.raises(ValueError, match="requires an effective output"):
        model.spd_power(0.375, (128, 512))


def test_cfg_parallel_without_guidance_is_refused(build_flux3):
    model = build_flux3("FLUX.3-image-klein-base", use_cfg_parallel=True)

    with pytest.raises(ValueError, match="--guidance_scale 1 disables it"):
        model._validate_args(_args(guidance_scale=1.0))


@pytest.mark.parametrize(
    ("name", "config", "guidance_scale", "calls_per_step"),
    [
        ("FLUX.3-image-klein", {}, None, 1),
        ("FLUX.3-image-klein-base", {}, 3.5, 2),
        ("FLUX.3-image-klein-base", {"use_cfg_parallel": True}, 3.5, 1),
        ("FLUX.3-image-klein-base", {}, 1.0, 1),
        # The guider keeps both branches at any scale other than 1.
        ("FLUX.3-image-klein-base", {}, 0.5, 2),
    ],
)
def test_hybrid_schedules_count_every_transformer_call(build_flux3, name, config, guidance_scale, calls_per_step):
    model = build_flux3(name, **config)

    assert model._calculate_hybrid_attention_step_multiplier(_args(guidance_scale=guidance_scale)) == calls_per_step


@pytest.mark.parametrize(
    ("attention_schedule", "gemm_schedule", "warmup_steps"),
    [(False, False, 2), (False, True, None), (True, False, None)],
)
def test_compile_warmup_runs_a_whole_schedule(
    build_flux3, monkeypatch, attention_schedule, gemm_schedule, warmup_steps
):
    model = build_flux3()
    state = SimpleNamespace(
        has_attention_schedule=lambda: attention_schedule,
        has_gemm_schedule=lambda: gemm_schedule,
    )
    base_model = "xfuser.model_executor.models.runner_models.base_model"
    monkeypatch.setattr(f"{base_model}.runtime_state_is_initialized", lambda: True)
    monkeypatch.setattr(f"{base_model}.get_runtime_state", lambda: state)

    assert model._compile_warmup_steps(_args()) == warmup_steps


def test_the_compiled_text_encoder_keeps_leaf_level_offload(build_flux3):
    model = build_flux3()

    assert "text_encoder" in model._get_compiled_pipe_components()
    assert model._block_level_offload_components() == ["transformer"]


def test_negative_prompt_is_refused(build_flux3):
    model = build_flux3()

    with pytest.raises(ValueError, match="does not accept a negative prompt"):
        model._validate_args(_args(negative_prompt="blurry"))


def test_size_off_the_token_grid_is_refused(build_flux3):
    model = build_flux3()

    with pytest.raises(ValueError, match="--width divisible by 16, got 1000"):
        model._validate_args(_args(height=1024, width=1000))


def test_text_to_image_defaults_to_1024_square(build_flux3):
    model = build_flux3()

    args = model._preprocess_args_images(_args())

    assert (args["height"], args["width"]) == (1024, 1024)


def test_edit_leaves_the_size_to_the_reference(build_flux3, monkeypatch):
    model = build_flux3()
    monkeypatch.setattr(
        "xfuser.model_executor.models.runner_models.base_model.load_image",
        lambda path: Image.new("RGB", (1600, 900)),
    )

    args = model._preprocess_args_images(_args(input_images=["ref.png"]))

    assert (args["height"], args["width"]) == (None, None)


def test_resizing_references_needs_a_target_size(build_flux3, monkeypatch):
    model = build_flux3()
    monkeypatch.setattr(
        "xfuser.model_executor.models.runner_models.base_model.load_image",
        lambda path: Image.new("RGB", (1600, 900)),
    )

    with pytest.raises(ValueError, match="--resize_input_images needs --height and --width"):
        model._preprocess_args_images(_args(input_images=["ref.png"], resize_input_images=True))


class _RecordingTransformer:
    def __init__(self):
        self.releases = 0

    def release_step_constants(self):
        self.releases += 1


class _RecordingPipe:
    def __init__(self, size):
        self.size = size
        self.calls = []
        self.transformer = _RecordingTransformer()

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return [Image.new("RGB", self.size)]


def test_each_prompt_is_its_own_pipeline_call(build_flux3):
    model = build_flux3()
    model.pipe = _RecordingPipe((1360, 768))
    reference = Image.new("RGB", (1600, 900))

    output = model._run_pipe(_args(prompt=["a bison", "a heron"], input_images=[reference], max_sequence_length=512))

    assert [call["prompt"] for call in model.pipe.calls] == ["a bison", "a heron"]
    assert all(call["image"] == [reference] for call in model.pipe.calls)
    assert all(call["max_sequence_length"] == 512 for call in model.pipe.calls)
    # Edits are sized by the pipeline; the saved name follows the image it produced.
    assert [(a["prompt"], a["height"], a["width"]) for a in output.pipe_args] == [
        ("a bison", 768, 1360),
        ("a heron", 768, 1360),
    ]


def test_a_seed_draws_the_same_noise_as_a_cpu_generator(build_flux3):
    # The model card seeds a CPU generator; the runner has to match it to reproduce its images.
    model = build_flux3()
    model.pipe = _RecordingPipe((1024, 1024))

    model._run_pipe(_args(seed=7))

    generator = model.pipe.calls[0]["generator"]
    assert generator.device.type == "cpu"
    assert torch.equal(torch.randn(4, generator=generator), torch.randn(4, generator=torch.Generator().manual_seed(7)))


def test_a_call_releases_the_transformers_step_constants(build_flux3):
    model = build_flux3()
    model.pipe = _RecordingPipe((1024, 1024))

    model._run_pipe(_args(prompt=["a bison", "a heron"]))

    assert model.pipe.transformer.releases == 1


def test_the_base_model_runs_the_requested_guidance_and_negative_prompt(build_flux3):
    model = build_flux3("FLUX.3-image-klein-base")
    pipe = _RecordingPipe((1024, 1024))
    pipe.guider = SimpleNamespace(guidance_scale=3.5)
    model.pipe = pipe

    model._run_pipe(_args(guidance_scale=5.0, negative_prompt="blurry", num_inference_steps=50))

    assert pipe.guider.guidance_scale == 5.0
    assert pipe.calls[0]["negative_prompt"] == "blurry"
    assert pipe.calls[0]["num_inference_steps"] == 50


class _Transformer(torch.nn.Module):
    def forward(self, hidden_states, encoder_hidden_states, timestep, img_ids, txt_ids):
        return hidden_states + 1


class _OpaqueWrapper(torch.nn.Module):
    """Stands in for FSDP1: the inner module behind a forward(*args, **kwargs)."""

    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


def test_a_wrapped_transformer_still_shows_its_forward_parameters(build_flux3):
    model = build_flux3()
    model.pipe = SimpleNamespace(transformer=_OpaqueWrapper(_Transformer()))

    model._expose_transformer_signature()

    transformer = model.pipe.transformer
    assert {"img_ids", "txt_ids"} <= set(inspect.signature(transformer.forward).parameters)
    out = transformer(torch.zeros(1), encoder_hidden_states=None, timestep=None, img_ids=None, txt_ids=None)
    assert torch.equal(out, torch.ones(1))


def test_an_unwrapped_transformer_is_left_alone(build_flux3):
    model = build_flux3()
    transformer = _Transformer()
    model.pipe = SimpleNamespace(transformer=transformer)

    model._expose_transformer_signature()

    assert "forward" not in vars(transformer)


@pytest.mark.parametrize(
    ("guidance_scale", "cfg_parallel", "forwards"),
    [(3.5, False, 2), (3.5, True, 1), (1.0, False, 1)],
)
def test_a_guided_base_step_counts_both_branches(build_flux3, guidance_scale, cfg_parallel, forwards):
    """Per-step schedules count forwards; a guided step on one rank group runs two."""
    model = build_flux3("FLUX.3-image-klein-base", use_cfg_parallel=cfg_parallel)

    assert model._calculate_hybrid_attention_step_multiplier({"guidance_scale": guidance_scale}) == forwards


def test_the_distilled_model_runs_one_forward_per_step(build_flux3):
    assert build_flux3()._calculate_hybrid_attention_step_multiplier({"guidance_scale": None}) == 1


def _per_token_feedforward():
    """A small Flux3FeedForward on per-token FP8 linears holding host tensors."""
    from diffusers.models.transformers.transformer_flux3 import Flux3FeedForward

    from xfuser.model_executor.layers.fp8_per_token_linear import xFuserFP8PerTokenLinear

    ff = Flux3FeedForward(dim=32, dim_out=32, inner_dim=16)
    for name, (k, n) in (("linear_in", (32, 32)), ("linear_out", (16, 32))):
        layer = xFuserFP8PerTokenLinear(k, n, bias=False, device="meta", dtype=torch.bfloat16)
        layer.weight_fp8 = torch.nn.Parameter(torch.zeros(n, k).to(torch.float8_e4m3fn), requires_grad=False)
        layer.register_buffer("weight_scale", torch.ones(1, n))
        setattr(ff, name, layer)
    return ff


@pytest.mark.parametrize(
    ("offload", "reason"),
    [
        (None, "aiter.ops.flydsl.gemm_a8w8_8wave_swiglu is not installed; ROCm/aiter#9967 adds"),
        ("enable_group_cpu_offload", "CPU offload is on"),
        ("enable_model_cpu_offload", "CPU offload is on"),
        ("enable_sequential_cpu_offload", "CPU offload is on"),
    ],
)
def test_the_fused_gateup_swiglu_warns_and_keeps_every_feedforward_where_it_cannot_run(
    build_flux3, monkeypatch, offload, reason
):
    """XFUSER_FP8_GATEUP_SWIGLU=1 without the kernel (no ROCm/aiter#9967), or under CPU offload."""
    import logging
    import sys

    from xfuser.core.utils import aiter_imports, runner_utils
    from xfuser.model_executor.layers import fp8_per_token_swiglu as swiglu

    model = build_flux3("FLUX.3-image-klein-base")
    if offload is not None:
        monkeypatch.setattr(model.config, offload, True)
    monkeypatch.setattr(aiter_imports, "_import_errors", {})
    monkeypatch.setitem(sys.modules, swiglu._KERNEL_MODULE, None)
    blocks = [SimpleNamespace(ff=_per_token_feedforward()) for _ in range(4)]
    model.pipe = SimpleNamespace(
        transformer=SimpleNamespace(
            txt_mode_blocks=blocks[:1],
            mode_blocks={"image": blocks[1:2], "image_cond": blocks[2:3]},
            single_transformer_blocks=blocks[3:],
        )
    )
    records = []
    handler = logging.Handler(level=logging.WARNING)
    handler.emit = records.append
    runner_utils.logger.addHandler(handler)
    try:
        model._fuse_fp8_gateup_swiglu()
    finally:
        runner_utils.logger.removeHandler(handler)

    (warning,) = [record.getMessage() for record in records]
    assert "0 of 4 feed-forwards" in warning and reason in warning
    assert all(type(block.ff).__name__ == "Flux3FeedForward" for block in blocks)
