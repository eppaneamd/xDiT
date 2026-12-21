"""XFUSER_TEXT_ENCODER_REPLAY: the FLUX.3 runner's gate, and the stock path the replay falls back to.

The replay's graphs and their numerics need a GPU (tests/integration/accelerator/model_executor/models/
test_flux3_text_encoder_replay_graph.py). These tests run transformers' real Qwen3-VL text model on the CPU.
"""

import logging
from types import SimpleNamespace

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3VLForConditionalGeneration"):
    pytest.skip("installed transformers has no Qwen3-VL", allow_module_level=True)

from xfuser import logger as xfuser_logger  # noqa: E402
from xfuser.model_executor.models.runner_models import base_model, flux3  # noqa: E402
from xfuser.model_executor.models.runner_models import text_encoder_replay as replay_module  # noqa: E402

LAYERS = 4
WINDOW = 9


def _tiny_qwen3_vl():
    config = transformers.Qwen3VLConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rope_scaling": {"rope_type": "default", "mrope_section": [1, 1, 2]},
        },
        vision_config={"depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2, "out_hidden_size": 32},
    )
    torch.manual_seed(0)
    return transformers.Qwen3VLForConditionalGeneration(config).eval()


def _hidden_states(model, **kwargs):
    """All hidden states of one call as the FLUX.3 text-encoder step makes it: a right-padded window."""
    input_ids = torch.randint(0, 64, (1, WINDOW), generator=torch.Generator().manual_seed(1))
    attention_mask = torch.ones(1, WINDOW, dtype=torch.long)
    attention_mask[:, 6:] = 0
    position_ids = torch.arange(WINDOW)[None].masked_fill(attention_mask == 0, 1)
    with torch.no_grad():
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_hidden_states=True,
            **{"use_cache": False, **kwargs},
        )
    return output.hidden_states


def _assert_bitwise(actual, expected):
    assert len(actual) == len(expected)
    for index, (a, b) in enumerate(zip(actual, expected)):
        assert torch.equal(a, b), index


def _logged(monkeypatch, level):
    records = []
    handler = logging.Handler(level=level)
    handler.emit = records.append
    # warn_once drops repeats across the whole session.
    monkeypatch.setattr(xfuser_logger, "_logged_once", set())
    for logger in (flux3.logger, replay_module.logger):
        logger.addHandler(handler)
    yield lambda: [record.getMessage() for record in records]
    for logger in (flux3.logger, replay_module.logger):
        logger.removeHandler(handler)


@pytest.fixture
def replay_warnings(monkeypatch):
    """Warnings the runner and the replay logged during this test."""
    yield from _logged(monkeypatch, logging.WARNING)


@pytest.fixture
def replay_logs(monkeypatch):
    """Messages the runner and the replay logged during this test, INFO and above."""
    yield from _logged(monkeypatch, logging.INFO)


# -- the runner's gate -------------------------------------------------------------------------------------------


@pytest.fixture
def flux3_runner(monkeypatch):
    """A FLUX.3 klein base runner whose compile, pipeline and replay install are stand-ins; `installs` records
    the calls of text_encoder_replay.install."""
    from xfuser import xFuserArgs
    from xfuser.runner import xFuserModelRunner

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    compiled = []
    monkeypatch.setattr(base_model.xFuserModel, "_compile_model", lambda self, input_args: compiled.append(input_args))
    installs = []
    monkeypatch.setattr(replay_module, "install", lambda *args: installs.append(args))
    monkeypatch.setattr(replay_module, "unsupported", lambda: None)
    encoded = []

    def build(requires_unconditional_embeds=True, **config):
        name = "FLUX.3-image-klein-base"
        runner = object.__new__(xFuserModelRunner)._select_model(name, xFuserArgs(model=name, **config))
        step = SimpleNamespace(
            inputs=[
                SimpleNamespace(name="max_sequence_length", default=8192),
                SimpleNamespace(name="text_encoder_out_layers", default=(4, 8)),
            ],
            pad_multiple=80,
            _get_qwen3_vl_prompt_embeds=lambda **kwargs: encoded.append(kwargs),
        )
        runner.pipe = SimpleNamespace(
            blocks=SimpleNamespace(sub_blocks={"text_encoder": step}),
            requires_unconditional_embeds=requires_unconditional_embeds,
            text_encoder=SimpleNamespace(model=SimpleNamespace(language_model="language model")),
            tokenizer="tokenizer",
            _execution_device="device",
        )
        # The compile mode reads the device's arch.
        runner._get_compile_mode = lambda: "reduce-overhead"
        return runner

    return SimpleNamespace(build=build, compiled=compiled, installs=installs, encoded=encoded)


@pytest.mark.parametrize(("value", "installed"), [(None, False), ("0", False), ("1", True)])
def test_the_runner_replays_the_text_encoder_only_when_asked(monkeypatch, flux3_runner, value, installed):
    if value is None:
        monkeypatch.delenv(replay_module.ENV, raising=False)
    else:
        monkeypatch.setenv(replay_module.ENV, value)
    runner = flux3_runner.build()

    runner._compile_model({"prompt": "a bison"})

    assert flux3_runner.compiled == [{"prompt": "a bison"}]
    assert len(flux3_runner.installs) == installed


@pytest.mark.parametrize(
    ("config", "compile_mode", "unsupported", "reason"),
    [
        ({"fully_shard_degree": 2}, "reduce-overhead", None, "the weights are sharded or offloaded"),
        ({"enable_group_cpu_offload": True}, "reduce-overhead", None, "the weights are sharded or offloaded"),
        ({"enable_model_cpu_offload": True}, "reduce-overhead", None, "the weights are sharded or offloaded"),
        ({}, "default", None, "compiles in mode 'default', without CUDA graphs"),
        ({}, "reduce-overhead", "no CUDA or ROCm device", "no CUDA or ROCm device"),
    ],
)
def test_the_runner_keeps_the_compiled_text_encoder_where_the_replay_cannot_run(
    monkeypatch, flux3_runner, replay_warnings, config, compile_mode, unsupported, reason
):
    monkeypatch.setenv(replay_module.ENV, "1")
    monkeypatch.setattr(replay_module, "unsupported", lambda: unsupported)
    runner = flux3_runner.build(**config)
    runner._get_compile_mode = lambda: compile_mode

    runner._compile_model({"prompt": "a bison"})

    assert flux3_runner.installs == []
    (warning,) = replay_warnings()
    assert warning.startswith(f"{replay_module.ENV} has no effect: ")
    assert reason in warning


@pytest.mark.parametrize(
    ("input_args", "requires_unconditional_embeds", "warmed"),
    [
        ({"prompt": "a bison"}, True, ["a bison", ""]),
        ({"prompt": ["a bison", "an owl"], "negative_prompt": "blur"}, True, ["a bison", "blur"]),
        ({"prompt": ["a bison", "an owl"], "negative_prompt": "blur"}, False, ["a bison"]),
    ],
)
def test_the_runner_warms_the_first_prompt_and_the_negative_prompt_the_guider_encodes(
    monkeypatch, flux3_runner, input_args, requires_unconditional_embeds, warmed
):
    monkeypatch.setenv(replay_module.ENV, "1")
    runner = flux3_runner.build(requires_unconditional_embeds=requires_unconditional_embeds)

    runner._compile_model(input_args)

    ((language_model, encode, prompts, device),) = flux3_runner.installs
    assert (language_model, prompts, device) == ("language model", warmed, "device")
    encode("a bison")
    (call,) = flux3_runner.encoded
    assert call["prompt"] == "a bison"
    assert (call["max_sequence_length"], call["pad_multiple"], call["hidden_states_layers"]) == (8192, 80, (4, 8))


# -- the replay's stock path -------------------------------------------------------------------------------------


def test_a_failed_capture_leaves_the_stock_text_encoder(monkeypatch, replay_warnings):
    model = _tiny_qwen3_vl()
    language_model = model.model.language_model
    layers = language_model.layers
    stock = _hidden_states(model)
    warm = []
    # The key holds each input's alignment, which the CPU allocator does not keep from call to call as the GPU's
    # caching allocator does; at 1 every call of the warm-up has one key.
    monkeypatch.setattr(replay_module, "_ALIGN", 1)

    # A probe call of the stock path, then a capture that fails at its first CUDA call.
    replay = replay_module.install(
        language_model, lambda prompt: warm.append(_hidden_states(model)), ["a bison"], torch.device("cuda", 0)
    )

    assert replay is None
    assert language_model.layers is layers
    assert len(warm) == 3
    for hidden_states in warm:
        _assert_bitwise(hidden_states, stock)
    _assert_bitwise(_hidden_states(model), stock)
    assert any("capture failed" in message for message in replay_warnings())


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({}, None),
        ({"use_cache": True}, "a KV cache"),
        ({"output_attentions": True}, "collected outputs"),
        ({"global_hook": True}, "global module hooks"),
    ],
)
def test_calls_the_replay_cannot_serve_run_the_stock_layers(replay_logs, kwargs, reason):
    model = _tiny_qwen3_vl()
    stock = _hidden_states(model)
    replay = replay_module.TextEncoderReplay(model.model.language_model, device_index=0)
    replay.attach()
    replay.warming = True
    handle = None
    if kwargs.pop("global_hook", False):
        handle = torch.nn.modules.module.register_module_forward_hook(lambda module, args, output: None)
    try:
        hidden_states = _hidden_states(model, **kwargs)
    finally:
        if handle is not None:
            handle.remove()

    _assert_bitwise(hidden_states, stock)
    if reason is None:
        # An eligible call keys the warm-up: its probe ran the stock layers and saw no CUDA-graph tree.
        (entry,) = replay.keys.values()
        assert (entry.start, entry.error) == (0, None)
    else:
        assert replay.keys == {}
        (message,) = replay_logs()
        assert message.startswith("text encoder replay: a call runs the stock path (")
        assert reason in message


@pytest.mark.parametrize(
    ("hook", "reason"),
    [
        (None, None),
        ("layer forward hook", "a hook other than the hidden-state collector's"),
        ("mlp pre-hook", "Qwen3VLTextMLP has a hook a replay would skip"),
    ],
)
def test_only_transformers_collector_hooks_may_run_beside_a_replayed_layer(hook, reason):
    model = _tiny_qwen3_vl()
    _hidden_states(model)  # transformers installs its collector hooks at the first call that collects
    layer = model.model.language_model.layers[0]
    if hook == "layer forward hook":
        layer.register_forward_hook(lambda module, args, output: None)
    elif hook == "mlp pre-hook":
        layer.mlp.register_forward_pre_hook(lambda module, args: None)

    if reason is None:
        inner, hooks = replay_module._layer_hooks(layer)
        assert inner is layer
        assert [replay_module._hook_key(h) for h in hooks] == ["hidden_states"]
    else:
        with pytest.raises(replay_module._Ineligible, match=reason):
            replay_module._layer_hooks(layer)


def test_the_replayed_layer_list_holds_the_same_modules_under_the_same_names():
    model = _tiny_qwen3_vl()
    language_model = model.model.language_model
    original = language_model.layers
    keys = list(model.state_dict())
    replay = replay_module.TextEncoderReplay(language_model, device_index=0)

    replay.attach()

    assert isinstance(language_model.layers, torch.nn.ModuleList)
    assert len(language_model.layers) == LAYERS
    assert all(language_model.layers[i] is original[i] for i in range(LAYERS))
    assert list(model.state_dict()) == keys
    replay.detach()
    assert language_model.layers is original
