"""XFUSER_TEXT_ENCODER_REPLAY on one GPU: the replayed decoder layers give the stock layers' hidden states bit for bit.

A Qwen3-VL text model at the width of FLUX.3's text encoder (hidden 2560, intermediate 9728, 32 query and 8 KV
heads of 128) with 6 layers and random weights, compiled layer by layer in reduce-overhead mode as the FLUX.3
runner compiles its text encoder. Dynamo's recompile limit is 2 here, so layers 0-1 compile and 2-5 run eager, as
layers 0-7 compile and 8-31 run eager at the default limit of 8 with FLUX.3's 32 layers. The warmed windows are 80
tokens, the text-encoder step's pad multiple, so the GEMMs have the rows of a short FLUX.3 prompt.
"""

import logging

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3VLForConditionalGeneration"):
    pytest.skip("installed transformers has no Qwen3-VL", allow_module_level=True)

from xfuser.model_executor.models.runner_models import text_encoder_replay  # noqa: E402

LAYERS = 6
COMPILED = 2
VOCAB = 1024
SENTINEL = 0xA5


@pytest.fixture
def text_encoder(monkeypatch):
    """The text encoder compiled as the runner compiles it, and an encode() as the text-encoder step's."""
    if not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    unsupported = text_encoder_replay.unsupported()
    if unsupported is not None:
        pytest.skip(unsupported)
    torch._dynamo.reset()
    monkeypatch.setattr(torch._dynamo.config, "recompile_limit", COMPILED)
    config = transformers.Qwen3VLConfig(
        text_config={
            "vocab_size": VOCAB,
            "hidden_size": 2560,
            "intermediate_size": 9728,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rope_scaling": {"rope_type": "default", "mrope_section": [24, 20, 20], "mrope_interleaved": True},
        },
        vision_config={"depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2, "out_hidden_size": 2560},
    )
    torch.manual_seed(0)
    with torch.device("cuda"):
        model = transformers.Qwen3VLForConditionalGeneration._from_config(config, dtype=torch.bfloat16).eval()
    layers = model.model.language_model.layers
    for index in range(len(layers)):
        layers[index] = torch.compile(layers[index], mode="reduce-overhead")
    # One CUDA-graph step per call, as the runner's _mark_cudagraph_steps marks a component it compiles with graphs.
    model.register_forward_pre_hook(
        lambda module, args, kwargs: torch.compiler.cudagraph_mark_step_begin(), with_kwargs=True, prepend=True
    )

    generator = torch.Generator().manual_seed(1)
    windows = {}
    # name: (window, real tokens). "short" and "other" share a key; "full" has no padding, so no attention mask
    # tensor reaches the layers; "long" is a window the warm-up does not see.
    for name, (window, real) in {"short": (80, 30), "other": (80, 50), "full": (80, 80), "long": (160, 100)}.items():
        input_ids = torch.randint(0, VOCAB, (1, window), generator=generator)
        attention_mask = torch.zeros(1, window, dtype=torch.long)
        attention_mask[:, :real] = 1
        windows[name] = (input_ids.cuda(), attention_mask.cuda())

    def encode(name):
        input_ids, attention_mask = windows[name]
        position_ids = torch.arange(input_ids.shape[1], device=input_ids.device)[None].masked_fill(
            attention_mask == 0, 1
        )
        with torch.no_grad():
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                output_hidden_states=True,
                use_cache=False,
            )
        # The step stacks the hidden states at once; the compiled layers' outputs live in their graphs' pools.
        return torch.stack(output.hidden_states)

    with torch.inference_mode():
        # The compile warm-up: the first call compiles and warms, the second records.
        stock = {}
        for name in windows:
            encode(name)
            stock[name] = encode(name)
        assert torch.equal(encode("short"), stock["short"])
        yield model.model.language_model, encode, stock
    torch._dynamo.reset()


def _same_bits(a, b):
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_replayed_layers_give_the_stock_hidden_states_bit_for_bit(text_encoder):
    language_model, encode, stock = text_encoder
    with torch.inference_mode():
        replay = text_encoder_replay.install(language_model, encode, ["short", "full"], torch.device("cuda"))

        assert replay is not None
        keys = {entry.describe(): entry for entry in replay.keys.values() if entry.graph is not None}
        short, full = (
            keys["hidden_states [1, 80, 2560], attention_mask tensor"],
            keys["hidden_states [1, 80, 2560], attention_mask None"],
        )
        # The warmed window keeps its compiled layers; the unpadded one compiled none (the limit was spent).
        assert (short.compiled, short.start) == (tuple(range(COMPILED)), COMPILED)
        assert (full.compiled, full.start) == ((), 0)
        for round_ in range(2):
            for name, replayed in (("short", True), ("other", True), ("full", True), ("long", False)):
                before = replay.replays
                hidden_states = encode(name)
                assert _same_bits(hidden_states, stock[name]), (round_, name)
                assert replay.replays - before == replayed, (round_, name)


def test_a_replay_writes_no_memory_that_a_later_recording_frees(text_encoder, monkeypatch):
    """The runner's calls after the warm-up record CUDA graphs, and Inductor's trees then drop every BLAS
    workspace (cudagraph_trees.clear_cublas_manager). A graph that kept a workspace outside its pool would write
    into whatever the allocator hands out there next."""
    language_model, encode, stock = text_encoder
    streams = []
    graph = torch.cuda.graph

    class RecordedGraph(graph):
        def __init__(self, cuda_graph, *args, **kwargs):
            super().__init__(cuda_graph, *args, **kwargs)
            streams.append(self.capture_stream)

    with torch.inference_mode():
        monkeypatch.setattr(torch.cuda, "graph", RecordedGraph)
        replay = text_encoder_replay.install(language_model, encode, ["short"], torch.device("cuda"))
        monkeypatch.setattr(torch.cuda, "graph", graph)
        assert replay is not None and streams

        torch.cuda.synchronize()
        torch._C._cuda_clearCublasWorkspaces()  # what the trees run around each warm-up and recording
        # A sentinel in every free block of the default pool on the capture streams and the current stream: each
        # stream's next allocations take these blocks.
        by_handle = {stream.cuda_stream: stream for stream in (*streams, torch.cuda.current_stream())}
        free = [
            (by_handle[segment["stream"]], block["size"])
            for segment in torch.cuda.memory_snapshot()
            if segment["stream"] in by_handle and tuple(segment.get("segment_pool_id", (0, 0))) == (0, 0)
            for block in segment["blocks"]
            if block["state"] == "inactive"
        ]
        sentinels = []
        for stream, size in free:
            with torch.cuda.stream(stream):
                sentinels.append(torch.full((size,), SENTINEL, dtype=torch.uint8, device="cuda"))
        torch.cuda.synchronize()
        assert sentinels

        for _ in range(2):
            before = replay.replays
            assert _same_bits(encode("short"), stock["short"])
            assert replay.replays == before + 1
        torch.cuda.synchronize()
        changed = sum(int((sentinel != SENTINEL).sum()) for sentinel in sentinels)
        assert changed == 0, f"replays changed {changed} bytes of memory the graph does not own"


class _Noisy(torch.nn.Module):
    """An activation that adds fresh noise on every call."""

    def __init__(self, act):
        super().__init__()
        self.act = act

    def forward(self, x):
        return self.act(x) + 1e-2 * torch.randn_like(x)


def test_a_replay_that_differs_from_the_stock_layers_is_not_used(text_encoder):
    """A layer whose eager call is not reproducible stands in for any difference the verification must catch: a
    replay draws other noise than the stock call it is compared with."""
    language_model, encode, _ = text_encoder
    original = language_model.layers
    mlp = original[COMPILED + 1]._orig_mod.mlp
    mlp.act_fn = _Noisy(mlp.act_fn)
    records = []
    handler = logging.Handler(level=logging.WARNING)
    handler.emit = records.append
    text_encoder_replay.logger.addHandler(handler)
    try:
        with torch.inference_mode():
            replay = text_encoder_replay.install(language_model, encode, ["short"], torch.device("cuda"))
    finally:
        text_encoder_replay.logger.removeHandler(handler)

    assert replay is None
    assert language_model.layers is original
    messages = [record.getMessage() for record in records]
    assert any("the replay differs from the stock call" in message for message in messages), messages
