"""Replay a compiled text encoder's eager decoder layers from one CUDA graph (``XFUSER_TEXT_ENCODER_REPLAY=1``).

The FLUX.3 runner compiles its Qwen3-VL text encoder layer by layer in ``reduce-overhead`` mode
(``flux3.py`` ``_get_compiled_pipe_components``, ``base_model.py`` ``_compile_model``). The layers share one code
object, transformers' ``GradientCheckpointingLayer.__call__``, and the guards of its Dynamo entries include the
length of transformers' hidden-state collector, which grows by one per layer. Each layer index therefore needs an
entry of its own: Dynamo's recompile limit (8) is spent on the first eight layers, and every later layer runs
eager, launching its kernels from Python one at a time.

``install`` runs after the compile warm-up. It encodes each warm-up prompt three times. Per input key (the shapes,
strides, dtypes, devices and alignment of a layer call's tensors, its other arguments, the collector's keys and
lengths, the grad, inference and backend switches, and the training mode) the calls are:

1. probe: the stock call, noting which layer calls ran through Inductor's CUDA-graph trees (the compiled layers);
2. capture: the layers after the last such layer, called as in the stock call inside one ``torch.cuda.graph``;
3. verify: the replay and the stock call on the same input, each hidden state compared bit for bit.

A key whose verifications all matched replays from then on: its compiled layers run as before, and the rest are
one graph launch. Every other input, a key that failed, and a call whose layer input differs from the capture's
run the stock path: the same layer modules, called with the same arguments. Nothing is captured after the
warm-up, and a change of Dynamo's cache entries for these layers after it turns the replay off for the process.

The graph's GEMMs keep the address of the BLAS workspace they were captured with, and write into it. PyTorch keeps
that workspace outside any graph's pool, and Inductor's CUDA-graph trees drop it before and after each warm-up and
recording (``torch/_inductor/cudagraph_trees.py`` ``clear_cublas_manager``), which the runner's later calls do. A
graph captured with it would then write into memory the allocator has freed and may hand to another tensor. So
the capture runs inside ``clear_cublas_manager`` too, as the trees' recordings do: its GEMMs take a new workspace
from the graph's private pool, which the graph holds for its life, and no eager GEMM on the capture stream takes
that workspace after it.
"""

import inspect
import os
import time
from types import SimpleNamespace
from typing import Callable, Iterable, Optional

import torch

from xfuser.core.utils.runner_utils import log
from xfuser.logger import init_logger

logger = init_logger(__name__)

ENV = "XFUSER_TEXT_ENCODER_REPLAY"
# transformers' forward hook that appends a layer's output to the active collector (the name is transformers').
_COLLECTOR_HOOK = (
    "transformers.utils.output_capturing",
    "install_output_capuring_hook.<locals>.output_capturing_hook",
)
# Static inputs are allocated at this alignment; a live input at another could take other kernels (vector width).
_ALIGN = 256
# Encodes per warm-up prompt: probe, capture, verify.
_WARM_CALLS = 3
_PROBE, _CAPTURE, _VERIFY, _REPLAY, _STOCK = "probe", "capture", "verify", "replay", "stock"


def requested() -> bool:
    """Whether ``XFUSER_TEXT_ENCODER_REPLAY`` asks for the replay (any value but 0; unset is 0)."""
    return os.environ.get(ENV, "0") != "0"


def _internals() -> SimpleNamespace:
    """The torch and transformers internals the replay reads; ImportError where this install lacks one."""
    from torch._dynamo.eval_frame import _debug_get_cache_entry_list
    from torch._inductor.cudagraph_trees import clear_cublas_manager, get_manager
    from transformers.utils.output_capturing import _active_collector

    return SimpleNamespace(
        cache_entries=_debug_get_cache_entry_list,
        clear_cublas_manager=clear_cublas_manager,
        tree_manager=get_manager,
        collector=_active_collector,
    )


def unsupported() -> Optional[str]:
    """Why this process cannot replay text-encoder layers, or None."""
    if not torch.cuda.is_available():
        return "no CUDA or ROCm device"
    try:
        _internals()
    except ImportError as e:
        return f"this torch or transformers lacks an internal the replay reads ({e})"
    return None


class _Ineligible(Exception):
    """The call runs the stock path; the message says why."""


def _signature(value):
    """What decides the host-side path of a layer call, for one argument."""
    if isinstance(value, torch.Tensor):
        if value.layout is not torch.strided:
            raise _Ineligible(f"a {value.layout} tensor argument")
        return (
            "T",
            tuple(value.shape),
            value.stride(),
            value.dtype,
            value.device,
            value.requires_grad,
            value.is_inference(),
            value.data_ptr() % _ALIGN,
        )
    if value is None or isinstance(value, (bool, int, float, str)):
        return (type(value).__name__, value)
    if isinstance(value, (tuple, list)):
        return (type(value).__name__, tuple(_signature(v) for v in value))
    raise _Ineligible(f"an argument of type {type(value).__name__}")


def _tensors(value, out):
    if isinstance(value, torch.Tensor):
        out.append(value)
    elif isinstance(value, (tuple, list)):
        for v in value:
            _tensors(v, out)
    return out


def _with_tensors(value, it):
    """`value` with its tensors replaced, in _tensors order, by the next ones of `it`."""
    if isinstance(value, torch.Tensor):
        return next(it)
    if isinstance(value, tuple):
        return tuple(_with_tensors(v, it) for v in value)
    if isinstance(value, list):
        return [_with_tensors(v, it) for v in value]
    return value


def _static(t):
    """A buffer of `t`'s size, strides and dtype holding a copy of it."""
    s = torch.empty_strided(t.size(), t.stride(), dtype=t.dtype, device=t.device)
    s.copy_(t)
    if s.data_ptr() % _ALIGN:
        raise _Ineligible("a static buffer is not aligned")
    return s


def _same_bits(a, b) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _touched(before, after) -> bool:
    return before[0] is not after[0] or before[1] is not after[1]


def _frame_codes(modules):
    """The code objects whose Dynamo entries decide whether a layer call runs compiled: OptimizedModule compiles
    its module's ``__call__`` (``torch/_dynamo/eval_frame.py``, ``OptimizedModule._initialize``)."""
    codes = []
    for module in modules:
        inner = getattr(module, "_orig_mod", None)
        code = getattr(type(inner).__call__, "__code__", None) if inner is not None else None
        if code is not None and code not in codes:
            codes.append(code)
    return codes


def _hook_key(hook):
    if (getattr(hook, "__module__", None), getattr(hook, "__qualname__", None)) != _COLLECTOR_HOOK:
        return None
    return inspect.getclosurevars(hook).nonlocals.get("key")


def _layer_hooks(module):
    """The inner layer and the forward hooks its stock call runs, where calling them with the replayed output is the
    same: transformers' hidden-state collector hook on the layer, and on its submodules only collector hooks for keys
    a replayed call does not collect."""
    inner = getattr(module, "_orig_mod", module)
    if module is not inner and (module._forward_hooks or module._forward_pre_hooks):
        raise _Ineligible("the compiled wrapper has hooks")
    if inner._forward_pre_hooks or inner._forward_hooks_with_kwargs:
        raise _Ineligible("a layer has pre-hooks or hooks with kwargs")
    hooks = []
    for hook in inner._forward_hooks.values():
        if _hook_key(hook) != "hidden_states":
            raise _Ineligible("a layer has a hook other than the hidden-state collector's")
        hooks.append(hook)
    for sub in inner.modules():
        if sub is inner:
            continue
        for hook in (*sub._forward_pre_hooks.values(), *sub._forward_hooks.values()):
            key = _hook_key(hook)
            if key is None or key == "hidden_states":
                raise _Ineligible(f"{type(sub).__name__} has a hook a replay would skip")
    return inner, tuple(hooks)


def _switches():
    """Global switches that choose kernels or the path of a layer call."""
    m = torch.backends.cuda.matmul
    precision = m.fp32_precision if hasattr(m, "fp32_precision") else m.allow_tf32
    return (
        torch.is_grad_enabled(),
        torch.is_inference_mode_enabled(),
        torch.is_autocast_enabled("cuda"),
        torch.are_deterministic_algorithms_enabled(),
        torch.get_default_dtype(),
        precision,
        m.allow_bf16_reduced_precision_reduction,
        m.allow_fp16_reduced_precision_reduction,
        torch.backends.cuda.flash_sdp_enabled(),
        torch.backends.cuda.mem_efficient_sdp_enabled(),
        torch.backends.cuda.math_sdp_enabled(),
    )


class _Key:
    """One input key: where its replay starts, its graph, its static buffers and its verification."""

    def __init__(self, key):
        self.key = key
        self.start = None  # the first replayed layer; the layers before it ran through CUDA-graph trees in the probe
        self.compiled = ()
        self.graph = None
        self.stack = None  # the replayed layers' outputs, stacked by the graph
        self.h = None  # static input of the first replayed layer
        self.h_signature = None
        self.names = ()
        self.statics = ()  # static copies of the tensors of the layer call's keyword arguments
        self.inners = ()
        self.hooks = ()
        self.params = ()
        self.verified = 0
        self.error = None
        self.pool_mib = None
        self.capture_ms = None

    def describe(self):
        shape = self.key[0][1]
        names = dict(self.key[1])
        mask = names.get("attention_mask", ("NoneType", None))[0]
        return f"hidden_states {list(shape)}, attention_mask {'tensor' if mask == 'T' else 'None'}"


class _Call:
    __slots__ = ("mode", "entry", "kw", "counts", "touched", "outs", "mismatch")

    def __init__(self, mode, entry=None, kw=None, counts=None):
        self.mode, self.entry, self.kw, self.counts = mode, entry, kw, counts
        self.touched, self.outs, self.mismatch = [], None, []


class _LayerCall:
    """One element of the iteration the language model's forward makes over its layers."""

    __slots__ = ("replay", "index", "module")

    def __init__(self, replay, index, module):
        self.replay, self.index, self.module = replay, index, module

    def __call__(self, *args, **kwargs):
        return self.replay._call(self.index, self.module, args, kwargs)


class _ReplayLayers(torch.nn.ModuleList):
    """The language model's layer list holding the same modules under the same names; iterating it yields the
    replay's per-layer calls. Indexing, len(), the module tree and the state dict are the ModuleList's; a slice is
    not supported, as ModuleList builds it through this class without the replay's calls."""

    def __init__(self, modules, calls):
        super().__init__(modules)
        self._replay_calls = calls

    def __iter__(self):
        return iter(self._replay_calls)


class TextEncoderReplay:
    """The replay of one language model's eager decoder layers; ``install`` builds and warms it."""

    def __init__(self, language_model, device_index: int):
        self.internals = _internals()
        self.lm = language_model
        self.original = language_model.layers
        self.blocks = list(self.original)
        self.n = len(self.blocks)
        self.device_index = device_index
        self.calls = [_LayerCall(self, j, m) for j, m in enumerate(self.blocks)]
        self.layers = _ReplayLayers(self.blocks, self.calls)
        self.codes = _frame_codes(self.blocks)
        self.keys = {}
        self.warming = False
        self.sealed = None  # (recompile_limit, entry counts) at the end of the warm-up
        self.off = None  # why the replay stopped for the process
        self.cur = None
        self.replays = 0  # calls served by a graph since the warm-up
        self._logged = set()

    # -- the layer list -------------------------------------------------------------------------------------------
    def attach(self):
        self.lm.layers = self.layers

    def detach(self):
        self.lm.layers = self.original

    # -- what the replay reads ------------------------------------------------------------------------------------
    def _entry_counts(self):
        return tuple(len(self.internals.cache_entries(code)) for code in self.codes)

    def _tree_mark(self):
        """What a call of a function compiled with CUDA graphs changes: recording, replaying or warming a node of
        Inductor's CUDA-graph trees makes it the manager's current node (``torch/_inductor/cudagraph_trees.py``
        ``record_function``, ``execute_node``, ``run_eager``). An eager call leaves both."""
        manager = self.internals.tree_manager(self.device_index, create_if_none_exists=False)
        return (manager, None if manager is None else manager.current_node)

    # -- one forward ----------------------------------------------------------------------------------------------
    def _note(self, reason):
        if reason not in self._logged:
            self._logged.add(reason)
            logger.info(f"text encoder replay: a call runs the stock path ({reason}).")

    def _stock(self, reason):
        self.cur = _Call(_STOCK)
        self._note(reason)

    def _key(self, args, kwargs):
        from torch.nn.modules import module as nn_module

        if nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks:
            raise _Ineligible("global module hooks")
        if len(args) != 1:
            raise _Ineligible("positional arguments besides hidden_states")
        if kwargs.get("past_key_values") is not None:
            raise _Ineligible("a KV cache")
        collected = self.internals.collector.get()
        if collected is not None and not set(collected) <= {"hidden_states"}:
            raise _Ineligible(f"collected outputs {sorted(collected)}")
        return (
            _signature(args[0]),
            tuple(sorted((name, _signature(value)) for name, value in kwargs.items())),
            None if collected is None else tuple(sorted((k, len(v)) for k, v in collected.items())),
            _switches(),
            self.blocks[0].training,
        )

    def _begin(self, args, kwargs):
        self.cur = None
        try:
            key = self._key(args, kwargs)
        except _Ineligible as e:
            return self._stock(str(e))
        entry = self.keys.get(key)
        if not self.warming:
            if self.off is not None:
                return self._stock("the replay is off: " + self.off)
            if entry is None or entry.graph is None:
                return self._stock("an input the warm-up did not capture")
            limit, counts = self.sealed
            if torch._dynamo.config.recompile_limit != limit or self._entry_counts() != counts:
                self.off = "Dynamo's cache entries for the layers changed after the warm-up"
                logger.warning(f"text encoder replay off: {self.off}; the text encoder runs the stock path.")
                return self._stock("the replay is off: " + self.off)
            if any(p.data_ptr() != ptr for p, ptr in entry.params):
                return self._stock("a replayed layer's weights moved")
            self.cur = _Call(_REPLAY, entry, kwargs)
            return
        if entry is None:
            entry = self.keys[key] = _Key(key)
        if entry.error is not None:
            return self._stock(entry.error)
        mode = _PROBE if entry.start is None else _CAPTURE if entry.graph is None else _VERIFY
        self.cur = _Call(mode, entry, kwargs, self._entry_counts())

    def _call(self, j, module, args, kwargs):
        if j == 0:
            self._begin(args, kwargs)
        c = self.cur
        if c is None or c.mode == _STOCK:
            out = module(*args, **kwargs)
        elif c.mode == _PROBE:
            before = self._tree_mark()
            out = module(*args, **kwargs)
            c.touched.append(_touched(before, self._tree_mark()))
        elif j < c.entry.start:
            out = module(*args, **kwargs)
        elif c.mode == _VERIFY:
            out = self._verify(c, j, module, args, kwargs)
        else:
            out = self._replayed(c, j, module, args, kwargs)
        if j == self.n - 1 and c is not None:
            self._end(c)
        return out

    def _same_kwargs(self, c, kwargs):
        return kwargs.keys() == c.kw.keys() and all(kwargs[n] is c.kw[n] for n in kwargs)

    def _load(self, e, h, kwargs):
        e.h.copy_(h)
        for static, live in zip(e.statics, _tensors([kwargs[n] for n in e.names], [])):
            static.copy_(live)

    def _replayed(self, c, j, module, args, kwargs):
        e, k = c.entry, c.entry.start
        if j == k:
            h = args[0]
            if (
                len(args) != 1
                or not self._same_kwargs(c, kwargs)
                or (e.graph is not None and _signature(h) != e.h_signature)
            ):
                c.mode = _STOCK
                self._note("the first replayed layer's input differs from the capture's")
                return module(*args, **kwargs)
            if c.mode == _CAPTURE:
                try:
                    self._capture(e, h, kwargs)
                except Exception as err:  # the capture failed: this call and the key run the stock path
                    e.error = f"capture failed: {type(err).__name__}: {str(err)[:200]}"
                    logger.warning(f"text encoder replay: {e.describe()}: {e.error}")
                    c.mode = _STOCK
                    return module(*args, **kwargs)
            else:
                self._load(e, h, kwargs)
                e.graph.replay()
            c.outs = e.stack.clone().unbind(0)
        elif len(args) != 1 or args[0] is not c.outs[j - k - 1] or not self._same_kwargs(c, kwargs):
            # The loop changed the hidden state between layers: the stock path from here, on its input.
            c.mode = _STOCK
            self._note("the hidden state changed between replayed layers")
            return module(*args, **kwargs)
        out = c.outs[j - k]
        for hook in e.hooks[j - k]:
            hook(e.inners[j - k], args, out)
        return out

    def _verify(self, c, j, module, args, kwargs):
        e, k = c.entry, c.entry.start
        if j == k:
            h = args[0]
            if len(args) != 1 or not self._same_kwargs(c, kwargs) or _signature(h) != e.h_signature:
                c.mismatch.append("input")
                c.outs = None
            else:
                self._load(e, h, kwargs)
                e.graph.replay()
                c.outs = e.stack.clone().unbind(0)
        before = self._tree_mark()
        out = module(*args, **kwargs)  # the stock call: the output of this call
        if _touched(before, self._tree_mark()):
            c.mismatch.append(f"layer {j} ran through a CUDA-graph tree")
        elif c.outs is not None and not _same_bits(out, c.outs[j - k]):
            c.mismatch.append(f"layer {j}")
        return out

    def _capture(self, e, h, kwargs):
        k = e.start
        hooks = [_layer_hooks(m) for m in self.blocks[k:]]
        names = tuple(kwargs)
        live = _tensors([kwargs[n] for n in names], [])
        if h.data_ptr() % _ALIGN or any(t.data_ptr() % _ALIGN for t in live):
            raise _Ineligible("an input is not aligned as a static buffer")
        t0 = time.perf_counter()
        torch.cuda.synchronize()
        static_h = _static(h)
        statics = tuple(_static(t) for t in live)
        it = iter(statics)
        static_kw = {n: _with_tensors(kwargs[n], it) for n in names}
        collector = self.internals.collector
        collected = collector.get()
        stream = torch.cuda.Stream()  # a fresh one per capture: a failed capture leaves nothing for the next
        prev_stream = torch.cuda.current_stream()
        counts = self._entry_counts()
        before = self._tree_mark()
        graph = torch.cuda.CUDAGraph()

        def run_layers():
            # The hooks append to a copy of the collector at the same lengths, so Dynamo's guards see what the
            # stock call sees, and the call's own collector is left to _replayed.
            token = collector.set(None if collected is None else {n: list(v) for n, v in collected.items()})
            try:
                x, outs = static_h, []
                for m in self.blocks[k:]:
                    x = m(x, **static_kw)
                    outs.append(x)
                return outs
            finally:
                collector.reset(token)

        try:
            # Warm the side stream first, as torch.cuda.graph's documentation asks for whole-network capture.
            stream.wait_stream(prev_stream)
            with torch.cuda.stream(stream):
                run_layers()
            prev_stream.wait_stream(stream)
            # The captured GEMMs keep the workspace they run with: none held outside the graph's pool (module doc).
            with self.internals.clear_cublas_manager(), torch.cuda.graph(graph, stream=stream):
                stack = torch.stack(run_layers())
        finally:
            if torch.cuda.current_stream() != prev_stream:
                torch.cuda.set_stream(prev_stream)
        with torch.cuda.stream(stream):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("the capture stream is still capturing")
        if _touched(before, self._tree_mark()) or self._entry_counts() != counts:
            raise _Ineligible("a CUDA-graph tree ran or Dynamo compiled during the capture")
        e.graph, e.stack, e.h, e.statics, e.names = graph, stack, static_h, statics, names
        e.h_signature = _signature(h)
        e.inners = tuple(inner for inner, _ in hooks)
        e.hooks = tuple(hk for _, hk in hooks)
        e.params = tuple((p, p.data_ptr()) for p in (next(m.parameters()) for m in e.inners))
        graph.replay()
        torch.cuda.synchronize()
        e.pool_mib = _pool_mib(graph)
        e.capture_ms = (time.perf_counter() - t0) * 1e3

    def _end(self, c):
        e = c.entry
        if c.mode in (_STOCK, _REPLAY, _CAPTURE) or e is None:
            if c.mode == _REPLAY:
                self.replays += 1
            return
        changed = self._entry_counts() != c.counts
        if c.mode == _PROBE:
            touched = [j for j, t in enumerate(c.touched) if t]
            if changed:
                e.error = "Dynamo compiled during the probe"
            elif len(c.touched) != self.n:
                e.error = "the probe did not see every layer"
            else:
                e.start = touched[-1] + 1 if touched else 0
                e.compiled = tuple(touched)
                if e.start >= self.n:
                    e.error = "every layer ran through a CUDA-graph tree"
        elif c.mode == _VERIFY:
            if changed:
                e.error = "Dynamo compiled during a verification"
            elif c.mismatch:
                e.error = "the replay differs from the stock call: " + ", ".join(c.mismatch[:4])
            else:
                e.verified += 1
            if e.error is not None:
                logger.warning(f"text encoder replay: {e.describe()}: {e.error}; the stock path for it.")

    # -- warm-up --------------------------------------------------------------------------------------------------
    def seal(self):
        """End the warm-up: keep the verified keys and drop the rest. Returns the kept keys."""
        self.warming = False
        self.cur = None
        self.sealed = (torch._dynamo.config.recompile_limit, self._entry_counts())
        ready = []
        for e in self.keys.values():
            if e.graph is not None and e.error is None and e.verified > 0:
                ready.append(e)
                continue
            e.graph = e.stack = e.h = None
            e.statics = ()
            if e.error is None:
                e.error = "not verified in the warm-up"
        for e in ready:
            compiled = f"layers {e.compiled[0]}-{e.compiled[-1]} compiled as before, " if e.compiled else ""
            pool = "pool size unknown" if e.pool_mib is None else f"{e.pool_mib:.1f} MiB in its pool"
            log(
                f"text_encoder: {e.describe()}: {compiled}layers {e.start}-{self.n - 1} replay from one CUDA graph; "
                f"bitwise equal to the stock path in {e.verified} verification call(s); {pool}; "
                f"captured in {e.capture_ms:.0f} ms.",
                log_from_all_processes=True,
            )
        if not ready:
            self.detach()
            reasons = sorted({e.error for e in self.keys.values()}) or ["no warm-up call reached the layers"]
            logger.warning(f"{ENV} captured nothing ({'; '.join(reasons)}); the text encoder runs the stock path.")
        return ready


def _pool_mib(graph):
    """The memory the allocator holds for `graph`'s private pool, in MiB; None where the snapshot does not say."""
    try:
        pool = tuple(graph.pool())
        segments = torch.cuda.memory_snapshot()
        return sum(s["total_size"] for s in segments if tuple(s.get("segment_pool_id", ())) == pool) / 2**20
    except Exception:
        return None


def install(
    language_model, encode: Callable[[str], object], prompts: Iterable[str], device: torch.device
) -> Optional[TextEncoderReplay]:
    """Attach the replay to ``language_model`` and warm it on ``prompts``; ``encode(prompt)`` runs the pipeline's
    text-encoder call. Returns the replay, or None where no input was captured and verified."""
    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    replay = TextEncoderReplay(language_model, index)
    replay.attach()
    replay.warming = True
    try:
        for prompt in dict.fromkeys(prompts):
            for _ in range(_WARM_CALLS):
                encode(prompt)
    except BaseException:
        replay.detach()
        raise
    finally:
        replay.warming = False
    if not replay.seal():
        return None
    return replay
