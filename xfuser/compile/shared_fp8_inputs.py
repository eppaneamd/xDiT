"""A post-grad pass over the FP8 conversions of the per-token FP8 GEMMs' inputs.

``xfuser::fp8_per_token_gemm`` converts its bf16 input to FP8 codes and row scales itself. In a compiled model that
leaves two things to save, which Inductor cannot see, since it does not look into the op:

- An attention converts the same rows once each for Q, K and V. Such GEMMs get one ``xfuser::fp8_per_token_quantize``
  of their input. The codes and scales are the ones each GEMM computes, so every output stays bit for bit the same.
- One kernel writes a feed-forward's activation in bf16 and the next converts it. Where a GEMM alone reads a GELU or a
  SwiGLU, one ``xfuser::fp8_per_token_activation`` computes both.
"""

from operator import getitem

import torch
import torch.nn.functional as F
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files
from torch._inductor.pattern_matcher import fwd_only
from torch._subclasses import FakeTensorMode

from xfuser.logger import init_logger
from xfuser.model_executor.layers import fp8_per_token_activation, fp8_per_token_linear  # registers the ops

logger = init_logger(__name__)

# These keep a tensor's elements in order, so inputs of one width that differ only by them have equal rows.
_VIEWS = (torch.ops.aten.view.default, torch.ops.aten.reshape.default, torch.ops.aten._unsafe_view.default)


def _rows_of(x: torch.fx.Node) -> tuple:
    """Equal for two inputs that hold the same rows."""
    width = x.meta["val"].shape[-1]
    while x.op == "call_function" and x.target in _VIEWS:
        x = x.args[0]
    return x, width


def _take_codes(graph: torch.fx.Graph, gemm: torch.fx.Node, codes: torch.fx.Node, scale: torch.fx.Node) -> None:
    """Replace ``gemm`` by the call that takes its input converted. A new node: the old one's metadata records the
    inputs it was traced with, and Inductor refuses a call whose inputs have another number."""
    with graph.inserting_before(gemm):
        call = graph.call_function(gemm.target, (codes, *gemm.args[1:3], scale))
    call.meta["val"] = gemm.meta["val"]
    gemm.replace_all_uses_with(call)
    graph.erase_node(gemm)


def _convert(graph: torch.fx.Graph, op, args: tuple) -> tuple[torch.fx.Node, ...]:
    """The codes and row scales that a new call of ``op`` returns, with the values the passes after this one read."""
    values = [a.meta["val"] if isinstance(a, torch.fx.Node) else a for a in args]
    converted = graph.call_function(op, args)
    with values[0].fake_mode:
        converted.meta["val"] = op(*values)
    parts = tuple(graph.call_function(getitem, (converted, i)) for i in range(2))
    for part, value in zip(parts, converted.meta["val"]):
        part.meta["val"] = value
    return parts


def _activations() -> dict:
    """Each activation the kernel computes, in the graph Inductor makes of it: {swiglu: (output node, input nodes)}."""
    calls = {False: (lambda x: F.gelu(x, approximate="tanh"), 1), True: (lambda x, other: F.silu(x) * other, 2)}
    with FakeTensorMode(), torch.no_grad():
        graphs = {
            swiglu: fwd_only(call, [torch.empty(1, 2, 16, dtype=torch.bfloat16) for _ in range(n)]).graph
            for swiglu, (call, n) in calls.items()
        }
    return {k: (g.output_node().args[0], g.find_nodes(op="placeholder")) for k, g in graphs.items()}


def _computes(node, pattern, inputs: dict) -> bool:
    """Whether ``node`` computes what ``pattern`` does; ``inputs`` then maps the pattern's placeholders to nodes."""
    if not isinstance(node, torch.fx.Node) or not isinstance(pattern, torch.fx.Node):
        return type(node) is type(pattern) and node == pattern
    if pattern.op == "placeholder":
        return inputs.setdefault(pattern, node) is node
    return (
        (node.op, node.target, node.kwargs) == (pattern.op, pattern.target, pattern.kwargs)
        and len(node.args) == len(pattern.args)
        and all(_computes(n, p, inputs) for n, p in zip(node.args, pattern.args))
    )


def _source(x: torch.fx.Node) -> torch.fx.Node:
    """What ``x`` views with its rows as they are, if nothing else reads it; else the last such view."""
    width = x.meta["val"].shape[-1]
    while len(x.users) == 1 and x.op == "call_function" and x.target in _VIEWS:
        if x.args[0].meta["val"].shape[-1] != width:
            break
        x = x.args[0]
    return x


def _without_bias(x: torch.fx.Node) -> tuple[torch.fx.Node, torch.fx.Node | None]:
    """(y, bias) where ``x`` holds the rows of ``y + bias``; else (x, None)."""
    total = _source(x)
    if total.target is torch.ops.aten.add.Tensor and not total.kwargs:
        y, bias = total.args
        if isinstance(bias, torch.fx.Node) and bias.meta["val"].shape == y.meta["val"].shape[-1:]:
            return y, bias
    return x, None


class SharedFP8Inputs(CustomGraphPass):
    def __init__(self):
        self.activations = _activations() if fp8_per_token_activation.available() else {}

    def __call__(self, graph: torch.fx.Graph) -> None:
        readers = {}
        for node in graph.find_nodes(op="call_function", target=torch.ops.xfuser.fp8_per_token_gemm.default):
            if len(node.args) > 3 and node.args[3] is not None or node.kwargs:
                continue  # its input is converted already
            dtype = node.args[1].meta["val"].dtype
            readers.setdefault((*_rows_of(node.args[0]), dtype), []).append(node)
        for (_, _, dtype), gemms in readers.items():
            x = gemms[0].args[0]
            if len(gemms) > 1:
                op, args = torch.ops.xfuser.fp8_per_token_quantize.default, (x, dtype)
            else:
                op, args = torch.ops.xfuser.fp8_per_token_activation.default, self._activation(x, dtype)
            if args is None:
                continue
            with graph.inserting_before(gemms[0]):
                parts = _convert(graph, op, args)
            for node in gemms:
                _take_codes(graph, node, *parts)
        graph.eliminate_dead_code()

    def _activation(self, x: torch.fx.Node, dtype: torch.dtype) -> tuple | None:
        """`fp8_per_token_activation`'s arguments for the rows ``x`` holds, or None where they are no activation, alone
        or after other columns (a single-stream block's attention output)."""
        if dtype != fp8_per_token_activation.FP8_DTYPE:
            return None
        y, prefix = _source(x), None
        if y.target is torch.ops.aten.cat.default and len(y.users) == 1 and len(y.args[0]) == 2:
            if y.args[1:] in ((-1,), (y.meta["val"].dim() - 1,)):
                prefix, y = y.args[0]
                y = _source(y)
        for swiglu, (pattern, placeholders) in self.activations.items():
            inputs = {}
            if len(y.users) != 1 or not _computes(y, pattern, inputs):
                continue
            tensors = [inputs[p] for p in placeholders]
            if not swiglu:
                tensors = _without_bias(tensors[0])
            elif tensors[0].meta["val"].shape != tensors[1].meta["val"].shape:
                return None
            return tensors[0], swiglu, tensors[1], prefix
        return None

    def uuid(self) -> bytes:
        # Inductor's cache of compiled graphs stays usable under the pass, and drops them when it changes.
        return get_hash_for_files((__file__, fp8_per_token_activation.__file__, fp8_per_token_linear.__file__))


def install() -> None:
    """Register the pass with Inductor, before the first compiled call. A pass someone else registered stays, alone."""
    config = torch._inductor.config
    if config.post_grad_custom_pre_pass is None:
        config.post_grad_custom_pre_pass = SharedFP8Inputs()
    elif not isinstance(config.post_grad_custom_pre_pass, SharedFP8Inputs):
        logger.warning(
            "Inductor has another post_grad_custom_pre_pass: each per-token FP8 GEMM converts its input itself."
        )
