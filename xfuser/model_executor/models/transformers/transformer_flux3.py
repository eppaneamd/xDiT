import functools
import types
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch._dynamo import mark_static_address
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_flux3 import (
    Flux3Attention,
    Flux3FeedForward,
    Flux3ModeTransformerBlock,
    Flux3SingleTransformerBlock,
    Flux3Transformer2DModel,
    _get_qkv_projections,
)

from xfuser.core.attention.spec import EXACT_KV_TOKENS_KEY, EXACT_Q_TOKENS_KEY
from xfuser.core.distributed import (
    get_runtime_state,
    get_sequence_parallel_rank,
    get_sequence_parallel_world_size,
    get_ulysses_parallel_group,
)
from xfuser.core.distributed.fp8_comms import register_fp8_comms_eligible_modules
from xfuser.logger import init_logger
from xfuser.model_executor.layers import fp8_per_token_ln_modulate, usp_sdma
from xfuser.model_executor.layers.fp8_per_token_linear import xFuserFP8PerTokenLinear
from xfuser.model_executor.layers.fused_qkv_norm_rope_flux3_flydsl import qkv_norm_rope_pack, serves_fp8
from xfuser.model_executor.layers.usp import USP, attention
from xfuser.model_executor.models.transformers.transformers_utils import (
    PerCallCache,
    StaticBlockInputs,
    chunk_and_pad_sequence,
    gather_and_unpad,
)

logger = init_logger(__name__)


class xFuserFlux3AttnProcessor:
    """Flux3AttnProcessor with the attention call routed through USP.

    Each sequence stage (text, image and reference-image modes, then the joint
    blocks) shares one instance. Before a stage runs, the transformer sets
    ``valid_kv_len`` to the stage's real length when the SP pad made the sequence
    longer, so the pad keys are dropped after the all-to-all, and ``local`` when
    every rank holds the whole stream, so attention runs without collectives.

    ``text_only`` marks the text stage's instance, which attends the prompt alone
    and runs on the cross-attention backend: the main backend unless
    ``--cross_attention_backend`` names another. ``exact_tokens`` marks the joint
    stage's prompt tokens, over the padded sequence, for backends that select KV
    blocks: their keys and their own query rows are computed exactly. Every other
    backend ignores it.
    """

    def __init__(self, text_only: bool = False):
        self.valid_kv_len: Optional[int] = None
        self.local = False
        self.text_only = text_only
        self.exact_tokens: Optional[torch.Tensor] = None

    def _backend(self):
        # The prompt is 80-512 tokens: too few KV blocks for a backend that selects blocks, so a
        # Sol or Sparge run names a dense one for it with --cross_attention_backend.
        return get_runtime_state().get_cross_attention_backend() if self.text_only else None

    def _attention_kwargs(self) -> Optional[Dict[str, Any]]:
        if self.valid_kv_len is None and self.exact_tokens is None:
            return None
        return {
            "valid_kv_len": self.valid_kv_len,
            EXACT_KV_TOKENS_KEY: self.exact_tokens,
            EXACT_Q_TOKENS_KEY: self.exact_tokens,
        }

    def __call__(
        self,
        attn: Flux3Attention,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if attention_mask is not None:
            raise NotImplementedError("FLUX.3 attention takes no mask.")

        query, key, value = _get_qkv_projections(attn, hidden_states)
        return self.attend(attn, query, key, value, image_rotary_emb)

    def attend(
        self,
        attn: Flux3Attention,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """The attention's output from its [b, s, heads * d] Q/K/V projections."""
        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))
        query, key, value = self._norm_rope(attn, query, key, value, image_rotary_emb)

        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        if self.local:
            hidden_states = attention(query, key, value, backend=self._backend())
        else:
            hidden_states = USP(
                query,
                key,
                value,
                attn_layer=attn,
                backend=self._backend(),
                attention_kwargs=self._attention_kwargs(),
                combine_qkv_a2a=True,
            )

        hidden_states = hidden_states.transpose(1, 2).flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states

    @staticmethod
    def _norm_rope(attn, query, key, value, image_rotary_emb):
        """QK norm and RoPE of [b, s, heads, d] projections, for any subset of heads."""
        # QK norm and RoPE in fp32 with one cast back, as upstream.
        query = attn.norm_q(query.float())
        key = attn.norm_k(key.float())

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        return query.to(value.dtype), key.to(value.dtype), value


@usp_sdma.sdma_processor(xFuserFlux3AttnProcessor)
class xFuserFlux3SdmaAttnProcessor(xFuserFlux3AttnProcessor):
    """xFuserFlux3AttnProcessor under --ulysses_a2a sdma --ulysses_sdma_overlap_qkv.

    The QK norm and RoPE act per head, so Q/K/V are projected one head group at a time and
    each group's exchange overlaps the next group's projection
    (usp_sdma.grouped_qkv_attention). With FlyDSL, one kernel per group norms and rotates Q/K
    and writes them, with V, straight into the group's send buffer. Calls that path does not
    cover take the base path.
    """

    sdma_grouped_qkv = True

    def __call__(
        self,
        attn: Flux3Attention,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if not self.local and attention_mask is None:
            grouped = usp_sdma.grouped_qkv_attention(
                attn,
                hidden_states,
                lambda q, k, v: self._norm_rope(attn, q, k, v, image_rotary_emb),
                backend=self._backend(),
                attention_kwargs=self._attention_kwargs(),
                group=get_ulysses_parallel_group(),
                pack=lambda qkv, world, head_dim: qkv_norm_rope_pack(
                    qkv, attn.norm_q, attn.norm_k, image_rotary_emb, world=world, head_dim=head_dim
                ),
                quant_pack=(
                    lambda qkv, world, head_dim, scales, dtype: qkv_norm_rope_pack(
                        qkv,
                        attn.norm_q,
                        attn.norm_k,
                        image_rotary_emb,
                        world=world,
                        head_dim=head_dim,
                        scales=scales,
                        fp8_dtype=dtype,
                    )
                )
                if serves_fp8(hidden_states)
                else None,
            )
            if grouped is not None:
                hidden_states = grouped.transpose(1, 2).flatten(2, 3).to(hidden_states.dtype)
                hidden_states = attn.to_out[0](hidden_states)
                return attn.to_out[1](hidden_states)
        return super().__call__(attn, hidden_states, attention_mask, image_rotary_emb)


def flux3_block_lists(transformer) -> tuple:
    """The FLUX.3 block lists in execution order: the text, image and reference-image modes', then the joint one."""
    return (
        transformer.txt_mode_blocks,
        transformer.mode_blocks["image"],
        transformer.mode_blocks["image_cond"],
        transformer.single_transformer_blocks,
    )


def flux3_attn_modules(transformer) -> list[torch.nn.Module]:
    """Return every FLUX.3 attention module that executes USP, in execution order."""
    return [block.attn for blocks in flux3_block_lists(transformer) for block in blocks]


# --- The block's FP8 input from one kernel (XFUSER_FLUX3_LN_MOD_FP8) ---------------------------
#
# On per-token FP8 linears, the Q, K, V and gate-up projections of a block each quantize the block's
# LayerNorm-modulate output themselves. A block that `use_fp8_input_kernel` set up computes that output's
# FP8 codes and row scales once (fp8_per_token_ln_modulate) and hands them to the four GEMMs.
#
# With XFUSER_FLUX3_RESIDUAL_LN_MOD_FP8, a block that `defer_residuals` set up also returns its input, outputs
# and modulation in place of its gated residual sum, and the next block's kernel forms the sum. The stages'
# loops hand that tuple on as they hand on the hidden states.

_fp8_input_warned = set()


def _warn_fp8_input_stock(reason: str) -> None:
    if reason not in _fp8_input_warned:
        _fp8_input_warned.add(reason)
        logger.warning(f"A FLUX.3 block call keeps its own LayerNorm-modulate and FP8 quantizations ({reason}).")


# Dynamo drops a logging call traced inside a compiled region; registered here, the call runs after the
# graph instead, without a graph break (as usp_sdma.warn_fallback).
_reorderable = getattr(torch._dynamo.config, "reorderable_logging_functions", None)
if _reorderable is not None:
    _reorderable.add(_warn_fp8_input_stock)


def _one_row_for_every_token(mod: torch.Tensor, width: int) -> bool:
    """Whether a [1, tokens, width] bf16 modulation is one row for every token, as the transformer expands it."""
    return (
        mod.dtype == torch.bfloat16
        and mod.dim() == 3
        and mod.shape[0] == 1
        and mod.shape[2] == width
        and mod.stride(2) == 1
        and (mod.shape[1] == 1 or mod.stride(1) == 0)
    )


def _fp8_input_call_reason(block, segments) -> Optional[str]:
    """Why this call of a set-up block keeps the block's own forward, or None. ``segments``: (rows, modulation) of
    each segment the kernel would read."""
    if not torch.compiler.is_compiling():
        return "the call is eager: the kernel reproduces the compiled path"
    k = block.norm.normalized_shape[0]
    for rows, mod in segments:
        if not (
            rows.dtype == torch.bfloat16
            and rows.dim() == 3
            and rows.shape[0] == 1
            and rows.shape[1] > 0
            and rows.shape[2] == k
            and rows.stride(2) == 1
        ):
            return "its rows are not bf16 [1, rows, K] with a contiguous last dimension"
        if not _one_row_for_every_token(mod, 3 * k):
            return "its modulation is not one row for every token"
    return None


def _ln_modulate_fp8(block, content, text=None):
    """The kernel's FP8 codes [rows, K] and scales [rows, 1] of the (rows, shift, scale) segments, text rows first.
    The kernel takes each modulation's [K] row, the one every token shares.

    The graph allocates the codes and scales. Inductor takes an op's outputs as possibly unaligned when one of its
    inputs may be, as a sequence-parallel shard of the rows is: an offset it cannot prove 16-byte aligned. The
    projections computed from those outputs inherit that. Inductor then compiles the Q/K norm that reads them without
    alignment hints, which sums in another order than in the stock block, whose LayerNorm output Inductor allocates."""
    x, shift, scale = content
    rows = x.shape[1] + (0 if text is None else text[0].shape[1])
    codes, scales = fp8_per_token_ln_modulate.empty_codes(rows, x.shape[-1], x.device)
    if text is None:
        text_args = (None, None, None)
    else:
        x_text, shift_text, scale_text = text
        text_args = (x_text, shift_text[0, 0], scale_text[0, 0])
    torch.ops.xfuser.fp8_per_token_ln_modulate(codes, scales, x, shift[0, 0], scale[0, 0], *text_args, block.norm.eps)
    return codes, scales


def _attention_and_feed_forward_fp8(block, codes, scales, leading_shape, image_rotary_emb):
    """The block's attention and feed-forward outputs on its input's FP8 codes and row scales: its processor's
    attention after Q/K/V from those codes, and `Flux3FeedForward.forward` with its gate-up GEMM on them."""
    attn, ff = block.attn, block.ff
    query, key, value = (
        m.forward_prequantized(codes, scales, leading_shape) for m in (attn.to_q, attn.to_k, attn.to_v)
    )
    attn_output = attn.processor.attend(attn, query, key, value, image_rotary_emb)
    ff_output = ff.linear_out(ff.act_fn(ff.linear_in.forward_prequantized(codes, scales, leading_shape)))
    return attn_output, ff_output


def _residual_ln_modulate_fp8(block, h, attn, ff, mod, shift, scale, text=None):
    """The kernel's residual form: the previous block's gated residual sum of ``h``, its attention and feed-forward
    outputs and its modulation ``mod``, then that sum's FP8 codes and scales under this block's ``shift`` and
    ``scale``. ``text``: (rows, modulation, shift, scale) of the text segment. Returns (codes, scales, the sum, the
    text rows' sum or None). The graph allocates them, as `_ln_modulate_fp8` does its outputs."""
    gate = torch.chunk(mod, 3, dim=-1)[2]
    if text is None:
        h_text, text_args = None, (None, None, None, None)
    else:
        h_text, mod_text, shift_text, scale_text = text
        gate_text = torch.chunk(mod_text, 3, dim=-1)[2]
        text_args = (h_text, gate_text[0, 0], shift_text[0, 0], scale_text[0, 0])
    out = fp8_per_token_ln_modulate.empty_residual_outputs(h, h_text)
    torch.ops.xfuser.fp8_per_token_residual_ln_modulate(
        *out, h, attn, ff, gate[0, 0], shift[0, 0], scale[0, 0], *text_args, block.norm.eps
    )
    return out


def _mode_residual(h, attn_output, ff_output, temb_mod):
    """`Flux3ModeTransformerBlock.forward`'s gated residual."""
    _, _, mod_gate = torch.chunk(temb_mod, 3, dim=-1)
    return h + mod_gate * (attn_output + ff_output)


def _single_residual(h, h_text, attn_output, ff_output, temb_mod, temb_mod_context):
    """`Flux3SingleTransformerBlock.forward`'s gated residual: (text rows, content rows)."""
    _, _, mod_gate = torch.chunk(temb_mod, 3, dim=-1)
    _, _, c_mod_gate = torch.chunk(temb_mod_context, 3, dim=-1)
    context_output, content_output = torch.split(attn_output + ff_output, [h_text.shape[1], h.shape[1]], dim=1)
    return h_text + c_mod_gate * context_output, h + mod_gate * content_output


def _mode_block_forward_fp8_input(
    self,
    hidden_states: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
    temb_mod: torch.Tensor,
    image_rotary_emb: Tuple[torch.Tensor, torch.Tensor],
) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
    """`Flux3ModeTransformerBlock.forward`, its Q/K/V and gate-up GEMMs on the FP8 input from one kernel.

    ``hidden_states`` may be the previous block's deferred residual, (h, attn_output, ff_output, temb_mod), whose sum
    the kernel forms first. A block `defer_residuals` set up returns its own in place of the sum."""
    deferred = hidden_states if isinstance(hidden_states, tuple) else None
    reason = _fp8_input_call_reason(self, [(hidden_states if deferred is None else deferred[0], temb_mod)])
    if reason is not None:
        _warn_fp8_input_stock(reason)
        if deferred is not None:
            hidden_states = _mode_residual(*deferred)
        return Flux3ModeTransformerBlock.forward(self, hidden_states, temb_mod, image_rotary_emb)
    mod_shift, mod_scale, mod_gate = torch.chunk(temb_mod, 3, dim=-1)

    if deferred is None:
        codes, scales = _ln_modulate_fp8(self, (hidden_states, mod_shift, mod_scale))
    else:
        codes, scales, hidden_states, _ = _residual_ln_modulate_fp8(self, *deferred, mod_shift, mod_scale)
    attn_output, ff_output = _attention_and_feed_forward_fp8(
        self, codes, scales, hidden_states.shape[:-1], image_rotary_emb
    )

    if getattr(self, "_xfuser_defers_residual", False):
        return hidden_states, attn_output, ff_output, temb_mod
    return hidden_states + mod_gate * (attn_output + ff_output)


def _single_block_forward_fp8_input(
    self,
    hidden_states: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
    encoder_hidden_states: Union[torch.Tensor, Tuple[()]],
    temb_mod: torch.Tensor,
    temb_mod_context: torch.Tensor,
    image_rotary_emb: Tuple[torch.Tensor, torch.Tensor],
) -> Tuple[Union[torch.Tensor, Tuple[()]], Union[torch.Tensor, Tuple[torch.Tensor, ...]]]:
    """`Flux3SingleTransformerBlock.forward`, its Q/K/V and gate-up GEMMs on the FP8 input from one kernel: text
    rows and content rows, each segment with its own modulation, in one launch.

    ``hidden_states`` may be the previous block's deferred residual, (h, h_text, attn_output, ff_output, temb_mod,
    temb_mod_context) with () as ``encoder_hidden_states``, whose sums the kernel forms first. A block
    `defer_residuals` set up returns () and its own in place of the sums."""
    deferred = hidden_states if isinstance(hidden_states, tuple) else None
    if deferred is not None:
        hidden_states, encoder_hidden_states = deferred[:2]
    has_text = encoder_hidden_states.shape[1] > 0
    segments = [(encoder_hidden_states, temb_mod_context)] if has_text else []
    reason = _fp8_input_call_reason(self, [*segments, (hidden_states, temb_mod)])
    if reason is not None:
        _warn_fp8_input_stock(reason)
        if deferred is not None:
            encoder_hidden_states, hidden_states = _single_residual(*deferred)
        return Flux3SingleTransformerBlock.forward(
            self, hidden_states, encoder_hidden_states, temb_mod, temb_mod_context, image_rotary_emb
        )
    mod_shift, mod_scale, mod_gate = torch.chunk(temb_mod, 3, dim=-1)
    c_mod_shift, c_mod_scale, c_mod_gate = torch.chunk(temb_mod_context, 3, dim=-1)

    if deferred is None:
        text = (encoder_hidden_states, c_mod_shift, c_mod_scale) if has_text else None
        codes, scales = _ln_modulate_fp8(self, (hidden_states, mod_shift, mod_scale), text)
    else:
        h, h_text, attn_previous, ff_previous, mod_previous, c_mod_previous = deferred
        text = (h_text, c_mod_previous, c_mod_shift, c_mod_scale) if has_text else None
        codes, scales, hidden_states, text_sum = _residual_ln_modulate_fp8(
            self, h, attn_previous, ff_previous, mod_previous, mod_shift, mod_scale, text
        )
        # Without text rows, the text rows' sum is h_text itself, empty.
        encoder_hidden_states = text_sum if has_text else h_text
    rows = encoder_hidden_states.shape[1] + hidden_states.shape[1]
    attn_output, ff_output = _attention_and_feed_forward_fp8(self, codes, scales, (1, rows), image_rotary_emb)

    if getattr(self, "_xfuser_defers_residual", False):
        return (), (hidden_states, encoder_hidden_states, attn_output, ff_output, temb_mod, temb_mod_context)
    output = attn_output + ff_output

    context_output, content_output = torch.split(
        output, [encoder_hidden_states.shape[1], hidden_states.shape[1]], dim=1
    )
    encoder_hidden_states = encoder_hidden_states + c_mod_gate * context_output
    hidden_states = hidden_states + mod_gate * content_output

    return encoder_hidden_states, hidden_states


_FP8_INPUT_FORWARDS = {
    Flux3ModeTransformerBlock: _mode_block_forward_fp8_input,
    Flux3SingleTransformerBlock: _single_block_forward_fp8_input,
}


def _fp8_input_block_reason(block) -> Optional[str]:
    """Why ``block`` cannot take its FP8 input from the kernel (static checks), or None."""
    if type(block) not in _FP8_INPUT_FORWARDS or "forward" in vars(block):
        return "not a FLUX.3 block with diffusers' forward"
    norm, attn, ff = block.norm, block.attn, block.ff
    if not isinstance(norm, torch.nn.LayerNorm) or norm.weight is not None or norm.bias is not None:
        return "its norm is not a LayerNorm without affine"
    if len(norm.normalized_shape) != 1:
        return "its LayerNorm spans more than the last dimension"
    k = norm.normalized_shape[0]
    reason = fp8_per_token_ln_modulate.k_reason(k)
    if reason is not None:
        return reason
    if not isinstance(attn.processor, xFuserFlux3AttnProcessor):
        return "its attention processor is not xDiT's"
    if type(ff) is not Flux3FeedForward:
        return "its feed-forward is not diffusers' Flux3FeedForward"
    linears = (attn.to_q, attn.to_k, attn.to_v, ff.linear_in)
    if not all(type(m) is xFuserFP8PerTokenLinear and m.in_features == k for m in linears):
        return "its Q, K, V and gate-up projections are not per-token FP8 linears"
    if any(m.weight_fp8.dtype != fp8_per_token_ln_modulate.FP8_DTYPE for m in linears):
        return f"its FP8 weights are not {fp8_per_token_ln_modulate.FP8_DTYPE}"
    # The block's forward calls the processor and the projections itself, so no hook of theirs would run.
    for m in (block, attn, ff, *linears):
        if m._forward_hooks or m._forward_pre_hooks or hasattr(m, "_diffusers_hook") or hasattr(m, "_hf_hook"):
            return "it, its attention, feed-forward or a projection has a hook"
    return None


def use_fp8_input_kernel(blocks) -> tuple[int, Optional[str]]:
    """Have each of ``blocks`` that can (`_fp8_input_block_reason`) LayerNorm-modulate and quantize its input in
    one kernel under torch.compile, its Q, K, V and gate-up GEMMs on those codes. The kernel is first checked
    against the stock path once per width, eps and device (`fp8_per_token_ln_modulate.probe_reason`). Returns how
    many blocks it set up, and why the others keep their forward (None when none does)."""
    reasons, taken = {}, 0
    for block in blocks:
        reason = _fp8_input_block_reason(block)
        if reason is None:
            weight = block.attn.to_q.weight_fp8
            reason = fp8_per_token_ln_modulate.probe_reason(
                block.norm.normalized_shape[0], block.norm.eps, weight.device
            )
        if reason is not None:
            reasons[reason] = reasons.get(reason, 0) + 1
            continue
        # Bound per instance, as FLUX.1's fused single blocks: Module.__call__ resolves `self.forward` per call.
        block.forward = _FP8_INPUT_FORWARDS[type(block)].__get__(block, type(block))
        taken += 1
    return taken, "; ".join(f"{n}: {reason}" for reason, n in reasons.items()) or None


# Dynamo keeps one cache of compiled variants per code object, shared by every block bound to that code, and runs a
# call eagerly once the cache holds recompile_limit variants (pipefusion_recompile_limit). Whether a call receives a
# deferred residual and whether its block defers are guarded, so each such role binds a copy of the forward with a
# code object of its own: each cache then holds no more variants than diffusers' forward's.
_ROLE_FORWARDS = {}


def _role_forward(cls, takes_residual: bool, defers: bool):
    """The FP8-input forward of ``cls`` for blocks that take a deferred residual or defer theirs, or both."""
    key = (cls, takes_residual, defers)
    if key not in _ROLE_FORWARDS:
        forward = _FP8_INPUT_FORWARDS[cls]
        name = f"{forward.__name__}_{'takes' if takes_residual else 'forms'}_{'defers' if defers else 'adds'}"
        code = forward.__code__.replace(co_name=name, co_qualname=name)
        _ROLE_FORWARDS[key] = types.FunctionType(code, forward.__globals__, name, forward.__defaults__)
    return _ROLE_FORWARDS[key]


def _on_fp8_input_kernel(block) -> bool:
    func = getattr(vars(block).get("forward"), "__func__", None)
    if func is None:
        return False
    cls = type(block)
    return func is _FP8_INPUT_FORWARDS.get(cls) or any(f is func for (c, *_), f in _ROLE_FORWARDS.items() if c is cls)


def defer_residuals(transformer) -> tuple[int, Optional[str]]:
    """In each FLUX.3 block list, have each block that `use_fp8_input_kernel` set up, but the list's first, defer
    its gated residual to the next block where that one is set up too: it returns its input, outputs and modulation,
    and the next block's kernel forms the sum (fp8_per_token_ln_modulate.residual_ln_modulate_fp8). The lists' loops
    are unchanged; each list's last block returns its sum. The residual form is first checked once per width, eps
    and device (`fp8_per_token_ln_modulate.probe_reason`): its sums against Inductor's compiled gated residual, its
    codes and scales against the first kernel's on those sums. Returns how many blocks defer theirs, and why the
    others in that position do not (None when all do)."""
    reasons, deferring = {}, 0
    for blocks in flux3_block_lists(transformer):
        for block, next_block in zip(blocks[1:-1], blocks[2:]):
            if not (_on_fp8_input_kernel(block) and _on_fp8_input_kernel(next_block)):
                continue
            weight = block.attn.to_q.weight_fp8
            reason = fp8_per_token_ln_modulate.probe_reason(
                block.norm.normalized_shape[0], block.norm.eps, weight.device, residual=True
            )
            if reason is not None:
                reasons[reason] = reasons.get(reason, 0) + 1
                continue
            block._xfuser_defers_residual = True
            deferring += 1
        for previous, block in zip(blocks[:-1], blocks[1:]):
            takes, defers = (
                getattr(previous, "_xfuser_defers_residual", False),
                getattr(block, "_xfuser_defers_residual", False),
            )
            if takes or defers:
                block.forward = _role_forward(type(block), takes, defers).__get__(block, type(block))
    return deferring, "; ".join(f"{n}: {reason}" for reason, n in reasons.items()) or None


class xFuserFlux3Transformer2DWrapper(Flux3Transformer2DModel):
    """Sequence-parallel FLUX.3 transformer.

    Every sequence is padded at its end to a multiple of the SP degree and split
    evenly across ranks, so after the Ulysses all-to-all the pad is a uniform
    suffix that ``valid_kv_len`` removes:

    - Per-mode blocks: the text, image and reference-image streams are attended
      separately. The image and reference streams are sharded, then gathered. A
      text stream of at most ``replicate_text_max_tokens`` runs whole on every
      rank instead, which skips its collectives for a little repeated compute.
    - Joint blocks: ``[text, image, reference]`` is sharded as one sequence. A
      rank's chunk can straddle the text/content boundary, so each block gets
      the chunk's text part (possibly empty) as ``encoder_hidden_states`` and the
      rest as ``hidden_states``. The blocks run unmodified; with one rank this is
      exactly the upstream call.
    """

    # Measured on 8x MI350X at 1024² (u8): replicating 80 or 400 text tokens saves about
    # 1.5 ms per eager forward of 38 ms; under HIP graphs the difference vanishes.
    replicate_text_max_tokens = 512

    # ConfigMixin picks the config keys to pass from this signature. Wrapping upstream's
    # __init__ shows it upstream's parameters; behind a bare **kwargs every key, flow_map
    # included, would fall back to its default.
    @functools.wraps(Flux3Transformer2DModel.__init__)
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._txt_processor = xFuserFlux3AttnProcessor(text_only=True)
        self._image_processor = xFuserFlux3AttnProcessor()
        self._image_cond_processor = xFuserFlux3AttnProcessor()
        self._joint_processor = xFuserFlux3AttnProcessor()
        self._exact_tokens: Dict[Tuple[int, int, torch.device], torch.Tensor] = {}
        stages = (
            (self.txt_mode_blocks, self._txt_processor),
            (self.mode_blocks["image"], self._image_processor),
            (self.mode_blocks["image_cond"], self._image_cond_processor),
            (self.single_transformer_blocks, self._joint_processor),
        )
        for blocks, processor in stages:
            for block in blocks:
                block.attn.processor = processor
        register_fp8_comms_eligible_modules(self, flux3_attn_modules(self))
        # The RoPE tables and modulations every compiled block of a step reads, and the
        # RoPE tables (float64, many small kernels) and text projection of a call's ids and
        # prompt embeddings, which its steps share.
        self._block_inputs = StaticBlockInputs()
        self._step_constants = PerCallCache()

    def release_step_constants(self) -> None:
        """Drop the per-call cache, and with it the prompt embeddings and ids it holds."""
        self._step_constants.clear()

    def _modulation(self, name: str, mod_row: torch.Tensor, seq_len: int) -> torch.Tensor:
        """The (batch, seq_len, 3 * dim) modulation of a mode whose tokens share one row."""
        mod = self._block_inputs(name, mod_row).expand(-1, seq_len, -1)
        mark_static_address(mod)
        return mod

    def _content_modulation(self, mod_rows, stream_lens, start: int, length: int) -> torch.Tensor:
        """The joint-block modulation of this rank's content tokens: positions ``start`` to
        ``start + length`` of the concatenated content streams, each with its own row.
        SP pad positions past the end take the last stream's row; their outputs are dropped."""
        pieces = []
        offset = 0
        for index, (mod_row, stream_len) in enumerate(zip(mod_rows, stream_lens)):
            end = offset + stream_len if index < len(mod_rows) - 1 else start + length
            overlap = min(end, start + length) - max(offset, start)
            if overlap > 0:
                pieces.append((index, mod_row, overlap))
            offset += stream_len
        if len(pieces) <= 1:
            index, mod_row, _ = pieces[0] if pieces else (0, mod_rows[0], 0)
            return self._modulation(f"joint.content_mod{index}", mod_row, length)
        return torch.cat([mod_row.expand(-1, overlap, -1) for _, mod_row, overlap in pieces], dim=1)

    def _rotary(self, name: str, rotary_emb: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._block_inputs(f"{name}.cos", rotary_emb[0]), self._block_inputs(f"{name}.sin", rotary_emb[1])

    def _joint_exact_tokens(self, txt_seq_len: int, padded_len: int, device: torch.device) -> torch.Tensor:
        # The prompt is a few percent of the joint sequence. A backend that selects KV blocks keeps
        # its keys exact for every query, and computes its own rows exactly: they become the text
        # stream every later joint block conditions on.
        # One tensor per shape, kept: the CUDA-graph-compiled joint blocks read it as a static
        # input, and a new tensor would make every block re-record its graph. Sequential CFG
        # alternates two shapes when the prompts' text windows differ (a long prompt against the
        # empty negative one).
        key = (txt_seq_len, padded_len, device)
        exact_tokens = self._exact_tokens.get(key)
        if exact_tokens is None:
            exact_tokens = torch.zeros(padded_len, dtype=torch.bool, device=device)
            exact_tokens[:txt_seq_len] = True
            self._exact_tokens[key] = exact_tokens
        return exact_tokens

    def _run_mode_blocks(
        self,
        name: str,
        blocks: torch.nn.ModuleList,
        processor: xFuserFlux3AttnProcessor,
        hidden_states: torch.Tensor,
        mod_row: torch.Tensor,
        rotary_emb: Tuple[torch.Tensor, torch.Tensor],
        local: bool = False,
    ) -> torch.Tensor:
        processor.local = local
        sp_world_size = get_sequence_parallel_world_size()
        seq_len = hidden_states.shape[1]
        pad = 0 if local else (sp_world_size - seq_len % sp_world_size) % sp_world_size
        processor.valid_kv_len = seq_len if pad else None
        if not local:
            sp_rank = get_sequence_parallel_rank()
            hidden_states = chunk_and_pad_sequence(hidden_states, sp_rank, sp_world_size, pad, dim=1)
            rotary_emb = tuple(chunk_and_pad_sequence(r, sp_rank, sp_world_size, pad, dim=0) for r in rotary_emb)

        temb_mod = self._modulation(f"{name}.mod", mod_row, hidden_states.shape[1])
        rotary_emb = self._rotary(name, rotary_emb)
        for block in blocks:
            hidden_states = block(hidden_states, temb_mod, rotary_emb)
        return hidden_states if local else gather_and_unpad(hidden_states, pad, dim=1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        img_ids: torch.Tensor,
        txt_ids: torch.Tensor,
        image_cond_hidden_states: Optional[torch.Tensor] = None,
        image_cond_ids: Optional[torch.Tensor] = None,
        target_timestep: Optional[torch.Tensor] = None,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        return_dict: bool = True,
    ) -> Union[Transformer2DModelOutput, Tuple[torch.Tensor]]:
        if image_cond_hidden_states is not None and image_cond_ids is None:
            raise ValueError("`image_cond_hidden_states` requires `image_cond_ids`.")
        if image_cond_hidden_states is None and image_cond_ids is not None:
            raise ValueError("`image_cond_ids` was passed without `image_cond_hidden_states`.")
        if (target_timestep is not None) != bool(self.config.flow_map):
            raise ValueError("`target_timestep` is required by, and only by, a flow-map transformer (`flow_map=True`).")

        batch_size, image_seq_len = hidden_states.shape[:2]
        dtype = hidden_states.dtype
        # One forward is one entry of the per-step schedules (--solattn_beta_schedule).
        get_runtime_state().increment_step_counter()

        # 1-4. Timestep embeddings, modulations, input projections and RoPE, as upstream.
        image_temb = self.time_proj(timestep.to(dtype) * 1000)
        image_temb = self.timestep_embedder(image_temb.to(dtype))[:, None, :]
        zero_temb = self.time_proj(torch.zeros(batch_size, device=hidden_states.device, dtype=dtype))
        zero_temb = self.timestep_embedder(zero_temb.to(dtype))[:, None, :]
        if target_timestep is not None:
            target_temb = self.time_proj(target_timestep.to(dtype) * 1000)
            target_temb = self.target_timestep_embedder(target_temb.to(dtype))[:, None, :]
            image_temb = image_temb + target_temb
            zero_temb = zero_temb + target_temb
        zero_temb_act = F.silu(zero_temb)

        # Every token of a mode has the same timestep, so each modulation is computed on
        # one row and broadcast instead of on every token of every rank.
        txt_early_mod = self.early_stream_modulations["txt"](zero_temb_act)
        txt_single_mod = self.single_stream_modulations["txt"](zero_temb_act)
        encoder_hidden_states = self._step_constants("context", encoder_hidden_states, self.context_embedder)
        txt_rotary_emb = self._step_constants("txt_ids", txt_ids, self.pos_embed)

        image_temb_act = F.silu(image_temb)
        image_early_mod = self.early_stream_modulations["image"](image_temb_act)
        image_single_mod = self.single_stream_modulations["image"](image_temb_act)
        hidden_states = self.x_embedders["image"](hidden_states)
        image_rotary_emb = self._step_constants("img_ids", img_ids, self.pos_embed)

        if image_cond_hidden_states is not None:
            cond_early_mod = self.early_stream_modulations["image_cond"](zero_temb_act)
            cond_single_mod = self.single_stream_modulations["image_cond"](zero_temb_act)
            image_cond_hidden_states = self.x_embedders["image_cond"](image_cond_hidden_states)
            cond_rotary_emb = self._step_constants("image_cond_ids", image_cond_ids, self.pos_embed)

        # 5. Per-mode blocks, each mode attended on its own; short text runs whole on every rank.
        replicate_text = (
            get_sequence_parallel_world_size() > 1 and encoder_hidden_states.shape[1] <= self.replicate_text_max_tokens
        )
        encoder_hidden_states = self._run_mode_blocks(
            "txt",
            self.txt_mode_blocks,
            self._txt_processor,
            encoder_hidden_states,
            txt_early_mod,
            txt_rotary_emb,
            local=replicate_text,
        )
        hidden_states = self._run_mode_blocks(
            "image", self.mode_blocks["image"], self._image_processor, hidden_states, image_early_mod, image_rotary_emb
        )
        streams = [
            (encoder_hidden_states, txt_single_mod, txt_rotary_emb),
            (hidden_states, image_single_mod, image_rotary_emb),
        ]
        if image_cond_hidden_states is not None:
            image_cond_hidden_states = self._run_mode_blocks(
                "image_cond",
                self.mode_blocks["image_cond"],
                self._image_cond_processor,
                image_cond_hidden_states,
                cond_early_mod,
                cond_rotary_emb,
            )
            streams.append((image_cond_hidden_states, cond_single_mod, cond_rotary_emb))

        # 6. Joint blocks over [text, image, reference], sharded as one sequence.
        txt_seq_len = encoder_hidden_states.shape[1]
        joint_states = torch.cat([s[0] for s in streams], dim=1)
        joint_rotary_emb = (
            torch.cat([s[2][0] for s in streams], dim=0),
            torch.cat([s[2][1] for s in streams], dim=0),
        )
        joint_seq_len = joint_states.shape[1]

        sp_rank = get_sequence_parallel_rank()
        sp_world_size = get_sequence_parallel_world_size()
        pad = (sp_world_size - joint_seq_len % sp_world_size) % sp_world_size
        self._joint_processor.valid_kv_len = joint_seq_len if pad else None
        self._joint_processor.exact_tokens = self._joint_exact_tokens(
            txt_seq_len, joint_seq_len + pad, joint_states.device
        )
        joint_states = chunk_and_pad_sequence(joint_states, sp_rank, sp_world_size, pad, dim=1)
        joint_rotary_emb = self._rotary(
            "joint", tuple(chunk_and_pad_sequence(r, sp_rank, sp_world_size, pad, dim=0) for r in joint_rotary_emb)
        )

        # Text tokens of this rank's chunk: the leading part, possibly none.
        chunk_len = joint_states.shape[1]
        local_txt_len = min(max(txt_seq_len - sp_rank * chunk_len, 0), chunk_len)
        context_states = joint_states[:, :local_txt_len]
        content_states = joint_states[:, local_txt_len:]
        context_mod = self._modulation("joint.txt_mod", txt_single_mod, local_txt_len)
        content_mod = self._content_modulation(
            [s[1] for s in streams[1:]],
            [s[0].shape[1] for s in streams[1:]],
            start=max(sp_rank * chunk_len - txt_seq_len, 0),
            length=chunk_len - local_txt_len,
        )

        for block in self.single_transformer_blocks:
            context_states, content_states = block(
                hidden_states=content_states,
                encoder_hidden_states=context_states,
                temb_mod=content_mod,
                temb_mod_context=context_mod,
                image_rotary_emb=joint_rotary_emb,
            )

        # 7. Output layers on this rank's image tokens, which follow its text tokens. They
        #    are per token, so only the output channels need gathering. Every image token
        #    has the same modulation, so the one image_temb row broadcasts.
        local_image_len = min(max(txt_seq_len + image_seq_len - sp_rank * chunk_len, 0), chunk_len) - local_txt_len
        hidden_states = content_states[:, :local_image_len]
        hidden_states = self.norm_out(hidden_states, image_temb)
        output = self.proj_out(hidden_states)
        output = F.pad(output, (0, 0, local_txt_len, chunk_len - local_txt_len - local_image_len))
        output = gather_and_unpad(output, pad, dim=1)[:, txt_seq_len : txt_seq_len + image_seq_len]

        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)
