# Triton compile-time parameters use uppercase names.
# ruff: noqa: N803
"""Target-context attention for LongSpark training.

Each sampled anchor attends to three sources:

* the global memory: learned queries that summarize the anchor's full target
  prefix into a fixed number of slots;
* the recent window: the last ``window`` rows of target K/V before the anchor;
* the draft block itself.

Captured target K/V is stored once per source sequence and shared by all of its
anchors. The three sources are combined with an exact softmax merge, so no
per-anchor K/V tensor is ever built.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from speculators.models.utils import conditional_torch_compile

from .kernels import append_short_attention, recent_window_attention, tl, triton

if TYPE_CHECKING:
    from collections.abc import Sequence

# Temporary-memory bounds for reading the global memory over long prefixes.
# They only change how the computation is chunked, not its result.
_ANCHOR_CHUNK_SIZE = 32
_SCAN_HEAD_DIM = 128
_MIN_SCAN_ANCHORS = 16
_LAYER_RANK = 4
_CONTEXT_RANK = 5
_KEY_CHUNK_THRESHOLD = 2048
_KEY_CHUNK_SIZE = 512


def _normalize_values(values, normalizer, dtype):
    denom = normalizer.clamp_min(torch.finfo(values.dtype).tiny)
    return (values / denom[..., None]).to(dtype)


_compiled_normalize = conditional_torch_compile(_normalize_values, dynamic=True)


@dataclass(frozen=True)
class SoftmaxState:
    """Unnormalized online-softmax state of one attention read.

    ``max_logits`` is the offset subtracted before exponentiation. Guarded
    prefix scans can share one maximum across multiple prefixes.
    """

    max_logits: torch.Tensor
    normalizer: torch.Tensor
    weighted_values: torch.Tensor

    def output(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        values = self.weighted_values
        normalize = (
            _compiled_normalize
            if values.is_cuda and dtype == torch.bfloat16 and triton is not None
            else _normalize_values
        )
        return normalize(values, self.normalizer, dtype or values.dtype)

    def normalized(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(output, logsumexp)``; rows without visible keys get ``-inf``."""
        visible = self.normalizer > 0
        safe_normalizer = self.normalizer.clamp_min(
            torch.finfo(self.normalizer.dtype).tiny
        )
        lse = self.max_logits + torch.log(safe_normalizer)
        lse = torch.where(visible, lse, torch.full_like(lse, float("-inf")))
        return self.output(), lse


def _grouped_attention(
    *,
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    attention_mask: torch.Tensor,
    key_chunk_size: int | None = None,
) -> SoftmaxState:
    """GQA softmax state over ``[batch, layers, heads, rows, dim]`` inputs.

    K/V are read in their original storage and dtype; only scores and
    accumulators are promoted. ``key_chunk_size`` splits the keys into chunks
    whose states are merged exactly.
    """
    if (
        query.ndim != _CONTEXT_RANK
        or keys.ndim != _CONTEXT_RANK
        or values.shape != keys.shape
    ):
        raise ValueError("query must be rank 5 and keys/values must be matching rank 5")
    batch, layers, query_heads, query_rows, head_dim = query.shape
    key_batch, key_layers, kv_heads, key_rows, key_head_dim = keys.shape
    if (key_batch, key_layers, key_head_dim) != (batch, layers, head_dim):
        raise ValueError("query and K/V batch/layer/head dimensions must align")
    if query_heads % kv_heads:
        raise ValueError(
            "query heads must be divisible by KV heads for grouped attention"
        )
    if attention_mask.shape != (batch, query_rows, key_rows):
        raise ValueError(
            f"attention_mask must have shape {(batch, query_rows, key_rows)}, "
            f"got {tuple(attention_mask.shape)}"
        )
    if attention_mask.dtype != torch.bool:
        raise ValueError("attention_mask must have dtype torch.bool")
    if key_chunk_size is not None and key_chunk_size < key_rows:
        merged: SoftmaxState | None = None
        for start in range(0, key_rows, key_chunk_size):
            stop = min(start + key_chunk_size, key_rows)
            part = _grouped_attention(
                query=query,
                keys=keys[..., start:stop, :],
                values=values[..., start:stop, :],
                attention_mask=attention_mask[..., start:stop],
            )
            merged = part if merged is None else _merge_softmax_states((merged, part))
        if merged is None:
            raise ValueError("empty key sequence")
        return merged

    # Cast the query rather than K/V so that K/V are never copied.
    query_for_scores = (
        query if query.dtype == keys.dtype else query.to(dtype=keys.dtype)
    )
    groups = query_heads // kv_heads
    grouped_query = query_for_scores.reshape(
        batch, layers, kv_heads, groups, query_rows, head_dim
    )
    scores = torch.einsum("blhgrd,blhtd->blhgrt", grouped_query, keys).reshape(
        batch, layers, query_heads, query_rows, key_rows
    )
    accumulator_dtype = (
        torch.float64 if torch.float64 in (keys.dtype, query.dtype) else torch.float32
    )
    scores = scores.to(dtype=accumulator_dtype) * (head_dim**-0.5)
    expanded_mask = attention_mask[:, None, None, :, :]
    has_visible_key = attention_mask.any(dim=-1)[:, None, None, :]
    masked_scores = scores.masked_fill(~expanded_mask, float("-inf"))
    max_logits = masked_scores.max(dim=-1).values
    safe_max = torch.where(has_visible_key, max_logits, torch.zeros_like(max_logits))
    # Mask before exp: an invisible score can otherwise overflow and leave
    # inf * 0 in backward even though its forward weight is later zeroed.
    weights = torch.exp(masked_scores - safe_max[..., None])
    normalizer = weights.sum(dim=-1)
    grouped_weights = weights.to(dtype=values.dtype).reshape(
        batch, layers, kv_heads, groups, query_rows, key_rows
    )
    weighted_values = torch.einsum(
        "blhgrt,blhtd->blhgrd",
        grouped_weights,
        values,
    ).reshape(batch, layers, query_heads, query_rows, head_dim)
    weighted_values = weighted_values.to(dtype=accumulator_dtype)
    return SoftmaxState(
        max_logits=torch.where(
            has_visible_key, max_logits, torch.zeros_like(max_logits)
        ),
        normalizer=normalizer,
        weighted_values=weighted_values,
    )


def _grouped_attention_single_layer(
    *,
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    attention_mask: torch.Tensor,
) -> SoftmaxState:
    """:func:`_grouped_attention` for ``[batch, heads, rows, dim]`` inputs."""
    if (
        query.ndim != _LAYER_RANK
        or keys.ndim != _LAYER_RANK
        or values.shape != keys.shape
    ):
        raise ValueError("4-D query/K/V tensors are required")
    state = _grouped_attention(
        query=query[:, None],
        keys=keys[:, None],
        values=values[:, None],
        attention_mask=attention_mask,
    )
    return SoftmaxState(
        max_logits=state.max_logits[:, 0],
        normalizer=state.normalizer[:, 0],
        weighted_values=state.weighted_values[:, 0],
    )


def _merge_softmax_states(parts: Sequence[SoftmaxState]) -> SoftmaxState:
    max_logits = torch.zeros_like(parts[0].max_logits)
    has_visible_key = torch.zeros_like(parts[0].normalizer, dtype=torch.bool)
    for part in parts:
        visible = part.normalizer > 0
        first_visible = visible & ~has_visible_key
        max_logits = torch.where(first_visible, part.max_logits, max_logits)
        max_logits = torch.where(
            visible & has_visible_key,
            torch.maximum(max_logits, part.max_logits),
            max_logits,
        )
        has_visible_key = has_visible_key | visible
    normalizer = torch.zeros_like(parts[0].normalizer)
    weighted_values = torch.zeros_like(parts[0].weighted_values)
    for part in parts:
        visible = part.normalizer > 0
        # Empty chunks have a placeholder maximum of zero. Exclude them
        # before exp, especially when every visible score is very negative.
        scale = torch.exp(
            (part.max_logits - max_logits).masked_fill(~visible, float("-inf"))
        )
        normalizer = normalizer + scale * part.normalizer
        weighted_values = weighted_values + scale[..., None] * part.weighted_values
    return SoftmaxState(max_logits, normalizer, weighted_values)


def _merge_normalized(
    parts: Sequence[tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    """Merge normalized ``(output, logsumexp)`` reads into one attention output.

    Sources with ``-inf`` logsumexp (no visible keys) contribute zero weight.
    """
    first_output = parts[0][0]
    accumulator_dtype = (
        torch.float64
        if any(torch.float64 in (output.dtype, lse.dtype) for output, lse in parts)
        else torch.float32
    )
    lse_stack = torch.stack(
        [lse.to(dtype=accumulator_dtype) for _, lse in parts], dim=0
    )
    merged_lse = torch.logsumexp(lse_stack, dim=0)
    safe_lse = torch.where(
        torch.isfinite(merged_lse), merged_lse, torch.zeros_like(merged_lse)
    )
    merged_output = torch.zeros_like(first_output, dtype=accumulator_dtype)
    for output, lse in parts:
        contribution = torch.where(
            torch.isfinite(lse),
            torch.exp(lse.to(dtype=accumulator_dtype) - safe_lse),
            torch.zeros_like(safe_lse),
        )
        merged_output = merged_output + contribution[..., None] * output.to(
            dtype=accumulator_dtype
        )
    return merged_output.to(dtype=first_output.dtype)


class GlobalMemory(nn.Module):
    """Learned queries that summarize the full target prefix per draft layer."""

    def __init__(
        self, *, num_layers: int, num_heads: int, num_slots: int, head_dim: int
    ):
        super().__init__()
        self.queries = nn.Parameter(
            torch.empty(num_layers, num_heads, num_slots, head_dim)
        )
        nn.init.normal_(self.queries, mean=0.0, std=head_dim**-0.5)

    @property
    def num_slots(self) -> int:
        return self.queries.shape[2]

    def expand(
        self, batch_size: int, *, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        return (
            self.queries[None]
            .expand(batch_size, -1, -1, -1, -1)
            .to(device=device, dtype=dtype)
        )

    def read(
        self,
        *,
        query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        prefix_mask: torch.Tensor,
        key_chunk_size: int | None = None,
    ) -> SoftmaxState:
        """Attend from ``query`` to the visible prefix of ``keys``/``values``."""
        mask = prefix_mask[:, None, :].expand(-1, self.num_slots, keys.shape[-2])
        return _grouped_attention(
            query=query,
            keys=keys,
            values=values,
            attention_mask=mask,
            key_chunk_size=key_chunk_size,
        )


# One warp scans a whole 128-channel head, so the reverse pass can
# write the complete dot product without a second reduction.
_PREFIX_SCAN_BLOCK_T = 8
_PREFIX_SCAN_MAX_LOGIT_SPAN = 60.0


if triton is not None:

    @triton.jit
    def _prefix_values_scan_kernel(
        weights_ptr,
        values_ptr,
        ends_ptr,
        out_ptr,
        stride_oq,
        stride_oa,
        stride_od,
        SEQ_LEN: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        REVERSE: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Forward prefix sum or reverse suffix scan over frozen target values.

        Each program processes one query slot. ``ends_ptr``
        maps each token index to its unique anchor output row, or ``-1`` if no
        anchor terminates at that token.
        """
        query_idx = tl.program_id(0)
        dim_offsets = tl.arange(0, HEAD_DIM)
        kv_idx = query_idx // GROUP_SIZE
        carry = tl.zeros((HEAD_DIM,), dtype=tl.float32)

        for block_idx in range(tl.cdiv(SEQ_LEN, BLOCK_T)):
            if REVERSE:
                token_offsets = (
                    SEQ_LEN - 1 - block_idx * BLOCK_T - tl.arange(0, BLOCK_T)
                )
            else:
                token_offsets = block_idx * BLOCK_T + tl.arange(0, BLOCK_T)
            valid = (token_offsets >= 0) & (token_offsets < SEQ_LEN)
            end_row = tl.load(ends_ptr + token_offsets, mask=valid, other=-1)
            val_offsets = (
                kv_idx * SEQ_LEN + token_offsets[:, None]
            ) * HEAD_DIM + dim_offsets[None, :]
            values = tl.load(
                values_ptr + val_offsets, mask=valid[:, None], other=0.0
            ).to(tl.float32)
            out_offsets = (
                query_idx * stride_oq
                + end_row[:, None] * stride_oa
                + dim_offsets[None, :] * stride_od
            )
            if REVERSE:
                term = tl.load(
                    out_ptr + out_offsets, mask=end_row[:, None] >= 0, other=0.0
                )
            else:
                weight = tl.load(
                    weights_ptr + query_idx * SEQ_LEN + token_offsets,
                    mask=valid,
                    other=0.0,
                )
                term = weight[:, None] * values

            running = tl.cumsum(term, axis=0) + carry[None, :]
            carry += tl.sum(term, axis=0)
            if REVERSE:
                grad_w = tl.sum(running * values, axis=1)
                grad_offsets = query_idx * SEQ_LEN + token_offsets
                tl.store(weights_ptr + grad_offsets, grad_w, mask=valid)
            else:
                tl.store(out_ptr + out_offsets, running, mask=end_row[:, None] >= 0)


class _PrefixValues(torch.autograd.Function):
    """Exact prefix weighted sum ``Y[a] = sum_{t <= end[a]} w[t] * V[t]``."""

    @staticmethod
    def forward(ctx, weights, values, ends, num_unique, group_size):
        num_queries, seq_len = weights.shape
        head_dim = values.shape[-1]
        out = weights.new_empty(num_queries, num_unique, head_dim)
        ctx.save_for_backward(values, ends)
        ctx.group_size = group_size
        with torch.cuda.device(weights.device):
            _prefix_values_scan_kernel[(num_queries,)](
                weights.contiguous(),
                values,
                ends,
                out,
                *out.stride(),
                SEQ_LEN=seq_len,
                HEAD_DIM=head_dim,
                GROUP_SIZE=group_size,
                REVERSE=False,
                BLOCK_T=_PREFIX_SCAN_BLOCK_T,
                num_warps=1,
            )
        return out

    @staticmethod
    def backward(ctx, grad_out):
        # dL/dw[t] = <V[t], sum_{a: end[a] >= t} dL/dY[a]>.
        values, ends = ctx.saved_tensors
        num_queries, _, head_dim = grad_out.shape
        seq_len = ends.numel()
        grad_w = grad_out.new_empty(num_queries, seq_len)
        with torch.cuda.device(grad_out.device):
            _prefix_values_scan_kernel[(num_queries,)](
                grad_w,
                values,
                ends,
                grad_out,
                *grad_out.stride(),
                SEQ_LEN=seq_len,
                HEAD_DIM=head_dim,
                GROUP_SIZE=ctx.group_size,
                REVERSE=True,
                BLOCK_T=_PREFIX_SCAN_BLOCK_T,
                num_warps=1,
            )
        return grad_w, None, None, None, None


class TargetContext:
    """Captured target K/V for one batch, shared by all draft layers."""

    def __init__(
        self,
        *,
        global_memory: GlobalMemory,
        keys: torch.Tensor,
        values: torch.Tensor,
        prefix_mask: torch.Tensor,
        source_indices: torch.Tensor,
        window: int,
    ) -> None:
        """
        Args:
            keys/values: ``[sources, layers, kv_heads, tokens, head_dim]``.
            prefix_mask: ``[anchors, tokens]``, the target tokens visible to
                each anchor.
            source_indices: ``[anchors]``, the source sequence of each anchor.
            window: number of most recent target rows read directly.
        """
        if keys.shape != values.shape or keys.ndim != _CONTEXT_RANK:
            raise ValueError(
                "target K/V must be matching [sources, layers, heads, tokens, dim]"
            )
        anchors = int(source_indices.numel())
        if anchors <= 0 or source_indices.ndim != 1:
            raise ValueError("source_indices must be a non-empty rank-1 tensor")
        if prefix_mask.shape != (anchors, keys.shape[-2]):
            raise ValueError("prefix_mask must be [anchors, target_tokens]")
        if prefix_mask.dtype != torch.bool:
            raise ValueError("prefix_mask must use dtype torch.bool")
        if torch.any(source_indices < 0) or torch.any(source_indices >= keys.shape[0]):
            raise ValueError("source_indices contains an invalid source")
        if not prefix_mask.any(dim=-1).all():
            raise ValueError("every anchor needs a visible target prefix")

        self.global_memory = global_memory
        self.keys = keys
        self.values = values
        self.prefix_mask = prefix_mask
        self.window = window
        self.source_indices = source_indices.to(device=keys.device, dtype=torch.long)
        self._queries = global_memory.queries.to(keys)
        self.global_queries = self._queries.expand(anchors, -1, -1, -1, -1)
        self.is_prefix = not bool((prefix_mask[:, 1:] & ~prefix_mask[:, :-1]).any())
        self._prefix_lengths = self.prefix_mask.sum(dim=-1, dtype=torch.long)
        self._cached_rows = tuple(self._source_rows())
        self.memory = self._read_global_memory()
        self._layer_global_queries = self._queries.unbind(0)
        self._layer_memory_outputs = self.memory.output(keys.dtype).unbind(1)

    @property
    def batch_size(self) -> int:
        return int(self.source_indices.numel())

    def _source_rows(self):
        if self.keys.size(0) == 1:
            yield 0, torch.arange(self.batch_size, device=self.keys.device)
            return
        for source_index in self.source_indices.unique(sorted=True).tolist():
            rows = torch.nonzero(
                self.source_indices == int(source_index), as_tuple=False
            ).flatten()
            yield int(source_index), rows

    def _source_kv(
        self,
        *,
        source_index: int,
        count: int,
        layer_index: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Expanded views of one source's K/V; nothing is copied.
        if layer_index is None:
            source_keys = self.keys[source_index : source_index + 1]
            source_values = self.values[source_index : source_index + 1]
        else:
            source_keys = self.keys[source_index : source_index + 1, layer_index]
            source_values = self.values[source_index : source_index + 1, layer_index]
        return (
            source_keys.expand(count, *source_keys.shape[1:]),
            source_values.expand(count, *source_values.shape[1:]),
        )

    def _read_global_memory(self) -> SoftmaxState:
        """Read the global memory of every anchor over its full prefix."""
        batch, layers, heads, slots, dim = self.global_queries.shape
        kv_heads, length = self.keys.shape[2:4]
        if (
            triton is not None
            and self.keys.is_cuda
            and dim == _SCAN_HEAD_DIM
            and self.keys.dtype in (torch.float32, torch.bfloat16)
            and self.values.dtype == self.keys.dtype
            and not self.values.requires_grad
            and not self.keys.requires_grad
            and heads % kv_heads == 0
            and batch >= _MIN_SCAN_ANCHORS
            and length > 0
            and self.is_prefix
        ):
            result = self._shared_prefix()
            if result is not None:
                return result
        return self._general_read()

    def _shared_prefix(self) -> SoftmaxState | None:
        """Compute prefix-shared Global16 summaries via a single scan per source."""
        _, layers, heads, slots, dim = self.global_queries.shape
        kv_heads, length = self.keys.shape[2:4]
        group_size = (heads // kv_heads) * slots
        # All anchor queries are expansions of the same learned parameter.
        query = self._queries.reshape(layers * kv_heads, group_size, dim)
        pieces = []
        order = []
        for source, rows in self._cached_rows:
            end = self._prefix_lengths.index_select(0, rows) - 1
            unique_ends, inverse = end.unique(sorted=True, return_inverse=True)
            restore_rows = not torch.equal(unique_ends, end)
            ends_map = end.new_full((length,), -1)
            ends_map[unique_ends] = torch.arange(unique_ends.numel(), device=end.device)
            keys = self.keys[source].reshape(layers * kv_heads, length, dim)
            scores = torch.bmm(query, keys.transpose(1, 2)).reshape(-1, length)
            scores = scores.float() * (dim**-0.5)
            # A fixed shift allows additive prefix scans; fall back if the logit
            # span could overflow/underflow exp in FP32.
            shift = scores.detach().amax(dim=1, keepdim=True)
            logit_span = shift - scores.detach().amin(dim=1, keepdim=True)
            if not (logit_span < _PREFIX_SCAN_MAX_LOGIT_SPAN).all():
                return None
            weights = (scores - shift).exp()
            # Use the same softmax offset for every prefix. The factor
            # exp(shift - prefix_max) cancels between numerator and denominator.
            # The range guard keeps even a one-token prefix above FP32 tiny.
            norm = weights.cumsum(dim=1).index_select(1, unique_ends)
            maxima = shift.expand_as(norm)
            weighted_vals = _PrefixValues.apply(
                weights,
                self.values[source].contiguous(),
                ends_map,
                unique_ends.numel(),
                group_size,
            )
            if restore_rows:
                maxima, norm, weighted_vals = (
                    tensor.index_select(1, inverse)
                    for tensor in (maxima, norm, weighted_vals)
                )
            pieces.append(
                tuple(
                    tensor.transpose(0, 1).reshape(
                        rows.numel(), layers, heads, slots, *tensor.shape[2:]
                    )
                    for tensor in (maxima, norm, weighted_vals)
                )
            )
            order.append(rows)
        if len(order) == 1:
            return SoftmaxState(*pieces[0])
        restore = torch.cat(order).argsort()
        return SoftmaxState(
            *(
                torch.cat(parts).index_select(0, restore)
                for parts in zip(*pieces, strict=True)
            )
        )

    def _general_read(self) -> SoftmaxState:
        batch, layers, heads, slots, head_dim = self.global_queries.shape
        accumulator_dtype = (
            torch.float64
            if self.global_queries.dtype == torch.float64
            else torch.float32
        )
        state_max = self.global_queries.new_empty(
            (batch, layers, heads, slots), dtype=accumulator_dtype
        )
        state_normalizer = torch.empty_like(state_max)
        state_weighted_values = self.global_queries.new_empty(
            (batch, layers, heads, slots, head_dim), dtype=accumulator_dtype
        )
        for source_index, rows in self._cached_rows:
            for row_chunk in rows.split(_ANCHOR_CHUNK_SIZE):
                group_keys, group_values = self._source_kv(
                    source_index=source_index, count=row_chunk.numel()
                )
                group_query = self.global_queries.index_select(0, row_chunk)
                group_prefix_mask = self.prefix_mask.index_select(0, row_chunk)
                key_chunk_size = (
                    _KEY_CHUNK_SIZE
                    if group_keys.shape[-2] > _KEY_CHUNK_THRESHOLD
                    else None
                )
                if key_chunk_size is None or not (
                    torch.is_grad_enabled() and group_query.requires_grad
                ):
                    group_state = self.global_memory.read(
                        query=group_query,
                        keys=group_keys,
                        values=group_values,
                        prefix_mask=group_prefix_mask,
                        key_chunk_size=key_chunk_size,
                    )
                else:
                    # Recompute chunked reads in backward to bound activations.
                    def read_chunked(
                        query, keys, values, prefix_mask, key_chunk_size=key_chunk_size
                    ):
                        state = self.global_memory.read(
                            query=query,
                            keys=keys,
                            values=values,
                            prefix_mask=prefix_mask,
                            key_chunk_size=key_chunk_size,
                        )
                        return (
                            state.max_logits,
                            state.normalizer,
                            state.weighted_values,
                        )

                    group_state = SoftmaxState(
                        *checkpoint(
                            read_chunked,
                            group_query,
                            group_keys,
                            group_values,
                            group_prefix_mask,
                            use_reentrant=False,
                        )
                    )
                state_max = state_max.index_copy(0, row_chunk, group_state.max_logits)
                state_normalizer = state_normalizer.index_copy(
                    0, row_chunk, group_state.normalizer
                )
                state_weighted_values = state_weighted_values.index_copy(
                    0, row_chunk, group_state.weighted_values
                )
        return SoftmaxState(state_max, state_normalizer, state_weighted_values)

    def attend(
        self,
        *,
        layer_index: int,
        query: torch.Tensor,
        block_keys: torch.Tensor,
        block_values: torch.Tensor,
        block_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attend to the global memory, the recent window and the draft block."""
        if query.shape[0] != self.batch_size:
            raise ValueError("draft query does not match the number of anchors")
        if block_keys.shape != block_values.shape or block_keys.ndim != _LAYER_RANK:
            raise ValueError("draft-block K/V must be matching rank-4 tensors")
        if block_attention_mask is not None and block_attention_mask.shape != (
            self.batch_size,
            query.shape[-2],
            block_keys.shape[-2],
        ):
            raise ValueError("draft-block attention mask has an invalid shape")

        global_keys = self._layer_global_queries[layer_index].expand(
            self.batch_size, -1, -1, -1
        )
        global_values = self._layer_memory_outputs[layer_index]
        if self.is_prefix:
            window = recent_window_attention(
                query=query,
                keys=self.keys[:, layer_index],
                values=self.values[:, layer_index],
                source_indices=self.source_indices,
                prefix_lengths=self._prefix_lengths,
                window=self.window,
            )
            if block_attention_mask is None:
                result = append_short_attention(
                    query, global_keys, global_values, block_keys, block_values, window
                )
                if result is not None:
                    return result
            return _merge_with_window(
                query,
                global_keys,
                global_values,
                block_keys,
                block_values,
                window,
                block_attention_mask,
            )

        output = torch.empty_like(query)
        for source_index, rows in self._cached_rows:
            group_query = query.index_select(0, rows)
            group_prefix_mask = self.prefix_mask.index_select(0, rows)
            lengths = self._prefix_lengths.index_select(0, rows)
            group_keys, group_values = self._source_kv(
                source_index=source_index,
                count=rows.numel(),
                layer_index=layer_index,
            )
            # Count visible tokens, including when the mask has gaps.
            window_mask = group_prefix_mask & (
                group_prefix_mask.long().cumsum(-1) > (lengths - self.window)[:, None]
            )
            window = _grouped_attention_single_layer(
                query=group_query,
                keys=group_keys,
                values=group_values,
                attention_mask=window_mask[:, None, :].expand(
                    -1, group_query.shape[-2], -1
                ),
            ).normalized()
            merged = _merge_with_window(
                group_query,
                global_keys.index_select(0, rows),
                global_values.index_select(0, rows),
                block_keys.index_select(0, rows),
                block_values.index_select(0, rows),
                window,
                None
                if block_attention_mask is None
                else block_attention_mask.index_select(0, rows),
            )
            output = output.index_copy(0, rows, merged)
        return output


def _merge_with_window(
    query, global_keys, global_values, block_keys, block_values, window, block_mask
):
    """PyTorch fallback for masked blocks or unsupported fused layouts."""

    def read(keys, values, mask=None):
        if mask is None:
            mask = torch.ones(
                query.size(0),
                query.size(2),
                keys.size(2),
                device=query.device,
                dtype=torch.bool,
            )
        return _grouped_attention_single_layer(
            query=query, keys=keys, values=values, attention_mask=mask
        ).normalized()

    return _merge_normalized(
        (
            read(global_keys, global_values),
            window,
            read(block_keys, block_values, block_mask),
        )
    ).to(query.dtype)
