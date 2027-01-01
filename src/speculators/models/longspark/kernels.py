# Triton compile-time parameters use uppercase names.
# ruff: noqa: N803
"""Triton kernels for LongSpark's target-context attention.

Each anchor attends to the last ``window`` rows of its own source sequence in
the captured target K/V cache. Rows are addressed through ``source_indices`` and
``prefix_lengths``, so no per-anchor copy of the window is materialized. Target
K/V is frozen, so the window backward kernel only computes the query gradient.
The two short, trainable sources extend the window's softmax state and backpropagate
through both its output and its log-normalizer.
"""

from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

try:  # Triton is optional; CPU runs use the PyTorch path in context.
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - exercised only in CPU-only installs.
    triton = None
    tl = None


_BLOCK_N = 32
_ATTENTION_RANK = 4
_MAX_SHORT_TOKENS = 16
_MAX_GROUP_ROWS = 32
_TILE_HEAD_DIM = 128


if triton is not None:

    @triton.jit
    def _weighted_dot(x, y):
        # Retain the low part of FP32 weights and upstream gradients.
        hi = x.to(y.dtype)
        result = tl.dot(hi, y, input_precision="ieee")
        if tl.constexpr(y.dtype != tl.float32):
            lo = (x - hi.to(tl.float32)).to(y.dtype)
            result += tl.dot(lo, y)
        return result

    @triton.jit
    def _window_attention_fwd_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        source_ptr,
        length_ptr,
        output_ptr,
        lse_ptr,
        stride_qa,
        stride_qh,
        stride_qr,
        stride_qd,
        stride_ks,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_vs,
        stride_vh,
        stride_vt,
        stride_vd,
        QUERY_HEADS: tl.constexpr,
        KV_HEADS: tl.constexpr,
        QUERY_ROWS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        WINDOW: tl.constexpr,
        SCALE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        tile = tl.program_id(0)
        anchor = tile // KV_HEADS
        kv_head = tile % KV_HEADS
        rows: tl.constexpr = (QUERY_HEADS // KV_HEADS) * QUERY_ROWS
        m = tl.arange(0, BLOCK_M)
        valid = m < rows
        row_id = tile * rows + m
        query_head = kv_head * (QUERY_HEADS // KV_HEADS) + m // QUERY_ROWS
        query_row = m % QUERY_ROWS

        source = tl.load(source_ptr + anchor)
        prefix_length = tl.load(length_ptr + anchor)
        window_start = tl.maximum(prefix_length - WINDOW, 0)
        window_length = prefix_length - window_start

        offsets_d = tl.arange(0, BLOCK_D)
        dimension_mask = offsets_d < HEAD_DIM
        query_offsets = (
            anchor * stride_qa
            + query_head[:, None] * stride_qh
            + query_row[:, None] * stride_qr
            + offsets_d[None, :] * stride_qd
        )
        row_mask = valid[:, None] & dimension_mask[None, :]
        query = tl.load(query_ptr + query_offsets, mask=row_mask, other=0.0)

        running_max = tl.full((BLOCK_M,), -float("inf"), tl.float32)
        running_sum = tl.zeros((BLOCK_M,), tl.float32)
        accumulator = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        offsets_n = tl.arange(0, BLOCK_N)

        for token_begin in range(0, WINDOW, BLOCK_N):
            token_offsets = token_begin + offsets_n
            token_mask = token_offsets < window_length
            token_positions = window_start + token_offsets
            key_offsets = (
                source * stride_ks
                + kv_head * stride_kh
                + token_positions[:, None] * stride_kt
                + offsets_d[None, :] * stride_kd
            )
            keys = tl.load(
                key_ptr + key_offsets,
                mask=token_mask[:, None] & dimension_mask[None, :],
                other=0.0,
            )
            scores = tl.dot(query, tl.trans(keys), input_precision="ieee") * SCALE
            scores = tl.where(token_mask[None, :], scores, -float("inf"))

            block_max = tl.max(scores, axis=1)
            next_max = tl.maximum(running_max, block_max)
            previous_scale = tl.exp(running_max - next_max)
            probabilities = tl.exp(scores - next_max[:, None])
            probabilities = tl.where(token_mask[None, :], probabilities, 0.0)

            value_offsets = (
                source * stride_vs
                + kv_head * stride_vh
                + token_positions[:, None] * stride_vt
                + offsets_d[None, :] * stride_vd
            )
            values = tl.load(
                value_ptr + value_offsets,
                mask=token_mask[:, None] & dimension_mask[None, :],
                other=0.0,
            )
            accumulator = accumulator * previous_scale[:, None]
            accumulator += _weighted_dot(probabilities, values)
            running_sum = running_sum * previous_scale + tl.sum(
                probabilities,
                axis=1,
            )
            running_max = next_max

        output = accumulator / running_sum[:, None]
        output_offsets = row_id[:, None] * HEAD_DIM + offsets_d[None, :]
        tl.store(output_ptr + output_offsets, output, mask=row_mask)
        tl.store(lse_ptr + row_id, running_max + tl.log(running_sum), mask=valid)

    @triton.jit
    def _window_attention_bwd_dq_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        source_ptr,
        length_ptr,
        output_ptr,
        lse_ptr,
        grad_output_ptr,
        grad_lse_ptr,
        grad_query_ptr,
        stride_qa,
        stride_qh,
        stride_qr,
        stride_qd,
        stride_ks,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_vs,
        stride_vh,
        stride_vt,
        stride_vd,
        QUERY_HEADS: tl.constexpr,
        KV_HEADS: tl.constexpr,
        QUERY_ROWS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        WINDOW: tl.constexpr,
        SCALE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        tile = tl.program_id(0)
        anchor = tile // KV_HEADS
        kv_head = tile % KV_HEADS
        rows: tl.constexpr = (QUERY_HEADS // KV_HEADS) * QUERY_ROWS
        m = tl.arange(0, BLOCK_M)
        valid = m < rows
        row_id = tile * rows + m
        query_head = kv_head * (QUERY_HEADS // KV_HEADS) + m // QUERY_ROWS
        query_row = m % QUERY_ROWS

        source = tl.load(source_ptr + anchor)
        prefix_length = tl.load(length_ptr + anchor)
        window_start = tl.maximum(prefix_length - WINDOW, 0)
        window_length = prefix_length - window_start

        offsets_d = tl.arange(0, BLOCK_D)
        dimension_mask = offsets_d < HEAD_DIM
        query_offsets = (
            anchor * stride_qa
            + query_head[:, None] * stride_qh
            + query_row[:, None] * stride_qr
            + offsets_d[None, :] * stride_qd
        )
        row_mask = valid[:, None] & dimension_mask[None, :]
        query = tl.load(query_ptr + query_offsets, mask=row_mask, other=0.0)
        output_offsets = row_id[:, None] * HEAD_DIM + offsets_d[None, :]
        output = tl.load(output_ptr + output_offsets, mask=row_mask, other=0.0)
        grad_output = tl.load(
            grad_output_ptr + output_offsets,
            mask=row_mask,
            other=0.0,
        )
        logsumexp = tl.load(lse_ptr + row_id, mask=valid, other=0.0)
        grad_logsumexp = tl.load(grad_lse_ptr + row_id, mask=valid, other=0.0)
        output_dot = tl.sum(grad_output * output, axis=1)

        grad_query = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        offsets_n = tl.arange(0, BLOCK_N)
        for token_begin in range(0, WINDOW, BLOCK_N):
            token_offsets = token_begin + offsets_n
            token_mask = token_offsets < window_length
            token_positions = window_start + token_offsets
            key_offsets = (
                source * stride_ks
                + kv_head * stride_kh
                + token_positions[:, None] * stride_kt
                + offsets_d[None, :] * stride_kd
            )
            keys = tl.load(
                key_ptr + key_offsets,
                mask=token_mask[:, None] & dimension_mask[None, :],
                other=0.0,
            )
            scores = tl.dot(query, tl.trans(keys), input_precision="ieee") * SCALE
            probabilities = tl.exp(scores - logsumexp[:, None])
            probabilities = tl.where(token_mask[None, :], probabilities, 0.0)

            value_offsets = (
                source * stride_vs
                + kv_head * stride_vh
                + token_positions[:, None] * stride_vt
                + offsets_d[None, :] * stride_vd
            )
            values = tl.load(
                value_ptr + value_offsets,
                mask=token_mask[:, None] & dimension_mask[None, :],
                other=0.0,
            )
            value_dot = _weighted_dot(grad_output, tl.trans(values))
            score_gradient = probabilities * (
                value_dot - output_dot[:, None] + grad_logsumexp[:, None]
            )
            grad_query += _weighted_dot(score_gradient, keys) * SCALE

        tl.store(grad_query_ptr + output_offsets, grad_query, mask=row_mask)

    @triton.jit
    def _append_attention_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        base_ptr,
        base_lse_ptr,
        out_ptr,
        lse_ptr,
        stride_ka,
        stride_kh,
        stride_kt,
        stride_va,
        stride_vh,
        stride_vt,
        KV_HEADS: tl.constexpr,
        ROWS: tl.constexpr,
        TOKENS: tl.constexpr,
        DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SCALE: tl.constexpr,
        grad_out_ptr=None,
        grad_lse_ptr=None,
        dq_ptr=None,
        dk_ptr=None,
        dv_ptr=None,
        dbase_ptr=None,
        dbase_lse_ptr=None,
    ):
        # One KV head and all its query heads. The global key can have a
        # zero anchor stride, and global values can be in scan order.
        tile = tl.program_id(0)
        anchor = tile // KV_HEADS
        head = tile % KV_HEADS
        m = tl.arange(0, BLOCK_M)
        n = tl.arange(0, BLOCK_N)
        d = tl.arange(0, DIM)
        rows = tile * ROWS + m
        offsets = rows[:, None] * DIM + d[None, :]
        valid = m < ROWS
        q = tl.load(query_ptr + offsets, valid[:, None], 0.0)
        k = tl.load(
            key_ptr
            + anchor * stride_ka
            + head * stride_kh
            + n[:, None] * stride_kt
            + d[None, :],
            n[:, None] < TOKENS,
            0.0,
        )
        v = tl.load(
            value_ptr
            + anchor * stride_va
            + head * stride_vh
            + n[:, None] * stride_vt
            + d[None, :],
            n[:, None] < TOKENS,
            0.0,
        )
        base = tl.load(base_ptr + offsets, valid[:, None], 0.0)
        base_lse = tl.load(base_lse_ptr + rows, valid, 0.0)

        # Match the grouped read's BF16 matmuls and FP32 softmax. Keep
        # weights relative to the local maximum until after the value dot.
        scores = tl.dot(q, tl.trans(k)).to(q.dtype).to(tl.float32) * SCALE
        scores = tl.where(n[None, :] < TOKENS, scores, -float("inf"))
        maximum, argmax = tl.max(scores, axis=1, return_indices=True)
        weights = tl.exp(scores - maximum[:, None])
        weighted = tl.dot(weights.to(v.dtype), v).to(v.dtype).to(tl.float32)
        if grad_out_ptr is None:
            shift = tl.maximum(base_lse, maximum)
            old = tl.exp(base_lse - shift)
            new = tl.exp(maximum - shift)
            denom = old + new * tl.sum(weights, axis=1)
            out = (old[:, None] * base + new[:, None] * weighted) / denom[:, None]
            tl.store(out_ptr + offsets, out, valid[:, None])
            tl.store(lse_ptr + rows, shift + tl.log(denom), valid)
        else:
            out = tl.load(out_ptr + offsets, valid[:, None], 0.0)
            lse = tl.load(lse_ptr + rows, valid, 0.0)
            do = tl.load(grad_out_ptr + offsets, valid[:, None], 0.0)
            dlse = tl.load(grad_lse_ptr + rows, valid, 0.0)
            # dS_i = p_i * (<dO, V_i - O> + dLSE). The old source
            # contributes through both its output and its log-normalizer.
            delta = dlse - tl.sum(do * out, axis=1)
            old = tl.exp(base_lse - lse)
            new = tl.exp(maximum - lse)
            tl.store(dbase_ptr + offsets, old[:, None] * do, valid[:, None])
            tl.store(
                dbase_lse_ptr + rows, old * (tl.sum(do * base, axis=1) + delta), valid
            )
            dwv = (do * new[:, None]).to(v.dtype)
            dw = tl.dot(dwv, tl.trans(v)).to(v.dtype).to(tl.float32)
            # Differentiate the local max as in the grouped PyTorch read.
            # In real arithmetic this correction cancels, but the two BF16
            # products can round differently.
            dmax = new * tl.sum(do * weighted, axis=1) - tl.sum(weights * dw, axis=1)
            ds = weights * (dw + (new * delta)[:, None])
            ds += tl.where(n[None, :] == argmax[:, None], dmax[:, None], 0.0)
            ds = (ds * SCALE).to(q.dtype)
            kv_offsets = (tile * TOKENS + n[:, None]) * DIM + d[None, :]
            tl.store(dq_ptr + offsets, tl.dot(ds, k), valid[:, None])
            tl.store(dk_ptr + kv_offsets, tl.dot(tl.trans(ds), q), n[:, None] < TOKENS)
            tl.store(
                dv_ptr + kv_offsets,
                tl.dot(tl.trans(weights.to(v.dtype)), dwv),
                n[:, None] < TOKENS,
            )


class _AppendAttention(torch.autograd.Function):
    """Add one short, unmasked source to an FP32 (output, logsumexp) pair."""

    @staticmethod
    def forward(ctx, query, keys, values, base, base_lse):
        anchors, kv_heads, tokens, dim = keys.shape
        rows = query.size(1) // kv_heads * query.size(2)
        out = torch.empty_like(base)
        lse = torch.empty_like(base_lse)
        ctx.grid = (anchors * kv_heads,)
        ctx.options = {
            "KV_HEADS": kv_heads,
            "ROWS": rows,
            "TOKENS": tokens,
            "DIM": dim,
            "BLOCK_M": max(16, triton.next_power_of_2(rows)),
            "BLOCK_N": _MAX_SHORT_TOKENS,
            "SCALE": dim**-0.5,
            "num_warps": 2 if rows <= _MAX_SHORT_TOKENS else 4,
        }
        tensors = query, keys, values, base, base_lse, out, lse
        ctx.save_for_backward(*tensors)
        with torch.cuda.device(query.device):
            _append_attention_kernel[ctx.grid](
                *tensors,
                *keys.stride()[:3],
                *values.stride()[:3],
                **ctx.options,
            )
        return out, lse

    @staticmethod
    def backward(ctx, grad_out, grad_lse):
        tensors = ctx.saved_tensors
        query, keys, values, base, base_lse = tensors[:5]
        grads = tuple(
            torch.empty_like(t, memory_format=torch.contiguous_format)
            for t in (query, keys, values, base, base_lse)
        )
        with torch.cuda.device(query.device):
            _append_attention_kernel[ctx.grid](
                *tensors,
                *keys.stride()[:3],
                *values.stride()[:3],
                grad_out_ptr=grad_out.contiguous(),
                grad_lse_ptr=grad_lse.contiguous(),
                dq_ptr=grads[0],
                dk_ptr=grads[1],
                dv_ptr=grads[2],
                dbase_ptr=grads[3],
                dbase_lse_ptr=grads[4],
                **ctx.options,
            )
        return grads


def append_short_attention(
    query: torch.Tensor,
    global_keys: torch.Tensor,
    global_values: torch.Tensor,
    block_keys: torch.Tensor,
    block_values: torch.Tensor,
    window: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor | None:
    """Append the global slots and the unmasked draft block to the recent window.

    The window supplies contiguous FP32 (output, logsumexp) tensors. Return
    None for layouts that do not fit in one tile per anchor and KV head.
    """
    if (
        triton is None
        or not query.is_cuda
        or query.dtype != torch.bfloat16
        or query.ndim != _ATTENTION_RANK
        or not query.numel()
        or query.size(-1) != _TILE_HEAD_DIM
        or global_keys.shape != global_values.shape
        or block_keys.shape != block_values.shape
        or window[0].shape != query.shape
        or window[1].shape != query.shape[:-1]
        or not all(
            t.is_contiguous() and t.device == query.device and t.dtype == torch.float32
            for t in window
        )
    ):
        return None
    for tensor in (global_keys, global_values, block_keys, block_values):
        if (
            tensor.ndim != _ATTENTION_RANK
            or tensor.dtype != query.dtype
            or tensor.device != query.device
            or tensor.size(0) != query.size(0)
            or tensor.size(-1) != query.size(-1)
            or tensor.stride(-1) != 1
            or not 0 < tensor.size(2) <= _MAX_SHORT_TOKENS
            or not tensor.size(1)
            or query.size(1) % tensor.size(1)
            or query.size(1) // tensor.size(1) * query.size(2) > _MAX_GROUP_ROWS
        ):
            return None

    query = query.contiguous()
    state = _AppendAttention.apply(query, global_keys, global_values, *window)
    out, _ = _AppendAttention.apply(query, block_keys, block_values, *state)
    return out.to(query.dtype)


def _validate_inputs(  # noqa: C901
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    source_indices: torch.Tensor,
    prefix_lengths: torch.Tensor,
    window: int,
) -> None:
    if triton is None:
        raise RuntimeError("recent-window attention requires Triton")
    if not query.is_cuda:
        raise ValueError("recent-window attention requires CUDA tensors")
    if keys.device != query.device or values.device != query.device:
        raise ValueError("query and K/V must be on one CUDA device")
    if keys.shape != values.shape or keys.ndim != _ATTENTION_RANK:
        raise ValueError("K/V must be matching [sources, heads, tokens, dim]")
    if query.ndim != _ATTENTION_RANK:
        raise ValueError("query must be [anchors, heads, rows, dim]")
    anchors, query_heads, _, head_dim = query.shape
    if keys.shape[-1] != head_dim:
        raise ValueError("query and K/V head dimensions must match")
    if query_heads % keys.shape[1]:
        raise ValueError("query heads must be divisible by K/V heads")
    if query.dtype != keys.dtype or keys.dtype != values.dtype:
        raise ValueError("query and K/V must use one dtype")
    if query.dtype not in {torch.bfloat16, torch.float16, torch.float32}:
        raise ValueError("recent-window attention supports bf16, fp16 and fp32")
    if source_indices.shape != (anchors,) or prefix_lengths.shape != (anchors,):
        raise ValueError("source indices and lengths must have one row per anchor")
    if source_indices.device != query.device or prefix_lengths.device != query.device:
        raise ValueError("index metadata must be on the query device")
    if source_indices.dtype not in {torch.int32, torch.int64}:
        raise ValueError("source indices must be integral")
    if prefix_lengths.dtype not in {torch.int32, torch.int64}:
        raise ValueError("prefix lengths must be integral")
    if window <= 0:
        raise ValueError("window must be positive")
    if window % _BLOCK_N:
        raise ValueError(f"window must be a multiple of {_BLOCK_N}")
    # Keep validation on the CUDA stream.  Converting either reduction to a
    # Python bool would synchronize every selected draft layer with the host.
    torch._assert_async(  # noqa: SLF001
        torch.all((source_indices >= 0) & (source_indices < keys.shape[0])),
        "source index is out of range",
    )
    torch._assert_async(  # noqa: SLF001
        torch.all((prefix_lengths > 0) & (prefix_lengths <= keys.shape[-2])),
        "prefix length is out of range",
    )


def _window_warps(rows: int, head_dim: int) -> int:
    return 2 if rows <= _MAX_GROUP_ROWS and head_dim <= _TILE_HEAD_DIM else 4


class _RecentWindowAttention(torch.autograd.Function):
    """Autograd wrapper for the recent-window kernels.

    Target K/V are frozen by the caller, so backward returns only the query
    gradient. ``output`` and ``logsumexp`` stay in FP32 for the softmax merge.
    """

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        source_indices: torch.Tensor,
        prefix_lengths: torch.Tensor,
        window: int,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _validate_inputs(
            query,
            keys,
            values,
            source_indices,
            prefix_lengths,
            window,
        )
        anchors, query_heads, query_rows, head_dim = query.shape
        output = torch.empty(query.shape, device=query.device, dtype=torch.float32)
        logsumexp = torch.empty(
            (anchors, query_heads, query_rows),
            device=query.device,
            dtype=torch.float32,
        )
        block_d = max(16, triton.next_power_of_2(head_dim))
        rows = query_heads // keys.shape[1] * query_rows
        grid = (anchors * keys.shape[1],)
        with torch.cuda.device(query.device):
            _window_attention_fwd_kernel[grid](
                query,
                keys,
                values,
                source_indices,
                prefix_lengths,
                output,
                logsumexp,
                *query.stride(),
                *keys.stride(),
                *values.stride(),
                QUERY_HEADS=query_heads,
                KV_HEADS=keys.shape[1],
                QUERY_ROWS=query_rows,
                HEAD_DIM=head_dim,
                WINDOW=window,
                SCALE=scale,
                BLOCK_M=max(16, triton.next_power_of_2(rows)),
                BLOCK_D=block_d,
                BLOCK_N=_BLOCK_N,
                num_warps=_window_warps(rows, head_dim),
                num_stages=2,
            )
        ctx.save_for_backward(
            query,
            keys,
            values,
            source_indices,
            prefix_lengths,
            output,
            logsumexp,
        )
        ctx.window = int(window)
        ctx.scale = float(scale)
        return output, logsumexp

    @staticmethod
    def backward(
        ctx,
        grad_output: torch.Tensor | None,
        grad_logsumexp: torch.Tensor | None,
    ):
        (
            query,
            keys,
            values,
            source_indices,
            prefix_lengths,
            output,
            logsumexp,
        ) = ctx.saved_tensors
        if grad_output is None:
            grad_output = torch.zeros_like(output)
        else:
            grad_output = grad_output.contiguous()
        if grad_logsumexp is None:
            grad_logsumexp = torch.zeros_like(logsumexp)
        else:
            grad_logsumexp = grad_logsumexp.contiguous()
        grad_query = torch.empty_like(query, memory_format=torch.contiguous_format)
        anchors, query_heads, query_rows, head_dim = query.shape
        block_d = max(16, triton.next_power_of_2(head_dim))
        rows = query_heads // keys.shape[1] * query_rows
        grid = (anchors * keys.shape[1],)
        with torch.cuda.device(query.device):
            _window_attention_bwd_dq_kernel[grid](
                query,
                keys,
                values,
                source_indices,
                prefix_lengths,
                output,
                logsumexp,
                grad_output,
                grad_logsumexp,
                grad_query,
                *query.stride(),
                *keys.stride(),
                *values.stride(),
                QUERY_HEADS=query_heads,
                KV_HEADS=keys.shape[1],
                QUERY_ROWS=query_rows,
                HEAD_DIM=head_dim,
                WINDOW=ctx.window,
                SCALE=ctx.scale,
                BLOCK_M=max(16, triton.next_power_of_2(rows)),
                BLOCK_D=block_d,
                BLOCK_N=_BLOCK_N,
                num_warps=_window_warps(rows, head_dim),
                num_stages=2,
            )
        return (
            grad_query,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def recent_window_attention(
    *,
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    source_indices: torch.Tensor,
    prefix_lengths: torch.Tensor,
    window: int,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attend to the last ``window`` target rows before each anchor.

    Args:
        query: ``[anchors, query_heads, query_rows, head_dim]``.
        keys/values: ``[sources, kv_heads, tokens, head_dim]``.
        source_indices: source sequence of every anchor.
        prefix_lengths: number of visible target tokens for every anchor.

    Returns:
        A pair ``(output, natural_logsumexp)`` in FP32.
    """

    if scale is None:
        scale = query.shape[-1] ** -0.5
    if window <= 0:
        raise ValueError("window must be positive")
    if not query.is_cuda or triton is None or window % _BLOCK_N:
        # Gather only visible window rows, retaining GQA sharing across heads.
        # Recompute in backward to avoid saving a K/V copy for every anchor.
        width = min(window, keys.size(2))
        positions = prefix_lengths[:, None] - torch.arange(
            width, 0, -1, device=query.device
        )
        visible = positions >= 0
        if not visible.any(-1).all():
            raise ValueError("every anchor needs a visible prefix")

        def read(q):
            dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
            index = (source_indices[:, None], positions.clamp_min(0))
            k = keys.detach().transpose(1, 2)[index].transpose(1, 2)
            v = values.detach().transpose(1, 2)[index].transpose(1, 2)
            grouped = q.unflatten(1, (keys.size(1), -1)).flatten(2, 3)
            scores = (grouped @ k.transpose(-1, -2)).to(dtype) * scale
            scores = scores.masked_fill(~visible[:, None, None, :], -torch.inf)
            out = scores.softmax(-1).to(v.dtype) @ v
            return out.to(dtype).reshape_as(q), scores.logsumexp(-1).reshape(
                q.shape[:-1]
            )

        return checkpoint(read, query, use_reentrant=False)
    return _RecentWindowAttention.apply(
        query,
        keys.detach(),
        values.detach(),
        source_indices,
        prefix_lengths,
        int(window),
        float(scale),
    )


__all__ = ["append_short_attention", "recent_window_attention"]
