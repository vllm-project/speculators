"""Use token-major storage for both FlashAttention and its gradient buffers."""

import json
import os
import time
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

BACKWARD_HEAD_CHUNK = 0
TRACE_DIRECTORY = None


def trace_memory(event, length, first_head=None):
    if TRACE_DIRECTORY is None:
        return
    free, total = torch.npu.mem_get_info()
    record = {
        "event": event,
        "rank": int(os.environ.get("RANK", "0")),
        "time": time.time(),
        "length": length,
        "first_head": first_head,
        "allocated_gib": torch.npu.memory_allocated() / 1024**3,
        "reserved_gib": torch.npu.memory_reserved() / 1024**3,
        "device_free_gib": free / 1024**3,
        "peak_allocated_gib": torch.npu.max_memory_allocated() / 1024**3,
    }
    path = Path(TRACE_DIRECTORY) / f"attention-memory-rank{record['rank']}.jsonl"
    with path.open("a") as stream:
        stream.write(json.dumps(record) + "\n")


def npu_forward(query, key, value, mask, scale):
    return torch.ops.npu.npu_fusion_attention(
        query,
        key,
        value,
        query.size(2),
        "BSND",
        atten_mask=mask,
        scale=scale,
        keep_prob=1.0,
    )[:3]


def npu_backward(query, key, value, grad, mask, maximum, total, output, scale):
    return torch.ops.npu.npu_fusion_attention_grad(
        query,
        key,
        value,
        grad,
        query.size(2),
        "BSND",
        atten_mask=mask,
        softmax_max=maximum,
        softmax_sum=total,
        attention_in=output,
        scale_value=scale,
        keep_prob=1.0,
    )[:3]


def accumulate_kv(grad_k, grad_v, dk, dv, stop):
    grad_k[:, :stop].add_(dk)
    grad_v[:, :stop].add_(dv)


class StatsPrefixAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query,
        key,
        value,
        indices,
        chunk_size,
        build_mask,
        scale,
        replay,
        keep_stats=True,
    ):
        # The all-to-all already stores the incoming tensors in token-major order.
        query, key, value = (tensor.transpose(1, 2) for tensor in (query, key, value))
        packet = replay.load() if replay is not None else None
        if packet is None:
            length = query.size(1)
            output = query.new_empty((*query.shape[:-1], value.size(-1)))
            statistics = []
            for start in range(0, length, chunk_size):
                stop = min(start + chunk_size, length)
                q = query[:, start:stop]
                mask = ~build_mask(indices[:, start:stop], q.transpose(1, 2), stop)
                chunk, maximum, total = npu_forward(
                    q,
                    key[:, :stop],
                    value[:, :stop],
                    mask,
                    scale,
                )
                output[:, start:stop].copy_(chunk)
                if keep_stats:
                    statistics.append((maximum, total))
            packet = (output.detach(), statistics) if keep_stats else None
            if replay is not None:
                replay.save(packet)
        else:
            output = packet[0].detach()
        ctx.save_for_backward(query, key, value, indices)
        ctx.packet = packet
        ctx.chunk_size = chunk_size
        ctx.build_mask = build_mask
        ctx.scale = scale
        return output.transpose(1, 2)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        query, key, value, indices = ctx.saved_tensors
        packet = ctx.packet
        ctx.packet = None
        grad_output = grad_output.transpose(1, 2)
        grad_q = query.new_empty(query.shape)
        grad_k = key.new_zeros(key.shape)
        grad_v = value.new_zeros(value.shape)
        length = query.size(1)
        # Same order and BF16 destination as the head-major reference.
        tiles = (length + ctx.chunk_size - 1) // ctx.chunk_size
        for tile in range(tiles - 1, -1, -1):
            start = tile * ctx.chunk_size
            stop = min(start + ctx.chunk_size, length)
            section = slice(start, stop)
            q = query[:, section]
            mask = ~ctx.build_mask(indices[:, section], q.transpose(1, 2), stop)
            k, v = key[:, :stop], value[:, :stop]
            if packet is None:
                output, maximum, total = npu_forward(q, k, v, mask, ctx.scale)
            else:
                saved_output, statistics = packet
                output = saved_output[:, section]
                maximum, total = statistics[tile]
            head_chunk = BACKWARD_HEAD_CHUNK or query.size(2)
            for first_head in range(0, query.size(2), head_chunk):
                heads = slice(first_head, min(first_head + head_chunk, query.size(2)))
                if tile == tiles - 1:
                    trace_memory("before-largest-prefix-backward", length, first_head)
                dq, dk, dv = npu_backward(
                    q[:, :, heads],
                    k[:, :, heads],
                    v[:, :, heads],
                    grad_output[:, section, heads],
                    mask,
                    maximum[:, heads],
                    total[:, heads],
                    output[:, :, heads],
                    ctx.scale,
                )
                if tile == tiles - 1:
                    trace_memory("after-largest-prefix-backward", length, first_head)
                grad_q[:, section, heads].copy_(dq)
                grad_k[:, :stop, heads].add_(dk)
                grad_v[:, :stop, heads].add_(dv)
                del dq, dk, dv
        return (
            grad_q.transpose(1, 2),
            grad_k.transpose(1, 2),
            grad_v.transpose(1, 2),
            None,
            None,
            None,
            None,
            None,
            None,
        )
