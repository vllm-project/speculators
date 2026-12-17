"""FlashAttention backward using forward statistics and checkpoint replay."""

from contextlib import contextmanager

import torch
from torch.autograd.function import once_differentiable


class AttentionReplay:
    """Keep one output/statistics packet per document across checkpoint replay."""

    def __init__(self):
        self.packets = []
        self.is_replaying = False
        self.cursor = 0

    @contextmanager
    def context(self, replay):
        previous = self.is_replaying
        self.is_replaying = replay
        self.cursor = 0
        try:
            yield
        finally:
            self.is_replaying = previous

    def contexts(self):
        return self.context(False), self.context(True)

    def load(self):
        if not self.is_replaying:
            return None
        packet = self.packets[self.cursor]
        self.cursor += 1
        return packet

    def save(self, packet):
        if not self.is_replaying:
            self.packets.append(packet)


def npu_forward(query, key, value, mask, scale):
    return torch.ops.npu.npu_fusion_attention(
        query,
        key,
        value,
        query.size(1),
        "BNSD",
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
        query.size(1),
        "BNSD",
        atten_mask=mask,
        softmax_max=maximum,
        softmax_sum=total,
        attention_in=output,
        scale_value=scale,
        keep_prob=1.0,
    )[:3]


def accumulate_kv(grad_k, grad_v, dk, dv, stop):
    grad_k[:, :, :stop].add_(dk)
    grad_v[:, :, :stop].add_(dv)


class StatsPrefixAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, indices, chunk_size, build_mask, scale, replay):
        packet = replay.load() if replay is not None else None
        if packet is None:
            length = query.size(2)
            output = query.new_empty((*query.shape[:-1], value.size(-1)))
            statistics = []
            for start in range(0, length, chunk_size):
                stop = min(start + chunk_size, length)
                q = query[:, :, start:stop]
                mask = ~build_mask(indices[:, start:stop], q, stop)
                chunk, maximum, total = npu_forward(
                    q,
                    key[:, :, :stop],
                    value[:, :, :stop],
                    mask,
                    scale,
                )
                output[:, :, start:stop].copy_(chunk)
                statistics.append((maximum, total))
            packet = (output.detach(), statistics)
            if replay is not None:
                replay.save(packet)
        else:
            output = packet[0].detach()
        # The checkpoint recomputes Q/K/V. Output and statistics stay resident,
        # independently of its saved-tensor hooks, and are reused on replay.
        ctx.save_for_backward(query, key, value, indices)
        ctx.packet = packet
        ctx.chunk_size = chunk_size
        ctx.build_mask = build_mask
        ctx.scale = scale
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        query, key, value, indices = ctx.saved_tensors
        output, statistics = ctx.packet
        ctx.packet = None
        grad_q = torch.empty_like(query, memory_format=torch.contiguous_format)
        grad_k = torch.zeros_like(key, memory_format=torch.contiguous_format)
        grad_v = torch.zeros_like(value, memory_format=torch.contiguous_format)
        length = query.size(2)
        for tile in range(len(statistics) - 1, -1, -1):
            start = tile * ctx.chunk_size
            stop = min(start + ctx.chunk_size, length)
            section = slice(start, stop)
            q = query[:, :, section]
            mask = ~ctx.build_mask(indices[:, section], q, stop)
            maximum, total = statistics[tile]
            dq, dk, dv = npu_backward(
                q,
                key[:, :, :stop],
                value[:, :, :stop],
                grad_output[:, :, section],
                mask,
                maximum,
                total,
                output[:, :, section],
                ctx.scale,
            )
            grad_q[:, :, section].copy_(dq)
            accumulate_kv(grad_k, grad_v, dk, dv, stop)
            del dq, dk, dv
        return grad_q, grad_k, grad_v, None, None, None, None, None
