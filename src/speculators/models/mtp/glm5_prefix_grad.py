"""Accumulate prefix attention gradients without per-chunk full-length tensors."""

import torch
from torch.autograd.function import once_differentiable


class PrefixAttention(torch.autograd.Function):
    """Recompute each query chunk and accumulate directly into full Q/K/V grads."""

    @staticmethod
    def forward(ctx, query, key, value, indices, chunk_size, attend):
        length = query.size(2)
        out = query.new_empty((*query.shape[:-1], value.size(-1)))
        for start in range(0, length, chunk_size):
            stop = min(start + chunk_size, length)
            chunk = attend(
                query[:, :, start:stop],
                key[:, :, :stop],
                value[:, :, :stop],
                indices[:, start:stop],
            )
            out[:, :, start:stop].copy_(chunk)
        ctx.save_for_backward(query, key, value, indices)
        ctx.chunk_size = chunk_size
        ctx.attend = attend
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        query, key, value, indices = ctx.saved_tensors
        grad_q = torch.empty_like(query, memory_format=torch.contiguous_format)
        grad_k = torch.zeros_like(key, memory_format=torch.contiguous_format)
        grad_v = torch.zeros_like(value, memory_format=torch.contiguous_format)
        length = query.size(2)
        chunk_size = ctx.chunk_size

        def local_gradients(start, stop):
            # Detach these views so their SliceBackward cannot allocate a
            # full-length gradient for every query chunk.
            q = query[:, :, start:stop].detach().requires_grad_()
            k = key[:, :, :stop].detach().requires_grad_()
            v = value[:, :, :stop].detach().requires_grad_()
            with torch.enable_grad():
                chunk = ctx.attend(q, k, v, indices[:, start:stop])
                return torch.autograd.grad(
                    chunk, (q, k, v), grad_output[:, :, start:stop]
                )

        # Reverse chunk order matches the baseline's gradient traversal.
        for start in range((length - 1) // chunk_size * chunk_size, -1, -chunk_size):
            stop = min(start + chunk_size, length)
            dq, dk, dv = local_gradients(start, stop)
            grad_q[:, :, start:stop].copy_(dq)
            grad_k[:, :, :stop].add_(dk)
            grad_v[:, :, :stop].add_(dv)
            del dq, dk, dv
        return grad_q, grad_k, grad_v, None, None, None
