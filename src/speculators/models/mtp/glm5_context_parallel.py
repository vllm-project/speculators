"""Context-parallel layouts and their differentiable rank exchange."""

import torch
from torch import distributed
from torch.nn import functional


class UnevenAllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor, send_counts, receive_counts, process_group):
        ctx.send_counts = send_counts
        ctx.receive_counts = receive_counts
        ctx.process_group = process_group
        output = tensor.new_empty((sum(receive_counts), *tensor.shape[1:]))
        distributed.all_to_all_single(
            output,
            tensor.contiguous(),
            output_split_sizes=receive_counts,
            input_split_sizes=send_counts,
            group=process_group,
        )
        return output

    @staticmethod
    def backward(ctx, gradient):
        output = gradient.new_empty((sum(ctx.send_counts), *gradient.shape[1:]))
        distributed.all_to_all_single(
            output,
            gradient.contiguous(),
            output_split_sizes=ctx.send_counts,
            input_split_sizes=ctx.receive_counts,
            group=ctx.process_group,
        )
        return output, None, None, None


def context_shard_sizes(length, size):
    base, remainder = divmod(length, size)
    return [base + (rank < remainder) for rank in range(size)]


def gather_context(tensor, sizes, group):
    local_length = tensor.shape[1]
    max_length = max(sizes)
    padded = functional.pad(tensor, (0, 0, 0, max_length - local_length)).contiguous()
    gathered = [torch.empty_like(padded) for _ in sizes]
    distributed.all_gather(gathered, padded, group=group)
    return torch.cat(
        [part[:, :length] for part, length in zip(gathered, sizes, strict=True)],
        dim=1,
    )


def sequence_to_heads(tensor, sizes, group):
    _, heads, local_length, width = tensor.shape
    local_heads = heads // len(sizes)
    send = (
        tensor[0].transpose(0, 1).reshape(local_length, len(sizes), local_heads, width)
    )
    send = send.transpose(0, 1).flatten(0, 1).contiguous()
    result = UnevenAllToAll.apply(send, [local_length] * len(sizes), sizes, group)
    return result.transpose(0, 1).unsqueeze(0)


def heads_to_sequence(tensor, sizes, rank, group):
    _, heads, _, width = tensor.shape
    local_length = sizes[rank]
    send = tensor[0].transpose(0, 1).contiguous()
    result = UnevenAllToAll.apply(send, sizes, [local_length] * len(sizes), group)
    return (
        result.reshape(len(sizes), local_length, heads, width)
        .transpose(0, 1)
        .reshape(1, local_length, heads * len(sizes) * width)
    )
