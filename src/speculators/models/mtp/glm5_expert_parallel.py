"""Differentiable token exchange for partitioned GLM MTP experts."""

import torch
from torch import distributed
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint

from .glm5_context_parallel import UnevenAllToAll

TOKEN_MATRIX_NDIM = 2


@torch.no_grad()
def normalize_expert_gradients_(parameters, expert_parallel_size: int) -> None:
    """Match the world-size averaging used for shared FSDP parameters.

    Dispatch backward sums contributions from all ranks in the EP group.
    FSDP only averages expert gradients across replicas of the same owner.
    """
    if expert_parallel_size == 1:
        return
    for parameter in parameters:
        gradient = parameter.grad
        if gradient is not None:
            local = gradient.to_local() if isinstance(gradient, DTensor) else gradient
            local.div_(expert_parallel_size)


def expert_partition(num_experts, parallel_size, parallel_rank, group_size):
    if parallel_size < 1 or num_experts % parallel_size:
        raise ValueError("Expert count must be divisible by expert parallel size")
    if not 0 <= parallel_rank < parallel_size:
        raise ValueError("Invalid expert parallel rank")
    count = num_experts // parallel_size
    if group_size < 1 or count % group_size:
        raise ValueError("Experts per rank must be divisible by expert group size")
    return parallel_rank * count, (parallel_rank + 1) * count


def dispatch_experts(
    flat, weights, selected, groups, num_experts, process_group, recompute=False
):
    parallel_size = distributed.get_world_size(process_group)
    parallel_rank = distributed.get_rank(process_group)
    if num_experts % parallel_size:
        raise ValueError("Expert count must be divisible by expert parallel size")
    if selected.ndim != TOKEN_MATRIX_NDIM or weights.shape != selected.shape:
        raise ValueError("Expected matching token-by-topk routes and weights")
    if flat.ndim != TOKEN_MATRIX_NDIM or flat.shape[0] != selected.shape[0]:
        raise ValueError("Token and route dimensions do not match")
    experts_per_rank = num_experts // parallel_size
    flattened_experts = selected.reshape(-1)
    order = torch.argsort(flattened_experts, stable=True)
    sorted_experts = flattened_experts[order]
    token_indices = torch.div(order, selected.shape[1], rounding_mode="floor")
    owners = torch.div(sorted_experts, experts_per_rank, rounding_mode="floor")
    send_sizes = torch.bincount(owners, minlength=parallel_size)
    receive_sizes = torch.empty_like(send_sizes)
    distributed.all_to_all_single(receive_sizes, send_sizes, group=process_group)
    send_counts = send_sizes.cpu().tolist()
    receive_counts = receive_sizes.cpu().tolist()
    received = UnevenAllToAll.apply(
        flat[token_indices], send_counts, receive_counts, process_group
    )
    received_experts = sorted_experts.new_empty(sum(receive_counts))
    distributed.all_to_all_single(
        received_experts,
        sorted_experts.contiguous(),
        output_split_sizes=receive_counts,
        input_split_sizes=send_counts,
        group=process_group,
    )
    local_order = torch.argsort(received_experts, stable=True)
    local_input = received[local_order]
    local_counts = (
        torch.bincount(received_experts, minlength=num_experts).cpu().tolist()
    )
    first_expert = parallel_rank * experts_per_rank
    last_expert = first_expert + experts_per_rank
    if sum(local_counts[first_expert:last_expert]) != received.shape[0]:
        raise RuntimeError("Received tokens routed to an unowned expert")
    outputs = []
    offset = 0
    owned_ids = []
    for group in groups:
        expert_ids = [int(name) for name in group.experts]
        owned_ids.extend(expert_ids)
        counts = [local_counts[expert_id] for expert_id in expert_ids]
        size = sum(counts)
        section = local_input[offset : offset + size]
        if recompute and torch.is_grad_enabled():
            result = checkpoint(
                group, section, expert_counts=counts, use_reentrant=False
            )
        else:
            result = group(section, expert_counts=counts)
        outputs.append(result)
        offset += size
    if owned_ids != list(range(first_expert, last_expert)):
        raise ValueError("Expert groups must cover the owned interval in order")
    if offset != received.shape[0]:
        raise RuntimeError("Expert dispatch did not consume all received tokens")
    processed = torch.cat(outputs, dim=0)
    inverse = torch.empty_like(local_order)
    inverse.scatter_(
        0, local_order, torch.arange(local_order.numel(), device=local_order.device)
    )
    returned = UnevenAllToAll.apply(
        processed[inverse], receive_counts, send_counts, process_group
    )
    contributions = returned * weights.reshape(-1)[order, None].to(flat.dtype)
    return torch.zeros_like(flat).index_add(0, token_indices, contributions)
