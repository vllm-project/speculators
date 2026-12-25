"""FP32 optimizer safeguards for CPU-offloaded native MTP training."""

import torch
from torch import distributed
from torch.distributed.tensor import DTensor, Shard


@torch.no_grad()
def clip_cpu_sharded_grad_norm_(parameters, max_norm, collective_device):
    gradients = []
    squared_norm = torch.zeros((), dtype=torch.float32)
    for parameter in parameters:
        if parameter.grad is None:
            continue
        gradient = parameter.grad
        if not isinstance(gradient, DTensor) or not all(
            isinstance(placement, Shard) for placement in gradient.placements
        ):
            raise ValueError(
                "CPU clipping requires exclusively sharded DTensor gradients"
            )
        local = gradient.to_local()
        if local.device.type != "cpu" or local.dtype != torch.float32:
            raise ValueError("CPU clipping requires FP32 CPU gradients")
        gradients.append(local)
        squared_norm.add_(torch.linalg.vector_norm(local).square())
    squared_norm = squared_norm.to(collective_device)
    distributed.all_reduce(squared_norm, op=distributed.ReduceOp.SUM)
    norm = squared_norm.sqrt()
    if not torch.isfinite(norm):
        raise FloatingPointError("Nonfinite global gradient norm")
    coefficient = (max_norm / (norm + 1e-6)).clamp(max=1.0).cpu()
    for gradient in gradients:
        gradient.mul_(coefficient)
    return norm


@torch.no_grad()
def clip_dtensor_grad_norm_(parameters, max_norm, collective_device):
    """Clip FSDP/EP gradients without stacking DTensor scalars.

    ``torch.nn.utils.clip_grad_norm_`` asks DTensor to stack per-parameter
    norms.  EP uses both a 2-rank DP mesh and an 8-rank shared mesh, so that
    operation has incompatible DeviceMesh metadata.  Compute norms from each
    parameter's local shard as ordinary tensors, then perform one scalar
    world reduction and scale the local shards in place.
    """
    local_grads = []
    squared_norm = torch.zeros((), dtype=torch.float32, device=collective_device)
    for parameter in parameters:
        gradient = parameter.grad
        if gradient is None:
            continue
        local = gradient.to_local() if isinstance(gradient, DTensor) else gradient
        if local.device.type == "cpu":
            local_norm = (
                torch.linalg.vector_norm(local.float()).square().to(collective_device)
            )
        else:
            local_norm = torch.linalg.vector_norm(local.float()).square()
            if local_norm.device != collective_device:
                local_norm = local_norm.to(collective_device)
        squared_norm.add_(local_norm)
        local_grads.append(local)
    distributed.all_reduce(squared_norm, op=distributed.ReduceOp.SUM)
    norm = squared_norm.sqrt()
    if not torch.isfinite(norm):
        raise FloatingPointError("Nonfinite global gradient norm")
    coefficient = (max_norm / (norm + 1e-6)).clamp(max=1.0)
    for local in local_grads:
        local.mul_(coefficient.to(local.device, dtype=local.dtype))
    return norm


def validate_optimizer_precision(optimizer):
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            if parameter.dtype != torch.float32:
                raise ValueError("AdamW requires FP32 master parameters")
            state = optimizer.state.get(parameter, {})
            for name in ("exp_avg", "exp_avg_sq"):
                if name in state and state[name].dtype != torch.float32:
                    raise ValueError(f"AdamW {name} must use FP32")


def gather_for_export(tensor, collective_device):
    if isinstance(tensor, DTensor):
        if tensor.to_local().device.type == "cpu":
            tensor = tensor.to(collective_device)
        return tensor.full_tensor()
    return tensor
