"""Distribute whole-matrix Newton-Schulz work across synchronized DDP replicas."""

from collections import deque
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor
from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz
from torch.optim.optimizer import _to_scalar

# Bound the number of full BF16 matrices waiting on a broadcast.
_MAX_PENDING = 8


def _owners(params: list[Tensor], world_size: int) -> list[int]:
    """Balance two rectangular products and one square product per iteration."""
    costs = []
    for param in params:
        m, n = sorted(param.shape)
        costs.append(m * m * (2 * n + m))
    loads = [0] * world_size
    owners = [0] * len(params)
    for index in sorted(range(len(params)), key=costs.__getitem__, reverse=True):
        owner = min(range(world_size), key=loads.__getitem__)
        owners[index] = owner
        loads[owner] += costs[index]
    return owners


class Muon(torch.optim.Muon):
    """Keep native Muon state on each replica and broadcast orthogonalized updates.

    Requires the same parameter order and synchronized gradients across the DDP
    process group. Ownership is transient so checkpoints can change world size.
    """

    def __init__(self, params, *, process_group: dist.ProcessGroup, **kwargs):
        super().__init__(params, **kwargs)
        self.process_group = process_group

    @torch.no_grad()
    def step(self, closure=None):
        world_size = dist.get_world_size(self.process_group)
        # Torch can normalize the BF16 momentum buffer in place without Nesterov.
        # Running that only on the owner would leave inconsistent replica state.
        if world_size == 1 or any(
            not group["nesterov"]
            and any(p.dtype == torch.bfloat16 for p in group["params"])
            for group in self.param_groups
        ):
            return super().step(closure)

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # A different set of missing gradients would reorder the collectives.
        # Check every group before mutating any optimizer state.
        parameters = [p for group in self.param_groups for p in group["params"]]
        if not parameters:
            return loss
        present = torch.tensor(
            [p.grad is not None for p in parameters],
            dtype=torch.int32,
            device=parameters[0].device,
        )
        dist.all_reduce(present, group=self.process_group)
        if ((present != 0) & (present != world_size)).any().item():
            raise RuntimeError(
                "DDP Muon requires matching gradient presence across ranks"
            )

        for group in self.param_groups:
            params: list[Tensor] = []
            grads: list[Tensor] = []
            buffers: list[Tensor] = []
            if self._init_group(group, params, grads, buffers):
                raise ValueError("Complex parameters are not supported")
            self._step_group(group, params, grads, buffers, world_size)
        return loss

    def _step_group(
        self,
        group: dict[str, Any],
        params: list[Tensor],
        grads: list[Tensor],
        buffers: list[Tensor],
        world_size: int,
    ) -> None:
        rank = dist.get_rank(self.process_group)
        lr = _to_scalar(group["lr"])
        momentum = group["momentum"]
        pending: deque[tuple[Tensor, Tensor, dist.Work]] = deque()

        def finish_oldest() -> None:
            param, update, work = pending.popleft()
            work.wait()
            scale = _adjust_lr(lr, group["adjust_lr_fn"], param.shape)
            param.mul_(1 - lr * group["weight_decay"])
            param.add_(update, alpha=-scale)

        owners = _owners(params, world_size)
        for owner, param, grad, buffer in zip(
            owners, params, grads, buffers, strict=True
        ):
            buffer.lerp_(grad, 1 - momentum)
            if owner == rank:
                direction = grad.lerp(buffer, momentum) if group["nesterov"] else buffer
                update = _zeropower_via_newtonschulz(
                    direction, group["ns_coefficients"], group["ns_steps"], group["eps"]
                ).contiguous()
            else:
                update = torch.empty(
                    param.shape, device=param.device, dtype=torch.bfloat16
                )

            work = dist.broadcast(
                update, group_src=owner, group=self.process_group, async_op=True
            )
            pending.append((param, update, work))
            if len(pending) >= _MAX_PENDING:
                finish_oldest()

        while pending:
            finish_oldest()
