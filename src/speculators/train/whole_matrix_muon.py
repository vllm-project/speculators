"""Muon that orthogonalizes row-sharded matrices whole, each on one rank.

``torch.optim.Muon`` runs Newton-Schulz on FSDP2's row-sharded ``DTensor`` parameters
through DTensor's generic matmul rules, which move rows between ranks inside the
iterations and make the update depend on the world size. Here each matrix's rows go to
one owner rank, which runs :func:`~speculators.train.muon.zeropower_via_newtonschulz`
on the whole matrix and sends the result's rows back; local momentum and weight updates
use the fused Triton kernels when eligible.
"""

from collections import defaultdict
from typing import Any, cast

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard
from torch.optim._muon import _adjust_lr
from torch.optim.optimizer import _to_scalar

from speculators.train.muon import (
    _apply_update,
    _fusable,
    _momentum_update,
    _step_group,
    zeropower_via_newtonschulz,
)

__all__ = ["Muon"]


class Muon(torch.optim.Muon):
    """``torch.optim.Muon`` that updates row-sharded matrices as unsharded ones.

    Each rank gathers at most one whole matrix at a time and runs
    :func:`~speculators.train.muon.zeropower_via_newtonschulz` on it; local
    momentum and weight updates use the fused Triton kernels when eligible.
    Parameters that are not ``Shard(0)`` ``DTensor``s take
    :class:`~speculators.train.muon.Muon`'s update, and the state layout is
    ``torch.optim.Muon``'s, so checkpoints load into either.
    """

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params: list[Tensor] = []
            grads: list[Tensor] = []
            buffers: list[Tensor] = []
            if self._init_group(group, params, grads, buffers):
                raise ValueError("Complex parameters are not supported")
            by_mesh = _row_sharded_by_mesh(params)
            sharded = {i for indices in by_mesh.values() for i in indices}
            rest = [i for i in range(len(params)) if i not in sharded]
            _step_group(
                group,
                [params[i] for i in rest],
                [grads[i] for i in rest],
                [buffers[i] for i in rest],
            )
            for mesh, indices in by_mesh.items():
                _sharded_muon(
                    mesh,
                    [params[i].shape for i in indices],
                    _local_rows(params, indices),
                    _local_rows(grads, indices),
                    _local_rows(buffers, indices),
                    group,
                )
        return loss


def _row_sharded_by_mesh(params: list[Tensor]) -> dict[DeviceMesh, list[int]]:
    """Indices of the parameters sharded by rows over a 1D mesh, per mesh."""
    by_mesh: dict[DeviceMesh, list[int]] = defaultdict(list)
    for i, param in enumerate(params):
        if isinstance(param, DTensor) and param.placements == (Shard(0),):
            by_mesh[param.device_mesh].append(i)
    return by_mesh


def _local_rows(tensors: list[Tensor], indices: list[int]) -> list[Tensor]:
    """This rank's rows of the given row-sharded ``DTensor``s."""
    return [cast("DTensor", tensors[i]).to_local() for i in indices]


def _sharded_muon(
    mesh: DeviceMesh,
    shapes: list[torch.Size],
    params: list[Tensor],
    grads: list[Tensor],
    buffers: list[Tensor],
    group: dict[str, Any],
) -> None:
    """Muon momentum and weight updates on local rows, Newton-Schulz whole."""
    scalar_lr = _to_scalar(group["lr"])
    momentum = group["momentum"]
    nesterov = group["nesterov"]
    decay = 1 - scalar_lr * group["weight_decay"]
    updates: list[Tensor] = []
    fused_flags: list[bool] = []
    for param, grad, buffer in zip(params, grads, buffers, strict=True):
        fused = _fusable(param, grad, buffer, momentum)
        fused_flags.append(fused)
        if fused:
            updates.append(_momentum_update(grad, buffer, momentum, nesterov))
        else:
            buffer.lerp_(grad, 1 - momentum)
            updates.append(grad.lerp(buffer, momentum) if nesterov else buffer)
    orthogonalized = _orthogonalize_whole(
        updates,
        shapes,
        mesh,
        group["ns_coefficients"],
        group["ns_steps"],
        group["eps"],
    )
    for param, update, shape, fused in zip(
        params, orthogonalized, shapes, fused_flags, strict=True
    ):
        step_size = -_adjust_lr(scalar_lr, group["adjust_lr_fn"], shape)
        if fused:
            _apply_update(param, update, decay, step_size)
        else:
            param.mul_(decay)
            param.add_(update, alpha=step_size)


def _orthogonalize_whole(
    updates: list[Tensor],
    shapes: list[torch.Size],
    mesh: DeviceMesh,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
) -> list[Tensor]:
    """This rank's rows of each matrix's Newton-Schulz result, run on the whole matrix.

    Costliest matrices first, so each round's matrices cost about the same; rank ``r``
    owns the ``r``-th matrix of each round.
    """
    world = mesh.size()
    rows = [_shard_rows(shape[0], world) for shape in shapes]
    order = sorted(
        range(len(shapes)), key=lambda i: -shapes[i].numel() * min(shapes[i])
    )
    results: dict[int, Tensor] = {}
    for start in range(0, len(order), world):
        owned = order[start : start + world]
        local_results = _orthogonalize_round(
            [updates[i] for i in owned],
            [rows[i] for i in owned],
            [shapes[i][1] for i in owned],
            mesh,
            ns_coefficients,
            ns_steps,
            eps,
        )
        results.update(zip(owned, local_results, strict=True))
    return [results[i] for i in range(len(shapes))]


def _orthogonalize_round(
    updates: list[Tensor],
    rows: list[list[int]],
    columns: list[int],
    mesh: DeviceMesh,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
) -> list[Tensor]:
    """One round: rank ``r`` gathers matrix ``r`` whole, orthogonalizes it, scatters it.

    :param rows: ``rows[m][r]`` is how many rows of matrix ``m`` rank ``r`` holds.
    :return: This rank's rows of each matrix's result.
    """
    group, world, rank = mesh.get_group(), mesh.size(), mesh.get_local_rank()
    padding = [0] * (world - len(updates))
    is_owner = rank < len(updates)
    owned_sizes = (
        [count * columns[rank] for count in rows[rank]] if is_owner else [0] * world
    )
    # Rows travel in bf16: Newton-Schulz starts by casting to bf16, so this is exact.
    whole = _all_to_all(
        torch.cat([update.bfloat16().flatten() for update in updates]),
        [update.numel() for update in updates] + padding,
        owned_sizes,
        group,
    )
    sent_back = whole.new_empty(0)
    if is_owner:
        result = zeropower_via_newtonschulz(
            whole.view(sum(rows[rank]), columns[rank]), ns_coefficients, ns_steps, eps
        )
        sent_back = result.flatten()
    received = [
        counts[rank] * width for counts, width in zip(rows, columns, strict=True)
    ]
    local = _all_to_all(sent_back, owned_sizes, received + padding, group)
    return [
        part.view(counts[rank], width)
        for part, counts, width in zip(
            local.split(received), rows, columns, strict=True
        )
    ]


def _shard_rows(length: int, world: int) -> list[int]:
    """Each rank's rows under ``Shard(0)``: ``torch.chunk``'s, the last ones short."""
    chunk = -(-length // world)
    return [max(0, min(chunk, length - rank * chunk)) for rank in range(world)]


def _all_to_all(
    send: Tensor, send_sizes: list[int], receive_sizes: list[int], group
) -> Tensor:
    """Send ``send_sizes[r]`` elements to rank ``r``; receive them in rank order."""
    received = send.new_empty(sum(receive_sizes))
    dist.all_to_all_single(received, send, receive_sizes, send_sizes, group=group)
    return received
