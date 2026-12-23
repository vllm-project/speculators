"""Muon that orthogonalizes row-sharded matrices whole, each on one rank.

``torch.optim.Muon`` runs Newton-Schulz on FSDP2's row-sharded ``DTensor`` parameters
through DTensor's generic matmul rules, which move rows between ranks inside the
iterations and make the update depend on the world size. Here each matrix's rows go to
one owner rank, which runs torch's Newton-Schulz on the whole matrix and sends the
result's rows back.
"""

from collections import defaultdict
from typing import cast

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard
from torch.optim._muon import _adjust_lr
from torch.optim._muon import muon as torch_muon
from torch.optim.optimizer import _to_scalar

from speculators.train.muon import zeropower_via_newtonschulz

__all__ = ["Muon"]

_HYPERPARAMETERS = (
    "lr",
    "weight_decay",
    "momentum",
    "nesterov",
    "ns_coefficients",
    "ns_steps",
    "eps",
    "adjust_lr_fn",
)


class Muon(torch.optim.Muon):
    """``torch.optim.Muon`` that updates row-sharded matrices exactly as unsharded ones.

    Each rank gathers at most one whole matrix at a time. Parameters that are not
    ``Shard(0)`` ``DTensor``s take torch's own update, and the state is
    ``torch.optim.Muon``'s, so checkpoints load into either.
    """

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params: list[Tensor] = []
            grads: list[Tensor] = []
            buffers: list[Tensor] = []
            has_complex = self._init_group(group, params, grads, buffers)
            hyperparameters = {key: group[key] for key in _HYPERPARAMETERS}
            by_mesh = _row_sharded_by_mesh(params)
            sharded = {i for indices in by_mesh.values() for i in indices}
            rest = [i for i in range(len(params)) if i not in sharded]
            torch_muon(
                [params[i] for i in rest],
                [grads[i] for i in rest],
                [buffers[i] for i in rest],
                **hyperparameters,
                has_complex=has_complex,
            )
            for mesh, indices in by_mesh.items():
                _sharded_muon(
                    mesh,
                    [params[i].shape for i in indices],
                    _local_rows(params, indices),
                    _local_rows(grads, indices),
                    _local_rows(buffers, indices),
                    **hyperparameters,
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
    *,
    lr: float,
    weight_decay: float,
    momentum: float,
    nesterov: bool,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
    adjust_lr_fn: str | None,
) -> None:
    """Torch's single-tensor Muon on local rows, Newton-Schulz on whole matrices."""
    scalar_lr = _to_scalar(lr)
    updates = []
    for grad, buffer in zip(grads, buffers, strict=True):
        buffer.lerp_(grad, 1 - momentum)
        updates.append(grad.lerp(buffer, momentum) if nesterov else buffer)
    orthogonalized = _orthogonalize_whole(
        updates, shapes, mesh, ns_coefficients, ns_steps, eps
    )
    for param, update, shape in zip(params, orthogonalized, shapes, strict=True):
        param.mul_(1 - scalar_lr * weight_decay)
        param.add_(update, alpha=-_adjust_lr(scalar_lr, adjust_lr_fn, shape))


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
